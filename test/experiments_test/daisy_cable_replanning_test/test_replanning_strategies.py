"""
Composing replanning strategies from triggers, retreats and recoveries, and recovering a
stuck motion by turning the shoulder pan joint.
"""

from __future__ import annotations

from dataclasses import fields
from math import ceil, pi
from pathlib import Path

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from cramph.composites import Parallel, Sequence, StoppedWhenTrue
from cramph.context import StatechartContext
from cramph.data_types import Framework, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from experiments.daisy_cable_replanning.collisions import (
    ActiveMotionTracker,
    ArmCollisionPairs,
)
from experiments.daisy_cable_replanning.command_line import (
    _parser,
    _replanning_parameters,
    _shoulder_pan_turn,
)
from experiments.daisy_cable_replanning.exceptions import (
    NoShoulderPanTurnWithinJointLimits,
    ReplanningWithoutTrigger,
    RetreatWithoutItsTrigger,
)
from experiments.daisy_cable_replanning.replanning import (
    MovingArm,
    PathSinceMotionStart,
    ProbedJointState,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
    RetractAlongRememberedPath,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ArmNearContact,
    ComposedReplanning,
    NearContact,
    PlannedPathRecovery,
    RetractTarget,
    RetryRecovery,
    RetractToLastSafeJointState,
    ShoulderPanTurnRecovery,
    StalledClearOfCollisions,
    Stalling,
    StallingClearOfCollisions,
)
from experiments.daisy_cable_replanning.shoulder_pan_turn import (
    ShoulderPanTurnPath,
    ShoulderPanTurnSettings,
)
from experiments.daisy_cable_replanning.trials import (
    CableDemoTrial,
    Command,
    TrialFiles,
)
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


def _robot(world: World) -> DAiSy:
    """
    :return: The DAiSy of the world.
    """
    return world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]


def _log(tmp_path: Path) -> ReplanningLog:
    """
    :return: A replanning log in the temporary directory.
    """
    return ReplanningLog(
        path=tmp_path / "log.jsonl", trial=0, motion_tracker=ActiveMotionTracker()
    )


def _turn_path(
    world: World, tmp_path: Path, *, turn_angle: float = pi
) -> ShoulderPanTurnPath:
    """
    :return: The shoulder pan turn of the right arm, unchecked for collisions, in a
        statechart of its own.
    """
    robot = _robot(world)
    path = ShoulderPanTurnPath(
        name="shoulder pan turn",
        connections=robot.right_arm.active_connections,
        moving_arm=MovingArm(arm=robot.right_arm, robot=robot, world=world),
        parameters=ReplanningParameters(),
        replanning_log=_log(tmp_path),
        checks_collisions=False,
        turn_angle=turn_angle,
    )
    Statechart(context=StatechartContext(world=world)).add_node(node=path)
    return path


def _right_arm_goal(world: World) -> CartesianPose:
    """
    :return: A pose goal of the right arm's tool frame.
    """
    return CartesianPose(
        kinematic_chain=KinematicChain(
            root=world.root, tip=_robot(world).right_arm.end_effector.tool_frame
        ),
        goal_pose=Pose3Dimensional(reference_frame=world.root),
    )


def _prepared_plan(world: World, transformation: ComposedReplanning) -> Sequence:
    """
    :return: A plan of one pose goal of the right arm, rewritten by the transformation.
    """
    plan = Sequence(nodes=[_right_arm_goal(world)])
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world,
            extensions=[
                RobotAccess(robot=_robot(world)),
                PlanRewriting(transformations=[transformation]),
            ],
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)
    executor.prepare(statechart=statechart)
    return plan


# %% shoulder pan turn


@pytest.mark.parametrize("pan", [1.2, -0.7])
def test_turn_goes_half_a_turn_towards_zero_with_the_other_joints_held(
    parked_daisy_world: World, tmp_path: Path, pan: float
):
    """
    The turn crosses zero by pi, logged once, with the other joints held.
    """
    path = _turn_path(parked_daisy_world, tmp_path)
    start = np.array([connection.position for connection in path.connections])
    start[0] = pan
    ProbedJointState(world=parked_daisy_world, connections=path.connections).write(
        start
    )
    expected = start.copy()
    expected[0] = pan - np.sign(pan) * pi

    waypoints = path.plan_waypoints()

    assert waypoints[0] == pytest.approx(start)
    assert waypoints[-1] == pytest.approx(expected)
    assert np.max(np.abs(np.diff(waypoints, axis=0))) <= (
        path.parameters.waypoint_spacing + 1e-12
    )
    assert path.replanning_log.path.read_text().count("\n") == 1


def test_turn_past_both_limits_is_refused(parked_daisy_world: World, tmp_path: Path):
    """
    A turn longer than the room on either side is refused.
    """
    limits = _robot(parked_daisy_world).right_arm.active_connections[0].dof.limits
    path = _turn_path(
        parked_daisy_world,
        tmp_path,
        turn_angle=limits.upper.position - limits.lower.position,
    )

    with pytest.raises(NoShoulderPanTurnWithinJointLimits):
        path.plan_waypoints()


def test_the_opposite_turn_is_offered_second_and_only_with_room_for_it(
    parked_daisy_world: World, tmp_path: Path
):
    """
    A pan joint within half a turn of zero can turn either way, one further out cannot.
    """
    path = _turn_path(parked_daisy_world, tmp_path)
    path.tries_opposite_direction = True
    start = np.zeros(len(path.connections))

    start[0] = 1.2
    turns = [goal[0] - start[0] for goal in path.goal_configurations(start=start)]
    start[0] = pi + 0.1
    turns_far_out = [
        goal[0] - start[0] for goal in path.goal_configurations(start=start)
    ]

    assert turns == pytest.approx([-pi, pi])
    assert turns_far_out == pytest.approx([-pi])


def test_a_refused_path_leaves_the_arm_where_it_is_if_asked(
    parked_daisy_world: World, tmp_path: Path
):
    """
    The refusal is kept, and the only waypoint is where the arm is.
    """
    limits = _robot(parked_daisy_world).right_arm.active_connections[0].dof.limits
    path = _turn_path(
        parked_daisy_world,
        tmp_path,
        turn_angle=limits.upper.position - limits.lower.position,
    )
    path.stays_when_refused = True

    (waypoint,) = path.plan_waypoints()

    assert waypoint == pytest.approx(
        [connection.position for connection in path.connections]
    )
    assert type(path.refusal) is NoShoulderPanTurnWithinJointLimits
    assert path.chosen_goal is None


# %% near contact


def _near_contact_monitor(world: World, distance: float) -> ArmNearContact:
    """
    :return: A monitor of the right arm counting every checked pair closer than the
        distance as in contact, in a statechart of its own.
    """
    robot = _robot(world)
    pairs = ArmCollisionPairs(world=world, robot=robot)
    monitor = ArmNearContact(
        name="near contact",
        connections=robot.right_arm.active_connections,
        contact_pairs=CollisionMatrix(
            collision_checks={
                CollisionCheck(
                    body_a=check.body_a, body_b=check.body_b, distance=distance
                )
                for check in pairs.collision_matrix_of(
                    robot.right_arm, distance
                ).collision_checks
            }
        ),
    )
    Statechart(context=StatechartContext(world=world)).add_node(node=monitor)
    return monitor


@pytest.mark.parametrize(
    "distance, observation",
    [(0.0, ObservationStateValue.FALSE), (10.0, ObservationStateValue.TRUE)],
)
def test_near_contact_observes_whether_a_pair_is_closer_than_its_distance(
    parked_daisy_world: World, distance: float, observation: ObservationStateValue
):
    """
    The monitor observes True exactly while a pair is closer than its distance.
    """
    monitor = _near_contact_monitor(parked_daisy_world, distance)

    assert monitor.on_tick() == observation


def test_near_contact_trigger_checks_the_arm_pairs_at_the_trigger_distance(
    parked_daisy_world: World,
):
    """
    The trigger checks every pair of the arm at the contact trigger distance.
    """
    robot = _robot(parked_daisy_world)
    parameters = ReplanningParameters(contact_trigger_distance=0.004)
    replanned = ReplannedGoal(
        goal=_right_arm_goal(parked_daisy_world),
        arm=robot.right_arm,
        robot=robot,
        world=parked_daisy_world,
    )

    monitor = NearContact().monitor(replanned=replanned, parameters=parameters)

    assert monitor.connections == robot.right_arm.active_connections
    assert {check.distance for check in monitor.contact_pairs.collision_checks} == {
        parameters.contact_trigger_distance
    }


# %% stall clear of collisions


def _held_back_stall_monitor(
    world: World, clearance: float
) -> StalledClearOfCollisions:
    """
    :return: The monitor of the stall-clear-of-collisions trigger of a pose goal of the
        right arm that a stronger task holds where it is, after the stall timeout ran
        out twice.
    """
    robot = _robot(world)
    parameters = ReplanningParameters()
    goal = _right_arm_goal(world)
    monitor = StallingClearOfCollisions(clearance=clearance).monitor(
        replanned=ReplannedGoal(
            goal=goal, arm=robot.right_arm, robot=robot, world=world
        ),
        parameters=parameters,
    )
    motion_control = MotionControl()
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[motion_control]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=goal)
    statechart.add_node(node=monitor)
    statechart.add_node(
        node=JointPositionList(
            goal_state=JointState.from_mapping(
                mapping={
                    connection: connection.position
                    for connection in robot.right_arm.active_connections
                }
            ),
            name="holding back",
            weight=goal.weight * 100,
        )
    )
    executor.compile(statechart=statechart)
    control_cycle = motion_control.qp_controller_config.control_time_step
    for _ in range(
        2 * ceil(parameters.stagnation_timeout / control_cycle.total_seconds())
    ):
        executor.tick()
    return monitor


@pytest.mark.parametrize(
    "clearance, observation",
    [(0.0, ObservationStateValue.TRUE), (10.0, ObservationStateValue.FALSE)],
)
def test_stall_counts_only_while_no_pair_of_the_arm_is_close(
    parked_daisy_world: World, clearance: float, observation: ObservationStateValue
):
    """
    A held-back goal of the parked arm stalls clear of collisions unless the clearance
    makes every pair close.
    """
    monitor = _held_back_stall_monitor(parked_daisy_world, clearance)

    assert monitor.stalled.observation_state == ObservationStateValue.TRUE
    assert monitor.observation_state == observation


def test_stall_clear_of_collisions_checks_the_buffer_zones_plus_the_clearance(
    parked_daisy_world: World,
):
    """
    A pair counts as close within Giskard's buffer zone of the pair plus the clearance.
    """
    robot = _robot(parked_daisy_world)
    trigger = StallingClearOfCollisions(clearance=0.02)
    manager = parked_daisy_world.collision_manager

    monitor = trigger.monitor(
        replanned=ReplannedGoal(
            goal=_right_arm_goal(parked_daisy_world),
            arm=robot.right_arm,
            robot=robot,
            world=parked_daisy_world,
        ),
        parameters=ReplanningParameters(),
    )

    checks = monitor.near_collision.contact_pairs.collision_checks
    assert checks
    assert all(
        check.distance
        == manager.get_buffer_zone_distance(body_a=check.body_a, body_b=check.body_b)
        + trigger.clearance
        for check in checks
    )


def test_trial_adds_the_stall_clear_of_collisions_trigger_after_the_others(
    tmp_path: Path,
):
    """
    A trial asked to stop on stalls clear of collisions adds that trigger to the others.
    """
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replans_on_stagnation=True,
        replans_on_contact=True,
        replans_on_stall_clear_of_collisions=True,
    )

    (transformation,) = trial._plan_transformations(ActiveMotionTracker())

    assert [type(trigger) for trigger in transformation.triggers] == [
        Stalling,
        NearContact,
        StallingClearOfCollisions,
    ]


# %% retracing the whole motion


def test_retracing_the_whole_motion_remembers_every_control_cycle(
    parked_daisy_world: World,
):
    """
    The whole-motion retreat remembers every control cycle and turns avoidance off.
    """
    retreat = RetractTarget.WHOLE_MOTION.retreat(parameters=ReplanningParameters())
    robot = _robot(parked_daisy_world)
    tracker = PathSinceMotionStart(
        name="path since motion start",
        connections=robot.right_arm.active_connections,
        waypoint_spacing=retreat.waypoint_spacing,
    )
    Statechart(context=StatechartContext(world=parked_daisy_world)).add_node(
        node=tracker
    )
    tracker.on_start()

    for _ in range(3):
        tracker.on_tick()

    assert len(tracker.passed_positions) == 4
    assert not retreat.avoids_collisions


# %% composed strategy


@pytest.mark.parametrize("avoids_collisions", [True, False])
def test_stalling_or_contact_retraces_the_motion_and_turns_the_shoulder_pan(
    parked_daisy_world: World, tmp_path: Path, avoids_collisions: bool
):
    """
    Both triggers stop the goal, which is recovered by a retrace and a turn.
    """
    parameters = ReplanningParameters()
    plan = _prepared_plan(
        parked_daisy_world,
        ComposedReplanning(
            parameters=parameters,
            replanning_log=_log(tmp_path),
            triggers=[Stalling(), NearContact()],
            retreat=RetractTarget.WHOLE_MOTION.retreat(parameters=parameters),
            recovery=ShoulderPanTurnRecovery(avoids_collisions=avoids_collisions),
        ),
    )

    (handled,) = plan.nodes
    stopped_on_contact = handled.handled_node
    stopped_on_stall = stopped_on_contact.monitored_node
    remembering = stopped_on_stall.monitored_node
    retrace, turn = handled.failure_handling_strategy.transformation.steps
    assert type(stopped_on_contact) is StoppedWhenTrue
    assert type(stopped_on_contact.monitor) is ArmNearContact
    assert type(stopped_on_stall.monitor) is Stalled
    assert [type(node) for node in remembering.nodes] == [
        CartesianPose,
        PathSinceMotionStart,
    ]
    assert remembering.nodes[1].waypoint_spacing == 0.0
    assert type(retrace) is Parallel
    if avoids_collisions:
        assert type(turn) is ShoulderPanTurnPath
        assert not turn.checks_collisions
    else:
        (turn_path,) = [
            node for node in turn.nodes if type(node) is ShoulderPanTurnPath
        ]
        assert turn_path.checks_collisions


def test_a_retry_only_retraces(parked_daisy_world: World, tmp_path: Path):
    """
    The recovery without a motion leaves the retrace as the only step.
    """
    parameters = ReplanningParameters()
    plan = _prepared_plan(
        parked_daisy_world,
        ComposedReplanning(
            parameters=parameters,
            replanning_log=_log(tmp_path),
            triggers=[Stalling()],
            retreat=RetractTarget.WHOLE_MOTION.retreat(parameters=parameters),
            recovery=RetryRecovery(),
        ),
    )

    (handled,) = plan.nodes
    (retrace,) = handled.failure_handling_strategy.transformation.steps
    assert any(type(node) is RetractAlongRememberedPath for node in retrace.nodes)


def test_a_strategy_without_trigger_is_refused(tmp_path: Path):
    """
    A strategy without a trigger is refused when it is composed.
    """
    with pytest.raises(ReplanningWithoutTrigger):
        ComposedReplanning(
            parameters=ReplanningParameters(),
            replanning_log=_log(tmp_path),
            triggers=[],
            recovery=PlannedPathRecovery(avoids_collisions=False),
        )


def test_retracting_to_the_last_safe_joint_state_needs_its_trigger(
    parked_daisy_world: World, tmp_path: Path
):
    """
    The retreat to the last safe joint state needs the illegal joint state trigger.
    """
    transformation = ComposedReplanning(
        parameters=ReplanningParameters(),
        replanning_log=_log(tmp_path),
        triggers=[Stalling()],
        retreat=RetractToLastSafeJointState(avoids_collisions=True),
        recovery=PlannedPathRecovery(avoids_collisions=True),
    )

    with pytest.raises(RetreatWithoutItsTrigger):
        _prepared_plan(parked_daisy_world, transformation)


# %% command line


@pytest.mark.parametrize("avoids_collisions", [True, False])
def test_trial_command_line_carries_contact_and_shoulder_pan_turn(
    tmp_path: Path, avoids_collisions: bool
):
    """
    The trial's command line carries the contact trigger and the turn settings.
    """
    settings = ShoulderPanTurnSettings(
        avoids_collisions=avoids_collisions,
        tries_opposite_direction=not avoids_collisions,
    )
    parameters = ReplanningParameters(contact_trigger_distance=0.002)
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replans_on_stagnation=True,
        replans_on_contact=True,
        replans_on_stall_clear_of_collisions=True,
        retract_target=RetractTarget.WHOLE_MOTION,
        shoulder_pan_turn=settings,
        replanning_parameters=parameters,
    )
    arguments = _parser().parse_args(
        trial.command_line[trial.command_line.index(Command.TRIAL) :]
    )

    assert arguments.replans_on_contact
    assert arguments.replans_on_stall_clear_of_collisions
    assert arguments.retract_target == RetractTarget.WHOLE_MOTION
    assert _shoulder_pan_turn(arguments) == settings
    assert _replanning_parameters(arguments) == parameters


# %% ticking framework


@pytest.mark.parametrize(
    "node_type", [PathSinceMotionStart, ArmNearContact, StalledClearOfCollisions]
)
def test_monitors_of_the_replanning_are_ticked_by_giskard(node_type: type) -> None:
    """
    A monitor listing a base without a framework first would be ticked by its parent's.
    """
    defaults = {field.name: field.default for field in fields(node_type)}
    assert defaults["ticking_framework"] is Framework.GISKARDPY
