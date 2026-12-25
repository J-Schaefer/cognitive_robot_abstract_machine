"""
Replanning the motions of the cable demo that collision avoidance leaves stuck.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.plans.plan_transformation import PlanRewriting
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.failure_handling import HandledOnFailure
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from experiments.daisy_cable_replanning.collisions import (
    ActiveMotionTracker,
    ArmCollisionPairs,
)
from experiments.daisy_cable_replanning.command_line import (
    _parser,
    _replanning_parameters,
)
from experiments.daisy_cable_replanning.replanning import (
    PathSinceLastClearJointState,
    PathSinceMotionStart,
    ProbedJointState,
    ReplanningLog,
    ReplanningParameters,
    RetractAlongRememberedPath,
    StallWatchedJoints,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    PlannedPathRecovery,
    RetractTarget,
    Stalling,
)
from experiments.daisy_cable_replanning.trials import (
    CableDemoTrial,
    Command,
    TrialFiles,
)
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForBodies,
)
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyJoint
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% collision pairs


def test_arm_pairs_ignore_temporary_rules_allowing_the_arm_to_collide(
    parked_daisy_world: World,
):
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    pairs = ArmCollisionPairs(world=parked_daisy_world, robot=robot)
    checked_before = pairs.collision_matrix_of(robot.right_arm, 0.0).collision_checks
    parked_daisy_world.collision_manager.add_temporary_rule(
        rule=AllowCollisionForBodies(bodies=pairs.bodies_of_arm[robot.right_arm])
    )

    checked_after = pairs.collision_matrix_of(robot.right_arm, 0.0).collision_checks

    assert checked_before != set()
    assert checked_after == checked_before


# %% path since the last clear joint state


def _clearance_tracker(world: World, clearance: float) -> PathSinceLastClearJointState:
    """
    :return: A tracker of the right arm that counts a joint state as clear while every
        pair of the arm's bodies keeps the clearance.
    """
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
    pairs = ArmCollisionPairs(world=world, robot=robot)
    return PathSinceLastClearJointState(
        name="path since last clear joint state",
        connections=robot.right_arm.active_connections,
        clearances=CollisionMatrix(
            collision_checks={
                CollisionCheck(
                    body_a=check.body_a, body_b=check.body_b, distance=clearance
                )
                for check in pairs.collision_matrix_of(
                    robot.right_arm, clearance
                ).collision_checks
            }
        ),
        waypoint_spacing=ReplanningParameters().waypoint_spacing,
    )


def _run_in_a_statechart(world: World, node: StatechartNode) -> None:
    """
    Add the node to a statechart of the world and start it, as the statechart does when
    the node starts running.
    """
    Statechart(context=StatechartContext(world=world)).add_node(node=node)
    node.on_start()


def _move_right_arm(
    world: World, tracker: PathSinceMotionStart, step: float
) -> np.ndarray:
    """
    :return: The positions the right arm was moved to, every joint the step further.
    """
    positions = np.array([connection.position for connection in tracker.connections])
    moved = positions + step
    ProbedJointState(world=world, connections=tracker.connections).write(moved)
    return moved


def test_tracker_restarts_the_path_while_the_arm_keeps_the_clearance(
    parked_daisy_world: World,
):
    tracker = _clearance_tracker(parked_daisy_world, clearance=0.0)
    _run_in_a_statechart(parked_daisy_world, tracker)

    moved = _move_right_arm(
        parked_daisy_world, tracker, step=2 * tracker.waypoint_spacing
    )
    tracker.on_tick()

    assert tracker.passed_positions == [pytest.approx(moved)]


def test_tracker_extends_the_path_while_the_arm_does_not_keep_the_clearance(
    parked_daisy_world: World,
):
    tracker = _clearance_tracker(parked_daisy_world, clearance=10.0)
    start = np.array([connection.position for connection in tracker.connections])
    _run_in_a_statechart(parked_daisy_world, tracker)

    _move_right_arm(parked_daisy_world, tracker, step=tracker.waypoint_spacing / 2)
    tracker.on_tick()
    long_step = _move_right_arm(
        parked_daisy_world, tracker, step=tracker.waypoint_spacing
    )
    tracker.on_tick()

    assert tracker.passed_positions == [pytest.approx(start), pytest.approx(long_step)]


def test_retract_follows_the_path_back_to_the_last_clear_joint_state(
    parked_daisy_world: World,
):
    tracker = _clearance_tracker(parked_daisy_world, clearance=10.0)
    _run_in_a_statechart(parked_daisy_world, tracker)
    for _ in range(3):
        _move_right_arm(parked_daisy_world, tracker, step=tracker.waypoint_spacing)
        tracker.on_tick()
    retract = RetractAlongRememberedPath(name="retract", monitor=tracker)

    waypoints = retract.plan_waypoints()

    assert retract.connections == tracker.connections
    assert len(waypoints) == 4
    assert waypoints == list(reversed(tracker.passed_positions))


def test_path_since_motion_start_keeps_the_whole_path_while_the_arm_is_clear(
    parked_daisy_world: World,
):
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    tracker = PathSinceMotionStart(
        name="path since motion start",
        connections=robot.right_arm.active_connections,
        waypoint_spacing=ReplanningParameters().waypoint_spacing,
    )
    start = np.array([connection.position for connection in tracker.connections])
    _run_in_a_statechart(parked_daisy_world, tracker)

    first = _move_right_arm(parked_daisy_world, tracker, step=tracker.waypoint_spacing)
    tracker.on_tick()
    second = _move_right_arm(parked_daisy_world, tracker, step=tracker.waypoint_spacing)
    tracker.on_tick()

    assert tracker.passed_positions == [
        pytest.approx(start),
        pytest.approx(first),
        pytest.approx(second),
    ]


# %% plan transformation


def _stagnation_replanning(
    tmp_path: Path,
    parameters: ReplanningParameters,
    retract_target: RetractTarget | None = None,
) -> ComposedReplanning:
    """
    :return: Replanning of stalled goals by OMPL, after retracting to the target if one
        is given.
    """
    return ComposedReplanning(
        parameters=parameters,
        replanning_log=ReplanningLog(
            path=tmp_path / "log.jsonl", trial=0, motion_tracker=ActiveMotionTracker()
        ),
        triggers=[Stalling()],
        retreat=(
            None
            if retract_target is None
            else retract_target.retreat(parameters=parameters)
        ),
        recovery=PlannedPathRecovery(avoids_collisions=False),
    )


@pytest.mark.parametrize("retract_target", [None, *RetractTarget])
def test_stagnation_replanning_puts_a_copy_of_the_goal_under_failure_handling(
    parked_daisy_world: World,
    tmp_path: Path,
    retract_target: RetractTarget | None,
):
    """
    Every retract target keeps the goal's pose and tool frame under failure handling.
    """
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    original = CartesianPose(
        kinematic_chain=KinematicChain(
            root=parked_daisy_world.root, tip=robot.right_arm.end_effector.tool_frame
        ),
        goal_pose=Pose3Dimensional(reference_frame=parked_daisy_world.root),
    )
    plan = Sequence(nodes=[original])
    transformation = _stagnation_replanning(
        tmp_path, ReplanningParameters(), retract_target
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=parked_daisy_world,
            extensions=[
                RobotAccess(robot=robot),
                PlanRewriting(transformations=[transformation]),
            ],
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)

    executor.prepare(statechart=statechart)

    (handled,) = plan.nodes
    goals = [node for node in plan.descendants if isinstance(node, CartesianPose)]
    assert type(handled) is HandledOnFailure
    assert [goal in handled.descendants for goal in goals] == [True]
    assert [(goal.goal_pose, goal.kinematic_chain.tip) for goal in goals] == [
        (original.goal_pose, original.kinematic_chain.tip)
    ]


@pytest.mark.parametrize(
    "stall_watched_joints",
    [None, StallWatchedJoints.ARM, StallWatchedJoints.ELBOW_AND_WRIST],
)
def test_stall_waits_for_the_chosen_arm_joints(
    parked_daisy_world: World,
    tmp_path: Path,
    stall_watched_joints: StallWatchedJoints | None,
):
    """
    The stall trigger waits for the joints the parameters name.
    """
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    plan = Sequence(
        nodes=[
            CartesianPose(
                kinematic_chain=KinematicChain(
                    root=parked_daisy_world.root,
                    tip=robot.right_arm.end_effector.tool_frame,
                ),
                goal_pose=Pose3Dimensional(reference_frame=parked_daisy_world.root),
            )
        ]
    )
    parameters = ReplanningParameters(
        stall_watched_joints=stall_watched_joints, joint_standstill_velocity=0.02
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=parked_daisy_world,
            extensions=[
                RobotAccess(robot=robot),
                PlanRewriting(
                    transformations=[_stagnation_replanning(tmp_path, parameters)]
                ),
            ],
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)

    executor.prepare(statechart=statechart)

    (stalled,) = [node for node in plan.descendants if isinstance(node, Stalled)]
    joints = {
        None: [],
        StallWatchedJoints.ARM: [
            DAiSyJoint.RIGHT_SHOULDER_PAN,
            DAiSyJoint.RIGHT_SHOULDER_LIFT,
            DAiSyJoint.RIGHT_ELBOW,
            DAiSyJoint.RIGHT_WRIST_1,
            DAiSyJoint.RIGHT_WRIST_2,
            DAiSyJoint.RIGHT_WRIST_3,
        ],
        StallWatchedJoints.ELBOW_AND_WRIST: [
            DAiSyJoint.RIGHT_ELBOW,
            DAiSyJoint.RIGHT_WRIST_1,
            DAiSyJoint.RIGHT_WRIST_2,
            DAiSyJoint.RIGHT_WRIST_3,
        ],
    }[stall_watched_joints]
    assert stalled.moving_degrees_of_freedom == [
        parked_daisy_world.get_connection_by_name(name=joint).dof for joint in joints
    ]
    assert stalled.standstill_velocity == parameters.joint_standstill_velocity


@pytest.mark.parametrize(
    "stall_watched_joints, executor_watched_joints",
    [
        (None, StallWatchedJoints.ELBOW_AND_WRIST),
        (StallWatchedJoints.ARM, StallWatchedJoints.ARM),
        (StallWatchedJoints.ELBOW_AND_WRIST, StallWatchedJoints.ELBOW_AND_WRIST),
    ],
)
def test_the_executor_of_a_trial_waits_for_the_joints_of_both_arms(
    parked_daisy_world: World,
    tmp_path: Path,
    stall_watched_joints: StallWatchedJoints | None,
    executor_watched_joints: StallWatchedJoints,
):
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replanning_parameters=ReplanningParameters(
            stall_watched_joints=stall_watched_joints
        ),
    )

    assert trial.stall_watched_degrees_of_freedom(robot=robot) == [
        connection.dof
        for arm in robot.all_arms
        for connection in executor_watched_joints.watched_connections(arm=arm)
    ]


def test_trial_command_line_carries_the_stall_parameters(tmp_path: Path):
    parameters = ReplanningParameters(
        stall_watched_joints=StallWatchedJoints.ELBOW_AND_WRIST,
        joint_standstill_velocity=0.02,
    )
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replans_on_stagnation=True,
        replanning_parameters=parameters,
    )
    arguments = trial.command_line[trial.command_line.index(Command.TRIAL) :]

    assert _replanning_parameters(_parser().parse_args(arguments)) == parameters


def test_a_goal_that_does_not_allow_replanning_is_left_as_it_is(
    parked_daisy_world: World, tmp_path: Path
):
    """
    A goal that forbids replanning is not rewritten.
    """
    robot = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    transformation = _stagnation_replanning(tmp_path, ReplanningParameters())

    assert not transformation.is_applicable(
        plan_node=CartesianPose(
            kinematic_chain=KinematicChain(
                root=parked_daisy_world.root,
                tip=robot.right_arm.end_effector.tool_frame,
            ),
            goal_pose=Pose3Dimensional(reference_frame=parked_daisy_world.root),
            allow_replanning=False,
        )
    )


# %% whole demo


def _trial(
    tmp_path: Path,
    name: str,
    replans_on_stagnation: bool,
    retract_target: RetractTarget | None = None,
) -> CableDemoTrial:
    return CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path / name, number=0),
        collision_avoidance=True,
        replans_on_stagnation=replans_on_stagnation,
        retract_target=retract_target,
    )


def test_collision_avoidance_alone_gets_stuck(tmp_path: Path):
    with pytest.raises(MotionMadeNoProgress):
        _trial(tmp_path, "avoidance", replans_on_stagnation=False).run()


def test_replanning_on_stagnation_completes_the_demo_without_collision(
    tmp_path: Path,
):
    trial = _trial(tmp_path, "replanning", replans_on_stagnation=True)

    trial.run()

    assert trial.files.collisions.read_text() == ""
    assert trial.files.replanning.read_text().count("\n") >= 1


def test_retracting_before_replanning_completes_the_demo_without_collision(
    tmp_path: Path,
):
    trial = _trial(
        tmp_path,
        "retracting",
        replans_on_stagnation=True,
        retract_target=RetractTarget.LAST_CLEAR_STATE,
    )

    trial.run()

    assert trial.files.collisions.read_text() == ""
    assert trial.files.replanning.read_text().count("\n") >= 1


def test_retracing_recent_steps_before_replanning_completes_the_demo_without_collision(
    tmp_path: Path,
):
    trial = _trial(
        tmp_path,
        "retracing",
        replans_on_stagnation=True,
        retract_target=RetractTarget.RECENT_STEPS,
    )

    trial.run()

    assert trial.files.collisions.read_text() == ""
    assert trial.files.replanning.read_text().count("\n") >= 1


def test_running_a_trial_again_replaces_the_logs_of_the_earlier_run(tmp_path: Path):
    trial = _trial(tmp_path, "again", replans_on_stagnation=False)
    trial.files.directory.mkdir(parents=True)
    stale_line = "stale entry of an earlier run\n"
    for log in (trial.files.collisions, trial.files.replanning):
        log.write_text(stale_line)

    with pytest.raises(MotionMadeNoProgress):
        trial.run()

    assert stale_line not in trial.files.collisions.read_text()
    assert not trial.files.replanning.exists()
