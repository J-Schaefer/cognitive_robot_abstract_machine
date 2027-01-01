"""
Forcing strategies on one goal, watching the arm meanwhile, and telling whether a goal
can be reached at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from cramph.composites import (
    CancelledWhenTrue,
    Sequence,
    StoppedWhenTrue,
    TryInOrder,
)
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.failure_handling import HandledOnFailure
from cramph.node import CancelStatechart
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.exceptions import (
    ContactDuringRecovery,
    GoalUnreachable,
)
from experiments.daisy_cable_recovery.forced_recovery import (
    AttemptRecorder,
    ForcedReplanning,
)
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.interventions import EarlierGoalsOnly
from experiments.daisy_cable_recovery.reachability import (
    GoalReachability,
    UnreachableGoalResponse,
)
from experiments.daisy_cable_recovery.records import (
    AttemptOutcome,
    PathCheck,
    Strategy,
    TrialOutcome,
    TriggerRecorder,
)
from experiments.daisy_cable_recovery.recovery_guard import ArmNewlyNearContact
from experiments.daisy_cable_recovery.trials import TrialSettings
from experiments.daisy_cable_replanning.exceptions import (
    BothHandsHoldTheCable,
    NoShoulderPanTurnWithinJointLimits,
)
from experiments.daisy_cable_replanning.replanning import (
    RefusablePath,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
    RetractAlongRememberedPath,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    NearContact,
    RetryRecovery,
    Stalling,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

from .conftest import DaisyWorkcell
from .test_plan_changes import _regrasp

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


@pytest.fixture()
def recorder(daisy_workcell: DaisyWorkcell) -> AttemptRecorder:
    """
    A recorder of a trial about to perform the regrasp.
    """
    tracker = DemoGoalTracker()
    tracker.begin_stage(stage="regrasp")
    return AttemptRecorder(
        trigger_recorder=TriggerRecorder(
            robot=daisy_workcell.robot, cable=daisy_workcell.cable, goal_tracker=tracker
        ),
        next_triggers=TrialSettings().stopping_monitors,
    )


def _forced(
    recorder: AttemptRecorder,
    tmp_path: Path,
    strategies: list[Strategy],
    response: UnreachableGoalResponse = UnreachableGoalResponse.RECOVER,
) -> ForcedReplanning:
    """
    :return: What forces the strategies on the third goal of the regrasp.
    """
    return ForcedReplanning(
        parameters=ReplanningParameters(),
        replanning_log=ReplanningLog(
            path=tmp_path / "log.jsonl", trial=0, motion_tracker=recorder.goal_tracker
        ),
        triggers=[Stalling(), NearContact()],
        strategies=strategies,
        goal=DemoGoal(stage="regrasp", index=2),
        goal_tracker=recorder.goal_tracker,
        attempt_recorder=recorder,
        unreachable_goal_response=response,
    )


def _replanned(workcell: DaisyWorkcell, *, distance: float) -> ReplannedGoal:
    """
    :param distance: How far from its current place the tool is to be, in metres.
    :return: A goal of the right arm.
    """
    world, arm = workcell.world, workcell.robot.right_arm
    goal_pose = Pose3Dimensional.from_xyz_rpy(
        x=distance, reference_frame=arm.end_effector.tool_frame
    )
    return ReplannedGoal(
        goal=CartesianPose(
            kinematic_chain=KinematicChain(
                root=world.root, tip=arm.end_effector.tool_frame
            ),
            goal_pose=goal_pose,
        ),
        arm=arm,
        robot=workcell.robot,
        world=world,
    )


# %% which goals are recovered


def test_only_the_named_goal_is_recovered_and_the_ones_before_as_usual(
    daisy_workcell: DaisyWorkcell, recorder: AttemptRecorder, tmp_path: Path
):
    """
    With another recovery, goals 1 and 2 are recovered, goal 3 allows it but is not.
    """
    forced = _forced(recorder, tmp_path, [Strategy.RETRY])
    usual = ComposedReplanning(
        parameters=forced.parameters,
        replanning_log=forced.replanning_log,
        triggers=forced.triggers,
        recovery=RetryRecovery(),
    )
    action = _regrasp(
        daisy_workcell,
        [
            EarlierGoalsOnly(
                transformation=usual,
                goal=forced.goal,
                goal_tracker=recorder.goal_tracker,
            ),
            forced,
        ],
    )
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)

    assert [
        index for index, goal in enumerate(goals) if type(goal) is HandledOnFailure
    ] == [1, 2]
    assert goals[2].failure_handling_strategy.maximum_attempts == len(forced.strategies)


# %% steps of an attempt


@pytest.mark.parametrize(
    "distance, response, steps",
    [
        (
            0.0,
            UnreachableGoalResponse.STOP,
            [RetractAlongRememberedPath, RefusablePath],
        ),
        (
            9.0,
            UnreachableGoalResponse.RECOVER,
            [RetractAlongRememberedPath, RefusablePath],
        ),
        (9.0, UnreachableGoalResponse.STOP, [CancelStatechart]),
        (
            9.0,
            UnreachableGoalResponse.RETRACE_AND_STOP,
            [RetractAlongRememberedPath, CancelStatechart],
        ),
    ],
)
def test_an_unreachable_goal_is_given_up_only_if_asked(
    daisy_workcell: DaisyWorkcell,
    recorder: AttemptRecorder,
    tmp_path: Path,
    distance: float,
    response: UnreachableGoalResponse,
    steps: list[type],
):
    """
    A goal nine metres away is given up, after a retrace if wanted, or recovered in
    vain.
    """
    forced = _forced(recorder, tmp_path, [Strategy.PAN_TURN], response)
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=distance))
    insertion = handled.failure_handling_strategy.transformation

    (recovery,) = insertion.nodes_to_insert(plan_node=handled.handled_node)

    assert type(recovery) is Sequence
    moving = [
        node.monitored_node.monitored_node.monitored_node.nodes[1]
        if isinstance(node, StoppedWhenTrue)
        else node
        for node in recovery.nodes
    ]
    assert len(moving) == len(steps)
    assert all(isinstance(node, step) for node, step in zip(moving, steps))
    (attempt,) = recorder.attempts
    assert attempt.strategy is Strategy.PAN_TURN
    assert (attempt.free_goal_configurations > 0) is (distance == 0.0)


@pytest.mark.parametrize("strategy", list(Strategy))
def test_every_strategy_but_the_wrist_turn_retraces_first(
    daisy_workcell: DaisyWorkcell,
    recorder: AttemptRecorder,
    tmp_path: Path,
    strategy: Strategy,
):
    """
    The wrist turn acts where the goal was stopped.
    """
    forced = _forced(recorder, tmp_path, [strategy])
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=0.0))

    (recovery,) = handled.failure_handling_strategy.transformation.nodes_to_insert(
        plan_node=handled.handled_node
    )

    retraces = [
        node
        for step in recovery.nodes
        for node in step.monitored_node.monitored_node.monitored_node.nodes
        if isinstance(node, RetractAlongRememberedPath)
    ]
    assert len(retraces) == (strategy is not Strategy.WRIST_TURN)


@pytest.mark.parametrize(
    "first, is_kept", [(Strategy.WRIST_TURN, True), (Strategy.RETRY, False)]
)
def test_the_way_back_reaches_past_a_strategy_that_did_not_retrace(
    daisy_workcell: DaisyWorkcell,
    recorder: AttemptRecorder,
    tmp_path: Path,
    first: Strategy,
    is_kept: bool,
):
    """
    After a wrist turn the next retrace still ends where the motion began.
    """
    forced = _forced(recorder, tmp_path, [first, Strategy.PAN_TURN])
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=0.0))
    insertion = handled.failure_handling_strategy.transformation
    path, joint = insertion.path, insertion.path.connections[0]
    path.on_start()
    began_at = joint.position
    joint.position = began_at + 0.5
    path.on_tick()

    (recovery,) = insertion.nodes_to_insert(plan_node=handled.handled_node)
    Statechart(context=StatechartContext(world=daisy_workcell.world)).add_node(
        node=recovery
    )
    path.on_start()

    way_back = [positions[0] for positions in path.passed_positions]
    assert way_back[0] == pytest.approx(began_at if is_kept else began_at + 0.5)
    assert way_back[-1] == pytest.approx(began_at + 0.5)


def test_a_stopped_strategy_is_backed_out_of_only_if_another_one_is_left(
    daisy_workcell: DaisyWorkcell, recorder: AttemptRecorder, tmp_path: Path
):
    """
    The first of two strategies can be undone, the last one ends the trial.
    """
    forced = _forced(recorder, tmp_path, [Strategy.PLANNED_PATH, Strategy.PAN_TURN])
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=0.0))
    insertion = handled.failure_handling_strategy.transformation

    (recovery,) = insertion.nodes_to_insert(plan_node=handled.handled_node)
    _, first, taken_or_next = recovery.nodes
    last = taken_or_next.nodes[1].nodes[-1]

    assert type(first) is TryInOrder
    assert type(last) is CancelledWhenTrue


@pytest.mark.parametrize(
    "first, retraces_then", [(Strategy.WRIST_TURN, True), (Strategy.ELBOW_FLIP, False)]
)
def test_a_refused_strategy_hands_over_to_the_next_one_which_retraces_only_once(
    daisy_workcell: DaisyWorkcell,
    recorder: AttemptRecorder,
    tmp_path: Path,
    first: Strategy,
    retraces_then: bool,
):
    """
    The arm retraces before the pan turn unless it did before the refused strategy.
    """
    forced = _forced(recorder, tmp_path, [first, Strategy.PAN_TURN])
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=0.0))
    insertion = handled.failure_handling_strategy.transformation
    (recovery,) = insertion.nodes_to_insert(plan_node=handled.handled_node)
    Statechart(context=StatechartContext(world=daisy_workcell.world)).add_node(
        node=recovery
    )
    taken, following = recovery.nodes[-1].nodes
    start, *steps = following.nodes
    taken.checked_path.refusal = NoShoulderPanTurnWithinJointLimits(
        position=0.0, turn_angle=9.0
    )

    observed = taken.on_tick()
    start.on_start()

    assert observed == ObservationStateValue.FALSE
    assert len(steps) == 1 + retraces_then
    assert [(a.strategy, a.outcome) for a in recorder.attempts[:1]] == [
        (first, AttemptOutcome.REFUSED)
    ]
    assert recorder.attempts[1].strategy is Strategy.PAN_TURN
    assert not insertion.is_applicable(plan_node=handled.handled_node)


# %% reachability


def test_a_goal_is_reachable_where_the_arm_is_and_not_beyond_its_length(
    daisy_workcell: DaisyWorkcell,
):
    """
    The check leaves the arm where it is.
    """
    connections = daisy_workcell.robot.right_arm.active_connections
    before = [connection.position for connection in connections]
    here, far = (
        GoalReachability(
            replanned=_replanned(daisy_workcell, distance=distance),
            parameters=ReplanningParameters(),
        ).free_configurations()
        for distance in (0.0, 9.0)
    )

    assert here
    assert far == []
    assert [connection.position for connection in connections] == before


# %% watching the arm


def test_a_pair_near_contact_from_the_start_does_not_stop_a_recovery(
    daisy_workcell: DaisyWorkcell,
):
    """
    With a distance no pair keeps, everything is in contact from the start.
    """
    near_contact = NearContact().monitor(
        replanned=_replanned(daisy_workcell, distance=0.0),
        parameters=ReplanningParameters(contact_trigger_distance=10.0),
    )
    monitor = ArmNewlyNearContact(
        connections=near_contact.connections, contact_pairs=near_contact.contact_pairs
    )
    Statechart(context=StatechartContext(world=daisy_workcell.world)).add_node(
        node=monitor
    )

    before_start = monitor.on_tick()
    monitor.on_start()

    assert before_start == ObservationStateValue.TRUE
    assert monitor.on_tick() == ObservationStateValue.FALSE


# %% outcomes


def test_a_contact_in_a_recovery_ends_the_trial_as_a_violation():
    """
    It counts like a contact collision avoidance reports.
    """
    error = ContactDuringRecovery(step="wrist flip")

    assert TrialOutcome.from_error(error=error) is TrialOutcome.COLLISION_VIOLATION


@pytest.mark.parametrize(
    "error, outcome",
    [
        (None, AttemptOutcome.GOAL_REACHED),
        (ContactDuringRecovery(step="wrist flip"), AttemptOutcome.CONTACT),
        (GoalUnreachable(goal="regrasp#2"), AttemptOutcome.GOAL_UNREACHABLE),
    ],
)
def test_the_end_of_the_trial_ends_the_running_attempt(
    daisy_workcell: DaisyWorkcell,
    recorder: AttemptRecorder,
    tmp_path: Path,
    error: Exception | None,
    outcome: AttemptOutcome,
):
    """
    A retry needs no path, whatever ended the trial.
    """
    forced = _forced(recorder, tmp_path, [Strategy.RETRY])
    handled = forced.replacement_for(_replanned(daisy_workcell, distance=0.0))
    (recovery,) = handled.failure_handling_strategy.transformation.nodes_to_insert(
        plan_node=handled.handled_node
    )
    Statechart(context=StatechartContext(world=daisy_workcell.world)).add_node(
        node=recovery
    )

    recorder.end_trial(exception=error)

    (attempt,) = recorder.attempts
    assert attempt.outcome is outcome
    assert attempt.path_check is PathCheck.NOT_NEEDED


@pytest.mark.parametrize(
    "refusal, path_check",
    [
        (BothHandsHoldTheCable(arm="right"), PathCheck.BOTH_HANDS_ON_CABLE),
        (
            NoShoulderPanTurnWithinJointLimits(position=0.0, turn_angle=9.0),
            PathCheck.BEYOND_JOINT_LIMITS,
        ),
    ],
)
def test_a_refusal_is_named_by_its_reason(refusal: Exception, path_check: PathCheck):
    """
    Each kind of refusal has a name of its own.
    """
    assert PathCheck.from_refusal(refusal=refusal) is path_check
