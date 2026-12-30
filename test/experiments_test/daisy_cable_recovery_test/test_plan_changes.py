"""
Numbering the goals of the demo and changing its plan before a run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from coraplex.robot_plans.actions.core.cable_actions import CableRegraspAction
from coraplex.robot_plans.actions.core.robot_body import SetGripperAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.failure_handling import HandledOnFailure
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.exceptions import CableInNoHand
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.interventions import (
    AfterRelease,
    CableInHand,
    EarlyShoulderPanTurn,
    EndRegraspAfterRelease,
    ReleaseAfterHandover,
    ReleaseDecision,
    ReleasingReplanning,
)
from experiments.daisy_cable_recovery.monitors import ObservedGoal, TriggerObservation
from experiments.daisy_cable_replanning.replanning import (
    ReplanningLog,
    ReplanningParameters,
)
from experiments.daisy_cable_replanning.replanning_strategies import NearContact
from experiments.daisy_cable_replanning.shoulder_pan_turn import ShoulderPanTurnPath
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.robot_parts import Arm

from .conftest import DaisyWorkcell

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


@pytest.fixture()
def goal_tracker() -> DemoGoalTracker:
    """
    A tracker about to number the goals of the regrasp.
    """
    tracker = DemoGoalTracker()
    tracker.begin_stage("regrasp")
    return tracker


@pytest.fixture()
def replanning_log(tmp_path: Path, goal_tracker: DemoGoalTracker) -> ReplanningLog:
    """
    A log in the temporary directory.
    """
    return ReplanningLog(
        path=tmp_path / "log.jsonl", trial=0, motion_tracker=goal_tracker
    )


def _regrasp(
    workcell: DaisyWorkcell, transformations: list[PlanTransformation]
) -> CableRegraspAction:
    """
    :return: The regrasp of a cable the left hand holds, rewritten by the
        transformations.
    """
    world = workcell.world
    _attach_cable(workcell, workcell.robot.left_arm)
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world,
            extensions=[
                RobotAccess(robot=workcell.robot),
                PlanRewriting(transformations=transformations),
            ],
        )
    )
    statechart = Statechart(context=executor.context)
    action = CableRegraspAction(
        cable_annotation=workcell.cable, hanger_body=workcell.hanger
    )
    statechart.add_node(node=action)
    executor.prepare(statechart=statechart)
    return action


def _attach_cable(workcell: DaisyWorkcell, arm: Arm) -> None:
    """
    Attach the cable to the tool frame of the arm.
    """
    with workcell.world.modify_world():
        workcell.world.move_branch(
            branch_root=workcell.cable.root, new_parent=arm.end_effector.tool_frame
        )


def _end_of_regrasp(
    workcell: DaisyWorkcell, decision: ReleaseDecision
) -> EndRegraspAfterRelease:
    """
    :return: The node ending a regrasp from the left to the right hand.
    """
    return EndRegraspAfterRelease(
        name="end the regrasp",
        cable=workcell.cable,
        first_arm=workcell.robot.left_arm,
        second_arm=workcell.robot.right_arm,
        decision=decision,
    )


def _started(workcell: DaisyWorkcell, node: StatechartNode) -> None:
    """
    Start the node in a statechart of its own.
    """
    Statechart(context=StatechartContext(world=workcell.world)).add_node(node=node)
    node.on_start()


# %% numbering


def test_the_goals_keep_their_numbers_whatever_changes_the_plan(
    daisy_workcell: DaisyWorkcell,
    goal_tracker: DemoGoalTracker,
    replanning_log: ReplanningLog,
):
    """
    An early release, an early turn and observing every goal leave the numbered goals,
    and lifting the cable after the handover stays goal 5 as in series 18.
    """
    parameters = ReplanningParameters()
    action = _regrasp(
        daisy_workcell,
        [
            ReleaseAfterHandover(),
            EarlyShoulderPanTurn(
                parameters=parameters,
                replanning_log=replanning_log,
                goal=DemoGoal(stage="regrasp", index=2),
                goal_tracker=goal_tracker,
            ),
            TriggerObservation(
                parameters=parameters,
                replanning_log=replanning_log,
                observed_triggers=TriggerObservation.every_trigger(
                    parameters=parameters
                ),
            ),
        ],
    )

    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)
    steps = action.nodes
    turn = steps[steps.index(goals[2]) - 1]

    assert len(goals) == 11
    assert [type(goal) for goal in goals].count(ObservedGoal) == 9
    assert type(goals[4].parent_node) is SetGripperAction
    assert type(goals[5]) is ObservedGoal
    assert type(turn) is Sequence
    assert any(type(node) is ShoulderPanTurnPath for node in turn.descendants)


# %% the hand-over pose


def test_the_hand_over_does_not_follow_the_yaw_of_the_post(
    turned_daisy_workcell: DaisyWorkcell,
):
    """
    With a turned post, the first hand still holds the cable 0.3 m in front and 0.6 m to
    the left of the robot, and both hands spread it from there to the left and right.
    """
    action = _regrasp(turned_daisy_workcell, [])
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)
    holding, right_spread, left_spread = (
        goals[index].goal_pose.position.to_np()[:2] for index in (1, 9, 10)
    )

    assert holding == pytest.approx([action.table_depth / 2, action.table_width / 2])
    assert left_spread - holding == pytest.approx([0.0, 0.3])
    assert right_spread - holding == pytest.approx([0.0, -0.3])


# %% releasing a hand


def test_an_early_release_opens_the_first_hand_before_the_cable_is_lifted(
    daisy_workcell: DaisyWorkcell,
):
    """
    The first hand opens before goal 5, and every goal after it allows replanning.
    """
    action = _regrasp(daisy_workcell, [ReleaseAfterHandover()])
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)
    release = action.nodes[action.nodes.index(goals[5]) - 1]

    assert type(release) is SetGripperAction
    assert (
        release.gripper_configuration.end_effector
        is daisy_workcell.robot.left_arm.end_effector
    )
    assert all(
        goal.allow_replanning for goal in goals[5:] if isinstance(goal, CartesianPose)
    )


def test_release_on_trigger_recovers_only_the_goals_with_both_hands_on_the_cable(
    daisy_workcell: DaisyWorkcell, replanning_log: ReplanningLog
):
    """
    Goals 5 to 10 are recovered.
    """
    action = _regrasp(
        daisy_workcell,
        [
            ReleasingReplanning(
                parameters=ReplanningParameters(),
                replanning_log=replanning_log,
                triggers=[NearContact()],
                cable=daisy_workcell.cable,
                decision=ReleaseDecision(),
            )
        ],
    )
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)

    assert [
        index for index, goal in enumerate(goals) if type(goal) is HandledOnFailure
    ] == [5, 6, 7, 8, 9, 10]


def test_observing_leaves_the_goals_a_release_recovers_to_it(
    daisy_workcell: DaisyWorkcell, replanning_log: ReplanningLog
):
    """
    Goals 5 to 10 are recovered, the pose goals before them are only observed.
    """
    parameters = ReplanningParameters()
    action = _regrasp(
        daisy_workcell,
        [
            TriggerObservation(
                parameters=parameters,
                replanning_log=replanning_log,
                observed_triggers=TriggerObservation.every_trigger(
                    parameters=parameters
                ),
                leaves_out_shared_cable_goals=True,
            ),
            ReleasingReplanning(
                parameters=parameters,
                replanning_log=replanning_log,
                triggers=[NearContact()],
                cable=daisy_workcell.cable,
                decision=ReleaseDecision(),
            ),
        ],
    )
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)

    assert [type(goals[index]) for index in (1, 2, 3)] == [ObservedGoal] * 3
    assert [type(goal) for goal in goals[5:]] == [HandledOnFailure] * 6


@pytest.mark.parametrize(
    "holds_in_second_hand, after_release",
    [(True, AfterRelease.REHANG), (False, AfterRelease.REPEAT_REGRASP)],
)
def test_the_demo_goes_on_by_which_hand_holds_the_cable(
    daisy_workcell: DaisyWorkcell,
    holds_in_second_hand: bool,
    after_release: AfterRelease,
):
    """
    The second hand hangs the cable back; the first one hands it over again.
    """
    arms = (daisy_workcell.robot.left_arm, daisy_workcell.robot.right_arm)
    _attach_cable(daisy_workcell, arms[holds_in_second_hand])
    decision = ReleaseDecision()

    _started(daisy_workcell, _end_of_regrasp(daisy_workcell, decision))

    assert decision.after_release is after_release


def test_a_cable_in_no_hand_is_reported(daisy_workcell: DaisyWorkcell):
    """
    A cable still on its hanger was let go of by both hands.
    """
    with pytest.raises(CableInNoHand):
        _started(daisy_workcell, _end_of_regrasp(daisy_workcell, ReleaseDecision()))


@pytest.mark.parametrize(
    "gripper_state, observation",
    [
        (GripperState.CLOSE, ObservationStateValue.TRUE),
        (GripperState.OPEN, ObservationStateValue.FALSE),
    ],
)
def test_only_a_closed_hand_holds_the_cable_attached_to_it(
    daisy_workcell: DaisyWorkcell,
    gripper_state: GripperState,
    observation: ObservationStateValue,
):
    """
    An open hand holds nothing, even with the cable attached to it.
    """
    arm = daisy_workcell.robot.right_arm
    _attach_cable(daisy_workcell, arm)
    arm.end_effector.get_joint_state_by_type(state_type=gripper_state).apply_to(
        world=daisy_workcell.world
    )
    node = CableInHand(name="in hand", cable=daisy_workcell.cable, arm=arm)

    assert node.on_tick() == observation
