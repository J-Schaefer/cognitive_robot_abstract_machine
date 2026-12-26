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
from cramph.failure_handling import HandledOnFailure
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.exceptions import HandoverNotComplete
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.interventions import (
    CableHandoverCheck,
    EarlyShoulderPanTurn,
    ReleaseAfterHandover,
    ReleasingReplanning,
)
from experiments.daisy_cable_recovery.monitors import ObservedGoal, TriggerObservation
from experiments.daisy_cable_replanning.replanning import (
    ReplanningLog,
    ReplanningParameters,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    NearContact,
    RetractTarget,
    ShoulderPanTurnRecovery,
)
from experiments.daisy_cable_replanning.shoulder_pan_turn import ShoulderPanTurnPath
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from semantic_digital_twin.robots.daisy import DAiSy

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
    with world.modify_world():
        world.move_branch(
            branch_root=workcell.cable.root,
            new_parent=workcell.robot.left_arm.end_effector.tool_frame,
        )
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


def _numbered_goal_types(action: CableRegraspAction) -> list[str]:
    """
    :return: The names of the numbered goals of the regrasp.
    """
    return [
        node.name
        for node in DemoGoalTracker.numbered_goals(statechart=action.statechart)
    ]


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
    Goals 5 to 10 are recovered by checking the handover, opening the left hand,
    retreating and turning.
    """
    parameters = ReplanningParameters()
    action = _regrasp(
        daisy_workcell,
        [
            ReleasingReplanning(
                parameters=parameters,
                replanning_log=replanning_log,
                triggers=[NearContact()],
                retreat=RetractTarget.WHOLE_MOTION.retreat(parameters=parameters),
                recovery=ShoulderPanTurnRecovery(avoids_collisions=False),
                cable=daisy_workcell.cable,
            )
        ],
    )
    goals = DemoGoalTracker.numbered_goals(statechart=action.statechart)
    recovered = [
        index for index, goal in enumerate(goals) if type(goal) is HandledOnFailure
    ]
    check, release, *retreat_and_recovery = goals[
        5
    ].failure_handling_strategy.transformation.steps

    assert recovered == [5, 6, 7, 8, 9, 10]
    assert check.releasing_arm is daisy_workcell.robot.left_arm
    assert check.holding_arm is daisy_workcell.robot.right_arm
    assert (
        release.gripper_configuration.end_effector is check.releasing_arm.end_effector
    )
    assert len(retreat_and_recovery) == 2


def test_a_hand_is_not_released_while_the_other_one_does_not_hold_the_cable(
    daisy_workcell: DaisyWorkcell,
):
    """
    A cable still on its hanger is held by no hand, so none is released.
    """
    check = CableHandoverCheck(
        name="other hand holds the cable",
        cable=daisy_workcell.cable,
        releasing_arm=daisy_workcell.robot.left_arm,
        holding_arm=daisy_workcell.robot.right_arm,
    )
    Statechart(context=StatechartContext(world=daisy_workcell.world)).add_node(
        node=check
    )

    with pytest.raises(HandoverNotComplete):
        check.on_start()
