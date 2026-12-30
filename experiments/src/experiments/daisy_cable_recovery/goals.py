"""
Naming the goals of the cable demo the same in every run, whatever recoveries run
between them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from coraplex.robot_plans.actions.core.cable_actions import CableRegraspAction
from coraplex.robot_plans.actions.core.robot_body import SetGripperAction
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.exceptions import UnknownDemoGoal
from experiments.daisy_cable_replanning.collisions import (
    ActiveMotionTracker,
    MotionLabel,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from semantic_digital_twin.datastructures.definitions import GripperState
from typing_extensions import Self

# %% names


@dataclass(frozen=True, order=True, kw_only=True)
class DemoGoal:
    """
    A goal of the cable demo, written like ``regrasp#5``.
    """

    stage: str
    """
    The stage of the demo the goal belongs to.
    """

    index: int
    """
    The place of the goal among the numbered goals of its stage, starting at 0.
    """

    @classmethod
    def from_text(cls, *, text: str) -> Self:
        """
        :param text: A goal as :meth:`__str__` writes it.
        """
        stage, index = text.split("#")
        return cls(stage=stage, index=int(index))

    def __str__(self) -> str:
        """
        :return: The goal as :meth:`from_text` reads it.
        """
        return f"{self.stage}#{self.index}"


# %% tracking


@dataclass(kw_only=True)
class DemoGoalTracker(ActiveMotionTracker):
    """
    Keeps the goal of the demo that started last and how often it was started.

    Differs from :class:`ActiveMotionTracker` in numbering the goals by their place in
    the plan, so a goal that runs again after a recovery keeps its number.
    """

    attempt: int = 0
    """
    How often the active goal was started, including this time.
    """

    _goals: list[StatechartNode] = field(default_factory=list, init=False)
    """
    The numbered goals of the running stage, in the order of their numbers.
    """

    _attempts: Counter[DemoGoal] = field(default_factory=Counter, init=False)
    """
    How often each goal was started, also counting earlier runs of a repeated stage.
    """

    _begun_stages: set[str] = field(default_factory=set, init=False)
    """
    The stages that began so far, including the running one.
    """

    @property
    def active_goal(self) -> DemoGoal | None:
        """
        :return: The goal that started last, ``None`` before the first one.
        """
        if self.active_motion is None:
            return None
        return DemoGoal(stage=self.active_motion.stage, index=self.active_motion.index)

    @property
    def active_node(self) -> StatechartNode | None:
        """
        :return: The node of the running stage's goal that started last, ``None`` before
            the first one.
        """
        if self.active_goal is None or self.active_goal.stage != self.stage:
            return None
        return self._goals[self.active_goal.index]

    def is_running(self, *, goal: DemoGoal) -> bool:
        """
        :param goal: A goal of the demo.
        :return: Whether the goal ran after the latest tick, rather than a recovery.
        """
        return goal.stage == self.stage and any(
            self._goals[goal.index] is node for node in self._running_motions
        )

    def begin_stage(self, *, stage: str) -> None:
        """
        Differs from :meth:`ActiveMotionTracker.begin_stage` in remembering the stages
        that began.
        """
        super().begin_stage(stage=stage)
        self._begun_stages.add(self.stage)

    def is_being_recovered(self, *, goal: DemoGoal) -> bool:
        """
        :param goal: A goal of the demo.
        :return: Whether the goal started and is to run again, but does not run after the
            latest tick.
        """
        return (
            self.active_goal == goal
            and self.active_node is not None
            and self.active_node.life_cycle_state == LifeCycleValue.NOT_STARTED
        )

    def runs_before(self, *, node: StatechartNode, goal: DemoGoal) -> bool:
        """
        :param node: A goal of the stage that is running or about to run.
        :param goal: A goal of the demo.
        :return: Whether the plan runs the node before the goal.
        """
        if goal.stage != self.stage:
            return goal.stage not in self._begun_stages
        numbered = self.numbered_goals(statechart=node.statechart)
        return node in numbered[: goal.index]

    def after_compile(self, *, executor: StatechartExecutor) -> None:
        """
        Number the goals of the stage about to run.
        """
        self._goals = self.numbered_goals(statechart=executor.statechart)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`after_compile` in keeping the numbers, since what joins a
        running plan recovers one of its goals.
        """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`ActiveMotionTracker.after_tick` in labelling a goal by its
        number and counting its attempts.
        """
        running = {
            node
            for node in self._goals
            if node.life_cycle_state == LifeCycleValue.RUNNING
        }
        for index, node in enumerate(self._goals):
            if node not in running or node in self._running_motions:
                continue
            self.active_motion = MotionLabel(
                stage=self.stage,
                index=index,
                action=type(node.parent_node).__name__,
                motion=node.name,
            )
            self._attempts[self.active_goal] += 1
            self.attempt = self._attempts[self.active_goal]
        self._running_motions = running

    def check_has_goal(self, *, goal: DemoGoal) -> None:
        """
        :param goal: A goal of the stage about to run.
        :raises UnknownDemoGoal: If the stage has no goal of that number.
        """
        if goal.index < len(self._goals):
            return
        raise UnknownDemoGoal(
            goal=str(goal),
            stage_goals=[
                str(DemoGoal(stage=self.stage, index=index))
                for index in range(len(self._goals))
            ],
        )

    @classmethod
    def numbered_goals(cls, *, statechart: Statechart) -> list[StatechartNode]:
        """
        :param statechart: The statechart of a stage.
        :return: The goals of the stage, in the order the plan runs them.
        """
        return [
            node
            for root in statechart.top_level_nodes
            for node in [root, *root.descendants]
            if cls._is_motion(node) and not cls._opens_a_hand_of_the_regrasp(node=node)
        ]

    @staticmethod
    def has_both_hands_on_the_cable(*, goal: CartesianPose) -> bool:
        """
        :param goal: A pose goal of the demo.
        :return: Whether it is a goal of the regrasp in which both hands hold the cable,
            which are those that do not allow replanning.
        """
        return (
            isinstance(goal.parent_node, CableRegraspAction)
            and not goal.allow_replanning
        )

    @staticmethod
    def _opens_a_hand_of_the_regrasp(*, node: StatechartNode) -> bool:
        """
        :return: Whether the node opens a gripper as a step of the regrasp, whose
            openings are not numbered: the first one finds the hand open already, and
            the other one's place depends on
            :attr:`CableRegraspAction.releases_after_handover`.
        """
        action = node.parent_node
        return (
            isinstance(action, SetGripperAction)
            and isinstance(action.parent_node, CableRegraspAction)
            and action.gripper_configuration.joint_state.state_type == GripperState.OPEN
        )
