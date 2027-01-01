"""
Monitors that recognise why an arm does not get to its goal, the triggers handing them
to a goal, and running them next to a goal without stopping it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import timedelta
from math import cos, pi

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
from coraplex.plans.plan_transformation import PlanTransformation
from cramph.composites import CompositeNodeEndingItsChildren, Sequence
from cramph.data_types import ObservationStateValue
from cramph.monitors import CountSimulationTimeSeconds
from cramph.node import CompositeNode, EndedByOwner, NodeArtifacts, StatechartNode
from experiments.daisy_cable_replanning.replanning import (
    ReplannedGoal,
    ReplanningParameters,
    ReplanningTransformation,
    StallWatchedJoints,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    NearContact,
    ReplanningTrigger,
    Stalling,
    StallingClearOfCollisions,
)
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.ticked_node import GiskardTickedNode
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% watching the joints of an arm over a window of time


@dataclass(eq=False, repr=False, kw_only=True)
class ArmWindowMonitor(MotionStatechartNode, EndedByOwner, ABC):
    """
    Observes True while its subclass's :meth:`is_detected` holds for how an arm moved
    over the last :attr:`window`, and False until it has run that long.
    """

    connections: list[ActiveConnection1DOF]
    """
    The joints of the arm, from the shoulder pan to the third wrist joint.
    """

    window: timedelta = timedelta(seconds=1)
    """
    Simulated time the movement is measured over.
    """

    _positions: deque[np.ndarray] = field(init=False, default_factory=deque, repr=False)
    """
    The positions of :attr:`connections` at every control cycle of the window, the
    earliest first.
    """

    _commanded_steps: deque[np.ndarray] = field(
        init=False, default_factory=deque, repr=False
    )
    """
    How far the commands of every control cycle of the window were to move each of
    :attr:`connections`, the earliest first.
    """

    @abstractmethod
    def is_detected(self) -> bool:
        """
        :return: Whether what this monitor recognises holds over the full window.
        """

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in beginning the
        window at the current positions.
        """
        cycles = round(
            self.window.total_seconds() / self.context.require_tick_duration()
        )
        self._positions = deque([self._current_positions()], maxlen=cycles + 1)
        self._commanded_steps = deque(maxlen=cycles)

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in moving the window on
        and observing :meth:`is_detected`.
        """
        self._positions.append(self._current_positions())
        self._commanded_steps.append(
            np.array([connection.velocity for connection in self.connections])
            * self.context.require_tick_duration()
        )
        window_is_full = len(self._positions) == self._positions.maxlen
        if window_is_full and self.is_detected():
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def _current_positions(self) -> np.ndarray:
        """
        :return: The positions :attr:`connections` are at.
        """
        return np.array([connection.position for connection in self.connections])


@dataclass(eq=False, repr=False, kw_only=True)
class WristSingularity(ArmWindowMonitor):
    """
    Detects a UR arm turning its first and third wrist joint against each other while
    the second one keeps their axes nearly parallel, so their turns cancel out.
    """

    largest_wrist_angle: float = 0.1
    """
    Distance of the second wrist joint from the nearest singular angle, in radians,
    below which the axes count as parallel.
    """

    smallest_turn: float = 0.1
    """
    How far each of the two joints has to turn over the window, in radians.
    """

    def is_detected(self) -> bool:
        wrist_angle = self._positions[-1][4]
        if abs(wrist_angle - pi * round(wrist_angle / pi)) >= self.largest_wrist_angle:
            return False
        turned = self._positions[-1] - self._positions[0]
        if min(abs(turned[3]), abs(turned[5])) < self.smallest_turn:
            return False
        # The axes point the same way at 0 and opposite ways at pi.
        return turned[3] * turned[5] * cos(wrist_angle) < 0


@dataclass(eq=False, repr=False, kw_only=True)
class JointsOscillating(ArmWindowMonitor):
    """
    Detects a joint covering a distance that hardly gets it anywhere.
    """

    smallest_distance: float = 0.05
    """
    Distance in radians a joint has to cover over the window, there and back added up.
    """

    largest_net_share: float = 0.5
    """
    Net movement of the joint as a share of the distance it covered, below which it
    oscillates rather than moves on.
    """

    def is_detected(self) -> bool:
        covered = self.covered_distances
        return bool(
            np.any(
                (covered > self.smallest_distance)
                & (self.net_movements < self.largest_net_share * covered)
            )
        )

    @property
    def covered_distances(self) -> np.ndarray:
        """
        :return: How far each joint moved over the window, there and back added up.
        """
        return np.sum(np.abs(np.diff(np.array(self._positions), axis=0)), axis=0)

    @property
    def net_movements(self) -> np.ndarray:
        """
        :return: How far each joint is from where it was when the window began; little
            next to :attr:`covered_distances` for a joint that oscillates.
        """
        return np.abs(self._positions[-1] - self._positions[0])


@dataclass(eq=False, repr=False, kw_only=True)
class JointsNotFollowing(ArmWindowMonitor):
    """
    Detects a joint moving another distance than it was commanded to.

    .. warning:: It reads the command from the velocity in the world state, which holds
        the last command only where nothing overwrites it with a measured velocity.
    """

    largest_lag: float = 0.05
    """
    Difference in radians between the commanded and the covered distance over the window
    above which a joint does not follow.
    """

    def is_detected(self) -> bool:
        return bool(self.lagging_connections)

    @property
    def lagging_connections(self) -> list[ActiveConnection1DOF]:
        """
        :return: The joints that do not follow their commands.
        """
        lags = np.abs(
            np.sum(self._commanded_steps, axis=0)
            - (self._positions[-1] - self._positions[0])
        )
        return [
            connection
            for connection, lag in zip(self.connections, lags)
            if lag > self.largest_lag
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class Oscillating(GiskardTickedNode, EndedByOwner, CompositeNode):
    """
    Observes True while :attr:`stalled` and :attr:`oscillating_joints` both do: a joint
    moves back and forth and the goal does not come closer.
    """

    stalled: Stalled
    """
    The monitor of the goal's progress, judging it by the error of the goal alone.
    """

    oscillating_joints: JointsOscillating
    """
    The monitor of the arm's joints.
    """

    def expand(self) -> None:
        """
        Differs from :meth:`~cramph.node.CompositeNode.expand` in adding both monitors
        as children.
        """
        self._add_child_to_statechart(node=self.stalled)
        self._add_child_to_statechart(node=self.oscillating_joints)

    def build_artifacts(self) -> NodeArtifacts:
        """
        Differs from :meth:`~cramph.node.StatechartNode.build_artifacts` in observing
        both monitors at once.
        """
        return NodeArtifacts(
            observation=sm.logic_and(
                self.stalled.observes_true, self.oscillating_joints.observes_true
            )
        )


# %% triggers


@dataclass(kw_only=True)
class NearWristSingularity(ReplanningTrigger):
    """
    The arm is held up at a wrist singularity, see :class:`WristSingularity`.

    It explains a stall and is no reason to stop a goal, since many goals pass a
    singularity and are reached.
    """

    smallest_turn: float = WristSingularity.smallest_turn
    """
    See :attr:`WristSingularity.smallest_turn`.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> WristSingularity:
        return WristSingularity(
            name="wrist singularity",
            connections=replanned.arm.active_connections,
            smallest_turn=self.smallest_turn,
        )


@dataclass(kw_only=True)
class Oscillation(ReplanningTrigger):
    """
    The arm moves back and forth without approaching its goal, see :class:`Oscillating`.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> Oscillating:
        return Oscillating(
            name="oscillating",
            stalled=Stalling().monitor(
                replanned=replanned,
                parameters=replace(parameters, stall_watched_joints=None),
            ),
            oscillating_joints=JointsOscillating(
                name="joints oscillating",
                connections=replanned.arm.active_connections,
            ),
        )


@dataclass(kw_only=True)
class NotFollowingCommands(ReplanningTrigger):
    """
    Something holds a joint of the arm back, see :class:`JointsNotFollowing`.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> JointsNotFollowing:
        return JointsNotFollowing(
            name="joints not following", connections=replanned.arm.active_connections
        )


@dataclass(kw_only=True)
class GoalTakingTooLong(ReplanningTrigger):
    """
    The goal runs longer than any goal that is reached, even if the arm still moves and
    creeps towards it.
    """

    time_limit: float
    """
    Simulated seconds the goal may run each time it starts.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> CountSimulationTimeSeconds:
        return CountSimulationTimeSeconds(
            name="goal taking too long", seconds=self.time_limit
        )


# %% observing a goal without stopping it


@dataclass(kw_only=True)
class ObservedTrigger:
    """
    A trigger that only observes a goal, with the parameters it does so with.
    """

    trigger: ReplanningTrigger
    """
    What is watched for.
    """

    parameters: ReplanningParameters
    """
    When the trigger fires.
    """


@dataclass(repr=False, eq=False, kw_only=True)
class ObservedGoal(CompositeNodeEndingItsChildren):
    """
    Runs a goal next to monitors whose observations change nothing, and ends the way the
    goal does.
    """

    goal: CartesianPose
    """
    The goal that is observed.
    """

    monitors: list[StatechartNode]
    """
    The monitors observing the goal.
    """

    def expand(self) -> None:
        """
        Add the goal, ended once it is reached, and the monitors reading it.
        """
        self._check_can_decide(node=self.goal)
        self._add_child_to_statechart(node=self.goal)
        self._succeed_at_its_goal(child=self.goal)
        self._add_children_to_statechart(nodes=self.monitors)

    def build_artifacts(self) -> NodeArtifacts:
        """
        Report how the goal ended, or nothing while it runs.
        """
        return NodeArtifacts(
            observation=sm.trinary_if_cases(
                cases=[
                    (self.goal.is_succeeded, sm.Scalar.const_true()),
                    (self.goal.is_failed_or_interrupted, sm.Scalar.const_false()),
                ],
                else_result=sm.Scalar.const_trinary_unknown(),
            )
        )


@dataclass(kw_only=True)
class TriggerObservation(ReplanningTransformation):
    """
    Lets triggers observe every pose goal of an arm, also those that do not allow
    replanning, without ever stopping one.
    """

    observed_triggers: list[ObservedTrigger]
    """
    The triggers to observe.
    """

    left_to: list[PlanTransformation] = field(default_factory=list)
    """
    What recovers goals of its own; those goals are not observed.
    """

    @staticmethod
    def every_trigger(*, parameters: ReplanningParameters) -> list[ObservedTrigger]:
        """
        :param parameters: What the triggers share, apart from the settings compared.
        :return: Every monitor, those of stalling, near contact and the wrist singularity
            once per setting that is compared.
        """
        stalls = [
            ObservedTrigger(
                trigger=Stalling(),
                parameters=replace(
                    parameters,
                    stagnation_timeout=timeout,
                    stall_watched_joints=watched_joints,
                ),
            )
            for timeout in (1.5, 3.0, 4.5)
            for watched_joints in (None, StallWatchedJoints.ELBOW_AND_WRIST)
        ]
        near_contacts = [
            ObservedTrigger(
                trigger=NearContact(),
                parameters=replace(parameters, contact_trigger_distance=distance),
            )
            for distance in (0.001, 0.002, 0.003, 0.005, 0.01)
        ]
        others = [
            ObservedTrigger(trigger=trigger, parameters=parameters)
            for trigger in (
                StallingClearOfCollisions(),
                *(
                    NearWristSingularity(smallest_turn=turn)
                    for turn in (0.05, 0.1, 0.15)
                ),
                Oscillation(),
                NotFollowingCommands(),
            )
        ]
        return [*stalls, *near_contacts, *others]

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTransformation.is_applicable` in also taking goals
        that do not allow replanning.
        """
        return (
            isinstance(plan_node.parent_node, Sequence)
            and self._arm_moved_by(plan_node) is not None
            and not any(
                transformation.is_applicable(plan_node=plan_node)
                for transformation in self.left_to
            )
        )

    @called_positionally
    def replacement_for(self, replanned: ReplannedGoal) -> ObservedGoal:
        return ObservedGoal(
            name=replanned.goal.name,
            goal=replanned.goal,
            monitors=[
                observed.trigger.monitor(
                    replanned=replanned, parameters=observed.parameters
                )
                for observed in self.observed_triggers
            ],
        )
