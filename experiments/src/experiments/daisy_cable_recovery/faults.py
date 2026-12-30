"""
Holding a joint back while a goal runs, and removing a suspected cause of a stall once
it happened.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from math import pi

from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.records import (
    FaultKind,
    InjectedFault,
    MonitorSetting,
    TriggerRecorder,
)
from experiments.daisy_cable_replanning.replanning import RetractAlongRememberedPath
from giskardpy.motion_control import MotionControl
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)

# %% changing what the controller was built from


@dataclass(kw_only=True)
class ControllerChange(TickingExecutorExtension, ABC):
    """
    Changes what holds a joint or an arm back while the controller runs.

    It has to be listed after :class:`~giskardpy.motion_control.MotionControl`, so a
    change made on a tick leaves the command of that tick alone.
    """

    @staticmethod
    def rebuild_controller(*, executor: StatechartExecutor) -> None:
        """
        Build the controller anew, which reads the position limits of the joints only
        when it is built.

        :param executor: The executor whose controller is built.
        """
        executor.require_extension(extension_type=MotionControl).after_compile(
            executor=executor
        )


# %% injected faults


@dataclass(kw_only=True)
class FaultInjection(ControllerChange):
    """
    Applies an :class:`InjectedFault`, taking back part of what the commands moved, from
    the first start of its goal until the goal ends, also while the goal is recovered.

    A joint that is held back moves freely while the arm retraces its motion. Narrowed
    limits stay, so whatever plans a recovery knows of them.
    """

    fault: InjectedFault
    """
    The fault to apply.
    """

    goal_tracker: DemoGoalTracker
    """
    Knows which goal runs.
    """

    connection: ActiveConnection1DOF
    """
    The joint with the fault.
    """

    spring_stretch: float = 0.3
    """
    Distance in radians from where the goal started at which :attr:`FaultKind.SPRING`
    stops the joint.
    """

    limit_margin: float = 0.1
    """
    Distance in radians from where the goal started at which :attr:`FaultKind.LIMIT`
    puts the position limits.
    """

    is_removed: bool = field(default=False, init=False)
    """
    Whether the fault was taken away for good.
    """

    _start_position: float | None = field(default=None, init=False)
    """
    Where the joint was when the goal first started, ``None`` before that; restarting
    the goal does not move what holds the joint back.
    """

    _is_applied: bool = field(default=False, init=False)
    """
    Whether the fault was in effect after the previous tick.
    """

    _previous_position: float = field(default=0.0, init=False)
    """
    Where the joint was after the previous tick.
    """

    _limits: DegreeOfFreedomLimits[float] | None = field(default=None, init=False)
    """
    The limits of the joint without the fault, while they are narrowed.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Start and end the fault with its goal, and take back what the joint moved too
        far while it lasts.
        """
        if self.is_removed or not self._lasts(executor=executor):
            self._end(executor=executor)
            return
        if not self._is_applied:
            self._start(executor=executor)
            return
        self._hold_back()
        self._previous_position = self.connection.position

    def _lasts(self, *, executor: StatechartExecutor) -> bool:
        """
        :return: Whether the fault is in effect after the latest tick.
        """
        goal = DemoGoal.from_text(text=self.fault.goal)
        if self.goal_tracker.is_running(goal=goal):
            return True
        if not self.goal_tracker.is_being_recovered(goal=goal):
            return False
        return self.fault.kind is FaultKind.LIMIT or not any(
            isinstance(node, RetractAlongRememberedPath)
            and node.life_cycle_state == LifeCycleValue.RUNNING
            for node in executor.statechart.nodes
        )

    def after_run(self, *, executor: StatechartExecutor) -> None:
        """
        Give the joint its own limits back, however the stage ended.
        """
        self._restore_limits()
        self._is_applied = False

    def remove(self, *, executor: StatechartExecutor) -> None:
        """
        Take the fault away for the rest of the trial.

        :param executor: The executor running the stage.
        """
        self.is_removed = True
        self._end(executor=executor)

    def _start(self, *, executor: StatechartExecutor) -> None:
        """
        Remember where the goal first started, and narrow the limits if that is the
        fault.
        """
        self._is_applied = True
        # The controller is built from plain numbers, which the state does not hold.
        self._previous_position = float(self.connection.position)
        if self._start_position is None:
            self._start_position = self._previous_position
        if self.fault.kind is not FaultKind.LIMIT:
            return
        degree_of_freedom = self.connection.raw_dof
        self._limits = degree_of_freedom.limits
        narrowed = deepcopy(self._limits)
        narrowed.lower.position = self._start_position - self.limit_margin
        narrowed.upper.position = self._start_position + self.limit_margin
        degree_of_freedom.limits = narrowed
        self.rebuild_controller(executor=executor)

    def _end(self, *, executor: StatechartExecutor) -> None:
        """
        Undo what :meth:`_start` did, if it did anything.
        """
        self._is_applied = False
        if self._limits is None:
            return
        self._restore_limits()
        self.rebuild_controller(executor=executor)

    def _restore_limits(self) -> None:
        """
        Give the joint the limits it had without the fault.
        """
        if self._limits is None:
            return
        self.connection.raw_dof.limits = self._limits
        self._limits = None

    def _hold_back(self) -> None:
        """
        Let the joint keep only the share of its last step the fault leaves it.
        """
        if self.fault.kind is FaultKind.LIMIT:
            return
        step = self.connection.position - self._previous_position
        self.connection.position = self._previous_position + step * self._share_of_step(
            step=step
        )

    def _share_of_step(self, *, step: float) -> float:
        """
        :param step: How far the last command moved the joint, in radians.
        :return: The share of the step the joint moves with the fault; a spring leaves
            the way back free.
        """
        if self.fault.kind is FaultKind.HOLD:
            return 0.0
        stretch = self._previous_position - self._start_position
        if stretch * step < 0:
            return 1.0
        return max(0.0, 1.0 - abs(stretch) / self.spring_stretch)


# %% removing a suspected cause


@dataclass(kw_only=True)
class SuspectedCause(ABC):
    """
    Something that may keep a stalled goal from its target.
    """

    @abstractmethod
    def remove(self, *, executor: StatechartExecutor) -> None:
        """
        Take the cause away for the rest of the stage.

        :param executor: The executor running the stage.
        """


@dataclass(kw_only=True)
class BufferZoneCause(SuspectedCause):
    """
    The buffer zone collision avoidance keeps between two bodies; a contact still ends
    the trial.
    """

    first_body: str
    """
    Name of one of the bodies.
    """

    second_body: str
    """
    Name of the other body.
    """

    def remove(self, *, executor: StatechartExecutor) -> None:
        world = executor.context.world
        world.collision_manager.put_temporary_rules_in_force(
            rules=[
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=0.0,
                    violated_distance=0.0,
                    body_group_a=[world.get_body_by_name(name=self.first_body)],
                    body_group_b=[world.get_body_by_name(name=self.second_body)],
                )
            ]
        )


@dataclass(kw_only=True)
class JointCause(SuspectedCause):
    """
    The position limits of a joint, and the fault injected into it if there is one.
    """

    connection: ActiveConnection1DOF
    """
    The joint.
    """

    fault_injection: FaultInjection | None
    """
    The fault injected into the trial, ``None`` if there is none.
    """

    added_range: float = 2 * pi
    """
    How far each limit is moved out, in radians.
    """

    def remove(self, *, executor: StatechartExecutor) -> None:
        if (
            self.fault_injection is not None
            and self.fault_injection.connection is self.connection
        ):
            self.fault_injection.remove(executor=executor)
        degree_of_freedom = self.connection.raw_dof
        widened = deepcopy(degree_of_freedom.limits)
        widened.lower.position -= self.added_range
        widened.upper.position += self.added_range
        degree_of_freedom.limits = widened
        ControllerChange.rebuild_controller(executor=executor)


@dataclass(kw_only=True)
class CauseRemoval(ControllerChange):
    """
    Removes a suspected cause on the tick a stall is first observed, without stopping
    the goal, so the trial is the same as without the removal up to there.
    """

    cause: SuspectedCause
    """
    What is removed.
    """

    trigger_recorder: TriggerRecorder
    """
    Records the stall.
    """

    stall: MonitorSetting
    """
    The monitor whose trigger removes the cause.
    """

    goal: DemoGoal | None = None
    """
    The goal that has to stall, ``None`` for the first one that does.
    """

    is_removed: bool = field(default=False, init=False)
    """
    Whether the cause was removed.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Remove the cause on the first tick after which the stall is recorded.
        """
        if self.is_removed or not self._has_stalled():
            return
        self.is_removed = True
        self.cause.remove(executor=executor)

    def _has_stalled(self) -> bool:
        """
        :return: Whether :attr:`stall` was recorded for :attr:`goal`.
        """
        return any(
            trigger.monitor == self.stall
            and (self.goal is None or trigger.goal == str(self.goal))
            for trigger in self.trigger_recorder.triggers
        )
