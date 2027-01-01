"""
Trying chosen strategies on one goal, one per trigger that stops it, and recording what
became of each.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from coraplex.exceptions import MotionDidNotFinish
from coraplex.plans.failures import MotionViolatedCollisionAvoidance
from coraplex.plans.plan_transformation import RecoveryByInsertion
from cramph.composites import Sequence, StoppedWhenTrue, TryInOrder
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from cramph.failure_handling import HandledOnFailure
from cramph.node import (
    CancelStatechart,
    FailsOnObservingFalse,
    NodeArtifacts,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from experiments.daisy_cable_recovery.exceptions import (
    ContactDuringRecovery,
    GoalUnreachable,
)
from experiments.daisy_cable_recovery.goals import DemoGoalTracker
from experiments.daisy_cable_recovery.interventions import (
    OneGoalOnly,
    WristAngleRecovery,
)
from experiments.daisy_cable_recovery.reachability import (
    GoalReachability,
    UnreachableGoalResponse,
)
from experiments.daisy_cable_recovery.records import (
    AttemptOutcome,
    ClosePair,
    MonitorSetting,
    PathCheck,
    RecoveryAttempt,
    Strategy,
    TriggerRecorder,
)
from experiments.daisy_cable_recovery.recovery_guard import RecoveryStepGuard
from experiments.daisy_cable_replanning.elbow_flip import ElbowFlipSettings
from experiments.daisy_cable_replanning.replanning import (
    PathSinceMotionStart,
    ProbedJointState,
    RecoveryBeforeStuckMotion,
    RefusablePath,
    ReplannedGoal,
    ReplanningParameters,
    RetractAlongRememberedPath,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ElbowFlipRecovery,
    PlannedPathRecovery,
    Recovery,
    ReplanningTrigger,
    RetryRecovery,
    ShoulderPanTurnRecovery,
    WristFlipRecovery,
)
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from krrood.patterns.called_positionally import called_positionally
from krrood.symbolic_math.symbolic_math import Scalar
from semantic_digital_twin.collision_checking.collision_matrix import CollisionMatrix

# %% recording


@dataclass(kw_only=True)
class RunningAttempt:
    """
    An attempt that has not ended yet, with what its record is filled from.
    """

    record: RecoveryAttempt
    """
    The record.
    """

    replanned: ReplannedGoal
    """
    The goal that is recovered.
    """

    path: RefusablePath | None
    """
    The path of the strategy, ``None`` if it has none.
    """

    guard: RecoveryStepGuard
    """
    What stops the retrace and the strategy.
    """

    close_pairs: CollisionMatrix
    """
    The pairs of the arm, each with the distance below which it is measured.
    """

    _previous_positions: np.ndarray = field(init=False)
    """
    Where the joints of the arm were after the previous tick.
    """

    def __post_init__(self) -> None:
        """
        Measure the rotation from here.
        """
        self._previous_positions = self._positions()

    def _positions(self) -> np.ndarray:
        """
        :return: Where the joints of the arm are.
        """
        return np.array(
            [
                float(connection.position)
                for connection in self.replanned.arm.active_connections
            ]
        )

    def measure(self) -> None:
        """
        Add what the last tick moved, and keep the smallest distance.
        """
        self._note_stop()
        positions = self._positions()
        rotations = self.record.joint_rotations + np.abs(
            positions - self._previous_positions
        )
        self.record.joint_rotations = rotations.tolist()
        self._previous_positions = positions
        world = self.replanned.world
        contacts = ProbedJointState(
            world=world, connections=self.replanned.arm.active_connections
        ).contacts_closer_than_allowed(positions, self.close_pairs)
        for contact in contacts:
            smallest = self.record.smallest_distance
            if smallest is not None and smallest.distance <= contact.distance:
                continue
            first_body, second_body = sorted(
                (contact.body_a.name.name, contact.body_b.name.name)
            )
            self.record.smallest_distance = ClosePair(
                first_body=first_body,
                second_body=second_body,
                distance=float(contact.distance),
                buffer_zone_distance=world.collision_manager.get_buffer_zone_distance(
                    body_a=contact.body_a, body_b=contact.body_b
                ),
            )

    def _note_stop(self) -> None:
        """
        Keep the first monitor that stopped the recovery, which soon observes nothing
        any more.
        """
        if self.record.stopped_by is not None:
            return
        self.record.stopped_by = next(
            (
                MonitorSetting.from_monitor(monitor=monitor)
                for monitor in self.guard.monitors
                if monitor.observation_state == ObservationStateValue.TRUE
            ),
            None,
        )

    def finish(self, *, outcome: AttemptOutcome, time: float) -> None:
        """
        Fill in how the attempt ended.

        :param outcome: How it ended.
        :param time: Simulated seconds since the trial started.
        """
        self.record.outcome = outcome
        self.record.end_time = time
        self._note_stop()
        if self.path is None:
            self.record.path_check = PathCheck.NOT_NEEDED
            return
        if self.path.refusal is not None:
            self.record.path_check = PathCheck.from_refusal(refusal=self.path.refusal)
            self.record.refusal = self.path.refusal.error_message()
            return
        if self.path.life_cycle_state == LifeCycleValue.NOT_STARTED:
            return
        self.record.path_check = PathCheck.FREE
        if isinstance(self.path, StraightJointPath):
            self.record.chosen_goal = self.path.chosen_goal


@dataclass(kw_only=True)
class AttemptRecorder(TickingExecutorExtension):
    """
    Records every attempt of a trial.
    """

    trigger_recorder: TriggerRecorder
    """
    Records the triggers and the time; it has to be listed before this extension.
    """

    next_triggers: list[MonitorSetting]
    """
    The monitors that would stop a goal after a recovery.
    """

    close_pair_clearance: float = TriggerRecorder.close_pair_clearance
    """
    How far outside its buffer zone, in metres, a pair is still measured.
    """

    attempts: list[RecoveryAttempt] = field(default_factory=list, init=False)
    """
    The attempts so far, the running one last.
    """

    _running: RunningAttempt | None = field(default=None, init=False)
    """
    The attempt that has not ended yet, if any.
    """

    _later_goals: list[str] | None = field(default=None, init=False)
    """
    The goals that started since the last attempt reached its goal, ``None`` once a
    trigger fired or if it did not reach it.
    """

    @property
    def goal_tracker(self) -> DemoGoalTracker:
        """
        :return: What knows the running goal.
        """
        return self.trigger_recorder.goal_tracker

    def begin(
        self,
        *,
        strategy: Strategy,
        replanned: ReplannedGoal,
        path: RefusablePath | None,
        guard: RecoveryStepGuard,
        free_goal_configurations: int,
    ) -> None:
        """
        Start recording an attempt, which ends the one before.

        :param strategy: See :attr:`RecoveryAttempt.strategy`.
        :param replanned: The goal that was stopped.
        :param path: The path of the strategy, ``None`` if it has none.
        :param guard: What stops the retrace and the strategy.
        :param free_goal_configurations: See
            :attr:`RecoveryAttempt.free_goal_configurations`.
        """
        if self._running is not None:
            self._finish(
                outcome=(
                    AttemptOutcome.STOPPED_AGAIN
                    if self._running.path is None or self._running.path.refusal is None
                    else AttemptOutcome.REFUSED
                )
            )
        record = RecoveryAttempt(
            goal=str(self.goal_tracker.active_goal),
            stopped_attempt=self.goal_tracker.attempt,
            strategy=strategy,
            start_time=self.trigger_recorder.time,
            free_goal_configurations=free_goal_configurations,
        )
        self.attempts.append(record)
        self._running = RunningAttempt(
            record=record,
            replanned=replanned,
            path=path,
            guard=guard,
            close_pairs=replanned.buffer_zone_collision_matrix(
                parameters=guard.parameters, clearance=self.close_pair_clearance
            ),
        )

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Measure the running attempt and end it once its goal is reached.
        """
        self._count_later_goals()
        if self._running is None:
            return
        self._running.measure()
        record = self._running.record
        goal = str(self.goal_tracker.active_goal)
        if goal == record.goal and self.goal_tracker.attempt == record.stopped_attempt:
            return
        if record.restart_time is None:
            record.restart_time = self.trigger_recorder.time
        if record.stopped_by is not None:
            # The arm backed out, so the goal runs for the next strategy, not this one.
            self._finish(outcome=AttemptOutcome.RECOVERY_STOPPED)
            return
        node = self.goal_tracker.active_node
        if goal != record.goal:
            self._later_goals = [goal]
        elif node.life_cycle_state == LifeCycleValue.SUCCEEDED:
            self._later_goals = []
        else:
            return
        self._finish(outcome=AttemptOutcome.GOAL_REACHED)

    def end_trial(self, *, exception: BaseException | None) -> None:
        """
        End the running attempt with the trial.

        :param exception: The error the trial ended with, ``None`` if it completed.
        """
        if exception is None and self._later_goals:
            # The last goal was reached as well.
            self.attempts[-1].further_goals_reached = len(self._later_goals)
        if self._running is not None:
            self._finish(outcome=self._outcome_from(exception=exception))

    def _outcome_from(self, *, exception: BaseException | None) -> AttemptOutcome:
        """
        :return: How the running attempt ended if the trial ended with the error.
        """
        match exception:
            case None:
                return AttemptOutcome.GOAL_REACHED
            case ContactDuringRecovery() | MotionViolatedCollisionAvoidance():
                return AttemptOutcome.CONTACT
            case GoalUnreachable():
                return AttemptOutcome.GOAL_UNREACHABLE
            case MotionDidNotFinish():
                if self._running.record.restart_time is None:
                    return AttemptOutcome.RECOVERY_STOPPED
                return AttemptOutcome.STOPPED_AGAIN
            case _:
                return AttemptOutcome.OTHER

    def _finish(self, *, outcome: AttemptOutcome) -> None:
        """
        End the running attempt, if any.
        """
        if self._running is None:
            return
        self._running.finish(outcome=outcome, time=self.trigger_recorder.time)
        self._running = None

    def _count_later_goals(self) -> None:
        """
        Count the goals that were reached since the last attempt, until a trigger fires.
        """
        if self._later_goals is None:
            return
        attempt = self.attempts[-1]
        goal = str(self.goal_tracker.active_goal)
        if goal not in (attempt.goal, *self._later_goals):
            self._later_goals.append(goal)
        # The one that started last still runs.
        attempt.further_goals_reached = max(0, len(self._later_goals) - 1)
        if any(
            trigger.monitor in self.next_triggers and trigger.time > attempt.end_time
            for trigger in self.trigger_recorder.triggers
        ):
            self._later_goals = None


# %% trying strategies


@dataclass(eq=False, repr=False, kw_only=True)
class PathOverAttempts(PathSinceMotionStart):
    """
    Remembers the path of a goal since it started at the end of the previous motion,
    also if the goal was stopped since and ran again without a retrace.
    """

    goes_on: bool = False
    """
    Whether the path goes on the next time this starts, rather than beginning there.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`PathSinceMotionStart.on_start` in keeping the path if it
        goes on.
        """
        if self.goes_on:
            self.passed_positions.append(self._current_positions())
            return
        super().on_start()


@dataclass(kw_only=True)
class PlannedAttempt:
    """
    The steps of one strategy before they run.
    """

    strategy: Strategy
    """
    The strategy.
    """

    path: RefusablePath | None
    """
    Its path, ``None`` if it has none.
    """

    guard: RecoveryStepGuard
    """
    What stops its steps.
    """

    steps: list[StatechartNode]
    """
    The steps, in order.
    """

    has_retraced: bool
    """
    Whether the arm is back where the motion began once the strategy starts.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class PathWasTaken(
    MotionStatechartNode, SucceedsOnObservingTrue, FailsOnObservingFalse
):
    """
    Succeeds if a path that ended was not refused, and fails otherwise.
    """

    checked_path: RefusablePath
    """
    The path.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in observing whether
        the path was taken.
        """
        if self.checked_path.refusal is None:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class StartOfNextAttempt(MotionStatechartNode, SucceedsOnObservingTrue):
    """
    Starts recording the attempt that follows a refused one.
    """

    insertion: InsertionOfNextStrategy
    """
    What planned the attempt.
    """

    attempt: PlannedAttempt
    """
    The attempt whose steps follow this node.
    """

    free_configurations: int
    """
    See :attr:`RecoveryAttempt.free_goal_configurations`.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        Differs from :meth:`~cramph.node.StatechartNode.build_artifacts` in observing
        True, since the node is done when it starts.
        """
        return NodeArtifacts(observation=Scalar.const_true())

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in starting the
        attempt.
        """
        self.insertion.start(
            attempt=self.attempt, free_configurations=self.free_configurations
        )


@dataclass(kw_only=True)
class InsertionOfNextStrategy(RecoveryBeforeStuckMotion):
    """
    Inserts the retrace and the next of :attr:`strategies` before the stopped goal, and
    the one after it in case the path is refused.
    """

    steps: list[StatechartNode] = field(init=False, default_factory=list)
    """
    The steps inserted last, built anew each time.
    """

    strategies: list[Strategy]
    """
    The strategies left to try, in order.
    """

    replanned: ReplannedGoal
    """
    The goal that is recovered.
    """

    path: PathOverAttempts
    """
    The node remembering the way back.
    """

    forced: ForcedReplanning
    """
    How the goal is recovered.
    """

    def is_applicable(self, *, plan_node: StoppedWhenTrue) -> bool:
        """
        Differs from :meth:`RecoveryBeforeStuckMotion.is_applicable` in giving up once
        no strategy is left.
        """
        return bool(self.strategies)

    def nodes_to_insert(self, *, plan_node: StoppedWhenTrue) -> list[StatechartNode]:
        """
        Differs from :meth:`RecoveryBeforeStuckMotion.nodes_to_insert` in building the
        steps for the state the goal was stopped in.
        """
        forced = self.forced
        free_configurations = len(
            GoalReachability(
                replanned=self.replanned, parameters=forced.parameters
            ).free_configurations()
        )
        if (
            not free_configurations
            and forced.unreachable_goal_response is not UnreachableGoalResponse.RECOVER
        ):
            attempt = self._attempt_at_giving_up()
        else:
            attempt = self._attempt_with(
                strategies=list(self.strategies),
                free_configurations=free_configurations,
                has_retraced=False,
            )
        self.start(attempt=attempt, free_configurations=free_configurations)
        self.steps = attempt.steps
        return super().nodes_to_insert(plan_node=plan_node)

    def start(self, *, attempt: PlannedAttempt, free_configurations: int) -> None:
        """
        Take the strategy of an attempt off the list and record it from now on.

        :param attempt: The attempt whose steps run next.
        :param free_configurations: See
            :attr:`RecoveryAttempt.free_goal_configurations`.
        """
        self.strategies.pop(0)
        self.path.goes_on = not attempt.has_retraced
        self.forced.attempt_recorder.begin(
            strategy=attempt.strategy,
            replanned=self.replanned,
            path=attempt.path,
            guard=attempt.guard,
            free_goal_configurations=free_configurations,
        )

    def _attempt_at_giving_up(self) -> PlannedAttempt:
        """
        :return: Ending the trial, after a retrace if wanted.
        """
        forced = self.forced
        guard = self._new_guard()
        retraces = (
            forced.unreachable_goal_response is UnreachableGoalResponse.RETRACE_AND_STOP
        )
        give_up = CancelStatechart(
            name="give up the goal",
            exception=GoalUnreachable(goal=str(forced.goal)),
        )
        return PlannedAttempt(
            strategy=self.strategies[0],
            path=None,
            guard=guard,
            steps=[*([self._retrace(guard=guard)] if retraces else []), give_up],
            has_retraced=retraces,
        )

    def _attempt_with(
        self,
        *,
        strategies: list[Strategy],
        free_configurations: int,
        has_retraced: bool,
    ) -> PlannedAttempt:
        """
        :param strategies: The strategy to try and those after it.
        :param free_configurations: See
            :attr:`RecoveryAttempt.free_goal_configurations`.
        :param has_retraced: Whether the arm is back where the motion began already.
        :return: The attempt with the first strategy, which goes on with the next one
            where the arm is if the path is refused.
        """
        strategy, *later = strategies
        guard = self._new_guard()
        path = self.forced.recovery_with(strategy=strategy).recovery_step(
            replanned=self.replanned,
            parameters=self.forced.parameters,
            replanning_log=self.forced.replanning_log,
        )
        retraces = strategy.retraces_first and not has_retraced
        attempt = PlannedAttempt(
            strategy=strategy,
            path=path,
            guard=guard,
            steps=[self._retrace(guard=guard)] if retraces else [],
            has_retraced=has_retraced or retraces,
        )
        if path is None:
            return attempt
        path.stays_when_refused = True
        attempt.steps.append(self._path_step(path=path, guard=guard, is_last=not later))
        if later:
            following = self._attempt_with(
                strategies=later,
                free_configurations=free_configurations,
                has_retraced=attempt.has_retraced,
            )
            attempt.steps.append(
                TryInOrder(
                    name=f"{path.name} taken or next strategy",
                    nodes=[
                        PathWasTaken(name=f"{path.name} taken", checked_path=path),
                        Sequence(
                            name=f"next strategy, {following.strategy}",
                            nodes=[
                                StartOfNextAttempt(
                                    name=f"start {following.strategy}",
                                    insertion=self,
                                    attempt=following,
                                    free_configurations=free_configurations,
                                ),
                                *following.steps,
                            ],
                        ),
                    ],
                )
            )
        return attempt

    def _new_guard(self) -> RecoveryStepGuard:
        """
        :return: What stops the steps of one attempt.
        """
        return RecoveryStepGuard(
            replanned=self.replanned, parameters=self.forced.parameters
        )

    def _retrace(self, *, guard: RecoveryStepGuard) -> StatechartNode:
        """
        :param guard: What stops the retrace.
        :return: The step moving the arm back to where the motion began.
        """
        return guard.guarded(
            step=RetractAlongRememberedPath(
                name="retrace the motion", monitor=self.path
            )
        )

    def _path_step(
        self, *, path: RefusablePath, guard: RecoveryStepGuard, is_last: bool
    ) -> StatechartNode:
        """
        :param path: The path of a strategy.
        :param guard: What stops it.
        :param is_last: Whether no other strategy is left.
        :return: The step following the path. If another strategy is left, a path that is
            stopped is backed out of, so the goal can run again.
        """
        if is_last:
            return guard.guarded(step=path)
        way_back = PathSinceMotionStart(
            name=f"path since {path.name} started",
            connections=self.replanned.arm.active_connections,
            waypoint_spacing=self.forced.retrace_spacing,
        )
        back_out_guard = self._new_guard()
        return TryInOrder(
            name=f"{path.name} or back out",
            nodes=[
                guard.guarded(step=path, path_monitor=way_back),
                back_out_guard.guarded(
                    step=RetractAlongRememberedPath(
                        name=f"back out of {path.name}", monitor=way_back
                    )
                ),
            ],
        )


@dataclass(kw_only=True)
class ForcedReplanning(OneGoalOnly):
    """
    Recovers one goal with :attr:`strategies`: the first one when a trigger stops the
    goal, the next one when its path is refused or the goal is stopped again, and
    nothing after the last one.
    """

    triggers: list[ReplanningTrigger]
    """
    The situations in which the goal gives way.
    """

    strategies: list[Strategy]
    """
    The strategies to try, in order.
    """

    attempt_recorder: AttemptRecorder
    """
    Records what became of each strategy.
    """

    unreachable_goal_response: UnreachableGoalResponse
    """
    What happens if no configuration reaches the goal without a collision.
    """

    retrace_spacing: float = 0.01
    """
    Joint difference in radians between the remembered states the arm retraces, so it
    does not stand still again for as long as it did before it was stopped.
    """

    @called_positionally
    def replacement_for(self, replanned: ReplannedGoal) -> HandledOnFailure:
        path = PathOverAttempts(
            name="path since motion start",
            connections=replanned.arm.active_connections,
            waypoint_spacing=self.retrace_spacing,
        )
        return HandledOnFailure(
            name=replanned.goal.name,
            handled_node=replanned.stopped_by(
                monitors=[
                    trigger.monitor(replanned=replanned, parameters=self.parameters)
                    for trigger in self.triggers
                ],
                path_monitor=path,
            ),
            failure_handling_strategy=RecoveryByInsertion(
                maximum_attempts=len(self.strategies),
                transformation=InsertionOfNextStrategy(
                    strategies=list(self.strategies),
                    replanned=replanned,
                    path=path,
                    forced=self,
                ),
            ),
        )

    @staticmethod
    def recovery_with(*, strategy: Strategy) -> Recovery:
        """
        :param strategy: The strategy to try.
        :return: What it does after the retrace, if it has one, along a path checked for
            collisions.
        """
        margin = ElbowFlipSettings.joint_limit_margin
        match strategy:
            case Strategy.PAN_TURN:
                return ShoulderPanTurnRecovery(
                    avoids_collisions=False, tries_opposite_direction=True
                )
            case Strategy.ELBOW_FLIP:
                return ElbowFlipRecovery(
                    avoids_collisions=False, joint_limit_margin=margin
                )
            case Strategy.WRIST_FLIP:
                return WristFlipRecovery(
                    avoids_collisions=False, joint_limit_margin=margin
                )
            case Strategy.PLANNED_PATH:
                return PlannedPathRecovery(avoids_collisions=False)
            case Strategy.RETRY:
                return RetryRecovery()
            case Strategy.WRIST_TURN:
                return WristAngleRecovery()
