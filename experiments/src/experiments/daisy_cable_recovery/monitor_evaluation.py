"""
How well the monitors recognise failures: their false alarms and missed failures, the
true cause of a stall found by removing suspected causes, and whether the diagnosis
names that cause.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from statistics import median

from experiments.daisy_cable_recovery.monitors import WristSingularity
from experiments.daisy_cable_recovery.records import (
    ClosePair,
    MonitorKind,
    MonitorSetting,
    RecoveryTrialRecord,
    TrialOutcome,
    TriggerRecord,
)
from experiments.daisy_cable_recovery.trials import (
    PlannedTrial,
    RecoveryKind,
    TrialOption,
    TrialSettings,
)

# %% alarms


@dataclass(kw_only=True)
class MonitorScore:
    """
    How one monitor did over the trials of a run in which nothing stopped a goal.
    """

    monitor: MonitorSetting
    """
    The monitor.
    """

    records: list[RecoveryTrialRecord]
    """
    The trials of the run.
    """

    def warning_times(self, *, outcome: TrialOutcome) -> list[float]:
        """
        :param outcome: How the trials considered ended.
        :return: For every such trial whose last goal the monitor fired in, the simulated
            seconds from its first firing in that goal to the end.
        """
        times = []
        for record in self.records:
            if record.outcome is not outcome:
                continue
            fired = [
                trigger.time
                for trigger in record.triggers
                if trigger.monitor == self.monitor
                and self._is_failing(trigger=trigger, record=record)
            ]
            if fired:
                times.append(record.end_time - fired[0])
        return times

    def missed_failures(self, *, outcome: TrialOutcome) -> int:
        """
        :param outcome: How the trials considered ended.
        :return: How many of them ended in a goal the monitor never fired in.
        """
        failures = sum(record.outcome is outcome for record in self.records)
        return failures - len(self.warning_times(outcome=outcome))

    def false_alarms(self) -> int:
        """
        :return: How many goals the monitor fired in although they were reached.
        """
        return sum(
            len(self._reached_goals_fired_in(record=record)) for record in self.records
        )

    def trials_with_false_alarm(self) -> int:
        """
        :return: How many trials hold a false alarm.
        """
        return sum(
            bool(self._reached_goals_fired_in(record=record)) for record in self.records
        )

    def _reached_goals_fired_in(self, *, record: RecoveryTrialRecord) -> set[str]:
        """
        :return: The goals of the trial the monitor fired in and that were reached.
        """
        return {
            trigger.goal
            for trigger in record.triggers
            if trigger.monitor == self.monitor
            and not self._is_failing(trigger=trigger, record=record)
            and not record.has_fault_seen_by(trigger=trigger)
        }

    @staticmethod
    def _is_failing(*, trigger: TriggerRecord, record: RecoveryTrialRecord) -> bool:
        """
        :return: Whether the trial ended in the goal the trigger fired in.
        """
        return trigger.goal == record.failing_goal


@dataclass(kw_only=True)
class MonitorEvaluation:
    """
    The scores of every monitor of a run in which nothing stopped a goal.
    """

    records: list[RecoveryTrialRecord]
    """
    The trials of the run.
    """

    def describe(self) -> str:
        """
        :return: The scores as a Markdown table, for the monitors that fired at least
            once.
        """
        stalls, violations = (
            sum(record.outcome is outcome for record in self.records)
            for outcome in (TrialOutcome.STALLED, TrialOutcome.COLLISION_VIOLATION)
        )
        lines = [
            f"{len(self.records)} trials: {stalls} stalled, {violations} ended with a "
            f"collision violation.",
            *self._describe_faults(),
            "",
            "| monitor | missed stalls | warning before stall (s) | missed violations "
            "| warning before violation (s) | false alarms | trials with false alarm |",
            "|---|---|---|---|---|---|---|",
        ]
        monitors = sorted(
            {
                trigger.monitor
                for record in self.records
                for trigger in record.triggers
                # It only labels stalls, see CauseLabels, so it raises no alarms.
                if trigger.monitor.kind is not MonitorKind.WRIST_SINGULARITY
            }
        )
        for monitor in monitors:
            score = MonitorScore(monitor=monitor, records=self.records)
            cells = [str(monitor)]
            for outcome in (TrialOutcome.STALLED, TrialOutcome.COLLISION_VIOLATION):
                cells.append(str(score.missed_failures(outcome=outcome)))
                cells.append(
                    self._median_of(times=score.warning_times(outcome=outcome))
                )
            cells.append(str(score.false_alarms()))
            cells.append(str(score.trials_with_false_alarm()))
            lines.append(f"| {' | '.join(cells)} |")
        return "\n".join(lines)

    def _describe_faults(self) -> list[str]:
        """
        :return: How many injected faults a monitor saw, empty if none was injected.
        """
        faulty = [
            record for record in self.records if record.injected_fault is not None
        ]
        if not faulty:
            return []
        seen = sum(
            any(
                record.has_fault_seen_by(trigger=trigger) for trigger in record.triggers
            )
            for record in faulty
        )
        return [
            "",
            f"A monitor named the faulty joint in {seen} of {len(faulty)} trials.",
        ]

    @staticmethod
    def _median_of(*, times: list[float]) -> str:
        """
        :return: The median and the range of the times, a dash if there are none.
        """
        if not times:
            return "–"
        return f"{median(times):.2f} ({min(times):.2f} to {max(times):.2f})"


# %% causes


class StallCause(StrEnum):
    """
    What may keep a goal from being reached.
    """

    COLLISION_AVOIDANCE = "collision avoidance"
    """
    The buffer zone of a pair of bodies.
    """

    JOINT_RESTRICTION = "joint restriction"
    """
    The position limit of a joint, or a fault injected into it.
    """

    WRIST_SINGULARITY = "wrist singularity"
    """
    The axes of the first and third wrist joint being parallel.
    """


@dataclass(kw_only=True)
class SuspectedStallCause:
    """
    A cause suspected at a stall, and the options of the trial repeated without it.
    """

    kind: StallCause
    """
    What kind of cause it is.
    """

    options: list[str]
    """
    The options of the trial that is repeated without the cause.
    """

    pair: ClosePair | None = None
    """
    The bodies whose buffer zone is suspected, ``None`` for another kind of cause.
    """

    def is_confirmed_by(
        self, *, repetition: RecoveryTrialRecord, stalled_goal: str
    ) -> bool:
        """
        :param repetition: The trial repeated without this cause.
        :param stalled_goal: The goal that stalled with it.
        :return: Whether the goal made progress again: it was reached, or it moved on
            until the two bodies touched.
        """
        # Both trials are the same up to the stall, so another goal is a later one.
        return repetition.failing_goal != stalled_goal or self.bodies_touch_in(
            repetition=repetition
        )

    def bodies_touch_in(self, *, repetition: RecoveryTrialRecord) -> bool:
        """
        :param repetition: The trial repeated without this cause.
        :return: Whether it ended because the bodies of :attr:`pair` touched.
        """
        return (
            self.pair is not None
            and repetition.outcome is TrialOutcome.COLLISION_VIOLATION
            and any(
                (pair.first_body, pair.second_body)
                == (self.pair.first_body, self.pair.second_body)
                and pair.distance <= 0
                for pair in repetition.close_pairs_at_end
            )
        )


@dataclass(kw_only=True)
class StalledTrial:
    """
    A trial that ended in a stall, with the state at its stall trigger.
    """

    record: RecoveryTrialRecord
    """
    The record of the trial, run with :attr:`TrialSettings.logs_triggers_only`.
    """

    stall: TriggerRecord
    """
    The first trigger of the default stall monitor in the goal the trial ended in.
    """

    @classmethod
    def from_records(cls, *, records: list[RecoveryTrialRecord]) -> list[StalledTrial]:
        """
        :param records: The trials of a run.
        :return: Those that ended in a stall.
        """
        stall_monitor = TrialSettings().stall
        return [
            cls(
                record=record,
                stall=next(
                    trigger
                    for trigger in record.triggers
                    if trigger.monitor == stall_monitor
                    and trigger.goal == record.failing_goal
                ),
            )
            for record in records
            if record.outcome is TrialOutcome.STALLED
        ]

    @property
    def fired_kinds(self) -> set[MonitorKind]:
        """
        :return: The kinds of monitors that fired in the goal the trial ended in.
        """
        return {
            trigger.monitor.kind
            for trigger in self.record.triggers
            if trigger.goal == self.record.failing_goal
        }

    @property
    def diagnosed_causes(self) -> set[StallCause]:
        """
        :return: The causes whose signature the monitors saw.
        """
        causes = set()
        if any(pair.is_inside_buffer_zone() for pair in self.stall.close_pairs):
            causes.add(StallCause.COLLISION_AVOIDANCE)
        if self.stall.limiting_joints or MonitorKind.NOT_FOLLOWING in self.fired_kinds:
            causes.add(StallCause.JOINT_RESTRICTION)
        if self.saw_wrist_singularity(smallest_turn=WristSingularity.smallest_turn):
            causes.add(StallCause.WRIST_SINGULARITY)
        return causes

    def saw_wrist_singularity(self, *, smallest_turn: float) -> bool:
        """
        :param smallest_turn: The setting of the monitor, see
            :attr:`WristSingularity.smallest_turn`.
        :return: Whether that monitor fired in the goal the trial ended in.
        """
        return any(
            trigger.monitor.kind is MonitorKind.WRIST_SINGULARITY
            and trigger.monitor.threshold == smallest_turn
            and trigger.goal == self.record.failing_goal
            for trigger in self.record.triggers
        )

    @property
    def _faulty_joints(self) -> list[str]:
        """
        :return: The joint a fault was injected into, whether a monitor saw it or not.
        """
        fault = self.record.injected_fault
        return [] if fault is None else [fault.joint]

    def suspected_causes(self) -> list[SuspectedStallCause]:
        """
        :return: Every cause to repeat the trial without: the buffer zone of each pair
            inside it, each restricted joint, and a wrist singularity if any setting of
            its monitor saw one.
        """
        at_trigger = [TrialOption.AT_TRIGGER, self.record.failing_goal]
        pairs = [
            SuspectedStallCause(
                kind=StallCause.COLLISION_AVOIDANCE,
                options=[
                    *self.record.options,
                    TrialOption.REMOVE_CAUSE,
                    pair.first_body,
                    pair.second_body,
                    *at_trigger,
                ],
                pair=pair,
            )
            for pair in self.stall.close_pairs
            if pair.is_inside_buffer_zone()
        ]
        joints = [
            SuspectedStallCause(
                kind=StallCause.JOINT_RESTRICTION,
                options=[
                    *self.record.options,
                    TrialOption.REMOVE_CAUSE,
                    joint,
                    *at_trigger,
                ],
            )
            for joint in sorted({*self.stall.limiting_joints, *self._faulty_joints})
        ]
        if MonitorKind.WRIST_SINGULARITY not in self.fired_kinds:
            return [*pairs, *joints]
        singularity = SuspectedStallCause(
            kind=StallCause.WRIST_SINGULARITY,
            options=[
                *(
                    option
                    for option in self.record.options
                    if option != TrialOption.LOG_TRIGGERS_ONLY
                ),
                TrialOption.RECOVERY,
                RecoveryKind.WRIST_ANGLE,
                *at_trigger,
            ],
        )
        return [*pairs, *joints, singularity]


@dataclass(kw_only=True)
class CauseLabels:
    """
    The stalled trials of a run, and their repetitions without one suspected cause.
    """

    stalled_trials: list[StalledTrial]
    """
    The stalled trials.
    """

    @classmethod
    def from_records(cls, *, records: list[RecoveryTrialRecord]) -> CauseLabels:
        """
        :param records: The trials of a run with
            :attr:`TrialSettings.logs_triggers_only`.
        """
        return cls(stalled_trials=StalledTrial.from_records(records=records))

    def planned_trials(self) -> list[PlannedTrial]:
        """
        :return: One trial per stalled trial and cause suspected in it.
        """
        repetitions = [
            (stalled.record.seed, cause.options)
            for stalled in self.stalled_trials
            for cause in stalled.suspected_causes()
        ]
        return [
            PlannedTrial(
                number=number, seed=seed, options=[str(option) for option in options]
            )
            for number, (seed, options) in enumerate(repetitions)
        ]

    def describe(
        self, *, repetitions: list[RecoveryTrialRecord], tolerance: float
    ) -> str:
        """
        :param repetitions: The records of :meth:`planned_trials`.
        :param tolerance: Largest joint difference in radians at the stall at which a
            repetition still counts as started from the same state.
        :return: How often each diagnosis met each true cause, as Markdown.
        """
        counts: Counter[tuple[str, str]] = Counter()
        singular = []
        agreeing = labelled = invalid = touching = 0
        by_trial = {
            (record.seed, tuple(record.options)): record for record in repetitions
        }
        for stalled in self.stalled_trials:
            true_causes = set()
            for cause in stalled.suspected_causes():
                repetition = by_trial.get(
                    (stalled.record.seed, tuple(map(str, cause.options)))
                )
                if repetition is None:
                    continue
                if not self._starts_from_the_same_stall(
                    stalled=stalled, repetition=repetition, tolerance=tolerance
                ):
                    invalid += 1
                    continue
                if cause.is_confirmed_by(
                    repetition=repetition, stalled_goal=stalled.record.failing_goal
                ):
                    true_causes.add(cause.kind)
                touching += cause.bodies_touch_in(repetition=repetition)
            if StallCause.WRIST_SINGULARITY in true_causes:
                singular.append(stalled)
            diagnosed = stalled.diagnosed_causes
            counts[self._names(causes=diagnosed), self._names(causes=true_causes)] += 1
            labelled += bool(true_causes)
            agreeing += bool(true_causes) and diagnosed == true_causes
        lines = [
            f"{len(self.stalled_trials)} stalled trials, {labelled} with a cause whose "
            f"removal let the goal go on; the diagnosis names exactly the true causes in "
            f"{agreeing} of them. In {touching} repetitions without a buffer zone, the "
            f"two bodies then touched. {invalid} repetitions did not start from the same "
            f"state and are left out.",
            "",
            "| diagnosed | true cause | trials |",
            "|---|---|---|",
        ]
        lines += [
            f"| {diagnosed} | {true} | {count} |"
            for (diagnosed, true), count in counts.most_common()
        ]
        lines += [
            "",
            "| wrist singularity, smallest turn (rad) | stalls labelled | of them "
            "confirmed | confirmed ones missed |",
            "|---|---|---|---|",
        ]
        turns = sorted(
            {
                trigger.monitor.threshold
                for stalled in self.stalled_trials
                for trigger in stalled.record.triggers
                if trigger.monitor.kind is MonitorKind.WRIST_SINGULARITY
            }
        )
        for turn in turns:
            labelled_stalls, confirmed = (
                sum(trial.saw_wrist_singularity(smallest_turn=turn) for trial in trials)
                for trials in (self.stalled_trials, singular)
            )
            lines.append(
                f"| {turn:g} | {labelled_stalls} | {confirmed} "
                f"| {len(singular) - confirmed} |"
            )
        return "\n".join(lines)

    @staticmethod
    def _starts_from_the_same_stall(
        *,
        stalled: StalledTrial,
        repetition: RecoveryTrialRecord,
        tolerance: float,
    ) -> bool:
        """
        :return: Whether the repetition stalled in the joint positions of the trial.
        """
        stall = next(
            (
                trigger
                for trigger in repetition.triggers
                if trigger.monitor == stalled.stall.monitor
                and trigger.goal == stalled.stall.goal
            ),
            None,
        )
        return stall is not None and all(
            abs(first - second) <= tolerance
            for first, second in zip(
                stall.joint_positions, stalled.stall.joint_positions
            )
        )

    @staticmethod
    def _names(*, causes: set[StallCause]) -> str:
        """
        :return: The causes as text, "none" if there are none.
        """
        return ", ".join(sorted(causes)) or "none"
