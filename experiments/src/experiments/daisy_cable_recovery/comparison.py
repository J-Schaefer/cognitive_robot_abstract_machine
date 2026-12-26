"""
Comparing runs of the same seeds at their triggers: whether a run repeats another one,
and whether a branch started from the same state as the run it is compared with.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from experiments.daisy_cable_recovery.records import (
    MonitorSetting,
    RecoveryTrialRecord,
    TriggerRecord,
)

# %% one trial


@dataclass(frozen=True, kw_only=True)
class TriggerIdentity:
    """
    What makes two triggers of two trials the same event.
    """

    goal: str
    """
    See :attr:`TriggerRecord.goal`.
    """

    attempt: int
    """
    See :attr:`TriggerRecord.attempt`.
    """

    monitor: MonitorSetting
    """
    See :attr:`TriggerRecord.monitor`.
    """

    occurrence: int
    """
    How often the monitor fired in this attempt before.
    """

    @classmethod
    def by_identity(
        cls, *, record: RecoveryTrialRecord
    ) -> dict[TriggerIdentity, TriggerRecord]:
        """
        :param record: The record of a trial.
        :return: Every trigger of the trial by its identity, in order of time.
        """
        fired: Counter[tuple] = Counter()
        triggers = {}
        for trigger in record.triggers:
            event = (trigger.goal, trigger.attempt, trigger.monitor)
            identity = cls(
                goal=trigger.goal,
                attempt=trigger.attempt,
                monitor=trigger.monitor,
                occurrence=fired[event],
            )
            fired[event] += 1
            triggers[identity] = trigger
        return triggers


@dataclass(kw_only=True)
class TrialComparison:
    """
    Two trials of the same seed.
    """

    reference: RecoveryTrialRecord
    """
    The trial that is compared with.
    """

    branch: RecoveryTrialRecord
    """
    The trial that is compared.
    """

    @property
    def has_same_triggers(self) -> bool:
        """
        :return: Whether both trials fired the same triggers in the same order.
        """
        return list(TriggerIdentity.by_identity(record=self.reference)) == list(
            TriggerIdentity.by_identity(record=self.branch)
        )

    @property
    def has_same_outcome(self) -> bool:
        """
        :return: Whether both trials ended the same way in the same goal.
        """
        return (
            self.reference.outcome,
            self.reference.failing_goal,
            self.reference.failing_attempt,
        ) == (
            self.branch.outcome,
            self.branch.failing_goal,
            self.branch.failing_attempt,
        )

    @property
    def largest_joint_difference(self) -> float:
        """
        :return: The largest difference in radians between the positions of a joint at a
            trigger both trials fired, 0 if they share none.
        """
        reference = TriggerIdentity.by_identity(record=self.reference)
        branch = TriggerIdentity.by_identity(record=self.branch)
        return max(
            (
                self._joint_difference(
                    first=reference[identity], second=branch[identity]
                )
                for identity in reference.keys() & branch.keys()
            ),
            default=0.0,
        )

    def is_repeated(self, *, tolerance: float) -> bool:
        """
        :param tolerance: Largest joint difference in radians that counts as none.
        :return: Whether the branch repeats the reference.
        """
        return (
            self.has_same_triggers
            and self.has_same_outcome
            and self.largest_joint_difference <= tolerance
        )

    def starts_from_the_same_state(self, *, tolerance: float) -> bool:
        """
        :param tolerance: Largest joint difference in radians that counts as none.
        :return: Whether the reference fired the trigger that first stopped a goal of the
            branch too, in the same joint positions; also if no goal was stopped.
        """
        reference = TriggerIdentity.by_identity(record=self.reference)
        first_stop = next(
            (
                (identity, trigger)
                for identity, trigger in TriggerIdentity.by_identity(
                    record=self.branch
                ).items()
                if trigger.stops_goal
            ),
            None,
        )
        if first_stop is None:
            return True
        identity, trigger = first_stop
        return (
            identity in reference
            and self._joint_difference(first=reference[identity], second=trigger)
            <= tolerance
        )

    @staticmethod
    def _joint_difference(*, first: TriggerRecord, second: TriggerRecord) -> float:
        """
        :return: The largest difference between the joint positions of the triggers.
        """
        return float(
            np.max(
                np.abs(
                    np.array(first.joint_positions) - np.array(second.joint_positions)
                )
            )
        )


# %% runs


@dataclass(kw_only=True)
class RunComparison:
    """
    A run compared with a reference run on the seeds both hold.
    """

    name: str
    """
    The name of the compared run.
    """

    trials: list[TrialComparison]
    """
    One comparison per shared seed.
    """

    tolerance: float
    """
    Largest joint difference in radians that counts as none.
    """

    @classmethod
    def from_records(
        cls,
        *,
        name: str,
        reference: list[RecoveryTrialRecord],
        branch: list[RecoveryTrialRecord],
        tolerance: float,
    ) -> RunComparison:
        """
        :param name: The name of the compared run.
        :param reference: The records of the reference run, one per seed.
        :param branch: The records of the compared run.
        :param tolerance: See :attr:`tolerance`.
        """
        by_seed = {record.seed: record for record in reference}
        return cls(
            name=name,
            trials=[
                TrialComparison(reference=by_seed[record.seed], branch=record)
                for record in branch
                if record.seed in by_seed
            ],
            tolerance=tolerance,
        )

    @staticmethod
    def table_header() -> str:
        """
        :return: The header of the table :meth:`table_row` writes a row of.
        """
        return (
            "| run | seeds | same triggers | same joint positions | same outcome "
            "| all three | largest joint difference (rad) | same state at first stop |\n"
            "|---|---|---|---|---|---|---|---|"
        )

    def table_row(self) -> str:
        """
        :return: How many seeds agree, as a Markdown table row.
        """
        agreeing = [
            sum(trial.has_same_triggers for trial in self.trials),
            sum(
                trial.largest_joint_difference <= self.tolerance
                for trial in self.trials
            ),
            sum(trial.has_same_outcome for trial in self.trials),
            sum(trial.is_repeated(tolerance=self.tolerance) for trial in self.trials),
        ]
        largest = max(
            (trial.largest_joint_difference for trial in self.trials), default=0.0
        )
        valid = sum(
            trial.starts_from_the_same_state(tolerance=self.tolerance)
            for trial in self.trials
        )
        return (
            f"| {self.name} | {len(self.trials)} | "
            + " | ".join(map(str, agreeing))
            + f" | {largest:.3g} | {valid} |"
        )

    def differences(self) -> list[str]:
        """
        :return: One line per seed that is not repeated.
        """
        return [
            f"- {self.name}, seed {trial.branch.seed}: "
            f"{trial.reference.outcome} at {trial.reference.failing_goal} → "
            f"{trial.branch.outcome} at {trial.branch.failing_goal}, "
            f"{len(trial.reference.triggers)} → {len(trial.branch.triggers)} triggers, "
            f"largest joint difference {trial.largest_joint_difference:.3g} rad"
            for trial in self.trials
            if not trial.is_repeated(tolerance=self.tolerance)
        ]


@dataclass(kw_only=True)
class OutcomeSummary:
    """
    How the trials of several runs ended.
    """

    runs: dict[str, list[RecoveryTrialRecord]]
    """
    The records of every run by its name.
    """

    def describe(self) -> str:
        """
        :return: A Markdown table with one row per outcome and goal, the most frequent
            one first, and one column per run.
        """
        counts = {
            name: Counter(self._ending(record=record) for record in records)
            for name, records in self.runs.items()
        }
        total = sum(counts.values(), Counter())
        lines = [
            f"| ended with | {' | '.join(self.runs)} |",
            "|---" * (len(self.runs) + 1) + "|",
            f"| trials | {' | '.join(str(len(r)) for r in self.runs.values())} |",
        ]
        lines += [
            f"| {ending} | {' | '.join(str(count[ending]) for count in counts.values())} |"
            for ending, _ in total.most_common()
        ]
        return "\n".join(lines)

    @staticmethod
    def _ending(*, record: RecoveryTrialRecord) -> str:
        """
        :return: The outcome of the trial and the goal it ended in.
        """
        if record.failing_goal is None:
            return str(record.outcome)
        return f"{record.outcome}, `{record.failing_goal}`"
