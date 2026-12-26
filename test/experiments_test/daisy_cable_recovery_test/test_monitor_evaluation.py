"""
Scoring monitors and finding the true cause of a stall.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from experiments.daisy_cable_recovery.monitor_evaluation import (
    CauseLabels,
    MonitorScore,
    StallCause,
    StalledTrial,
)
from experiments.daisy_cable_recovery.records import (
    ClosePair,
    FaultKind,
    InjectedFault,
    MonitorKind,
    MonitorSetting,
    RecoveryTrialRecord,
    TrialOutcome,
)
from experiments.daisy_cable_recovery.trials import TrialOption, TrialSettings

from .recorded_trials import recorded_trial, recorded_trigger

# %% helpers


def _pair(distance: float) -> ClosePair:
    """
    :return: The forearm and its gripper at the distance, with a buffer zone of 5 mm.
    """
    return ClosePair(
        first_body="forearm",
        second_body="gripper",
        distance=distance,
        buffer_zone_distance=0.005,
    )


def _trial_stalled_by_a_pair() -> RecoveryTrialRecord:
    """
    :return: A trial that ended in a stall with a pair inside its buffer zone.
    """
    return recorded_trial(
        triggers=[recorded_trigger(goal="regrasp#2", close_pairs=[_pair(0.004)])],
        outcome=TrialOutcome.STALLED,
        failing_goal="regrasp#2",
        options=[TrialOption.LOG_TRIGGERS_ONLY],
    )


# %% scores


def test_an_alarm_counts_as_false_only_in_a_goal_that_was_reached():
    """
    A monitor firing in a reached goal and in the failing one has one false alarm and
    warned from its first firing in the failing goal on.
    """
    trial = recorded_trial(
        triggers=[
            recorded_trigger(goal="grasp#3", time=5.0),
            recorded_trigger(goal="regrasp#2", time=12.0),
            recorded_trigger(goal="regrasp#2", time=15.0),
        ],
        outcome=TrialOutcome.STALLED,
        failing_goal="regrasp#2",
    )
    score = MonitorScore(monitor=TrialSettings().stall, records=[trial])

    assert score.false_alarms() == 1
    assert score.missed_failures(outcome=TrialOutcome.STALLED) == 0
    assert score.warning_times(outcome=TrialOutcome.STALLED) == [trial.end_time - 12.0]


def test_a_failure_without_an_alarm_is_missed():
    """
    A stall in a goal the monitor did not fire in is missed.
    """
    trial = recorded_trial(
        triggers=[recorded_trigger(goal="grasp#3")],
        outcome=TrialOutcome.STALLED,
        failing_goal="regrasp#2",
    )
    score = MonitorScore(monitor=TrialSettings().stall, records=[trial])

    assert score.missed_failures(outcome=TrialOutcome.STALLED) == 1


def test_an_alarm_on_an_injected_fault_is_not_false():
    """
    A monitor naming the faulty joint is right even if the goal was reached.
    """
    monitor = MonitorSetting(kind=MonitorKind.NOT_FOLLOWING, threshold=0.05)
    trial = recorded_trial(
        triggers=[
            recorded_trigger(goal="grasp#7", monitor=monitor, lagging_joints=["elbow"])
        ],
        injected_fault=InjectedFault(
            kind=FaultKind.SPRING, joint="elbow", goal="grasp#7"
        ),
    )
    without_fault = replace(trial, injected_fault=None)

    assert MonitorScore(monitor=monitor, records=[trial]).false_alarms() == 0
    assert MonitorScore(monitor=monitor, records=[without_fault]).false_alarms() == 1


# %% causes


def test_a_stall_is_repeated_without_the_buffer_zone_of_its_close_pair():
    """
    A stall with a pair inside its buffer zone is diagnosed as collision avoidance and
    repeated with exactly that pair's buffer zone removed at the stall.
    """
    trial = _trial_stalled_by_a_pair()
    (stalled,) = StalledTrial.from_records(records=[trial])

    (repetition,) = CauseLabels(stalled_trials=[stalled]).planned_trials()

    assert stalled.diagnosed_causes == {StallCause.COLLISION_AVOIDANCE}
    assert repetition.seed == trial.seed
    assert repetition.options == [
        *trial.options,
        TrialOption.REMOVE_CAUSE,
        "forearm",
        "gripper",
        TrialOption.AT_TRIGGER,
        trial.failing_goal,
    ]


@pytest.mark.parametrize(
    "without_buffer, without_fault, true_cause",
    [
        (TrialOutcome.COMPLETED, TrialOutcome.STALLED, "collision avoidance"),
        (TrialOutcome.COLLISION_VIOLATION, TrialOutcome.STALLED, "collision avoidance"),
        (TrialOutcome.COLLISION_VIOLATION, TrialOutcome.COMPLETED, "joint restriction"),
        (TrialOutcome.STALLED, TrialOutcome.STALLED, "none"),
    ],
)
def test_a_contact_explains_a_stall_only_if_no_removal_reaches_the_goal(
    without_buffer: TrialOutcome, without_fault: TrialOutcome, true_cause: str
):
    """
    The true cause is the one whose removal reaches the goal, or else the buffer zone of
    the pair that touches without it.
    """
    trial = replace(
        _trial_stalled_by_a_pair(),
        injected_fault=InjectedFault(
            kind=FaultKind.HOLD, joint="wrist", goal="regrasp#2"
        ),
    )
    labels = CauseLabels.from_records(records=[trial])
    repetitions = [
        recorded_trial(
            triggers=trial.triggers,
            outcome=outcome,
            failing_goal=(
                None if outcome is TrialOutcome.COMPLETED else trial.failing_goal
            ),
            options=planned.options,
            close_pairs_at_end=[_pair(-0.0001)],
        )
        for planned, outcome in zip(
            labels.planned_trials(), (without_buffer, without_fault), strict=True
        )
    ]

    description = labels.describe(repetitions=repetitions, tolerance=0.0)

    assert f"| collision avoidance | {true_cause} | 1 |" in description


@pytest.mark.parametrize("smallest_turn, is_diagnosed", [(0.05, False), (0.1, True)])
def test_a_wrist_singularity_is_diagnosed_at_the_default_turn_only(
    smallest_turn: float, is_diagnosed: bool
):
    """
    Every setting suspects the singularity, so all can be compared, but only the default
    one diagnoses it.
    """
    trial = recorded_trial(
        triggers=[
            recorded_trigger(
                goal="grasp#3",
                monitor=MonitorSetting(
                    kind=MonitorKind.WRIST_SINGULARITY, threshold=smallest_turn
                ),
            ),
            recorded_trigger(goal="grasp#3"),
        ],
        outcome=TrialOutcome.STALLED,
        failing_goal="grasp#3",
    )
    (stalled,) = StalledTrial.from_records(records=[trial])

    assert [cause.kind for cause in stalled.suspected_causes()] == [
        StallCause.WRIST_SINGULARITY
    ]
    assert (StallCause.WRIST_SINGULARITY in stalled.diagnosed_causes) == is_diagnosed
