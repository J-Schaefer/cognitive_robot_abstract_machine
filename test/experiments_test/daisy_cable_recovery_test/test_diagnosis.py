"""
Naming the one cause of a stall.
"""

from __future__ import annotations

from dataclasses import replace
from math import pi

import pytest
from experiments.daisy_cable_recovery.diagnosis import StallCause, StallDiagnosis
from experiments.daisy_cable_recovery.records import ClosePair, TriggerRecord

from .recorded_trials import recorded_trigger

# %% helpers


def _pair(distance: float) -> ClosePair:
    """
    :return: The forearm and its gripper at the distance, with a buffer zone of 10 mm.
    """
    return ClosePair(
        first_body="forearm",
        second_body="gripper",
        distance=distance,
        buffer_zone_distance=0.01,
    )


def _cause(stall: TriggerRecord, *earlier: TriggerRecord) -> StallCause:
    """
    :return: The cause of the stall, after the earlier triggers.
    """
    return StallDiagnosis.from_stall(stall=stall, triggers=[*earlier, stall]).cause


# %% ranking


@pytest.mark.parametrize(
    "limiting_joints, distance, wrist_2, cause",
    [
        (["wrist"], 0.005, 0.0, StallCause.JOINT_RESTRICTION),
        ([], 0.005, 0.0, StallCause.COLLISION_AVOIDANCE),
        ([], 0.02, 0.0, StallCause.WRIST_SINGULARITY),
        ([], 0.02, -pi + 0.05, StallCause.WRIST_SINGULARITY),
        ([], 0.02, 1.0, StallCause.UNKNOWN),
    ],
)
def test_the_first_cause_that_applies_is_named(
    limiting_joints: list[str], distance: float, wrist_2: float, cause: StallCause
):
    """
    A restricted joint comes before a pair inside its buffer zone, and both before the
    wrist standing at a singular angle.
    """
    stall = recorded_trigger(
        goal="regrasp#8",
        limiting_joints=limiting_joints,
        close_pairs=[_pair(distance)],
        joint_position=wrist_2,
    )

    assert _cause(stall) is cause


def test_only_joints_lagging_in_the_same_attempt_restrict_the_goal():
    """
    A joint that lagged in an earlier goal or attempt does not explain the stall.
    """
    stall = recorded_trigger(goal="rehang#1", time=20.0)
    lagging = recorded_trigger(goal="rehang#1", time=15.0, lagging_joints=["wrist"])

    assert _cause(stall, lagging) is StallCause.JOINT_RESTRICTION
    assert _cause(stall, replace(lagging, goal="rehang#0")) is StallCause.UNKNOWN
    assert _cause(replace(stall, attempt=2), lagging) is StallCause.UNKNOWN


def test_the_diagnosis_tells_the_values_behind_it():
    """
    The log line names the cause and the pair that decided it.
    """
    stall = recorded_trigger(goal="regrasp#2", close_pairs=[_pair(0.005)])
    diagnosis = StallDiagnosis.from_stall(stall=stall, triggers=[stall])

    assert str(diagnosis).startswith(StallCause.COLLISION_AVOIDANCE)
    assert " - ".join(diagnosis.pressed_pair) in str(diagnosis)
