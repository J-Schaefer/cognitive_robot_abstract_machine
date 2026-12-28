"""
Recording how close the bodies of the robot came.
"""

from __future__ import annotations

import pytest
from experiments.daisy_cable_recovery.goals import DemoGoalTracker
from experiments.daisy_cable_recovery.records import ClosePair, TriggerRecorder
from semantic_digital_twin.robots.daisy import DAiSy

from .conftest import DaisyWorkcell

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)


def _pair(distance: float) -> ClosePair:
    """
    :return: Two bodies at the distance, with a buffer zone of 5 mm.
    """
    return ClosePair(
        first_body="forearm",
        second_body="gripper",
        distance=distance,
        buffer_zone_distance=0.005,
    )


def test_the_smallest_distance_of_a_pair_is_kept_with_its_time(
    daisy_workcell: DaisyWorkcell, monkeypatch: pytest.MonkeyPatch
):
    """
    A pair that comes closer and moves away again is recorded where it was closest.
    """
    recorder = TriggerRecorder(
        robot=daisy_workcell.robot,
        cable=daisy_workcell.cable,
        goal_tracker=DemoGoalTracker(),
    )

    for time, distance in enumerate((0.004, 0.001, 0.003)):
        monkeypatch.setattr(recorder, "close_pairs", lambda: [_pair(distance)])
        recorder.time = float(time)
        recorder._record_distances()

    (smallest,) = recorder.smallest_distances.values()
    assert smallest.pair == _pair(0.001)
    assert smallest.time == 1.0
