"""
Comparing trials of the same seed at their triggers.
"""

from __future__ import annotations

import pytest
from experiments.daisy_cable_recovery.comparison import TrialComparison
from experiments.daisy_cable_recovery.records import TrialOutcome

from .recorded_trials import near_contact, recorded_trial, recorded_trigger


def test_a_trial_repeats_itself():
    """
    Two trials with the same triggers, positions and end count as repeated.
    """
    trials = [recorded_trial(triggers=[recorded_trigger(goal="grasp#3")])] * 2

    assert TrialComparison(reference=trials[0], branch=trials[1]).is_repeated(
        tolerance=0.0
    )


@pytest.mark.parametrize("tolerance, is_repeated", [(0.0, False), (0.2, True)])
def test_joint_positions_may_differ_by_the_tolerance(
    tolerance: float, is_repeated: bool
):
    """
    A trial whose joints differ at a trigger is repeated only within the tolerance.
    """
    comparison = TrialComparison(
        reference=recorded_trial(triggers=[recorded_trigger(goal="grasp#3")]),
        branch=recorded_trial(
            triggers=[recorded_trigger(goal="grasp#3", joint_position=0.1)]
        ),
    )

    assert comparison.largest_joint_difference == pytest.approx(0.1)
    assert comparison.is_repeated(tolerance=tolerance) == is_repeated


def test_another_failing_goal_is_another_outcome():
    """
    Two stalls in different goals do not count as the same outcome.
    """
    reference, branch = (
        recorded_trial(triggers=[], outcome=TrialOutcome.STALLED, failing_goal=goal)
        for goal in ("grasp#3", "regrasp#2")
    )

    assert not TrialComparison(reference=reference, branch=branch).has_same_outcome


@pytest.mark.parametrize("joint_position, is_valid", [(0.0, True), (0.1, False)])
def test_a_branch_is_valid_if_the_reference_was_in_the_state_of_its_first_stop(
    joint_position: float, is_valid: bool
):
    """
    Further triggers of the reference do not matter, the state at the stop does.
    """
    reference = recorded_trial(
        triggers=[
            recorded_trigger(goal="grasp#3", monitor=near_contact()),
            recorded_trigger(goal="regrasp#2"),
        ]
    )
    branch = recorded_trial(
        triggers=[
            recorded_trigger(
                goal="regrasp#2", stops_goal=True, joint_position=joint_position
            )
        ]
    )

    assert (
        TrialComparison(reference=reference, branch=branch).starts_from_the_same_state(
            tolerance=0.0
        )
        == is_valid
    )
