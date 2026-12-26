"""
Reading the options of a trial.
"""

from __future__ import annotations

import pytest
from experiments.daisy_cable_recovery.command_line import trial_settings
from experiments.daisy_cable_recovery.exceptions import IncompatibleTrialOptions
from experiments.daisy_cable_recovery.goals import DemoGoal
from experiments.daisy_cable_recovery.records import FaultKind, InjectedFault
from experiments.daisy_cable_recovery.trials import (
    RecoveryKind,
    TrialOption,
    TrialSettings,
)


def test_a_trial_without_options_has_the_default_settings():
    """
    No option leaves every setting at its default.
    """
    assert trial_settings([]) == TrialSettings()


def test_options_describe_the_settings_of_a_trial():
    """
    A fault, a removed cause and the goal it is removed at are read from the options.
    """
    settings = trial_settings(
        [
            TrialOption.LOG_TRIGGERS_ONLY,
            TrialOption.INJECT_FAULT,
            FaultKind.HOLD,
            "right_elbow_joint",
            "grasp#7",
            TrialOption.REMOVE_CAUSE,
            "right_elbow_joint",
            TrialOption.AT_TRIGGER,
            "grasp#7",
        ]
    )

    assert settings == TrialSettings(
        logs_triggers_only=True,
        fault=InjectedFault(
            kind=FaultKind.HOLD, joint="right_elbow_joint", goal="grasp#7"
        ),
        removed_cause=["right_elbow_joint"],
        trigger_goal=DemoGoal(stage="grasp", index=7),
    )


@pytest.mark.parametrize(
    "options",
    [
        [TrialOption.LOG_TRIGGERS_ONLY, TrialOption.RECOVERY, RecoveryKind.PAN_TURN],
        [TrialOption.REMOVE_CAUSE, "right_elbow_joint"],
        [TrialOption.RECOVERY, RecoveryKind.WRIST_ANGLE],
        ["--early-release", "--release-on-trigger"],
        [TrialOption.LOG_TRIGGERS_ONLY, TrialOption.REMOVE_CAUSE, "a", "b", "c"],
    ],
)
def test_contradicting_options_are_refused(options: list[str]):
    """
    Options that would silently do nothing together are refused.
    """
    with pytest.raises(IncompatibleTrialOptions):
        trial_settings(options)
