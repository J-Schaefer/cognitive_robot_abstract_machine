"""
Reading the options of a trial.
"""

from __future__ import annotations

import pytest
from experiments.daisy_cable_recovery.command_line import (
    _spell_out_control_settings,
    trial_settings,
)
from experiments.daisy_cable_recovery.exceptions import IncompatibleTrialOptions
from experiments.daisy_cable_recovery.goals import DemoGoal
from experiments.daisy_cable_recovery.records import FaultKind, InjectedFault, Strategy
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
        [TrialOption.FORCE_RECOVERY, Strategy.RETRY],
        [TrialOption.LOG_TRIGGERS_ONLY, TrialOption.REMOVE_CAUSE, "a", "b", "c"],
    ],
)
def test_contradicting_options_are_refused(options: list[str]):
    """
    Options that would silently do nothing together are refused.
    """
    with pytest.raises(IncompatibleTrialOptions):
        trial_settings(options)


def test_a_forced_recovery_takes_one_strategy_per_attempt():
    """
    The strategies keep their order, next to the triggers that are only logged.
    """
    settings = trial_settings(
        [
            TrialOption.LOG_TRIGGERS_ONLY,
            TrialOption.FORCE_RECOVERY,
            Strategy.PAN_TURN,
            Strategy.RETRY,
            TrialOption.AT_TRIGGER,
            "rehang#1",
        ]
    )

    assert settings == TrialSettings(
        logs_triggers_only=True,
        forced_recoveries=[Strategy.PAN_TURN, Strategy.RETRY],
        trigger_goal=DemoGoal(stage="rehang", index=1),
    )


# %% control settings


def test_a_run_spells_out_the_control_settings_it_was_not_given():
    """
    The record of a trial tells the rate and the braking time also if they are defaults.
    """
    options = _spell_out_control_settings([TrialOption.CONTROL_RATE, "20"])

    assert trial_settings(options) == TrialSettings(control_rate=20.0)
    assert options == [
        TrialOption.CONTROL_RATE,
        "20",
        TrialOption.BRAKING_TIME,
        f"{TrialSettings.braking_time:g}",
    ]


@pytest.mark.parametrize(
    "settings, ticks",
    [
        (TrialSettings(), 20),
        (TrialSettings(control_rate=20.0), 5),
        (TrialSettings(ticks_per_sample=1), 1),
    ],
)
def test_the_world_is_recorded_every_quarter_of_a_second_unless_told_otherwise(
    settings: TrialSettings, ticks: int
):
    """
    A sample stands for the same time at every control rate.
    """
    assert settings.recorded_ticks_per_sample == ticks
