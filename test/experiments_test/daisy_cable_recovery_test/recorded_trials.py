"""
Records of trials that never ran, for the tests that evaluate them.
"""

from __future__ import annotations

from experiments.daisy_cable_recovery.records import (
    ClosePair,
    InjectedFault,
    MonitorKind,
    MonitorSetting,
    RecoveryTrialRecord,
    TrialOutcome,
    TriggerRecord,
)
from experiments.daisy_cable_recovery.trials import TrialSettings
from semantic_digital_twin.robots.daisy import DAiSyRightArm

# %% records


def recorded_trigger(
    *,
    goal: str,
    monitor: MonitorSetting | None = None,
    time: float = 10.0,
    joint_position: float = 1.0,
    stops_goal: bool = False,
    close_pairs: list[ClosePair] | None = None,
    lagging_joints: list[str] | None = None,
    limiting_joints: list[str] | None = None,
) -> TriggerRecord:
    """
    :return: A trigger in the first attempt of the goal, of the default stall monitor
        unless another one is given.
    """
    return TriggerRecord(
        goal=goal,
        attempt=1,
        monitor=monitor or TrialSettings().stall,
        stops_goal=stops_goal,
        time=time,
        arm=DAiSyRightArm.__name__,
        joint_positions=[joint_position] * 12,
        close_pairs=close_pairs or [],
        closed_grippers=[],
        cable_parent="hanger",
        limiting_joints=limiting_joints or [],
        lagging_joints=lagging_joints or [],
        covered_distances=[],
        net_movements=[],
    )


def recorded_trial(
    *,
    triggers: list[TriggerRecord],
    outcome: TrialOutcome = TrialOutcome.COMPLETED,
    failing_goal: str | None = None,
    seed: int = 0,
    options: list[str] | None = None,
    injected_fault: InjectedFault | None = None,
    close_pairs_at_end: list[ClosePair] | None = None,
) -> RecoveryTrialRecord:
    """
    :return: A trial of 20 simulated seconds with the triggers.
    """
    return RecoveryTrialRecord(
        number=seed,
        seed=seed,
        options=options or [],
        injected_fault=injected_fault,
        outcome=outcome,
        failure=None,
        failing_goal=failing_goal,
        failing_attempt=None if failing_goal is None else 1,
        end_time=20.0,
        close_pairs_at_end=close_pairs_at_end or [],
        self_collisions=0,
        triggers=triggers,
    )


def near_contact() -> MonitorSetting:
    """
    :return: A near contact monitor.
    """
    return MonitorSetting(kind=MonitorKind.NEAR_CONTACT, threshold=0.001)
