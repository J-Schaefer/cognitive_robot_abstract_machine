"""
Naming the one cause of a stall from what its triggers recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import pi

from experiments.daisy_cable_recovery.records import TriggerRecord

# %% causes


class StallCause(StrEnum):
    """
    What keeps a goal from being reached.
    """

    JOINT_RESTRICTION = "joint restriction"
    """
    The position limit of a joint, or something holding the joint back.
    """

    COLLISION_AVOIDANCE = "collision avoidance"
    """
    The buffer zone of a pair of bodies.
    """

    WRIST_SINGULARITY = "wrist singularity"
    """
    The axes of the first and third wrist joint being parallel.
    """

    UNKNOWN = "unknown"
    """
    None of the others.
    """


# %% diagnosis


@dataclass(frozen=True, kw_only=True)
class StallDiagnosis:
    """
    The values recorded at a stall that tell its cause, and the cause they name.
    """

    restricted_joints: tuple[str, ...]
    """
    Names of the joints at a blocking limit or not following their commands.
    """

    pressed_pair: tuple[str, str] | None
    """
    Names of the bodies deepest inside their buffer zone, ``None`` if no pair is inside.
    """

    wrist_angle: float
    """
    Distance of the second wrist joint from its nearest singular angle, in radians.
    """

    largest_singular_angle: float = 0.1
    """
    The :attr:`wrist_angle` in radians below which the wrist counts as singular.
    """

    @classmethod
    def from_stall(
        cls, *, stall: TriggerRecord, triggers: list[TriggerRecord]
    ) -> StallDiagnosis:
        """
        :param stall: The stall to diagnose.
        :param triggers: The triggers of the trial, of which those of the same attempt
            at the goal up to the stall count.
        """
        lagging = {
            joint
            for trigger in triggers
            if (trigger.goal, trigger.attempt) == (stall.goal, stall.attempt)
            and trigger.time <= stall.time
            for joint in trigger.lagging_joints
        }
        inside = [pair for pair in stall.close_pairs if pair.is_inside_buffer_zone()]
        wrist_2 = stall.wrist_2_position
        return cls(
            restricted_joints=tuple(sorted({*stall.limiting_joints, *lagging})),
            pressed_pair=(
                (inside[0].first_body, inside[0].second_body) if inside else None
            ),
            wrist_angle=abs(wrist_2 - pi * round(wrist_2 / pi)),
        )

    @property
    def cause(self) -> StallCause:
        """
        :return: The first cause that applies. A restricted joint also drives the arm
            into buffer zones, and an arm held by one may end in a singular wrist, so
            the later causes count only without the earlier ones.
        """
        if self.restricted_joints:
            return StallCause.JOINT_RESTRICTION
        if self.pressed_pair is not None:
            return StallCause.COLLISION_AVOIDANCE
        if self.is_wrist_singular:
            return StallCause.WRIST_SINGULARITY
        return StallCause.UNKNOWN

    @property
    def is_wrist_singular(self) -> bool:
        """
        :return: Whether the wrist stands at a singular angle, whatever caused that.
        """
        return self.wrist_angle < self.largest_singular_angle

    def __str__(self) -> str:
        """
        :return: The cause and the values behind it, for a log.
        """
        pair = " - ".join(self.pressed_pair) if self.pressed_pair else "none"
        joints = ", ".join(self.restricted_joints) or "none"
        return (
            f"{self.cause} (restricted joints: {joints}; pair inside its buffer zone: "
            f"{pair}; wrist_2 {self.wrist_angle:.2f} rad from singular)"
        )
