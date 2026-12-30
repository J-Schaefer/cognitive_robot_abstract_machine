"""
Recovering a stuck motion by bending the second wrist joint of a UR arm the other way,
with the tool frame back where it was, and running the motion again from there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from experiments.daisy_cable_replanning.arm_kinematics import UniversalRobotsKinematics
from experiments.daisy_cable_replanning.elbow_flip import ArmFlip
from experiments.daisy_cable_replanning.exceptions import NoWristFlipWithinJointLimits
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath

# %% flipped configurations


@dataclass(kw_only=True)
class WristFlip(ArmFlip):
    """
    The flip that bends the second wrist joint the other way, with the shoulder pan
    where it is and the elbow on the same side.
    """

    same_angle_tolerance: float = 1e-4
    """
    Largest difference in radians at which two shoulder pan angles are the same.
    """

    def flipped_configurations(self, *, positions: np.ndarray) -> list[np.ndarray]:
        kinematics = UniversalRobotsKinematics.from_arm(arm=self.arm)
        reaching = kinematics.configurations_reaching(
            pose=kinematics.last_link_pose(positions=positions)
        )
        return [
            flipped
            for configuration in reaching
            if self._is_flip(configuration=configuration, positions=positions)
            for flipped in self._nearest_full_turns(
                positions=positions,
                flipped=dict(enumerate(configuration[1:].tolist(), start=1)),
            )
        ]

    def _is_flip(self, *, configuration: np.ndarray, positions: np.ndarray) -> bool:
        """
        :return: Whether only the wrist is bent the other way than at the positions.
        """
        pan_difference = UniversalRobotsKinematics.nearest_to_zero(
            angles=configuration[:1] - positions[:1]
        )
        bends = np.sin(configuration) * np.sin(positions) > 0
        return bool(
            abs(pan_difference[0]) < self.same_angle_tolerance
            and bends[2]
            and not bends[4]
        )


# %% the motion


@dataclass(eq=False, repr=False, kw_only=True)
class WristFlipPath(StraightJointPath):
    """
    Moves an arm in a straight line in joint space to the nearest configuration with the
    wrist bent the other way whose line is free of collisions.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    def goal_configurations(
        self, *, start: np.ndarray
    ) -> list[np.ndarray] | NoWristFlipWithinJointLimits:
        candidates = WristFlip(
            arm=self.moving_arm.arm, joint_limit_margin=self.joint_limit_margin
        ).flipped_configurations(positions=start)
        if not candidates:
            return NoWristFlipWithinJointLimits(
                start=start.tolist(), joint_limit_margin=self.joint_limit_margin
            )
        return candidates
