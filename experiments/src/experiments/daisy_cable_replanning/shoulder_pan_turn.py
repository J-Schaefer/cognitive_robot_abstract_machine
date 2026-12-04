"""
Recovering a stuck motion by turning the shoulder pan joint of a UR arm half a turn,
towards the side of its range with more room, and running the motion again from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from experiments.daisy_cable_replanning.exceptions import (
    NoShoulderPanTurnWithinJointLimits,
)
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath

# %% settings


@dataclass(frozen=True, kw_only=True)
class ShoulderPanTurnSettings:
    """
    How a stuck motion is recovered by turning the shoulder pan joint.
    """

    avoids_collisions: bool = False
    """
    Whether the arm turns with Giskard's collision avoidance on and without checking
    the turn beforehand, rather than along a turn checked to be free of collisions with
    collision avoidance off.
    """


# %% the motion


@dataclass(eq=False, repr=False, kw_only=True)
class ShoulderPanTurnPath(StraightJointPath):
    """
    Turns the shoulder pan joint of an arm, the first of its active connections, by
    :attr:`turn_angle` towards the limit further away, with every other joint held.
    """

    turn_angle: float = pi
    """
    How far the shoulder pan joint turns, in radians.
    """

    def goal_configurations(self, *, start: np.ndarray) -> list[np.ndarray]:
        """
        :raises NoShoulderPanTurnWithinJointLimits: If the turn passes the limit it
            turns towards.
        """
        limits = self.connections[0].dof.limits
        room_above = limits.upper.position - start[0]
        room_below = start[0] - limits.lower.position
        if max(room_above, room_below) < self.turn_angle:
            raise NoShoulderPanTurnWithinJointLimits(
                position=float(start[0]), turn_angle=self.turn_angle
            )
        goal = start.copy()
        goal[0] += self.turn_angle if room_above >= room_below else -self.turn_angle
        return [goal]
