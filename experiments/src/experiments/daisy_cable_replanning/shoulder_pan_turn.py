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

    tries_opposite_direction: bool = False
    """
    Whether the arm turns towards the nearer limit if the turn towards the one further
    away collides and there is room for it.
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

    tries_opposite_direction: bool = False
    """
    See :attr:`ShoulderPanTurnSettings.tries_opposite_direction`.
    """

    def goal_configurations(
        self, *, start: np.ndarray
    ) -> list[np.ndarray] | NoShoulderPanTurnWithinJointLimits:
        limits = self.connections[0].dof.limits
        room_above = limits.upper.position - start[0]
        room_below = start[0] - limits.lower.position
        if max(room_above, room_below) < self.turn_angle:
            return NoShoulderPanTurnWithinJointLimits(
                position=float(start[0]), turn_angle=self.turn_angle
            )
        preferred_turn = (
            self.turn_angle if room_above >= room_below else -self.turn_angle
        )
        turns = [preferred_turn]
        if (
            self.tries_opposite_direction
            and min(room_above, room_below) >= self.turn_angle
        ):
            turns.append(-preferred_turn)
        goals = []
        for turn in turns:
            goal = start.copy()
            goal[0] += turn
            goals.append(goal)
        return goals
