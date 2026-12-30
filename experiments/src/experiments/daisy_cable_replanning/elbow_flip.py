"""
Recovering a stuck motion by moving the elbow of a UR arm to its other side, with the
tool frame back where it was, and running the motion again from there.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from itertools import product
from math import ceil, floor, pi

import numpy as np
from experiments.daisy_cable_replanning.exceptions import NoElbowFlipWithinJointLimits
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% settings


@dataclass(frozen=True, kw_only=True)
class ElbowFlipSettings:
    """
    How a stuck motion is recovered by an elbow flip.
    """

    retraces: bool = True
    """
    Whether the arm retraces its last control cycles, with Giskard's collision
    avoidance on, before its elbow is flipped, when no retract target is given.
    """

    avoids_collisions: bool = False
    """
    Whether the arm flips with Giskard's collision avoidance on and without checking
    the flip beforehand, rather than along a flip checked to be free of collisions with
    collision avoidance off.
    """

    joint_limit_margin: float = pi / 4
    """
    Distance in radians every joint the flip moves keeps from its position limits at
    the flipped configuration.
    """


# %% flipped configurations


class FlippedJoint(IntEnum):
    """
    The joints an elbow flip moves, by their index in the active connections of a UR
    arm, which run from the shoulder pan to the third wrist joint.
    """

    SHOULDER_LIFT = 1
    ELBOW = 2
    WRIST_1 = 3


@dataclass(kw_only=True)
class ArmFlip(ABC):
    """
    The configurations of a UR arm that keep the pose of its tool frame with one joint
    bent the other way, within the joint limits less a margin.
    """

    arm: Arm
    """
    The UR arm that is flipped.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    @abstractmethod
    def flipped_configurations(self, *, positions: np.ndarray) -> list[np.ndarray]:
        """
        :param positions: Positions of the arm's active connections.
        :return: Every flipped configuration, one per choice of the full turns of the
            joints the flip moves, the nearest to the positions first; empty if the joint
            limits less the margin leave none.
        """

    def _nearest_full_turns(
        self, *, positions: np.ndarray, flipped: dict[int, float]
    ) -> list[np.ndarray]:
        """
        :param positions: Positions of the arm's active connections.
        :param flipped: The flipped positions of the joints that move, by their index.
        :return: The positions with the flipped ones in place, one per choice of their
            full turns, the nearest to the positions first.
        """
        connections = self.arm.active_connections
        alternatives = [
            self._full_turns_within_limits(
                position=position, connection=connections[joint]
            )
            for joint, position in flipped.items()
        ]
        configurations = []
        for choice in product(*alternatives):
            configuration = positions.copy()
            configuration[list(flipped)] = choice
            configurations.append(configuration)
        return sorted(
            configurations,
            key=lambda configuration: np.max(np.abs(configuration - positions)),
        )

    def _full_turns_within_limits(
        self, *, position: float, connection: ActiveConnection1DOF
    ) -> list[float]:
        """
        :return: The positions a whole number of full turns away from the position that
            keep the margin to the connection's limits.
        """
        lower = connection.dof.limits.lower.position + self.joint_limit_margin
        upper = connection.dof.limits.upper.position - self.joint_limit_margin
        return [
            position + 2 * pi * turns
            for turns in range(
                ceil((lower - position) / (2 * pi)),
                floor((upper - position) / (2 * pi)) + 1,
            )
        ]


@dataclass(kw_only=True)
class ElbowFlip(ArmFlip):
    """
    The flip that puts the elbow on the other side of the line from shoulder to wrist.
    """

    def flipped_configurations(self, *, positions: np.ndarray) -> list[np.ndarray]:
        shoulder, elbow = (
            positions[FlippedJoint.SHOULDER_LIFT],
            positions[FlippedJoint.ELBOW],
        )
        # Mirroring the elbow across the line from shoulder to wrist turns the upper
        # arm by twice the angle between that line and the upper arm.
        upper_arm_turn = 2 * np.arctan2(
            self._link_length(joint=FlippedJoint.WRIST_1) * np.sin(elbow),
            self._link_length(joint=FlippedJoint.ELBOW)
            + self._link_length(joint=FlippedJoint.WRIST_1) * np.cos(elbow),
        )
        flipped = {
            FlippedJoint.SHOULDER_LIFT: shoulder + upper_arm_turn,
            FlippedJoint.ELBOW: -elbow,
            # Keeps the sum of the three parallel joints, so the tool keeps its pose.
            FlippedJoint.WRIST_1: positions[FlippedJoint.WRIST_1]
            - upper_arm_turn
            + 2 * elbow,
        }
        return self._nearest_full_turns(positions=positions, flipped=flipped)

    def _link_length(self, *, joint: FlippedJoint) -> float:
        """
        :return: The offset along the x axis of the joint's parent link at which the
            joint sits, the length of the link before it.
        """
        connection = self.arm.active_connections[joint]
        return float(connection.parent_T_connection_expression.to_np()[0, 3])


# %% the motion


@dataclass(eq=False, repr=False, kw_only=True)
class ElbowFlipPath(StraightJointPath):
    """
    Moves an arm in a straight line in joint space to the nearest flipped configuration
    whose line is free of collisions.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    def goal_configurations(
        self, *, start: np.ndarray
    ) -> list[np.ndarray] | NoElbowFlipWithinJointLimits:
        candidates = ElbowFlip(
            arm=self.moving_arm.arm, joint_limit_margin=self.joint_limit_margin
        ).flipped_configurations(positions=start)
        if not candidates:
            return NoElbowFlipWithinJointLimits(
                start=start.tolist(), joint_limit_margin=self.joint_limit_margin
            )
        return candidates
