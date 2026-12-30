"""
Every configuration of a UR arm that puts its last link at a pose, in closed form.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin

import numpy as np
from semantic_digital_twin.robots.robot_parts import Arm
from typing_extensions import Self

# %% kinematics


@dataclass(frozen=True, kw_only=True)
class DenavitHartenbergJoint:
    """
    A joint in the Denavit-Hartenberg convention, without its angle.
    """

    length: float = 0.0
    """
    Distance in metres between this joint's axis and the next one's.
    """

    offset: float = 0.0
    """
    Distance in metres along this joint's axis.
    """

    twist: float = 0.0
    """
    Angle in radians between this joint's axis and the next one's.
    """

    def transform(self, *, angle: float) -> np.ndarray:
        """
        :param angle: The position of the joint in radians.
        :return: The pose of the next joint's frame in the frame of this one.
        """
        cos_twist, sin_twist = cos(self.twist), sin(self.twist)
        cos_angle, sin_angle = cos(angle), sin(angle)
        return np.array(
            [
                [
                    cos_angle,
                    -sin_angle * cos_twist,
                    sin_angle * sin_twist,
                    self.length * cos_angle,
                ],
                [
                    sin_angle,
                    cos_angle * cos_twist,
                    -cos_angle * sin_twist,
                    self.length * sin_angle,
                ],
                [0.0, sin_twist, cos_twist, self.offset],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )


@dataclass(kw_only=True)
class UniversalRobotsKinematics:
    """
    The kinematics of a UR arm between the parent of its shoulder pan joint and its last
    link.
    """

    joints: list[DenavitHartenbergJoint]
    """
    The joints from the shoulder pan to the third wrist joint.
    """

    tolerance: float = 1e-6
    """
    Largest difference of an entry of the pose a configuration reaches to the wanted
    pose, and the smallest sine of the second wrist joint's angle that is not singular.
    """

    @classmethod
    def from_arm(cls, *, arm: Arm) -> Self:
        """
        :param arm: A UR arm, whose lengths are read from its model.
        """
        origins = [
            connection.parent_T_connection_expression.to_np()[:3, 3]
            for connection in arm.active_connections
        ]
        return cls(
            joints=[
                DenavitHartenbergJoint(offset=float(origins[0][2]), twist=pi / 2),
                DenavitHartenbergJoint(length=float(origins[2][0])),
                DenavitHartenbergJoint(length=float(origins[3][0])),
                DenavitHartenbergJoint(offset=abs(float(origins[3][2])), twist=pi / 2),
                DenavitHartenbergJoint(offset=abs(float(origins[4][1])), twist=-pi / 2),
                DenavitHartenbergJoint(offset=abs(float(origins[5][1]))),
            ]
        )

    def last_link_pose(self, *, positions: np.ndarray) -> np.ndarray:
        """
        :param positions: Positions of the joints.
        :return: The pose of the last link in the frame the shoulder pan turns in.
        """
        pose = np.eye(4)
        for joint, position in zip(self.joints, positions):
            pose = pose @ joint.transform(angle=position)
        return pose

    def configurations_reaching(self, *, pose: np.ndarray) -> list[np.ndarray]:
        """
        :param pose: Where the last link is to be, in the frame the shoulder pan turns
            in.
        :return: Up to eight configurations, every angle within half a turn of 0, empty
            if the pose is out of reach. At a singular wrist, where infinitely many
            reach the pose, those with the third wrist joint at 0.
        """
        return [
            configuration
            for pan in self._pan_angles(pose=pose)
            for wrist_2 in self._wrist_2_angles(pose=pose, pan=pan)
            for configuration in self._configurations_with(
                pose=pose, pan=pan, wrist_2=wrist_2
            )
            if np.max(np.abs(self.last_link_pose(positions=configuration) - pose))
            < self.tolerance
        ]

    def _pan_angles(self, *, pose: np.ndarray) -> list[float]:
        """
        :return: The shoulder pan angles that put the plane of the arm where the fifth
            joint has to be.
        """
        x, y, _, _ = pose @ np.array([0.0, 0.0, -self.joints[5].offset, 1.0])
        distance = hypot(x, y)
        if distance < abs(self.joints[3].offset):
            return []
        opening = acos(self.joints[3].offset / distance)
        return [atan2(y, x) + side * opening + pi / 2 for side in (1, -1)]

    def _wrist_2_angles(self, *, pose: np.ndarray, pan: float) -> list[float]:
        """
        :return: The angles of the second wrist joint that give the last link its
            distance to the plane of the arm, bent either way.
        """
        cosine = (
            pose[0, 3] * sin(pan) - pose[1, 3] * cos(pan) - self.joints[3].offset
        ) / self.joints[5].offset
        if abs(cosine) > 1 + self.tolerance:
            return []
        angle = acos(np.clip(cosine, -1.0, 1.0))
        return [angle, -angle]

    def _configurations_with(
        self, *, pose: np.ndarray, pan: float, wrist_2: float
    ) -> list[np.ndarray]:
        """
        :return: The configurations with these two angles, with the elbow bent either
            way.
        """
        wrist_3 = 0.0
        if abs(sin(wrist_2)) > self.tolerance:
            wrist_3 = atan2(
                (-pose[0, 1] * sin(pan) + pose[1, 1] * cos(pan)) / sin(wrist_2),
                (pose[0, 0] * sin(pan) - pose[1, 0] * cos(pan)) / sin(wrist_2),
            )
        # What is left for the three parallel joints to reach.
        shoulder_T_wrist_1 = (
            np.linalg.inv(self.joints[0].transform(angle=pan))
            @ pose
            @ np.linalg.inv(
                self.joints[4].transform(angle=wrist_2)
                @ self.joints[5].transform(angle=wrist_3)
            )
        )
        x, y, _, _ = shoulder_T_wrist_1 @ np.array(
            [0.0, -self.joints[3].offset, 0.0, 1.0]
        )
        upper_arm, forearm = self.joints[1].length, self.joints[2].length
        cosine = (x**2 + y**2 - upper_arm**2 - forearm**2) / (2 * upper_arm * forearm)
        if abs(cosine) > 1 + self.tolerance:
            return []
        bend = acos(np.clip(cosine, -1.0, 1.0))
        configurations = []
        for elbow in (bend, -bend):
            lift = atan2(y, x) - atan2(
                forearm * sin(elbow), upper_arm + forearm * cos(elbow)
            )
            wrist_1_transform = (
                np.linalg.inv(
                    self.joints[1].transform(angle=lift)
                    @ self.joints[2].transform(angle=elbow)
                )
                @ shoulder_T_wrist_1
            )
            wrist_1 = atan2(wrist_1_transform[1, 0], wrist_1_transform[0, 0])
            configurations.append(
                self.nearest_to_zero(
                    angles=np.array([pan, lift, elbow, wrist_1, wrist_2, wrist_3])
                )
            )
        return configurations

    @staticmethod
    def nearest_to_zero(*, angles: np.ndarray) -> np.ndarray:
        """
        :param angles: Angles in radians.
        :return: The angles less the full turns that put them within half a turn of 0.
        """
        return (angles + pi) % (2 * pi) - pi


# %% configurations of an arm of a world


@dataclass(kw_only=True)
class ArmConfigurations:
    """
    The configurations of a UR arm of a world that put its tool frame at a pose.
    """

    arm: Arm
    """
    The arm.
    """

    def last_link_pose(self, *, root_T_tool: np.ndarray) -> np.ndarray:
        """
        :param root_T_tool: The pose of the tool frame in the root of the world.
        :return: Where the last link is with the tool frame there, in the frame the
            shoulder pan turns in.
        """
        world = self.arm._world
        first, last = (self.arm.active_connections[index] for index in (0, -1))
        root_T_base = world.compute_forward_kinematics_np(
            root=world.root, tip=first.parent
        )
        last_link_T_tool = world.compute_forward_kinematics_np(
            root=last.child, tip=self.arm.end_effector.tool_frame
        )
        return (
            np.linalg.inv(root_T_base) @ root_T_tool @ np.linalg.inv(last_link_T_tool)
        )

    def configurations_reaching(self, *, root_T_tool: np.ndarray) -> list[np.ndarray]:
        """
        :param root_T_tool: The pose of the tool frame in the root of the world.
        :return: See :meth:`UniversalRobotsKinematics.configurations_reaching`; only
            those with a full turn of every joint within its position limits.
        """
        kinematics = UniversalRobotsKinematics.from_arm(arm=self.arm)
        return [
            configuration
            for configuration in kinematics.configurations_reaching(
                pose=self.last_link_pose(root_T_tool=root_T_tool)
            )
            if self._is_within_limits(configuration=configuration)
        ]

    def _is_within_limits(self, *, configuration: np.ndarray) -> bool:
        """
        :return: Whether every joint can take its angle, give or take full turns.
        """
        return all(
            any(
                connection.dof.limits.lower.position
                <= angle + turn
                <= connection.dof.limits.upper.position
                for turn in (-2 * pi, 0.0, 2 * pi)
            )
            for connection, angle in zip(self.arm.active_connections, configuration)
        )
