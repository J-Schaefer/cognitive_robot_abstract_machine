"""
The closed-form configurations of the arms of DAiSy, and flipping a wrist with them.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from experiments.daisy_cable_replanning.arm_kinematics import (
    ArmConfigurations,
    UniversalRobotsKinematics,
)
from experiments.daisy_cable_replanning.elbow_flip import ElbowFlipSettings
from experiments.daisy_cable_replanning.wrist_flip import WristFlip
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


def _arms(world: World) -> list[Arm]:
    """
    :return: The arms of the DAiSy of the world.
    """
    (robot,) = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)
    return robot.all_arms


def _tool_pose(world: World, arm: Arm, positions: np.ndarray) -> np.ndarray:
    """
    :return: The pose of the arm's tool frame with its joints at the positions.
    """
    # Setting them one by one also updates the forward kinematics of the world.
    for connection, position in zip(arm.active_connections, positions):
        connection.position = float(position)
    return world.compute_forward_kinematics_np(
        root=world.root, tip=arm.end_effector.tool_frame
    ).copy()


# %% closed form


def test_every_closed_form_configuration_reaches_the_pose_and_the_own_one_is_found(
    parked_daisy_world: World,
):
    """
    The forward kinematics of the world confirm every configuration of random poses.
    """
    generator = np.random.default_rng(0)
    for arm in _arms(parked_daisy_world):
        for positions in generator.uniform(-pi, pi, size=(20, 6)):
            pose = _tool_pose(parked_daisy_world, arm, positions)
            found = ArmConfigurations(arm=arm).configurations_reaching(root_T_tool=pose)

            differences = [
                UniversalRobotsKinematics.nearest_to_zero(
                    angles=configuration - positions
                )
                for configuration in found
            ]
            assert min(np.max(np.abs(each)) for each in differences) < 1e-4
            for configuration in found:
                assert _tool_pose(
                    parked_daisy_world, arm, configuration
                ) == pytest.approx(pose, abs=1e-5)


def test_a_pose_beyond_the_length_of_the_arm_has_no_configuration(
    parked_daisy_world: World,
):
    """
    Two metres further away, nothing reaches the pose.
    """
    arm = _arms(parked_daisy_world)[0]
    pose = _tool_pose(parked_daisy_world, arm, np.zeros(6))
    pose[0, 3] += 2.0

    assert ArmConfigurations(arm=arm).configurations_reaching(root_T_tool=pose) == []


# %% wrist flip


def test_a_wrist_flip_keeps_the_tool_and_bends_only_the_wrist_the_other_way(
    parked_daisy_world: World,
):
    """
    The pan stays, the elbow stays on its side, and the second wrist joint changes sign.
    """
    margin = ElbowFlipSettings.joint_limit_margin
    positions = np.array([0.3, -1.2, 1.4, -0.9, 1.1, 0.4])
    for arm in _arms(parked_daisy_world):
        pose = _tool_pose(parked_daisy_world, arm, positions)

        flips = WristFlip(arm=arm, joint_limit_margin=margin).flipped_configurations(
            positions=positions
        )

        assert flips
        distances = [np.max(np.abs(flip - positions)) for flip in flips]
        assert distances == sorted(distances)
        for flip in flips:
            assert flip[0] == positions[0]
            assert np.sin(flip[2]) * np.sin(positions[2]) > 0
            assert np.sin(flip[4]) == pytest.approx(-np.sin(positions[4]))
            assert _tool_pose(parked_daisy_world, arm, flip) == pytest.approx(
                pose, abs=1e-5
            )
