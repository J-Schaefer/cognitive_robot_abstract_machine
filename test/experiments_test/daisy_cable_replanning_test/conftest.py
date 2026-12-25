"""
Fixtures of the DAiSy cable replanning experiment: a DAiSy world of its own per test,
since the tests attach callbacks to it and move its arms.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world import World

# %% DAiSy world


@pytest.fixture()
def parked_daisy_world() -> World:
    """
    A DAiSy world with both arms parked.
    """
    if not DAiSy.is_description_installed():
        pytest.skip("DAiSy not installed")
    world = URDFParser.from_file(file_path=DAiSy.get_ros_file_path()).create_world()
    DAiSy.from_world(world=world)
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    return world


@pytest.fixture()
def right_forearm_touching_gripper() -> np.ndarray:
    """
    Positions of both DAiSy arms, left arm first, in which the right forearm reaches
    into the side cylinder of the right gripper.
    """
    data = Path(__file__).parent / "right_forearm_touches_gripper.json"
    return np.array(json.loads(data.read_text())["positions"])


@pytest.fixture()
def safe_right_posture() -> tuple[float, ...]:
    """
    A collision-free posture of the right DAiSy arm, from the cable demo script.
    """
    return DemoScript.daisy_cable_demo().load().SafeArmPosture.RIGHT.value
