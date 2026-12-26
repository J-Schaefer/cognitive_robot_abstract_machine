"""
Fixtures of the DAiSy cable recovery experiments: the DAiSy world of the replanning
experiments, with the cable workcell in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.semantic_annotations.cable import Cable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from ..daisy_cable_replanning_test.conftest import parked_daisy_world  # noqa: F401

# %% workcell


@dataclass(kw_only=True)
class DaisyWorkcell:
    """
    A parked DAiSy next to its cable workcell.
    """

    world: World
    """
    The world of the robot and the workcell.
    """

    robot: DAiSy
    """
    The robot.
    """

    cable: Cable
    """
    The cable, hanging from the hanger.
    """

    hanger: Body
    """
    The hanger.
    """


@pytest.fixture()
def daisy_workcell(parked_daisy_world: World) -> DaisyWorkcell:  # noqa: F811
    """
    A parked DAiSy next to its nominal cable workcell.
    """
    demo = DemoScript.daisy_cable_demo().load()
    (robot,) = parked_daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )
    workcell = demo.CableWorkcell.find_or_add_to(
        parked_daisy_world, robot, demo.CableWorkcellLayout()
    )
    return DaisyWorkcell(
        world=parked_daisy_world,
        robot=robot,
        cable=workcell.cable,
        hanger=workcell.hanger,
    )
