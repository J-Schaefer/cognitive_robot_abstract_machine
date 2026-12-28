"""
Fixtures of the DAiSy cable recovery experiments: the DAiSy world of the replanning
experiments, with the cable workcell in it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from experiments.daisy_cable_replanning.trials import TaskVariation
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


def _workcell_in(*, world: World, post_turn: float) -> DaisyWorkcell:
    """
    :param post_turn: How far the post is turned from its nominal yaw, in radians.
    :return: The DAiSy of the world next to a new cable workcell.
    """
    demo = DemoScript.daisy_cable_demo().load()
    (robot,) = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)
    layout = demo.CableWorkcellLayout()
    workcell = demo.CableWorkcell.find_or_add_to(
        world, robot, replace(layout, post_yaw=layout.post_yaw + post_turn)
    )
    return DaisyWorkcell(
        world=world, robot=robot, cable=workcell.cable, hanger=workcell.hanger
    )


@pytest.fixture()
def daisy_workcell(parked_daisy_world: World) -> DaisyWorkcell:  # noqa: F811
    """
    A parked DAiSy next to its nominal cable workcell.
    """
    return _workcell_in(world=parked_daisy_world, post_turn=0.0)


@pytest.fixture()
def turned_daisy_workcell(parked_daisy_world: World) -> DaisyWorkcell:  # noqa: F811
    """
    A parked DAiSy next to a cable workcell whose post is turned as far as the wide task
    variation turns it.
    """
    return _workcell_in(
        world=parked_daisy_world, post_turn=TaskVariation.WIDE.noise.post_yaw
    )
