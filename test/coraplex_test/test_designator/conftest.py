from __future__ import annotations

from copy import deepcopy

import pytest
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.semantic_annotations.cable import Cable
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ...plan_running import robot_extensions
from ..world_snapshot import WorldSnapshot


@pytest.fixture(scope="session")
def cable_hanger_world(daisy_world):
    """
    A copy of the DAiSy world with a cable hanging from a hanger in front of the robot.
    """
    world = deepcopy(daisy_world)
    hanger_body = Body(
        name=PrefixedName(name="hanger"),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.05))]),
        visual=ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.05, z=0.05))]),
    )

    hanger_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
        pos_x=0.4,
        pos_y=0.0,
        pos_z=0.5,
        reference_frame=world.root,
    )

    with world.modify_world():
        hanger_connection = Connection6DoF.create_with_dofs(
            world=world,
            parent=world.root,
            child=hanger_body,
            name=PrefixedName(name="hanger_connection"),
            parent_T_connection_expression=hanger_pose,
        )
        world.add_connection(connection=hanger_connection)

        Cable.create_with_new_body_in_world(
            name=PrefixedName(name="cable"),
            world=world,
            hanging_from=hanger_body,
            length=0.3,
            mount_offset_x=0.0,
            mount_offset_y=0.0,
            height_offset=0.0,
        )

    return world


@pytest.fixture
def immutable_cable_hanger_world(cable_hanger_world):
    """
    The shared cable hanger world, its DAiSy and the context extensions of its plans,
    returned to its initial model and state after the test.
    """
    snapshot = WorldSnapshot.capture(world=cable_hanger_world)
    daisy = cable_hanger_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]
    yield cable_hanger_world, daisy, robot_extensions(daisy)
    snapshot.restore()


@pytest.fixture
def mutable_cable_hanger_world(cable_hanger_world):
    """
    A copy of the cable hanger world, its DAiSy and the context extensions of its plans.
    """
    world = deepcopy(cable_hanger_world)
    daisy = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
    return world, daisy, robot_extensions(daisy)
