"""
Fixtures of the trial review: a short trial of DAiSy recorded over two plans, between
which a box is fixed to the right tool.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.trial_review.recording import (
    RecordedTrial,
    TrialAttribute,
    TrialRecorder,
)
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% a recorded trial


@dataclass(kw_only=True)
class RecordedDaisyTrial:
    """
    A trial of DAiSy turning its right shoulder there and back, recorded, with the world
    it ran in.
    """

    world: World
    """
    The world the trial ran in, as the trial left it.
    """

    environment: World
    """
    A copy of the world as it was before the trial, with the box fixed to the root.
    """

    trial: RecordedTrial
    """
    The recorded trial.
    """

    box: Body
    """
    The box, fixed to the world's root during the first plan and to the right tool
    during the second.
    """


@pytest.fixture()
def recorded_daisy_trial(daisy_world_copy: World) -> RecordedDaisyTrial:
    """
    DAiSy turns its right shoulder pan by 0.3 rad and back, recorded every 5 ticks; the
    box moves from the root to the right tool between the two turns.
    """
    world = daisy_world_copy
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
    with world.modify_world():
        box = Body(
            name=PrefixedName(name="box"),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]),
        )
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.0, z=1.0
                ),
            )
        )
    environment = deepcopy(world)
    recorder = TrialRecorder(ticks_per_sample=5)
    shoulder = robot.right_arm.active_connections[0]
    for name, position in (("there", 0.3), ("back", 0.0)):
        if name == "back":
            with world.modify_world():
                world.move_branch_with_fixed_connection(
                    branch_root=box, new_parent=robot.right_arm.end_effector.tool_frame
                )
        recorder.begin_plan(name=name)
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world, extensions=[RobotAccess(robot=robot)]
            ),
            extensions=[recorder],
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(
            node=JointPositionList(
                goal_state=JointState.from_mapping(mapping={shoulder: position})
            )
        )
        executor.compile(statechart=statechart)
        executor.execute()
    return RecordedDaisyTrial(
        world=world,
        environment=environment,
        trial=recorder.recorded_trial(
            number=3,
            failure=None,
            attributes=[TrialAttribute(name="seed", value="7")],
        ),
        box=box,
    )
