"""
The cable demonstrations against a standalone Giskard running in its own process, as
when ``daisy_standalone`` is launched next to them.
"""

from __future__ import annotations

import time
from datetime import timedelta
from importlib.resources import files
from pathlib import Path

import numpy
import pytest

from semantic_digital_twin.robots.daisy import DAiSy

pytest.importorskip("rclpy")
pytest.importorskip("superdex.physics")

from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from experiments.minimal_cable_demo.demo import MinimalCableDemonstration
from semantic_digital_twin.semantic_annotations.deformable_cable import DeformableCable

from semantic_digital_twin.world import World

from ..real_stretch_demo_test.conftest import StandaloneControllerProcess

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% standalone Giskard process


@pytest.fixture()
def daisy_controller_process():
    """
    A standalone Giskard simulating DAiSy, running in its own process.
    """
    launcher = files("giskardpy").joinpath(
        "middleware/ros2/scripts/iai_robots/daisy/daisy_standalone.py"
    )
    with StandaloneControllerProcess(launcher_path=Path(str(launcher))) as controller:
        yield controller


def world_once_cables_are_gone(
    *, controller: StandaloneControllerProcess, timeout_seconds: float = 10.0
) -> World:
    """
    :param controller: The Giskard process.
    :param timeout_seconds: How long to wait for its world to hold no cable.
    :return: Its world as served once it holds no cable, or after the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    world = controller.session.fetch_world()
    while (
        world.get_semantic_annotations_by_type(semantic_annotation_type=DeformableCable)
        and time.monotonic() < deadline
    ):
        time.sleep(0.1)
        world = controller.session.fetch_world()
    return world


# %% following a Giskard in another process


def test_the_cable_reaches_a_giskard_in_another_process_and_leaves_it_again(
    daisy_controller_process: StandaloneControllerProcess,
):
    """
    After homing the arms through Giskard, the simulation starts with the robot where
    Giskard holds it; Giskard's own process holds the simulated cable where it lies, and
    no cable once the demonstration is torn down.
    """
    demonstration = MinimalCableDemonstration(headless=True, uses_running_giskard=True)
    world, daisy = demonstration.create_world()
    demonstration.perform_kinematically(
        daisy=daisy, steps=[ParkArmsAction(arms=daisy.all_arms)]
    )
    cable = demonstration.lay_cable_on_the_table(world=world)
    simulation = demonstration.create_simulation(world=world)
    try:
        demonstration.let_the_cable_settle(
            simulation=simulation, duration=timedelta(seconds=0.2)
        )
        session = daisy_controller_process.session
        [cable_in_giskard] = session.fetch_world().get_semantic_annotations_by_type(
            semantic_annotation_type=DeformableCable
        )
        simulated_corners = cable.centreline.corners
        simulated_joint_positions = {
            degree_of_freedom.name: world.state[degree_of_freedom.id].position
            for connection in world.get_semantic_annotations_by_type(
                semantic_annotation_type=DAiSy
            )[0].connections
            for degree_of_freedom in connection.dofs
        }
        giskard_joint_positions = {
            name: demonstration.giskard_world.state.to_position_dict()[name]
            for name in simulated_joint_positions
        }
    finally:
        demonstration.tear_down(simulation=simulation)

    # The copy follows the simulated cable asynchronously, so it may lag a step behind.
    numpy.testing.assert_allclose(
        cable_in_giskard.centreline.corners,
        simulated_corners,
        atol=demonstration.cable_radius,
    )
    assert simulated_joint_positions == pytest.approx(giskard_joint_positions)
    assert (
        world_once_cables_are_gone(
            controller=daisy_controller_process
        ).get_semantic_annotations_by_type(semantic_annotation_type=DeformableCable)
        == []
    )
