"""
The monitors recognising how an arm moved, and observing a goal without changing it.
"""

from __future__ import annotations

from dataclasses import fields
from math import pi

import numpy as np
import pytest
from cramph.context import StatechartContext
from cramph.data_types import Framework, ObservationStateValue
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.monitors import (
    ArmWindowMonitor,
    JointsNotFollowing,
    JointsOscillating,
    Oscillating,
    WristSingularity,
)
from experiments.daisy_cable_replanning.replanning import ProbedJointState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


def _observation_after(
    *,
    world: World,
    monitor_type: type[ArmWindowMonitor],
    start: list[float],
    velocities: list[float],
    moved_share: float = 1.0,
    turns_back: bool = False,
) -> ObservationStateValue:
    """
    :param start: Positions of the right arm the movement starts at.
    :param velocities: The commanded velocity of each joint.
    :param moved_share: The share of its command each joint moves.
    :param turns_back: Whether the joints reverse their direction every tick.
    :return: What the monitor of the right arm observes after a full window.
    """
    (robot,) = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)
    connections = robot.right_arm.active_connections
    context = StatechartContext(world=world)
    context.set_tick_duration(tick_duration=0.05)
    monitor = monitor_type(name="monitor", connections=connections)
    Statechart(context=context).add_node(node=monitor)
    probe = ProbedJointState(world=world, connections=connections)
    positions = np.array(start)
    probe.write(positions)
    monitor.on_start()
    direction = 1
    for _ in range(round(monitor.window.total_seconds() / 0.05)):
        positions = positions + direction * moved_share * 0.05 * np.array(velocities)
        probe.write(positions)
        for connection, velocity in zip(connections, velocities):
            world.state[connection.dof.id].velocity = direction * velocity
        observation = monitor.on_tick()
        direction = -direction if turns_back else direction
    return observation


# %% wrist singularity


@pytest.mark.parametrize(
    "wrist_2, wrist_1_velocity, wrist_3_velocity, observation",
    [
        (0.02, 0.2, -0.2, ObservationStateValue.TRUE),
        (0.02, 0.2, 0.2, ObservationStateValue.FALSE),
        (pi, 0.2, 0.2, ObservationStateValue.TRUE),
        (0.5, 0.2, -0.2, ObservationStateValue.FALSE),
        (0.02, 0.2, 0.0, ObservationStateValue.FALSE),
    ],
)
def test_wrist_singularity_needs_cancelling_turns_about_parallel_axes(
    parked_daisy_world: World,
    wrist_2: float,
    wrist_1_velocity: float,
    wrist_3_velocity: float,
    observation: ObservationStateValue,
):
    """
    The turns cancel out if they are opposed at 0, and if they agree at pi, where the
    axes point opposite ways.
    """
    assert (
        _observation_after(
            world=parked_daisy_world,
            monitor_type=WristSingularity,
            start=[1.0, -1.0, -1.9, -1.8, wrist_2, 0.4],
            velocities=[0, 0, 0, wrist_1_velocity, 0, wrist_3_velocity],
        )
        == observation
    )


# %% movement of the joints


def test_a_joint_turning_back_and_forth_oscillates(parked_daisy_world: World):
    """
    A joint that chatters in place oscillates, one that rests or moves on does not.
    """
    chattering, resting, moving_on = (
        _observation_after(
            world=parked_daisy_world,
            monitor_type=JointsOscillating,
            start=[1.0, -1.0, -1.9, -1.8, 1.5, 0.4],
            velocities=[velocity, 0, 0, 0, 0, 0],
            turns_back=turns_back,
        )
        for velocity, turns_back in ((0.1, True), (0.0, True), (0.1, False))
    )

    assert chattering == ObservationStateValue.TRUE
    assert resting == ObservationStateValue.FALSE
    assert moving_on == ObservationStateValue.FALSE


@pytest.mark.parametrize(
    "moved_share, observation",
    [(1.0, ObservationStateValue.FALSE), (0.0, ObservationStateValue.TRUE)],
)
def test_a_held_joint_does_not_follow_its_commands(
    parked_daisy_world: World, moved_share: float, observation: ObservationStateValue
):
    """
    A joint that stays while it is commanded to move does not follow.
    """
    assert (
        _observation_after(
            world=parked_daisy_world,
            monitor_type=JointsNotFollowing,
            start=[1.0, -1.0, -1.9, -1.8, 1.5, 0.4],
            velocities=[0, 0, 0.2, 0, 0, 0],
            moved_share=moved_share,
        )
        == observation
    )


def test_net_movement_tells_oscillating_from_moving_on():
    """
    Both joints cover 0.4 rad, but only the second one gets anywhere.
    """
    monitor = JointsOscillating(name="oscillating", connections=[])
    monitor._positions.extend(
        np.array(positions) for positions in ([0.0, 0.0], [0.2, 0.2], [0.0, 0.4])
    )

    assert monitor.covered_distances == pytest.approx([0.4, 0.4])
    assert monitor.net_movements == pytest.approx([0.0, 0.4])


# %% ticking framework


@pytest.mark.parametrize(
    "node_type", [WristSingularity, JointsOscillating, JointsNotFollowing, Oscillating]
)
def test_monitors_are_ticked_by_giskard(node_type: type) -> None:
    """
    A monitor listing a base without a framework first would be ticked by its parent's.
    """
    defaults = {field.name: field.default for field in fields(node_type)}
    assert defaults["ticking_framework"] is Framework.GISKARDPY
