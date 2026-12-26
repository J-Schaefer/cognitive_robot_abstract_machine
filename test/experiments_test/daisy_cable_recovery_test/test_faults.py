"""
Holding a joint back and removing what restricts it.
"""

from __future__ import annotations

from math import pi

import pytest
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from experiments.daisy_cable_recovery.faults import (
    BufferZoneCause,
    FaultInjection,
    JointCause,
)
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.records import FaultKind, InjectedFault
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyJoint, DAiSyLink
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


class AlwaysRunningGoal(DemoGoalTracker):
    """
    A tracker whose goal runs all the time.
    """

    def is_running(self, *, goal: DemoGoal) -> bool:
        return True


def _moving_elbow(world: World) -> StatechartExecutor:
    """
    :return: An executor moving the right elbow by 1 rad.
    """
    elbow = world.get_connection_by_name(name=DAiSyJoint.RIGHT_ELBOW)
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=JointPositionList(
            goal_state=JointState.from_mapping(mapping={elbow: elbow.position + 1.0})
        )
    )
    executor.compile(statechart=statechart)
    return executor


def _injected(world: World, kind: FaultKind) -> FaultInjection:
    """
    :return: The fault of the right elbow, during a goal that always runs.
    """
    return FaultInjection(
        fault=InjectedFault(kind=kind, joint=DAiSyJoint.RIGHT_ELBOW, goal="grasp#7"),
        goal_tracker=AlwaysRunningGoal(),
        connection=world.get_connection_by_name(name=DAiSyJoint.RIGHT_ELBOW),
    )


# %% faults


@pytest.mark.parametrize("kind", list(FaultKind))
def test_a_fault_keeps_the_joint_near_where_the_goal_started_until_it_is_removed(
    parked_daisy_world: World, kind: FaultKind
):
    """
    The elbow stays within the reach of the fault, and gets to its target without it.
    """
    executor = _moving_elbow(parked_daisy_world)
    fault = _injected(parked_daisy_world, kind)
    executor.extensions.append(fault)
    elbow = fault.connection
    start = elbow.position
    # The fault is measured from the end of the goal's first tick.
    first_step = elbow.raw_dof.limits.upper.velocity * 0.05
    reach = {
        FaultKind.HOLD: 0.0,
        FaultKind.SPRING: fault.spring_stretch,
        FaultKind.LIMIT: fault.limit_margin,
    }[kind]

    for _ in range(600):
        executor.tick()
    held_back_at = elbow.position
    fault.remove(executor=executor)
    for _ in range(600):
        executor.tick()

    assert abs(held_back_at - start) <= reach + first_step
    assert elbow.position == pytest.approx(start + 1.0, abs=0.02)


# %% removing a cause


def test_removing_a_joint_cause_widens_its_limits(parked_daisy_world: World):
    """
    Both limits of the joint move out by a full turn.
    """
    executor = _moving_elbow(parked_daisy_world)
    elbow = parked_daisy_world.get_connection_by_name(name=DAiSyJoint.RIGHT_ELBOW)
    lower, upper = (
        limits.position
        for limits in (elbow.raw_dof.limits.lower, elbow.raw_dof.limits.upper)
    )

    JointCause(connection=elbow, fault_injection=None).remove(executor=executor)

    assert elbow.raw_dof.limits.lower.position == pytest.approx(lower - 2 * pi)
    assert elbow.raw_dof.limits.upper.position == pytest.approx(upper + 2 * pi)


def test_removing_a_buffer_zone_leaves_the_contact_distance(parked_daisy_world: World):
    """
    Without its buffer zone, a pair is still checked, at a distance of zero.
    """
    manager = parked_daisy_world.collision_manager
    bodies = [
        parked_daisy_world.get_body_by_name(name=link)
        for link in (DAiSyLink.RIGHT_FOREARM, DAiSyLink.RIGHT_GRIPPER_BASE)
    ]

    BufferZoneCause(
        first_body=DAiSyLink.RIGHT_FOREARM, second_body=DAiSyLink.RIGHT_GRIPPER_BASE
    ).remove(executor=_moving_elbow(parked_daisy_world))

    assert manager.get_buffer_zone_distance(body_a=bodies[0], body_b=bodies[1]) == 0.0
    assert any(
        {check.body_a, check.body_b} == set(bodies)
        for check in manager.collision_matrix.collision_checks
    )
