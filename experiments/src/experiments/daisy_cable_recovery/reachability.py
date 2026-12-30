"""
Whether an arm can reach a goal at all, in any of its configurations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from experiments.daisy_cable_replanning.arm_kinematics import ArmConfigurations
from experiments.daisy_cable_replanning.collisions import IllegalJointStateDatabase
from experiments.daisy_cable_replanning.replanning import (
    ProbedJointState,
    ReplannedGoal,
    ReplanningParameters,
)


class UnreachableGoalResponse(StrEnum):
    """
    What happens to a stopped goal that no configuration reaches without a collision.
    """

    RECOVER = "recover"
    """
    It is recovered like any other, and the record tells it cannot be reached.
    """

    STOP = "stop"
    """
    The trial ends where the arm is.
    """

    RETRACE_AND_STOP = "retrace-and-stop"
    """
    The arm retraces its motion first.
    """


@dataclass(kw_only=True)
class GoalReachability:
    """
    The configurations that reach a goal, with the other arm and everything else where it
    is.

    .. note:: The goal's tolerance is not used, so a goal right at the edge of the reach
        may count as unreachable although the arm gets close enough to it.
    """

    replanned: ReplannedGoal
    """
    The goal and its arm.
    """

    parameters: ReplanningParameters
    """
    The distance below which two bodies collide.
    """

    def free_configurations(self) -> list[np.ndarray]:
        """
        :return: The configurations reaching the goal without a collision, without those
            that only differ by full turns.
        """
        world = self.replanned.world
        root_T_tool = world.transform(
            spatial_object=self.replanned.goal.goal_pose, target_frame=world.root
        )
        configurations = ArmConfigurations(
            arm=self.replanned.arm
        ).configurations_reaching(root_T_tool=root_T_tool.to_np())
        collision_matrix = self.replanned.path_planner(
            self.parameters,
            IllegalJointStateDatabase.for_daisy_arms().joint_configurations(world),
        ).collision_matrix()
        with ProbedJointState(
            world=world, connections=self.replanned.arm.active_connections
        ) as probe:
            return [
                configuration
                for configuration in configurations
                if probe.is_collision_free(configuration, collision_matrix)
            ]
