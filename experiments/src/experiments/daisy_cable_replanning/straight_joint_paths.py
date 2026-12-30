"""
Recovering a stuck motion by moving an arm in a straight line in joint space to a
configuration chosen once the recovery starts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import ceil

import numpy as np
from experiments.daisy_cable_replanning.collisions import IllegalJointStateDatabase
from experiments.daisy_cable_replanning.exceptions import (
    BothHandsHoldTheCable,
    NoCollisionFreeStraightJointPath,
    RejectedGoalConfiguration,
)
from experiments.daisy_cable_replanning.replanning import (
    MovingArm,
    ProbedJointState,
    RefusablePath,
    ReplanningLog,
    ReplanningParameters,
)
from krrood.exceptions import DataclassException
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_parts import EndEffector

# %% the motion


@dataclass(eq=False, repr=False, kw_only=True)
class StraightJointPath(RefusablePath, ABC):
    """
    Moves an arm in a straight line in joint space, from where it is when it starts, to
    the nearest of its subclass's goal configurations, whose line is free of collisions
    if :attr:`checks_collisions`.
    """

    moving_arm: MovingArm
    """
    The arm that is moved.
    """

    parameters: ReplanningParameters
    """
    How densely the line is checked for collisions and the spacing of its waypoints.
    """

    replanning_log: ReplanningLog
    """
    Where the path is recorded.
    """

    checks_collisions: bool = True
    """
    Whether the line is checked for collisions before the arm moves along it; without
    the check, the line to the nearest goal configuration is taken.
    """

    chosen_goal: int | None = field(init=False, default=None)
    """
    The place of the configuration the arm moves to in :meth:`goal_configurations`,
    ``None`` if the path was refused or did not start yet.
    """

    @abstractmethod
    def goal_configurations(
        self, *, start: np.ndarray
    ) -> list[np.ndarray] | DataclassException:
        """
        :param start: Positions of :attr:`connections` the path starts at.
        :return: The configurations the path may end in, the preferred one first, or why
            there is none.
        """

    def find_waypoints(self) -> list[np.ndarray] | DataclassException:
        """
        Differs from :meth:`RefusablePath.find_waypoints` in refusing the path if both
        grippers are closed, or if :attr:`checks_collisions` and the line to every goal
        configuration brings two bodies closer than the collision margin.
        """
        arms = self.moving_arm.robot.all_arms
        if all(self.is_closed(end_effector=arm.end_effector) for arm in arms):
            return BothHandsHoldTheCable(arm=self.moving_arm.arm.name.name)
        start = np.array([connection.position for connection in self.connections])
        candidates = self.goal_configurations(start=start)
        if isinstance(candidates, DataclassException):
            return candidates
        if not self.checks_collisions:
            self.chosen_goal = 0
            return self._recorded_line(start=start, goal=candidates[0])
        collision_matrix = self.moving_arm.path_planner(
            self.parameters,
            IllegalJointStateDatabase.for_daisy_arms().joint_configurations(
                self.moving_arm.world
            ),
        ).collision_matrix()
        collisions = []
        with ProbedJointState(
            world=self.moving_arm.world, connections=self.connections
        ) as probe:
            for index, candidate in enumerate(candidates):
                contacts = next(
                    (
                        (state, contacts)
                        for state in self._line(
                            start=start,
                            goal=candidate,
                            spacing=self._collision_check_spacing(),
                        )
                        if (
                            contacts := probe.contacts_closer_than_allowed(
                                state, collision_matrix
                            )
                        )
                    ),
                    None,
                )
                if contacts is None:
                    self.chosen_goal = index
                    return self._recorded_line(start=start, goal=candidate)
                state, pairs = contacts
                collisions.append(
                    RejectedGoalConfiguration(
                        positions=state.tolist(),
                        distance_to_illegal_configurations=np.inf,
                        contacts=pairs,
                    )
                )
        return NoCollisionFreeStraightJointPath(
            recovery=self.name, start=start.tolist(), collisions=collisions
        )

    def _recorded_line(
        self, *, start: np.ndarray, goal: np.ndarray
    ) -> list[np.ndarray]:
        """
        :return: The waypoints of the line from the start to the goal, after recording
            them in :attr:`replanning_log`.
        """
        waypoints = self._line(
            start=start, goal=goal, spacing=self.parameters.waypoint_spacing
        )
        self.replanning_log.record(waypoints)
        return waypoints

    def _collision_check_spacing(self) -> float:
        """
        :return: The Euclidean joint distance between the states of the line that are
            checked, as dense as the planner checks its paths.
        """
        extents = [
            connection.dof.limits.upper.position - connection.dof.limits.lower.position
            for connection in self.connections
        ]
        return self.parameters.validity_checking_resolution * float(
            np.linalg.norm(extents)
        )

    @staticmethod
    def _line(
        *, start: np.ndarray, goal: np.ndarray, spacing: float
    ) -> list[np.ndarray]:
        """
        :return: Evenly spaced states from the start to the goal, no further apart than
            the spacing in any joint.
        """
        steps = max(1, ceil(np.max(np.abs(goal - start)) / spacing))
        return list(np.linspace(start, goal, steps + 1))

    @staticmethod
    def is_closed(*, end_effector: EndEffector) -> bool:
        """
        :return: Whether every finger of the gripper is nearer its closed than its open
            position; in the cable demo a closed gripper holds the cable.
        """
        closed = end_effector.get_joint_state_by_type(state_type=GripperState.CLOSE)
        opened = end_effector.get_joint_state_by_type(state_type=GripperState.OPEN)
        return all(
            abs(connection.position - closed.target_value(connection=connection))
            < abs(connection.position - opened.target_value(connection=connection))
            for connection in closed.connections
        )
