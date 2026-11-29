"""
Recovering a stuck motion by moving the elbow of a UR arm to its other side, with the
tool frame back where it was, and running the motion again from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from itertools import product
from math import ceil, floor, pi

import numpy as np
from experiments.daisy_cable_replanning.collisions import IllegalJointStateDatabase
from experiments.daisy_cable_replanning.exceptions import (
    BothHandsHoldTheCable,
    NoCollisionFreeElbowFlip,
    NoElbowFlipWithinJointLimits,
    RejectedGoalConfiguration,
)
from experiments.daisy_cable_replanning.replanning import (
    InsertedRecoveryReplanning,
    MonitoredGoalWithRecovery,
    MovingArm,
    ProbedJointState,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
)
from giskardpy.motion_statechart.monitors.joint_monitors import RecentJointStates
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointWaypointPath,
    RetraceRecentJointStates,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_parts import Arm, EndEffector
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% settings


@dataclass(frozen=True, kw_only=True)
class ElbowFlipSettings:
    """
    How a stuck motion is recovered by an elbow flip.
    """

    retraces: bool = True
    """
    Whether the arm retraces its last control cycles, with Giskard's collision
    avoidance on, before its elbow is flipped.
    """

    joint_limit_margin: float = pi / 4
    """
    Distance in radians every joint the flip moves keeps from its position limits at
    the flipped configuration.
    """


# %% flipped configurations


class FlippedJoint(IntEnum):
    """
    The joints an elbow flip moves, by their index in the active connections of a UR
    arm, which run from the shoulder pan to the third wrist joint.
    """

    SHOULDER_LIFT = 1
    ELBOW = 2
    WRIST_1 = 3


@dataclass(kw_only=True)
class ElbowFlip:
    """
    The configurations of a UR arm with the elbow on the other side of the line from
    shoulder to wrist and the tool frame at the same pose, within the joint limits less a
    margin.
    """

    arm: Arm
    """
    The UR arm whose elbow is flipped.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    def flipped_configurations(self, positions: np.ndarray) -> list[np.ndarray]:
        """
        :param positions: Positions of the arm's active connections.
        :return: Every flipped configuration, one per choice of the full turns of the
            shoulder lift and the first wrist joint, the nearest to the positions first;
            empty if the joint limits less the margin leave none.
        """
        connections = self.arm.active_connections
        shoulder, elbow = (
            positions[FlippedJoint.SHOULDER_LIFT],
            positions[FlippedJoint.ELBOW],
        )
        # Mirroring the elbow across the line from shoulder to wrist turns the upper
        # arm by twice the angle between that line and the upper arm.
        upper_arm_turn = 2 * np.arctan2(
            self._link_length(FlippedJoint.WRIST_1) * np.sin(elbow),
            self._link_length(FlippedJoint.ELBOW)
            + self._link_length(FlippedJoint.WRIST_1) * np.cos(elbow),
        )
        flipped = {
            FlippedJoint.SHOULDER_LIFT: shoulder + upper_arm_turn,
            FlippedJoint.ELBOW: -elbow,
            # Keeps the sum of the three parallel joints, so the tool keeps its pose.
            FlippedJoint.WRIST_1: positions[FlippedJoint.WRIST_1]
            - upper_arm_turn
            + 2 * elbow,
        }
        alternatives = [
            self._full_turns_within_limits(
                position=flipped[joint], connection=connections[joint]
            )
            for joint in FlippedJoint
        ]
        configurations = []
        for choice in product(*alternatives):
            configuration = positions.copy()
            configuration[list(FlippedJoint)] = choice
            configurations.append(configuration)
        return sorted(
            configurations,
            key=lambda configuration: np.max(np.abs(configuration - positions)),
        )

    def _link_length(self, joint: FlippedJoint) -> float:
        """
        :return: The offset along the x axis of the joint's parent link at which the
            joint sits, the length of the link before it.
        """
        connection = self.arm.active_connections[joint]
        return float(connection.parent_T_connection_expression.to_np()[0, 3])

    def _full_turns_within_limits(
        self, *, position: float, connection: ActiveConnection1DOF
    ) -> list[float]:
        """
        :return: The positions a whole number of full turns away from the position that
            keep the margin to the connection's limits.
        """
        lower = connection.dof.limits.lower.position + self.joint_limit_margin
        upper = connection.dof.limits.upper.position - self.joint_limit_margin
        return [
            position + 2 * pi * turns
            for turns in range(
                ceil((lower - position) / (2 * pi)),
                floor((upper - position) / (2 * pi)) + 1,
            )
        ]


# %% the motion


@dataclass(eq=False, repr=False, kw_only=True)
class ElbowFlipPath(JointWaypointPath):
    """
    Moves an arm in a straight line in joint space, from where it is when it starts, to
    the nearest flipped configuration whose line is free of collisions.
    """

    moving_arm: MovingArm
    """
    The arm whose elbow is flipped.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    parameters: ReplanningParameters
    """
    How densely the line is checked for collisions and the spacing of its waypoints.
    """

    replanning_log: ReplanningLog
    """
    Where the path is recorded.
    """

    def plan_waypoints(self) -> list[np.ndarray]:
        """
        :raises BothHandsHoldTheCable: If both grippers are closed.
        :raises NoElbowFlipWithinJointLimits: If no flipped configuration keeps the
            margin to the joint limits.
        :raises NoCollisionFreeElbowFlip: If the line to every flipped configuration
            brings two bodies closer than the collision margin.
        """
        arms = self.moving_arm.robot.all_arms
        if all(self._is_closed(arm.end_effector) for arm in arms):
            raise BothHandsHoldTheCable(arm=self.moving_arm.arm.name.name)
        start = np.array([connection.position for connection in self.connections])
        candidates = ElbowFlip(
            arm=self.moving_arm.arm, joint_limit_margin=self.joint_limit_margin
        ).flipped_configurations(start)
        if not candidates:
            raise NoElbowFlipWithinJointLimits(
                start=start.tolist(), joint_limit_margin=self.joint_limit_margin
            )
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
            for candidate in candidates:
                contacts = next(
                    (
                        (state, contacts)
                        for state in self._line(
                            start, candidate, self._collision_check_spacing()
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
                    waypoints = self._line(
                        start, candidate, self.parameters.waypoint_spacing
                    )
                    self.replanning_log.record(waypoints)
                    return waypoints
                state, pairs = contacts
                collisions.append(
                    RejectedGoalConfiguration(
                        positions=state.tolist(),
                        distance_to_illegal_configurations=np.inf,
                        contacts=pairs,
                    )
                )
        raise NoCollisionFreeElbowFlip(start=start.tolist(), collisions=collisions)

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
    def _line(start: np.ndarray, goal: np.ndarray, spacing: float) -> list[np.ndarray]:
        """
        :return: Evenly spaced states from the start to the goal, no further apart than
            the spacing in any joint.
        """
        steps = max(1, ceil(np.max(np.abs(goal - start)) / spacing))
        return list(np.linspace(start, goal, steps + 1))

    @staticmethod
    def _is_closed(end_effector: EndEffector) -> bool:
        """
        :return: Whether every finger of the gripper is nearer its closed than its open
            position; in the cable demo a closed gripper holds the cable.
        """
        closed = end_effector.get_joint_state_by_type(GripperState.CLOSE)
        opened = end_effector.get_joint_state_by_type(GripperState.OPEN)
        return all(
            abs(connection.position - closed.target_value(connection))
            < abs(connection.position - opened.target_value(connection))
            for connection in closed.connections
        )


# %% plan transformation


@dataclass
class ElbowFlipReplanning(InsertedRecoveryReplanning):
    """
    Stops every pose goal once it stops approaching its pose, flips the elbow of its
    arm, after retracing the arm's last control cycles if :attr:`settings` say so, and
    runs the goal again.
    """

    settings: ElbowFlipSettings = field(default_factory=ElbowFlipSettings, kw_only=True)
    """
    Whether the arm retraces first and how far the flip keeps from the joint limits.
    """

    def monitored_goal_with_recovery(
        self, replanned: ReplannedGoal
    ) -> MonitoredGoalWithRecovery:
        flip = replanned.without_collision_avoidance(
            ElbowFlipPath(
                name="elbow flip",
                connections=replanned.arm.active_connections,
                moving_arm=replanned,
                joint_limit_margin=self.settings.joint_limit_margin,
                parameters=self.parameters,
                replanning_log=self.replanning_log,
            )
        )
        if not self.settings.retraces:
            return MonitoredGoalWithRecovery(
                monitored_goal=self._stopped_once_stalled(
                    monitored_node=replanned.goal, arm=replanned.arm
                ),
                recovery_steps=[flip],
            )
        recent_joint_states = RecentJointStates(
            name="recent joint states",
            connections=replanned.arm.active_connections,
            control_cycles=self.parameters.retraced_control_cycles,
        )
        return MonitoredGoalWithRecovery(
            monitored_goal=self._stopped_once_stalled_remembering_its_path(
                goal=replanned.goal,
                path_monitor=recent_joint_states,
                arm=replanned.arm,
            ),
            recovery_steps=[
                RetraceRecentJointStates(
                    name="retrace recent joint states", monitor=recent_joint_states
                ),
                flip,
            ],
        )
