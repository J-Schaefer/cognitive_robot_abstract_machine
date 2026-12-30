"""
Replanning strategies composed of interchangeable parts: the triggers that stop a pose
goal, the retreat that moves its arm back first, and the recovery that moves the arm
somewhere the goal can be run again from.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
from coraplex.plans.plan_transformation import RecoveryByInsertion
from cramph.data_types import ObservationStateValue
from cramph.failure_handling import HandledOnFailure
from cramph.node import CompositeNode, EndedByOwner, NodeArtifacts, StatechartNode
from experiments.daisy_cable_replanning.collisions import IllegalJointStateDatabase
from experiments.daisy_cable_replanning.elbow_flip import ElbowFlipPath
from experiments.daisy_cable_replanning.exceptions import (
    ReplanningWithoutTrigger,
    RetreatWithoutItsTrigger,
)
from experiments.daisy_cable_replanning.replanning import (
    PathSinceLastClearJointState,
    PathSinceMotionStart,
    PlannedJointPathToPose,
    ProbedJointState,
    RecoveryBeforeStuckMotion,
    RefusablePath,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
    ReplanningTransformation,
    RetractAlongRememberedPath,
)
from experiments.daisy_cable_replanning.shoulder_pan_turn import ShoulderPanTurnPath
from experiments.daisy_cable_replanning.wrist_flip import WristFlipPath
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.monitors.joint_monitors import (
    CloseToJointConfigurations,
    RecentJointStates,
)
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointWaypointPath,
    RetraceRecentJointStates,
    RetractToLastSafeJointConfiguration,
)
from giskardpy.ticked_node import GiskardTickedNode
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% triggers


@dataclass(kw_only=True)
class ReplanningTrigger(ABC):
    """
    A situation in which a pose goal gives way to its recovery.
    """

    def watches(self, *, goal: CartesianPose) -> bool:
        """
        :param goal: A pose goal that allows replanning.
        :return: Whether this trigger applies to the goal at all.
        """
        return True

    @abstractmethod
    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> StatechartNode:
        """
        :param replanned: The pose goal that is replaced.
        :param parameters: When the goal gives way.
        :return: A new node observing True once the goal has to give way.
        """


@dataclass(kw_only=True)
class Stalling(ReplanningTrigger):
    """
    The goal stops approaching its pose short of reaching it while, with
    :attr:`ReplanningParameters.stall_watched_joints`, those joints of the arm stand
    still.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> Stalled:
        watched_joints = parameters.stall_watched_joints
        return Stalled(
            name="no longer progressing",
            monitored_node=replanned.goal,
            timeout=timedelta(seconds=parameters.stagnation_timeout),
            moving_degrees_of_freedom=(
                []
                if watched_joints is None
                else [
                    connection.dof
                    for connection in watched_joints.watched_connections(
                        arm=replanned.arm
                    )
                ]
            ),
            standstill_velocity=parameters.joint_standstill_velocity,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ArmNearContact(MotionStatechartNode, EndedByOwner):
    """
    Observes True while a pair of bodies of an arm is closer than the distance of its
    check.
    """

    connections: list[ActiveConnection1DOF]
    """
    The joints of the arm.
    """

    contact_pairs: CollisionMatrix
    """
    The pairs of bodies, each with the distance below which it counts as in contact.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in observing whether a
        pair is in contact.
        """
        if self.contacts():
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def contacts(self) -> list[ClosestPoints]:
        """
        :return: The pairs that are in contact now.
        """
        positions = np.array([connection.position for connection in self.connections])
        return ProbedJointState(
            world=self.world, connections=self.connections
        ).contacts_closer_than_allowed(positions, self.contact_pairs)


@dataclass(kw_only=True)
class NearContact(ReplanningTrigger):
    """
    A body of the arm comes closer than
    :attr:`ReplanningParameters.contact_trigger_distance` to a body it may not touch,
    before Giskard reports the collision as violated.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> ArmNearContact:
        planned_pairs = replanned.path_planner(
            parameters,
            IllegalJointStateDatabase.for_daisy_arms().joint_configurations(
                replanned.world
            ),
        ).collision_matrix()
        return ArmNearContact(
            name="near contact",
            connections=replanned.arm.active_connections,
            contact_pairs=CollisionMatrix(
                collision_checks={
                    CollisionCheck(
                        body_a=check.body_a,
                        body_b=check.body_b,
                        distance=parameters.contact_trigger_distance,
                    )
                    for check in planned_pairs.collision_checks
                }
            ),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class StalledClearOfCollisions(GiskardTickedNode, EndedByOwner, CompositeNode):
    """
    Observes True while :attr:`stalled` observes True and no pair of :attr:`near_collision`
    is closer than its distance: a stall that collision avoidance does not explain.
    """

    stalled: Stalled
    """
    The monitor of the goal's stall.
    """

    near_collision: ArmNearContact
    """
    The monitor observing True while a pair of the arm's bodies is close.
    """

    def expand(self) -> None:
        """
        Differs from :meth:`~cramph.node.CompositeNode.expand` in adding both monitors
        as children.
        """
        self._add_child_to_statechart(node=self.stalled)
        self._add_child_to_statechart(node=self.near_collision)

    def build_artifacts(self) -> NodeArtifacts:
        """
        Differs from :meth:`~cramph.node.StatechartNode.build_artifacts` in observing
        the stall only while no pair is close.
        """
        return NodeArtifacts(
            observation=sm.logic_and(
                self.stalled.observes_true,
                sm.logic_not(self.near_collision.observes_true),
            )
        )


@dataclass(kw_only=True)
class StallingClearOfCollisions(ReplanningTrigger):
    """
    The goal stalls as with :class:`Stalling` while every pair of the arm's bodies keeps
    Giskard's buffer zone plus :attr:`clearance`.

    Collision avoidance cannot cause such a stall; on the real robot, something the
    model does not know holds the arm, such as the cable caught somewhere.
    """

    clearance: float = 0.0
    """
    Distance in metres on top of each pair's buffer zone within which a pair counts as
    close.
    """

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> StalledClearOfCollisions:
        return StalledClearOfCollisions(
            name="stalled clear of collisions",
            stalled=Stalling().monitor(replanned=replanned, parameters=parameters),
            near_collision=ArmNearContact(
                name="collision close",
                connections=replanned.arm.active_connections,
                contact_pairs=replanned.buffer_zone_collision_matrix(
                    parameters=parameters, clearance=self.clearance
                ),
            ),
        )


@dataclass(kw_only=True)
class NearIllegalJointState(ReplanningTrigger):
    """
    The arms come closer than :attr:`ReplanningParameters.trigger_distance` to an
    illegal joint state, in a goal of an action illegal joint states were recorded in.
    """

    illegal_joint_states: IllegalJointStateDatabase
    """
    The joint states to stay away from.
    """

    def watches(self, *, goal: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTrigger.watches` in watching only the actions
        illegal joint states were recorded in.
        """
        return type(goal.parent_node).__name__ in {
            state.motion.action
            for state in self.illegal_joint_states.illegal_joint_states
        }

    def monitor(
        self, *, replanned: ReplannedGoal, parameters: ReplanningParameters
    ) -> CloseToJointConfigurations:
        return CloseToJointConfigurations(
            name="close to illegal joint state",
            configurations=self.illegal_joint_states.joint_configurations(
                replanned.world
            ),
            threshold=parameters.trigger_distance,
            safe_distance=parameters.safe_distance,
        )


# %% retreats


@dataclass(kw_only=True)
class RetreatPlan:
    """
    The node remembering the way back while a goal runs, and the step moving the arm
    back along it once the goal gave way.
    """

    path_monitor: StatechartNode | None
    """
    The node running next to the goal to remember the way back; ``None`` if the step
    needs none.
    """

    step: JointWaypointPath
    """
    The step moving the arm back.
    """


@dataclass(kw_only=True)
class Retreat(ABC):
    """
    Where an arm whose goal gave way moves back to before it is recovered.
    """

    avoids_collisions: bool
    """
    Whether Giskard's collision avoidance stays on for the arm while it moves back.
    """

    @abstractmethod
    def plan_retreat(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        trigger_monitors: list[StatechartNode],
    ) -> RetreatPlan:
        """
        :param replanned: The pose goal that is replaced.
        :param parameters: How far back the arm moves.
        :param trigger_monitors: The monitors of the strategy's triggers for this goal.
        :return: The nodes remembering the way back and moving the arm along it.
        """


@dataclass(kw_only=True)
class RetractToLastSafeJointState(Retreat):
    """
    Back to the last joint state the :class:`NearIllegalJointState` trigger found at
    least :attr:`ReplanningParameters.safe_distance` from every illegal joint state.
    """

    def plan_retreat(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        trigger_monitors: list[StatechartNode],
    ) -> RetreatPlan:
        """
        :raises RetreatWithoutItsTrigger: If no trigger watches the illegal joint
            states.
        """
        monitor = next(
            (
                monitor
                for monitor in trigger_monitors
                if isinstance(monitor, CloseToJointConfigurations)
            ),
            None,
        )
        if monitor is None:
            raise RetreatWithoutItsTrigger(
                retreat=type(self).__name__, trigger=NearIllegalJointState.__name__
            )
        return RetreatPlan(
            path_monitor=None,
            step=RetractToLastSafeJointConfiguration(
                name="retract to last safe joint state", monitor=monitor
            ),
        )


@dataclass(kw_only=True)
class RetraceRecentControlCycles(Retreat):
    """
    Back through every joint state of the last
    :attr:`ReplanningParameters.retraced_control_cycles` control cycles of the goal.
    """

    def plan_retreat(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        trigger_monitors: list[StatechartNode],
    ) -> RetreatPlan:
        recent_joint_states = RecentJointStates(
            name="recent joint states",
            connections=replanned.arm.active_connections,
            control_cycles=parameters.retraced_control_cycles,
        )
        return RetreatPlan(
            path_monitor=recent_joint_states,
            step=RetraceRecentJointStates(
                name="retrace recent joint states", monitor=recent_joint_states
            ),
        )


@dataclass(kw_only=True)
class RetraceMotion(Retreat):
    """
    Back along the path of the goal to the joint state it started at, where the previous
    motion reached its goal.
    """

    waypoint_spacing: float = 0.0
    """
    Largest joint difference, in radians, between consecutive remembered joint states;
    ``0`` remembers the joint state of every control cycle, so the arm retraces its
    exact trajectory.
    """

    def plan_retreat(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        trigger_monitors: list[StatechartNode],
    ) -> RetreatPlan:
        path = PathSinceMotionStart(
            name="path since motion start",
            connections=replanned.arm.active_connections,
            waypoint_spacing=self.waypoint_spacing,
        )
        return RetreatPlan(
            path_monitor=path,
            step=RetractAlongRememberedPath(name="retrace the motion", monitor=path),
        )


@dataclass(kw_only=True)
class RetraceToLastClearJointState(Retreat):
    """
    Back along the path of the goal to its last joint state in which every pair of the
    arm's bodies kept its Giskard buffer zone plus
    :attr:`ReplanningParameters.retract_clearance`, or to its start if there was none.
    """

    def plan_retreat(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        trigger_monitors: list[StatechartNode],
    ) -> RetreatPlan:
        path = PathSinceLastClearJointState(
            name="path since last clear joint state",
            connections=replanned.arm.active_connections,
            waypoint_spacing=parameters.waypoint_spacing,
            clearances=replanned.buffer_zone_collision_matrix(
                parameters=parameters, clearance=parameters.retract_clearance
            ),
        )
        return RetreatPlan(
            path_monitor=path,
            step=RetractAlongRememberedPath(
                name="retract to the last clear joint state", monitor=path
            ),
        )


class RetractTarget(StrEnum):
    """
    Where a stuck arm retracts to, along the path it came, before it is recovered.
    """

    LAST_CLEAR_STATE = "last-clear-state"
    """
    :class:`RetraceToLastClearJointState`, with collision avoidance on.
    """

    MOTION_START = "motion-start"
    """
    :class:`RetraceMotion` through joint states
    :attr:`ReplanningParameters.waypoint_spacing` apart, with collision avoidance on.
    """

    RECENT_STEPS = "recent-steps"
    """
    :class:`RetraceRecentControlCycles`, with collision avoidance off.
    """

    WHOLE_MOTION = "whole-motion"
    """
    :class:`RetraceMotion` through the joint state of every control cycle, with
    collision avoidance off.
    """

    def retreat(self, *, parameters: ReplanningParameters) -> Retreat:
        """
        :param parameters: The spacing of the joint states a retreat to
            :attr:`MOTION_START` passes.
        :return: The retreat to this target.
        """
        match self:
            case RetractTarget.LAST_CLEAR_STATE:
                return RetraceToLastClearJointState(avoids_collisions=True)
            case RetractTarget.MOTION_START:
                return RetraceMotion(
                    avoids_collisions=True,
                    waypoint_spacing=parameters.waypoint_spacing,
                )
            case RetractTarget.RECENT_STEPS:
                return RetraceRecentControlCycles(avoids_collisions=False)
            case RetractTarget.WHOLE_MOTION:
                return RetraceMotion(avoids_collisions=False)


# %% recoveries


@dataclass(kw_only=True)
class Recovery(ABC):
    """
    Where an arm whose goal gave way is moved, so the goal can run again from there.
    """

    avoids_collisions: bool
    """
    Whether Giskard's collision avoidance stays on for the arm while it is moved.
    """

    @abstractmethod
    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> RefusablePath | None:
        """
        :param replanned: The pose goal that is replaced.
        :param parameters: How the recovery's path is planned.
        :param replanning_log: Where the path is recorded.
        :return: The step moving the arm, ``None`` if it is not moved.
        """


@dataclass(kw_only=True)
class RetryRecovery(Recovery):
    """
    Running the goal again from where the retreat left the arm.
    """

    avoids_collisions: bool = field(default=False, init=False)
    """
    Without a motion, it does not matter.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> None:
        return None


@dataclass(kw_only=True)
class PlannedPathRecovery(Recovery):
    """
    Along a path OMPL plans to a joint configuration reaching the goal pose, free of
    collisions and clear of the illegal joint states.
    """

    illegal_joint_states: IllegalJointStateDatabase = field(
        default_factory=IllegalJointStateDatabase.for_daisy_arms
    )
    """
    The joint states the path keeps clear of.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> PlannedJointPathToPose:
        return PlannedJointPathToPose(
            name="planned joint path",
            connections=replanned.arm.active_connections,
            planner=replanned.path_planner(
                parameters,
                self.illegal_joint_states.joint_configurations(replanned.world),
            ),
            goal_sampler=replanned.goal_sampler(parameters),
            goal_pose=replanned.goal.goal_pose,
            replanning_log=replanning_log,
        )


@dataclass(kw_only=True)
class ElbowFlipRecovery(Recovery):
    """
    Flipping the elbow to its other side, with the tool frame back where it was, along a
    straight joint path checked to be free of collisions unless Giskard avoids them.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> ElbowFlipPath:
        return ElbowFlipPath(
            name="elbow flip",
            connections=replanned.arm.active_connections,
            moving_arm=replanned,
            joint_limit_margin=self.joint_limit_margin,
            parameters=parameters,
            replanning_log=replanning_log,
            checks_collisions=not self.avoids_collisions,
        )


@dataclass(kw_only=True)
class WristFlipRecovery(Recovery):
    """
    Bending the second wrist joint the other way, with the tool frame back where it was,
    along a straight joint path checked to be free of collisions unless Giskard avoids
    them.
    """

    joint_limit_margin: float
    """
    Distance in radians every joint the flip moves keeps from its position limits.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> WristFlipPath:
        return WristFlipPath(
            name="wrist flip",
            connections=replanned.arm.active_connections,
            moving_arm=replanned,
            joint_limit_margin=self.joint_limit_margin,
            parameters=parameters,
            replanning_log=replanning_log,
            checks_collisions=not self.avoids_collisions,
        )


@dataclass(kw_only=True)
class ShoulderPanTurnRecovery(Recovery):
    """
    Turning the shoulder pan joint half a turn towards the limit further away, along a
    straight joint path checked to be free of collisions unless Giskard avoids them.
    """

    tries_opposite_direction: bool = False
    """
    See :attr:`ShoulderPanTurnSettings.tries_opposite_direction`.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> ShoulderPanTurnPath:
        return ShoulderPanTurnPath(
            name="shoulder pan turn",
            connections=replanned.arm.active_connections,
            moving_arm=replanned,
            tries_opposite_direction=self.tries_opposite_direction,
            parameters=parameters,
            replanning_log=replanning_log,
            checks_collisions=not self.avoids_collisions,
        )


# %% composed strategy


@dataclass(kw_only=True)
class ComposedReplanning(ReplanningTransformation):
    """
    Puts each goal under failure handling that, once one of :attr:`triggers` stopped it,
    inserts the :attr:`retreat` and the :attr:`recovery` before the goal and runs the
    goal again.

    .. warning:: The recovery changes the statechart while it runs, so it only works in a
        statechart ticked in this process.
    """

    triggers: list[ReplanningTrigger]
    """
    The situations in which a goal gives way; at least one.
    """

    recovery: Recovery
    """
    Where the arm is moved before the goal runs again.
    """

    retreat: Retreat | None = None
    """
    Where the arm moves back to before the recovery, or ``None`` to recover it where the
    goal gave way.
    """

    goes_on_when_refused: bool = False
    """
    Whether the goal runs again from where the retreat left the arm if the path of the
    recovery is refused, rather than ending the plan with the refusal.
    """

    def __post_init__(self) -> None:
        """
        :raises ReplanningWithoutTrigger: If :attr:`triggers` is empty.
        """
        if not self.triggers:
            raise ReplanningWithoutTrigger()

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTransformation.is_applicable` in also asking every
        trigger whether it watches the goal.
        """
        return super().is_applicable(plan_node=plan_node) and all(
            trigger.watches(goal=plan_node) for trigger in self.triggers
        )

    def replacement_for(self, replanned: ReplannedGoal) -> HandledOnFailure:
        trigger_monitors = [
            trigger.monitor(replanned=replanned, parameters=self.parameters)
            for trigger in self.triggers
        ]
        recovery_steps = []
        recovery_step = self.recovery.recovery_step(
            replanned=replanned,
            parameters=self.parameters,
            replanning_log=self.replanning_log,
        )
        if recovery_step is not None:
            recovery_step.stays_when_refused = self.goes_on_when_refused
            recovery_steps.append(
                self._guarded(
                    step=recovery_step,
                    avoids_collisions=self.recovery.avoids_collisions,
                    replanned=replanned,
                )
            )
        path_monitor = None
        if self.retreat is not None:
            retreat = self.retreat.plan_retreat(
                replanned=replanned,
                parameters=self.parameters,
                trigger_monitors=trigger_monitors,
            )
            recovery_steps.insert(
                0,
                self._guarded(
                    step=retreat.step,
                    avoids_collisions=self.retreat.avoids_collisions,
                    replanned=replanned,
                ),
            )
            path_monitor = retreat.path_monitor
        return HandledOnFailure(
            name=replanned.goal.name,
            handled_node=replanned.stopped_by(
                monitors=trigger_monitors, path_monitor=path_monitor
            ),
            failure_handling_strategy=RecoveryByInsertion(
                maximum_attempts=1,
                transformation=RecoveryBeforeStuckMotion(steps=recovery_steps),
            ),
        )

    @staticmethod
    def _guarded(
        *,
        step: JointWaypointPath,
        avoids_collisions: bool,
        replanned: ReplannedGoal,
    ) -> StatechartNode:
        """
        :return: The step, followed while Giskard's collision avoidance leaves the arm
            alone unless it avoids collisions.
        """
        if avoids_collisions:
            return step
        return replanned.without_collision_avoidance(step)
