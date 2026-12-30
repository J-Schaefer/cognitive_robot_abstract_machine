"""
Changes to the plan of the demo that recover a goal, keep it from failing or release a
hand, each in a way none of the parts of the replanning experiments does.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from enum import StrEnum
from math import pi

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.plan_transformation import (
    ConfigurationTransformation,
    PlanTransformation,
    RecoveryByInsertion,
)
from coraplex.robot_plans.actions.core.cable_actions import CableRegraspAction
from coraplex.robot_plans.actions.core.robot_body import SetGripperAction
from cramph.composites import Sequence, TryInOrder
from cramph.data_types import ObservationStateValue
from cramph.failure_handling import HandledOnFailure
from cramph.node import (
    FailsOnObservingFalse,
    NodeArtifacts,
    SucceedsOnObservingTrue,
)
from experiments.daisy_cable_recovery.exceptions import (
    CableInNoHand,
    NotAnArmGoal,
)
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_replanning.replanning import (
    MovingArm,
    PathSinceMotionStart,
    RecoveryBeforeStuckMotion,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
    ReplanningTransformation,
    RetractAlongRememberedPath,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    Recovery,
    ReplanningTrigger,
    ShoulderPanTurnRecovery,
)
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood.patterns.called_positionally import called_positionally
from krrood.symbolic_math.symbolic_math import Scalar
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.cable import Cable

# %% turning before a goal


@dataclass(kw_only=True)
class EarlyShoulderPanTurn(ReplanningTransformation):
    """
    Turns the shoulder pan joint of an arm half a turn, along a path checked for
    collisions, right before :attr:`goal` starts for the first time.
    """

    goal: DemoGoal
    """
    The goal the arm turns before.
    """

    goal_tracker: DemoGoalTracker
    """
    Numbers the goals and knows the running stage.
    """

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTransformation.is_applicable` in applying to
        :attr:`goal` only, whether or not it allows replanning.
        """
        if self.goal.stage != self.goal_tracker.stage:
            return False
        goals = self.goal_tracker.numbered_goals(statechart=plan_node.statechart)
        return self.goal.index < len(goals) and goals[self.goal.index] is plan_node

    def apply(self, *, plan_node: CartesianPose) -> None:
        """
        Differs from :meth:`ReplanningTransformation.apply` in leaving the goal and
        inserting the turn before it.

        :raises NotAnArmGoal: If the goal moves no arm of the robot.
        """
        arm = self._arm_moved_by(plan_node)
        if arm is None:
            raise NotAnArmGoal(goal=str(self.goal))
        turned = ReplannedGoal(
            goal=plan_node,
            arm=arm,
            robot=plan_node.context.require_extension(extension_type=RobotAccess).robot,
            world=plan_node.world,
        )
        plan_node.parent_node.insert_before(
            reference=plan_node, node=self.replacement_for(turned)
        )

    @called_positionally
    def replacement_for(self, replanned: ReplannedGoal) -> Sequence:
        """
        Differs from :meth:`ReplanningTransformation.replacement_for` in returning the
        turn, which runs before the goal instead of in its place.
        """
        turn = ShoulderPanTurnRecovery(avoids_collisions=False).recovery_step(
            replanned=replanned,
            parameters=self.parameters,
            replanning_log=self.replanning_log,
        )
        return Sequence(
            name=f"turn before {self.goal}",
            nodes=[replanned.without_collision_avoidance(turn)],
        )


# %% releasing the first hand


@dataclass(kw_only=True)
class ReleaseAfterHandover(ConfigurationTransformation[CableRegraspAction]):
    """
    Lets the regrasp release the first hand right after the second one closed.
    """

    def is_applicable(self, *, plan_node: CableRegraspAction) -> bool:
        return True

    def apply(self, *, plan_node: CableRegraspAction) -> None:
        plan_node.releases_after_handover = True


class AfterRelease(StrEnum):
    """
    How the demo goes on once a hand let go of the cable in the regrasp.
    """

    REHANG = "rehang"
    """
    The second hand holds the cable, so the rest of the regrasp is skipped.
    """

    REPEAT_REGRASP = "repeat the regrasp"
    """
    The first hand still holds the cable, so it is handed over again.
    """


@dataclass(kw_only=True)
class ReleaseDecision:
    """
    Tells whoever performs the stages that a release ended the regrasp early.
    """

    after_release: AfterRelease | None = None
    """
    How the demo goes on, ``None`` while nothing ended the stage early.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class CableInHand(MotionStatechartNode, SucceedsOnObservingTrue, FailsOnObservingFalse):
    """
    Succeeds if :attr:`arm` holds the cable when it starts, and fails otherwise.
    """

    cable: Cable
    """
    The cable that is handed over.
    """

    arm: Arm
    """
    The arm that may hold the cable.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in observing whether the
        cable is attached to the arm and its gripper is closed.
        """
        end_effector = self.arm.end_effector
        parent = self.cable.root.parent_kinematic_structure_entity
        if parent is end_effector.tool_frame and StraightJointPath.is_closed(
            end_effector=end_effector
        ):
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class EndRegraspAfterRelease(MotionStatechartNode, SucceedsOnObservingTrue):
    """
    Decides how the demo goes on from which hand holds the cable, which ends the stage.
    """

    cable: Cable
    """
    The cable that is handed over.
    """

    first_arm: Arm
    """
    The arm that held the cable before the handover.
    """

    second_arm: Arm
    """
    The arm the cable is handed over to.
    """

    decision: ReleaseDecision
    """
    Where the decision is written.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        Differs from :meth:`~cramph.node.StatechartNode.build_artifacts` in observing
        True, since the node decides when it starts.
        """
        return NodeArtifacts(observation=Scalar.const_true())

    def on_start(self) -> None:
        """
        :raises CableInNoHand: If the cable is attached to neither arm.
        """
        parent = self.cable.root.parent_kinematic_structure_entity
        if parent is self.second_arm.end_effector.tool_frame:
            self.decision.after_release = AfterRelease.REHANG
        elif parent is self.first_arm.end_effector.tool_frame:
            self.decision.after_release = AfterRelease.REPEAT_REGRASP
        else:
            raise CableInNoHand(cable_parent=parent.name.name)


@dataclass(kw_only=True)
class ReleasingReplanning(ReplanningTransformation):
    """
    Recovers the goals of the regrasp in which both hands hold the cable.

    Once a trigger fires, the hand the cable is not attached to lets go, the moving arm
    retraces its motion, and the stage ends, see :class:`AfterRelease`.
    """

    triggers: list[ReplanningTrigger]
    """
    The situations in which a goal gives way.
    """

    cable: Cable
    """
    The cable both hands hold.
    """

    decision: ReleaseDecision
    """
    Where it is written how the demo goes on.
    """

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTransformation.is_applicable` in taking exactly
        the goals of the regrasp that do not allow replanning.
        """
        return (
            DemoGoalTracker.has_both_hands_on_the_cable(goal=plan_node)
            and self._arm_moved_by(plan_node) is not None
        )

    @called_positionally
    def replacement_for(self, replanned: ReplannedGoal) -> HandledOnFailure:
        # The plan is rewritten before the regrasp runs, so the first hand holds it.
        first_hand = self.cable.root.parent_kinematic_structure_entity
        first_arm = MovingArm.arm_with_tool_frame(replanned.robot, first_hand)
        (second_arm,) = [
            arm for arm in replanned.robot.all_arms if arm is not first_arm
        ]
        path = PathSinceMotionStart(
            name="path since motion start",
            connections=replanned.arm.active_connections,
            waypoint_spacing=0.0,
        )
        steps = [
            TryInOrder(
                name="release the hand without the cable",
                nodes=[
                    self._release(holding_arm=second_arm, releasing_arm=first_arm),
                    self._release(holding_arm=first_arm, releasing_arm=second_arm),
                ],
            ),
            replanned.without_collision_avoidance(
                RetractAlongRememberedPath(name="retrace the motion", monitor=path)
            ),
            EndRegraspAfterRelease(
                name="end the regrasp",
                cable=self.cable,
                first_arm=first_arm,
                second_arm=second_arm,
                decision=self.decision,
            ),
        ]
        return HandledOnFailure(
            name=replanned.goal.name,
            handled_node=replanned.stopped_by(
                monitors=[
                    trigger.monitor(replanned=replanned, parameters=self.parameters)
                    for trigger in self.triggers
                ],
                path_monitor=path,
            ),
            failure_handling_strategy=RecoveryByInsertion(
                maximum_attempts=1,
                transformation=RecoveryBeforeStuckMotion(steps=steps),
            ),
        )

    def _release(self, *, holding_arm: Arm, releasing_arm: Arm) -> Sequence:
        """
        :return: Opening the gripper of the releasing arm if the other one holds the
            cable.
        """
        return Sequence(
            name=f"{releasing_arm.name.name} lets go",
            nodes=[
                CableInHand(
                    name=f"{holding_arm.name.name} holds the cable",
                    cable=self.cable,
                    arm=holding_arm,
                ),
                SetGripperAction(
                    gripper_configuration=releasing_arm.end_effector.default_configuration(
                        state_type=GripperState.OPEN
                    )
                ),
            ],
        )


# %% recovering one goal only


@dataclass(kw_only=True)
class OneGoalOnly(ReplanningTransformation, ABC):
    """
    Replaces :attr:`goal` only and leaves every other goal as it is.
    """

    goal: DemoGoal
    """
    The goal to recover.
    """

    goal_tracker: DemoGoalTracker
    """
    Numbers the goals and knows the running stage.
    """

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ReplanningTransformation.is_applicable` in applying to
        :attr:`goal` only.
        """
        if (
            not super().is_applicable(plan_node=plan_node)
            or self.goal.stage != self.goal_tracker.stage
        ):
            return False
        goals = self.goal_tracker.numbered_goals(statechart=plan_node.statechart)
        return goals.index(plan_node) == self.goal.index


@dataclass(kw_only=True)
class ReplanningOfOneGoal(OneGoalOnly, ComposedReplanning):
    """
    Recovers one goal as :class:`ComposedReplanning` does.
    """


@dataclass(kw_only=True)
class EarlierGoalsOnly(PlanTransformation[CartesianPose]):
    """
    Applies a transformation only to the goals the plan runs before :attr:`goal`.
    """

    transformation: ReplanningTransformation
    """
    What is applied.
    """

    goal: DemoGoal
    """
    The first goal that is left as it is.
    """

    goal_tracker: DemoGoalTracker
    """
    Numbers the goals and knows the running stage.
    """

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        return self.transformation.is_applicable(
            plan_node=plan_node
        ) and self.goal_tracker.runs_before(node=plan_node, goal=self.goal)

    def apply(self, *, plan_node: CartesianPose) -> None:
        self.transformation.apply(plan_node=plan_node)


# %% leaving a wrist singularity


@dataclass(eq=False, repr=False, kw_only=True)
class WristAnglePath(StraightJointPath):
    """
    Turns the second wrist joint of a UR arm to :attr:`wrist_angle` away from the
    nearest singular angle, to the side it is on if that path is free, with every other
    joint held.
    """

    wrist_angle: float = 0.5
    """
    Distance from the singular angle the joint is turned to, in radians.
    """

    def goal_configurations(self, *, start: np.ndarray) -> list[np.ndarray]:
        singular_angle = pi * round(start[4] / pi)
        side = 1.0 if start[4] >= singular_angle else -1.0
        goals = []
        for direction in (side, -side):
            goal = start.copy()
            goal[4] = singular_angle + direction * self.wrist_angle
            goals.append(goal)
        return goals


@dataclass(kw_only=True)
class WristAngleRecovery(Recovery):
    """
    Restarting the goal with the second wrist joint away from its singular angle, along
    a path checked for collisions.
    """

    avoids_collisions: bool = field(default=False, init=False)
    """
    Off, since the path is checked.
    """

    def recovery_step(
        self,
        *,
        replanned: ReplannedGoal,
        parameters: ReplanningParameters,
        replanning_log: ReplanningLog,
    ) -> WristAnglePath:
        return WristAnglePath(
            name="wrist away from its singularity",
            connections=replanned.arm.active_connections,
            moving_arm=replanned,
            parameters=parameters,
            replanning_log=replanning_log,
        )
