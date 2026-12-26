"""
Changes to the plan of the demo that recover a goal, keep it from failing or release a
hand, each in a way none of the parts of the replanning experiments does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.plan_transformation import ConfigurationTransformation
from coraplex.robot_plans.actions.core.cable_actions import CableRegraspAction
from coraplex.robot_plans.actions.core.robot_body import SetGripperAction
from cramph.composites import Sequence
from cramph.failure_handling import HandledOnFailure
from cramph.node import NodeArtifacts, StatechartNode, SucceedsOnObservingTrue
from experiments.daisy_cable_recovery.exceptions import (
    HandoverNotComplete,
    NotAnArmGoal,
)
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_replanning.replanning import (
    MovingArm,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
    ReplanningTransformation,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    Recovery,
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


@dataclass(eq=False, repr=False, kw_only=True)
class CableHandoverCheck(MotionStatechartNode, SucceedsOnObservingTrue):
    """
    Refuses to go on unless :attr:`holding_arm` holds the cable.
    """

    cable: Cable
    """
    The cable that is handed over.
    """

    releasing_arm: Arm
    """
    The arm about to let go of the cable.
    """

    holding_arm: Arm
    """
    The arm that has to hold the cable by then.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        Differs from :meth:`~cramph.node.StatechartNode.build_artifacts` in observing
        True, since the check is made when the node starts.
        """
        return NodeArtifacts(observation=Scalar.const_true())

    def on_start(self) -> None:
        """
        :raises HandoverNotComplete: If the cable is not attached to the holding arm or
            its gripper is open.
        """
        parent = self.cable.root.parent_kinematic_structure_entity
        end_effector = self.holding_arm.end_effector
        if parent is end_effector.tool_frame and StraightJointPath.is_closed(
            end_effector=end_effector
        ):
            return
        raise HandoverNotComplete(
            releasing_arm=self.releasing_arm.name.name,
            holding_arm=self.holding_arm.name.name,
            cable_parent=parent.name.name,
        )


@dataclass(kw_only=True)
class ReleasingReplanning(ComposedReplanning):
    """
    Recovers the goals of the regrasp in which both hands hold the cable: once a trigger
    fires, the hand that held the cable first lets go, and the retreat and the recovery
    follow.
    """

    cable: Cable
    """
    The cable both hands hold.
    """

    def is_applicable(self, *, plan_node: CartesianPose) -> bool:
        """
        Differs from :meth:`ComposedReplanning.is_applicable` in taking exactly the
        goals of the regrasp that do not allow replanning.
        """
        return (
            isinstance(plan_node.parent_node, CableRegraspAction)
            and not plan_node.allow_replanning
            and self._arm_moved_by(plan_node) is not None
        )

    @called_positionally
    def replacement_for(self, replanned: ReplannedGoal) -> HandledOnFailure:
        """
        Differs from :meth:`ComposedReplanning.replacement_for` in checking the handover
        and releasing the first hand before the retreat.
        """
        handled = super().replacement_for(replanned)
        # The plan is rewritten before the regrasp runs, so the first hand holds it.
        first_hand = self.cable.root.parent_kinematic_structure_entity
        releasing_arm = MovingArm.arm_with_tool_frame(replanned.robot, first_hand)
        (holding_arm,) = [
            arm for arm in replanned.robot.all_arms if arm is not releasing_arm
        ]
        handled.failure_handling_strategy.transformation.steps[:0] = [
            CableHandoverCheck(
                name="other hand holds the cable",
                cable=self.cable,
                releasing_arm=releasing_arm,
                holding_arm=holding_arm,
            ),
            SetGripperAction(
                gripper_configuration=releasing_arm.end_effector.default_configuration(
                    state_type=GripperState.OPEN
                )
            ),
        ]
        return handled


# %% recovering one goal only


@dataclass(kw_only=True)
class ReplanningOfOneGoal(ComposedReplanning):
    """
    Recovers :attr:`goal` only and leaves every other goal as it is.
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
        Differs from :meth:`ComposedReplanning.is_applicable` in applying to
        :attr:`goal` only.
        """
        if (
            not super().is_applicable(plan_node=plan_node)
            or self.goal.stage != self.goal_tracker.stage
        ):
            return False
        goals = self.goal_tracker.numbered_goals(statechart=plan_node.statechart)
        return goals.index(plan_node) == self.goal.index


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
