"""
Exceptions of the DAiSy cable replanning experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from semantic_digital_twin.collision_checking.collision_detector import (
        ClosestPoints,
    )


@dataclass
class RejectedGoalConfiguration:
    """
    A goal configuration of the planned joints and why the planner may not end in it.
    """

    positions: list[float]
    """
    Positions of the planned joints at the goal.
    """

    distance_to_illegal_configurations: float
    """
    Joint distance, in radians, to the nearest illegal joint configuration.
    """

    contacts: list[ClosestPoints]
    """
    The pairs of bodies closer than their allowed distance at the goal.
    """

    def reason(self, clearance: float) -> str:
        """
        :param clearance: The joint distance the goal has to keep from every illegal
            joint configuration.
        :return: Why the goal was rejected.
        """
        reasons = [
            f"{contact.body_a.name.name} - {contact.body_b.name.name} at "
            f"{contact.distance * 1000:.1f} mm"
            for contact in self.contacts
        ]
        if self.distance_to_illegal_configurations < clearance:
            reasons.append(
                f"{self.distance_to_illegal_configurations:.3f} rad from an illegal "
                f"joint configuration"
            )
        return ", ".join(reasons)


@dataclass
class NoValidGoalConfiguration(DataclassException):
    """
    Raised when every goal configuration given to the planner is in collision or too
    close to an illegal joint configuration, so no path is searched for.
    """

    start: list[float]
    """
    Positions of the planned joints at the start.
    """

    rejected_goals: list[RejectedGoalConfiguration]
    """
    Every goal configuration and why it was rejected.
    """

    clearance: float
    """
    The joint distance, in radians, a goal has to keep from every illegal joint
    configuration.
    """

    def error_message(self) -> str:
        reasons = "\n".join(
            f"  goal {index}: {goal.reason(self.clearance)}"
            for index, goal in enumerate(self.rejected_goals)
        )
        return (
            f"None of the {len(self.rejected_goals)} goal configurations for the path "
            f"from {self.start} is valid, so no path was searched for:\n{reasons}"
        )

    def suggest_correction(self) -> str:
        return (
            "If every goal has the same contact, the target pose itself brings the arm "
            "into contact: move the target, or exclude a body the motion is meant to "
            "touch from the planner's collision checks."
        )


@dataclass
class NoJointPathFound(DataclassException):
    """
    Raised when the sampling-based planner finds no path to the goal that is free of
    collisions and clear of the illegal joint states.
    """

    start: list[float]
    """
    Positions of the planned joints at the start.
    """

    goals: list[list[float]]
    """
    The valid alternative positions of the planned joints at the goal that were searched
    for.
    """

    planning_time: float
    """
    How long the planner searched, in seconds.
    """

    def error_message(self) -> str:
        return (
            f"No collision-free joint path from {self.start} to any of "
            f"{len(self.goals)} goal configurations was found within "
            f"{self.planning_time} s."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the planner more time or more goal seeds, lower the clearance to the "
            "illegal joint states, or check whether the start is itself in collision."
        )


@dataclass
class IncompatibleJointNames(DataclassException):
    """
    Raised when two databases of illegal joint states give positions of different
    joints, so their states cannot be compared.
    """

    recorded_joint_names: list[str]
    """
    The joints of the recorded database.
    """

    kept_joint_names: list[str]
    """
    The joints of the kept database.
    """

    def error_message(self) -> str:
        return (
            f"The recorded database gives positions of {self.recorded_joint_names}, "
            f"the kept one of {self.kept_joint_names}."
        )

    def suggest_correction(self) -> str:
        return "Choose a kept database recorded for the same robot."


# %% straight joint paths


@dataclass
class BothHandsHoldTheCable(DataclassException):
    """
    Raised when an arm is to swing along a straight joint path while both grippers hold
    the cable, which the swing would drag along with the arm's tool.
    """

    arm: str
    """
    Name of the arm that was to swing.
    """

    def error_message(self) -> str:
        return f"{self.arm} may not swing while both hands hold the cable."

    def suggest_correction(self) -> str:
        return (
            "Forbid replanning for motions with both hands on the cable, or recover "
            "them in another way."
        )


@dataclass(kw_only=True)
class NoCollisionFreeStraightJointPath(DataclassException):
    """
    Raised when the straight joint path to every goal configuration of a recovery brings
    two bodies closer than allowed.
    """

    recovery: str
    """
    Name of the recovery whose path collides.
    """

    start: list[float]
    """
    Positions of the arm's joints the path starts at.
    """

    collisions: list[RejectedGoalConfiguration]
    """
    Per goal configuration, the first colliding state on the way to it.
    """

    def error_message(self) -> str:
        reasons = "\n".join(
            f"  goal {index}: {collision.reason(clearance=0.0)}"
            for index, collision in enumerate(self.collisions)
        )
        return (
            f"The straight path of {self.recovery} from {self.start} to each of its "
            f"{len(self.collisions)} goal configurations collides:\n{reasons}"
        )

    def suggest_correction(self) -> str:
        return (
            "Retrace further first, move with collision avoidance instead, or recover "
            "the motion in another way."
        )


# %% elbow flip


@dataclass
class NoElbowFlipWithinJointLimits(DataclassException):
    """
    Raised when every configuration with the elbow on the other side comes closer to a
    joint limit than the margin allows.
    """

    start: list[float]
    """
    Positions of the arm's joints the flip starts at.
    """

    joint_limit_margin: float
    """
    Distance in radians every moved joint has to keep from its limits.
    """

    def error_message(self) -> str:
        return (
            f"No elbow flip from {self.start} keeps {self.joint_limit_margin:.3f} rad "
            f"from the joint limits."
        )

    def suggest_correction(self) -> str:
        return "Lower the joint limit margin, or recover the motion in another way."


# %% wrist flip


@dataclass(kw_only=True)
class NoWristFlipWithinJointLimits(DataclassException):
    """
    Raised when the arm cannot hold its tool where it is with the second wrist joint
    bent the other way and every moved joint clear of its limits.
    """

    start: list[float]
    """
    Positions of the arm's joints the flip starts at.
    """

    joint_limit_margin: float
    """
    Distance in radians every moved joint has to keep from its limits.
    """

    def error_message(self) -> str:
        return (
            f"No wrist flip from {self.start} reaches the tool pose and keeps "
            f"{self.joint_limit_margin:.3f} rad from the joint limits."
        )

    def suggest_correction(self) -> str:
        return "Lower the joint limit margin, or recover the motion in another way."


# %% shoulder pan turn


@dataclass(kw_only=True)
class NoShoulderPanTurnWithinJointLimits(DataclassException):
    """
    Raised when turning the shoulder pan joint by the turn angle towards the side with
    more room would still pass one of its position limits.
    """

    position: float
    """
    Position of the shoulder pan joint in radians before the turn.
    """

    turn_angle: float
    """
    The angle in radians the joint was to turn.
    """

    def error_message(self) -> str:
        return (
            f"Turning the shoulder pan joint from {self.position:.3f} rad by "
            f"{self.turn_angle:.3f} rad passes a joint limit in either direction."
        )

    def suggest_correction(self) -> str:
        return "Turn by a smaller angle, or recover the motion in another way."


# %% replanning strategies


@dataclass(kw_only=True)
class ReplanningWithoutTrigger(DataclassException):
    """
    Raised when a replanning strategy is composed without a trigger, so it would never
    stop the goals it replaces.
    """

    def error_message(self) -> str:
        return "A replanning strategy needs at least one trigger."

    def suggest_correction(self) -> str:
        return "Give the strategy a trigger, such as stalling or near contact."


@dataclass(kw_only=True)
class RetreatWithoutItsTrigger(DataclassException):
    """
    Raised when a retreat that reads a trigger's monitor is composed without that
    trigger.
    """

    retreat: str
    """
    Name of the type of the retreat.
    """

    trigger: str
    """
    Name of the type of the trigger whose monitor the retreat reads.
    """

    def error_message(self) -> str:
        return f"{self.retreat} needs the trigger {self.trigger} in the same strategy."

    def suggest_correction(self) -> str:
        return f"Add {self.trigger} to the triggers, or choose another retreat."
