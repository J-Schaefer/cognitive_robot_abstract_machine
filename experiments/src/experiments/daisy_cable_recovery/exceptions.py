"""
Exceptions of the DAiSy cable recovery experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class UnknownDemoGoal(DataclassException):
    """
    Raised when an option names a goal its stage of the demo does not have.
    """

    goal: str
    """
    The goal that was named.
    """

    stage_goals: list[str]
    """
    Every goal the stage has.
    """

    def error_message(self) -> str:
        return f"The demo has no goal {self.goal}."

    def suggest_correction(self) -> str:
        return f"Name one of {', '.join(self.stage_goals)}."


@dataclass(kw_only=True)
class NotAnArmGoal(DataclassException):
    """
    Raised when an arm is to turn before a goal that moves no arm to a pose, such as one
    moving a gripper.
    """

    goal: str
    """
    The goal that was named.
    """

    def error_message(self) -> str:
        return f"{self.goal} does not move an arm to a pose, so no arm turns before it."

    def suggest_correction(self) -> str:
        return "Name a goal that moves the tool frame of an arm to a pose."


@dataclass(kw_only=True)
class CableInNoHand(DataclassException):
    """
    Raised when a hand let go of the cable and neither arm holds it.
    """

    cable_parent: str
    """
    Name of the body the cable is attached to.
    """

    def error_message(self) -> str:
        return f"No hand holds the cable, it is attached to {self.cable_parent}."

    def suggest_correction(self) -> str:
        return "Release a hand only while the other one holds the cable."


@dataclass(kw_only=True)
class HandoverFailedRepeatedly(DataclassException):
    """
    Raised when the cable is still in the first hand after the regrasp was repeated.
    """

    handovers: int
    """
    How often the regrasp was performed.
    """

    def error_message(self) -> str:
        return f"The first hand still holds the cable after {self.handovers} handovers."

    def suggest_correction(self) -> str:
        return "Check why the second gripper does not get hold of the cable."


@dataclass(kw_only=True)
class ContactDuringRecovery(DataclassException):
    """
    Raised when an arm touches something while it retraces its motion or is recovered,
    where collision avoidance leaves it alone.
    """

    step: str
    """
    Name of the step the arm moved in.
    """

    def error_message(self) -> str:
        return f"The arm touched something during '{self.step}'."

    def suggest_correction(self) -> str:
        return (
            "Check whether something kept a joint from following, so the arm left the "
            "path that was checked."
        )


@dataclass(kw_only=True)
class GoalUnreachable(DataclassException):
    """
    Raised when a goal is given up because no configuration of its arm reaches it
    without a collision.
    """

    goal: str
    """
    The goal, see :class:`~experiments.daisy_cable_recovery.goals.DemoGoal`.
    """

    def error_message(self) -> str:
        return f"No configuration of the arm reaches {self.goal} without a collision."

    def suggest_correction(self) -> str:
        return "Move the target or what is in its way, or use the other arm."


@dataclass(kw_only=True)
class RunWithOtherOptions(DataclassException):
    """
    Raised when a run is continued with other options than it was started with, which
    would mix two configurations in one database.
    """

    run: str
    """
    The directory of the run.
    """

    started_with: list[str]
    """
    The options of the trials the run holds.
    """

    continued_with: list[str]
    """
    The options of the trials to add.
    """

    def error_message(self) -> str:
        return (
            f"{self.run} holds trials run with {self.started_with}, not with "
            f"{self.continued_with}."
        )

    def suggest_correction(self) -> str:
        return "Write the trials to another output directory."


@dataclass(kw_only=True)
class IncompatibleTrialOptions(DataclassException):
    """
    Raised when the options of a trial contradict each other.
    """

    reason: str
    """
    Which options cannot be combined, and why.
    """

    def error_message(self) -> str:
        return f"The options of the trial cannot be combined: {self.reason}"

    def suggest_correction(self) -> str:
        return "Leave out one of the options."
