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
class HandoverNotComplete(DataclassException):
    """
    Raised when a hand is to let go of the cable while the other hand does not hold it.
    """

    releasing_arm: str
    """
    Name of the arm that was to let go.
    """

    holding_arm: str
    """
    Name of the arm that should hold the cable.
    """

    cable_parent: str
    """
    Name of the body the cable is attached to.
    """

    def error_message(self) -> str:
        return (
            f"{self.releasing_arm} may not let go of the cable: {self.holding_arm} does "
            f"not hold it, it is attached to {self.cable_parent}."
        )

    def suggest_correction(self) -> str:
        return "Release a hand only after the other one closed on the cable."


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
