"""
Watching an arm while it retraces its motion or is recovered, where Giskard's collision
avoidance leaves it alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta

from cramph.composites import CancelledWhenTrue, Parallel, StoppedWhenTrue
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode
from experiments.daisy_cable_recovery.exceptions import ContactDuringRecovery
from experiments.daisy_cable_replanning.replanning import (
    PathSinceMotionStart,
    ReplannedGoal,
    ReplanningParameters,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ArmNearContact,
    NearContact,
)
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.joint_tasks import JointWaypointPath
from semantic_digital_twin.world_description.world_entity import Body

# %% monitors


@dataclass(eq=False, repr=False, kw_only=True)
class ArmNewlyNearContact(ArmNearContact):
    """
    Observes True while a pair is in contact that was not when this started.

    A goal stopped near a contact leaves its arm there, and only the retrace moves it
    away again.
    """

    _pairs_at_start: set[frozenset[Body]] = field(
        init=False, default_factory=set, repr=False
    )
    """
    The pairs in contact when this started.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in remembering the
        pairs in contact.
        """
        self._pairs_at_start = self._pairs_in_contact()

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`ArmNearContact.on_tick` in leaving out the pairs in contact
        from the start.
        """
        if self._pairs_in_contact() - self._pairs_at_start:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def _pairs_in_contact(self) -> set[frozenset[Body]]:
        """
        :return: The bodies of every pair that is in contact now.
        """
        return {
            frozenset((contact.body_a, contact.body_b)) for contact in self.contacts()
        }


# %% guard


@dataclass(kw_only=True)
class RecoveryStepGuard:
    """
    Stops the steps of a recovery that stall or come too close to something, and ends
    the plan with :class:`ContactDuringRecovery` once the arm touches something.
    """

    replanned: ReplannedGoal
    """
    The goal that is recovered.
    """

    parameters: ReplanningParameters
    """
    When a step stalls and which distance is too close, as for a goal.
    """

    monitors: list[StatechartNode] = field(init=False, default_factory=list)
    """
    The monitors that stop a guarded step, without those of a contact.
    """

    def guarded(
        self,
        *,
        step: JointWaypointPath,
        path_monitor: PathSinceMotionStart | None = None,
    ) -> CancelledWhenTrue:
        """
        :param step: A step moving the arm of the goal.
        :param path_monitor: The node remembering the way the step moves the arm, if any.
        :return: The step, watched, with collision avoidance leaving the arm alone.
        """
        stalled = Stalled(
            name=f"{step.name} no longer progressing",
            monitored_node=step,
            timeout=timedelta(seconds=self.parameters.stagnation_timeout),
            moving_degrees_of_freedom=[
                connection.dof for connection in self.replanned.arm.active_connections
            ],
            standstill_velocity=self.parameters.joint_standstill_velocity,
        )
        near_contact = self._near_contact(distance=None)
        too_close = ArmNewlyNearContact(
            name=f"{step.name} too close",
            connections=near_contact.connections,
            contact_pairs=near_contact.contact_pairs,
        )
        self.monitors += [stalled, too_close]
        moving = self.replanned.without_collision_avoidance(step)
        if path_monitor is not None:
            moving = Parallel(
                name=f"{step.name} remembering its path",
                nodes=[moving, path_monitor],
                minimum_success=1,
            )
        return CancelledWhenTrue(
            name=f"{step.name} guarded",
            monitor=self._near_contact(distance=0.0),
            monitored_node=StoppedWhenTrue(
                monitor=too_close,
                monitored_node=StoppedWhenTrue(
                    monitor=stalled,
                    monitored_node=moving,
                ),
            ),
            exception=ContactDuringRecovery(step=step.name),
        )

    def _near_contact(self, *, distance: float | None) -> ArmNearContact:
        """
        :param distance: Distance in metres below which a pair is in contact, ``None``
            for the one that stops a goal.
        :return: A new monitor of the pairs of the arm.
        """
        parameters = self.parameters
        if distance is not None:
            parameters = replace(parameters, contact_trigger_distance=distance)
        return NearContact().monitor(replanned=self.replanned, parameters=parameters)
