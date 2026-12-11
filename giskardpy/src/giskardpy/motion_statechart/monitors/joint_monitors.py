"""
Monitors of the positions of joints.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    ActiveConnection1DOF,
)
from cramph.data_types import ObservationStateValue
from cramph.node import EndedByOwner
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.mixins import (
    HasConnectionsParameter,
    HasThresholdParameter,
)
from cramph.node import NodeArtifacts

# %% joint monitors


@dataclass(eq=False, repr=False, kw_only=True)
class JointPositionReached(MotionStatechartNode, EndedByOwner, HasThresholdParameter):
    """
    Monitors if a joint position is reached within a certain threshold.
    """

    connection: ActiveConnection1DOF
    """
    Monitored joint connection.
    """

    position: float
    """
    Target position to monitor.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: The observation that the connection is within the threshold of the
            target position, measured along the shortest angle for a revolute connection
            without position limits.
        """
        current = self.connection.dof.variables.position
        if (
            isinstance(self.connection, ScrewAxisConnection)
            and self.connection.behaves_like_a_revolute_connection
        ) and not self.connection.dof.has_position_limits():
            error = sm.shortest_angular_distance(current, self.position)
        else:
            error = self.position - current
        return NodeArtifacts(observation=sm.abs(error) < self.threshold)


# %% recent joint states


@dataclass(eq=False, repr=False, kw_only=True)
class RecentJointStates(EndedByOwner, MotionStatechartNode, HasConnectionsParameter):
    """
    Remembers the positions the connections held during the last
    :attr:`remembered_duration` while it runs; observes False throughout.
    """

    remembered_duration: timedelta = timedelta(seconds=10)
    """
    How far back the positions are remembered.
    """

    states: deque[np.ndarray] = field(init=False, default_factory=deque)
    """
    The remembered positions of :attr:`connections`, one per control cycle, the earliest
    first.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in remembering only
        the positions the connections start at.
        """
        self.states = deque(
            [self.connection_positions], maxlen=self.remembered_control_cycles
        )

    @property
    def remembered_control_cycles(self) -> int:
        """
        How many control cycles :attr:`remembered_duration` covers, at least the one the
        connections start at.
        """
        return max(
            1,
            round(
                self.remembered_duration.total_seconds()
                / self.context.require_tick_duration()
            ),
        )

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in remembering the
        positions of this control cycle.
        """
        self.states.append(self.connection_positions)
        return ObservationStateValue.FALSE
