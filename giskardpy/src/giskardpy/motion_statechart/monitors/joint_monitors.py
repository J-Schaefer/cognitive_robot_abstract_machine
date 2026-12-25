"""
Monitors of the positions of joints.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    ActiveConnection1DOF,
)
from cramph.data_types import ObservationStateValue
from cramph.node import EndedByOwner
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.mixins import HasThresholdParameter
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


# %% closeness to a set of joint configurations


@dataclass
class JointConfigurationSet:
    """
    Joint configurations of a group of connections, each compared to other
    configurations only on the connections it marks as relevant.
    """

    connections: list[ActiveConnection1DOF]
    """
    The connections the configurations give positions for, in column order.
    """

    positions: np.ndarray
    """
    One configuration per row, one connection per column.
    """

    relevant_connections: np.ndarray
    """
    Per configuration and connection, whether the connection's position counts when the
    configuration is compared to another one.
    """

    def distance_to(self, positions: np.ndarray) -> float:
        """
        :param positions: Positions of :attr:`connections`.
        :return: The smallest, over all configurations, largest position difference on
            the connections the configuration marks as relevant; infinite if the set is
            empty.
        """
        if len(self.positions) == 0:
            return np.inf
        differences = np.where(
            self.relevant_connections, np.abs(self.positions - positions), 0.0
        )
        return float(np.min(np.max(differences, axis=1)))

    def current_positions(self) -> np.ndarray:
        """
        :return: The positions the connections are at in the world.
        """
        return np.array([connection.position for connection in self.connections])


@dataclass(eq=False, repr=False, kw_only=True)
class CloseToJointConfigurations(MotionStatechartNode, EndedByOwner):
    """
    Observes True while the connections are closer than :attr:`threshold` to a
    configuration of a set, and remembers the last positions they held while at least
    :attr:`safe_distance` away from all of them.
    """

    configurations: JointConfigurationSet
    """
    The configurations to stay away from.
    """

    threshold: float = 0.15
    """
    Distance, as measured by :meth:`JointConfigurationSet.distance_to`, below which the
    connections count as close.
    """

    safe_distance: float = 0.3
    """
    Distance at or above which positions count as safe.
    """

    last_safe_positions: np.ndarray | None = field(init=False, default=None)
    """
    The last positions of the connections that were at least :attr:`safe_distance` away
    from every configuration, or the positions this node started at if there were none.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in taking the
        positions the connections start at as the last safe ones.
        """
        self.last_safe_positions = self.configurations.current_positions()

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in remembering safe
        positions and observing whether the connections are close.
        """
        positions = self.configurations.current_positions()
        distance = self.configurations.distance_to(positions)
        if distance >= self.safe_distance:
            self.last_safe_positions = positions
        if distance < self.threshold:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


# %% recent joint states


@dataclass(eq=False, repr=False, kw_only=True)
class RecentJointStates(MotionStatechartNode, EndedByOwner):
    """
    Remembers the positions the connections held in the last :attr:`control_cycles`
    control cycles while it runs; observes False throughout.
    """

    connections: list[ActiveConnection1DOF]
    """
    The connections whose positions are remembered.
    """

    control_cycles: int = 200
    """
    How many of the latest positions are remembered.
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
        self.states = deque([self._current_positions()], maxlen=self.control_cycles)

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in remembering the
        positions of this control cycle.
        """
        self.states.append(self._current_positions())
        return ObservationStateValue.FALSE

    def _current_positions(self) -> np.ndarray:
        """
        :return: The positions :attr:`connections` are at.
        """
        return np.array([connection.position for connection in self.connections])
