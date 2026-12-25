"""
Putting a world into the state a recorded trial had at a moment of it.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np
from experiments.trial_review.recording import BodyAttachment, RecordedTrial
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Self

# %% replay


@dataclass(kw_only=True)
class TrialReplay:
    """
    A world showing a recorded trial at any moment of it.

    A body whose fixed connection the trial recorded differently from the world's, or
    changed during the trial, floats freely in the world and is put where its recorded
    parent and pose place it.
    """

    world: World
    """
    The world the trial is shown in, holding every body the trial's world held.
    """

    trial: RecordedTrial | None
    """
    The trial shown, ``None`` until one is.
    """

    _columns: list[int] = field(default_factory=list, init=False)
    """
    The column in the world's state of every degree of freedom the trial recorded.
    """

    floating_bodies: set[str] = field(default_factory=set, init=False)
    """
    The full names of the bodies floating freely in :attr:`world`.
    """

    _attachments: dict[str, list[BodyAttachment]] = field(
        default_factory=dict, init=False
    )
    """
    The recorded attachments of every floating body, in order of time.
    """

    _entities: dict[str, KinematicStructureEntity] = field(
        default_factory=dict, init=False
    )
    """
    The world's bodies and frames, by their full names.
    """

    @classmethod
    def floating_body_names(cls, *, world: World, trial: RecordedTrial) -> set[str]:
        """
        :return: The full names of the bodies the trial fixed to another parent, or at
            another pose, than the world does.
        """
        fixed = {
            str(connection.child.name): connection
            for connection in world.connections
            if type(connection) is FixedConnection
        }
        return {
            attachment.body_name
            for attachment in trial.attachments
            if attachment.body_name in fixed
            and not cls._matches(
                world=world,
                attachment=attachment,
                connection=fixed[attachment.body_name],
            )
        }

    @classmethod
    def in_world(cls, *, world: World, floating_body_names: set[str]) -> Self:
        """
        :param world: A world of the bodies of the trials to show, which is changed.
        :param floating_body_names: The bodies to let float, see
            :meth:`floating_body_names`.
        :return: A replay in the world, showing no trial yet.
        """
        replay = cls(world=world, trial=None)
        entities = replay._entities_by_name()
        with world.modify_world():
            for name in floating_body_names:
                body = entities[name]
                world.remove_connection(connection=body.parent_connection)
                world.add_connection(
                    connection=Connection6DoF.create_with_dofs(
                        parent=world.root, child=body, world=world
                    )
                )
        # Read after the modification, which may bind the entities anew.
        replay._entities = replay._entities_by_name()
        replay.floating_bodies = set(floating_body_names)
        return replay

    def _entities_by_name(self) -> dict[str, KinematicStructureEntity]:
        """
        :return: The world's bodies and frames, by their full names.
        """
        return {
            str(entity.name): entity
            for entity in self.world.kinematic_structure_entities
        }

    def show_trial(self, *, trial: RecordedTrial) -> None:
        """
        Show the trial from now on, at its start.

        :param trial: A trial whose floating bodies are those of this replay.
        """
        self.trial = trial
        degrees_of_freedom = {
            str(dof.name): dof for dof in self.world.degrees_of_freedom
        }
        self._columns = self.world.state.column_indices(
            dofs=[degrees_of_freedom[name] for name in trial.degree_of_freedom_names]
        )
        self._attachments = {name: [] for name in self.floating_bodies}
        for attachment in trial.attachments:
            if attachment.body_name in self._attachments:
                self._attachments[attachment.body_name].append(attachment)
        self.show(sample_index=0)

    def show(self, *, sample_index: int) -> None:
        """
        Put the world into the state the trial recorded in the sample.
        """
        sample = self.trial.samples[sample_index]
        self.world.state.positions[self._columns] = sample.positions
        self.world.notify_state_change()
        placed: set[str] = set()
        for name in self.floating_bodies:
            self._place(name=name, time=sample.time, placed=placed)

    def sample_index_at(self, *, time: float) -> int:
        """
        :return: The index of the last sample recorded at or before the time.
        """
        times = [sample.time for sample in self.trial.samples]
        return max(0, bisect_right(times, time) - 1)

    def _place(self, *, name: str, time: float, placed: set[str]) -> None:
        """
        Put the floating body where its attachment at the time places it, after its
        parent if that floats as well.
        """
        if name in placed:
            return
        attachments = self._attachments[name]
        times = [attachment.time for attachment in attachments]
        attachment = attachments[max(0, bisect_right(times, time) - 1)]
        if attachment.parent_name in self.floating_bodies:
            self._place(name=attachment.parent_name, time=time, placed=placed)
        root_T_parent = self.world.compute_forward_kinematics_np(
            root=self.world.root, tip=self._entities[attachment.parent_name]
        )
        # Looked up now, since a mirror of the world may have replaced the connection.
        self._entities[
            name
        ].parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
            data=root_T_parent @ np.array(attachment.parent_T_body).reshape(4, 4),
            reference_frame=self.world.root,
        )
        placed.add(name)

    @staticmethod
    def _matches(
        *, world: World, attachment: BodyAttachment, connection: FixedConnection
    ) -> bool:
        """
        :return: Whether the attachment fixes its body as the connection of the world
            does.
        """
        return str(connection.parent.name) == attachment.parent_name and np.allclose(
            world.compute_forward_kinematics_np(
                root=connection.parent, tip=connection.child
            ).flatten(),
            attachment.parent_T_body,
            atol=1e-6,
        )
