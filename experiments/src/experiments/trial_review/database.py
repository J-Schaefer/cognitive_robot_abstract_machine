"""
The SQLite databases recorded runs are kept in: one per run holding its trials, and one
holding the worlds, with their meshes, that the runs of a series share.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from experiments.trial_review.recording import (
    RecordedEnvironment,
    RecordedRun,
    RecordedTrial,
    TrialAttribute,
)
from krrood.adapters.json_serializer import to_json
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.utils import create_engine
from semantic_digital_twin.world import World
from sqlalchemy import select
from sqlalchemy.orm import Session, noload
from typing_extensions import Any

# %% files


class DatabaseFileName(StrEnum):
    """
    The names the databases of a run and of its series are given.
    """

    TRIALS = "trials.sqlite"
    """
    The database of a run, next to its other output.
    """

    ENVIRONMENTS = "environments.sqlite"
    """
    The database of the worlds the runs of a series share, in the directory of the
    series.
    """


@dataclass(kw_only=True)
class ReviewDatabase:
    """
    An SQLite file holding recorded objects, which several processes may write to.
    """

    path: Path
    """
    The file of the database.
    """

    busy_timeout: float = 600.0
    """
    Seconds a write waits for another process writing at the same time.
    """

    def session(self) -> Session:
        """
        :return: A new session on the database, whose tables are created if missing.
        """
        from experiments.orm.ormatic_interface import Base

        self.path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            f"sqlite:///{self.path}", connect_args={"timeout": self.busy_timeout}
        )
        Base.metadata.create_all(bind=engine)
        return Session(engine)

    def store(self, *, recorded: Any) -> None:
        """
        :param recorded: The object to store, with every object it references.
        """
        with self.session() as session:
            session.add(to_data_access_object(source_object=recorded))
            session.commit()


# %% a run


@dataclass(kw_only=True)
class TrialOverview:
    """
    What a list of trials shows of each, read without the trial's recording.
    """

    number: int
    """
    See :attr:`RecordedTrial.number`.
    """

    failure: str | None
    """
    See :attr:`RecordedTrial.failure`.
    """

    duration: float
    """
    See :attr:`RecordedTrial.duration`.
    """

    attributes: list[TrialAttribute]
    """
    See :attr:`RecordedTrial.attributes`.
    """


@dataclass(kw_only=True)
class RunDatabase(ReviewDatabase):
    """
    The database of one run: its :class:`RecordedRun` and its trials.
    """

    def run(self) -> RecordedRun:
        """
        :return: The run the database records.
        """
        from experiments.orm.ormatic_interface import RecordedRunDAO

        with self.session() as session:
            return (
                session.scalars(select(RecordedRunDAO)).one().from_data_access_object()
            )

    def trial_overviews(self) -> list[TrialOverview]:
        """
        :return: An overview of every trial, ordered by number.
        """
        from experiments.orm.ormatic_interface import RecordedTrialDAO

        query = (
            select(RecordedTrialDAO)
            .options(
                noload(RecordedTrialDAO.plans),
                noload(RecordedTrialDAO.samples),
                noload(RecordedTrialDAO.attachments),
            )
            .order_by(RecordedTrialDAO.number)
        )
        with self.session() as session:
            return [
                TrialOverview(
                    number=trial.number,
                    failure=trial.failure,
                    duration=trial.duration,
                    attributes=[
                        TrialAttribute(
                            name=association.target.name,
                            value=association.target.value,
                        )
                        for association in trial.attributes
                    ],
                )
                for trial in session.scalars(query)
            ]

    def trial(self, *, number: int) -> RecordedTrial:
        """
        :param number: The number of the trial.
        :return: The trial with its whole recording.
        """
        from experiments.orm.ormatic_interface import RecordedTrialDAO

        with self.session() as session:
            return (
                session.scalars(
                    select(RecordedTrialDAO).where(RecordedTrialDAO.number == number)
                )
                .one()
                .from_data_access_object()
            )


# %% the environments of a series


@dataclass(kw_only=True)
class EnvironmentDatabase(ReviewDatabase):
    """
    The database of the worlds the runs of a series start from, each stored once.
    """

    def store_once(self, *, label: str, world: World) -> str:
        """
        Store the world unless an identical one is stored already.

        :param label: What the world shows, the start of its name.
        :param world: The world.
        :return: The name the world is stored under.
        """
        from experiments.orm.ormatic_interface import RecordedEnvironmentDAO

        name = f"{label}-{self._fingerprint(world)}"
        with self.session() as session:
            stored = session.scalars(
                select(RecordedEnvironmentDAO.name).where(
                    RecordedEnvironmentDAO.name == name
                )
            ).first()
        if stored is None:
            self.store(recorded=RecordedEnvironment(name=name, world=world))
        return name

    def world(self, *, name: str) -> World:
        """
        :param name: The name the world is stored under.
        :return: The world.
        """
        from experiments.orm.ormatic_interface import RecordedEnvironmentDAO

        with self.session() as session:
            return (
                session.scalars(
                    select(RecordedEnvironmentDAO).where(
                        RecordedEnvironmentDAO.name == name
                    )
                )
                .one()
                .from_data_access_object()
                .world
            )

    @classmethod
    def _fingerprint(cls, world: World) -> str:
        """
        :return: A digest of the world's bodies, their shapes and how they are
            connected, which is the same for two worlds built the same way.
        """
        digest = hashlib.sha256()
        for body in sorted(world.bodies, key=lambda body: str(body.name)):
            digest.update(str(body.name).encode())
            for shape in [*body.visual.shapes, *body.collision.shapes]:
                digest.update(
                    json.dumps(
                        cls._without_identifiers(to_json(shape)),
                        sort_keys=True,
                        default=str,
                    ).encode()
                )
        for connection in sorted(world.connections, key=lambda c: str(c.name)):
            digest.update(
                f"{connection.name}:{connection.parent.name}>{connection.child.name}".encode()
            )
            digest.update(
                world.compute_forward_kinematics_np(
                    root=connection.parent, tip=connection.child
                )
                .round(9)
                .tobytes()
            )
        return digest.hexdigest()[:16]

    @classmethod
    def _without_identifiers(cls, data: Any) -> Any:
        """
        :return: The JSON data without the UUIDs, which differ every time a world is
            built.
        """
        if isinstance(data, dict):
            if data.get("__json_type__") == "uuid.UUID":
                return None
            return {key: cls._without_identifiers(value) for key, value in data.items()}
        if isinstance(data, list):
            return [cls._without_identifiers(value) for value in data]
        return data
