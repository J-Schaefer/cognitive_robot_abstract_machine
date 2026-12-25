"""
What a trial leaves behind for review, and the executor extension recording it: the
timeline of every motion plan, the world's degrees of freedom over time and the bodies
fixed to another body.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from cramph.orm.model import NodeStatesAtTick
from cramph.statechart import Statechart
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection

# %% the recorded trial


@dataclass(kw_only=True)
class TrialAttribute:
    """
    A named property of a trial, such as its seed or a setting it ran with, shown next
    to it when it is reviewed.
    """

    name: str
    """
    What the property is.
    """

    value: str
    """
    The property's value, as text.
    """


@dataclass(kw_only=True)
class RecordedPlanNode:
    """
    A node of a recorded motion plan.
    """

    index: int
    """
    The node's index in its statechart, which orders the values of
    :class:`~cramph.orm.model.NodeStatesAtTick`.
    """

    name: str
    """
    The node's name.
    """

    type_name: str
    """
    The name of the node's class.
    """

    parent_index: int | None
    """
    The index of the composite node the node is a child of, ``None`` for a top level
    node.
    """


@dataclass(kw_only=True)
class RecordedPlan:
    """
    The timeline of one motion plan of a trial: its nodes and their states at every tick
    they changed at.
    """

    name: str
    """
    The name of the plan, such as the stage of the trial it performed.
    """

    start_time: float
    """
    When the plan started, in seconds since the trial started.
    """

    tick_duration: float
    """
    How many seconds one tick stands for.
    """

    end_tick: int
    """
    The number of ticks the plan ran for.
    """

    nodes: list[RecordedPlanNode]
    """
    The plan's nodes, in index order, including those it took while it ran.
    """

    states: list[NodeStatesAtTick]
    """
    The states of the nodes at every tick they changed at; a node that joined later is
    missing from the values recorded before.
    """

    @property
    def end_time(self) -> float:
        """
        :return: When the plan ended, in seconds since the trial started.
        """
        return self.start_time + self.end_tick * self.tick_duration


@dataclass(kw_only=True)
class WorldSample:
    """
    The positions of the world's degrees of freedom at one moment of a trial.
    """

    time: float
    """
    Seconds since the trial started.
    """

    positions: list[float]
    """
    The position of every degree of freedom, in the order of
    :attr:`RecordedTrial.degree_of_freedom_names`.
    """


@dataclass(kw_only=True)
class BodyAttachment:
    """
    A body fixed to a parent at a pose, from a moment of a trial on.
    """

    time: float
    """
    Seconds since the trial started.
    """

    body_name: str
    """
    The full name of the body.
    """

    parent_name: str
    """
    The full name of the body the body is fixed to.
    """

    parent_T_body: list[float]
    """
    The pose of the body relative to its parent, as the 16 entries of a homogeneous
    transformation matrix, row by row.
    """


@dataclass(kw_only=True)
class RecordedTrial:
    """
    Everything recorded of one trial of a run.
    """

    number: int
    """
    The number of the trial in its run.
    """

    failure: str | None
    """
    The type and message of the error the trial ended with, ``None`` if it completed.
    """

    attributes: list[TrialAttribute]
    """
    Properties of the trial, such as its seed and settings.
    """

    plans: list[RecordedPlan]
    """
    The motion plans the trial performed, in order.
    """

    degree_of_freedom_names: list[str]
    """
    The full names of the world's degrees of freedom the samples give positions of.
    """

    samples: list[WorldSample]
    """
    The positions of the degrees of freedom over the trial, in order of time.
    """

    attachments: list[BodyAttachment]
    """
    The fixed connections the trial started with, and every one that changed later, in
    order of time.
    """

    ticks_per_sample: int
    """
    How many ticks apart :attr:`samples` were recorded, besides the first and last tick
    of every plan.
    """

    duration: float
    """
    How many seconds of simulated time the trial took.
    """


# %% recording


@dataclass(kw_only=True)
class TrialRecorder(TickingExecutorExtension):
    """
    Records a trial over every executor it extends, one after another, each running one
    motion plan: the plan's timeline, the world's degrees of freedom every
    :attr:`ticks_per_sample` ticks and the fixed connections whenever they change.
    """

    ticks_per_sample: int = 5
    """
    How many ticks apart the degrees of freedom are recorded; the first and last tick of
    every plan are recorded as well.
    """

    plans: list[RecordedPlan] = field(default_factory=list)
    """
    The timelines of the plans that ended.
    """

    samples: list[WorldSample] = field(default_factory=list)
    """
    The recorded positions of the degrees of freedom.
    """

    attachments: list[BodyAttachment] = field(default_factory=list)
    """
    The fixed connections the trial started with, and every one that changed later.
    """

    degree_of_freedom_names: list[str] = field(default_factory=list)
    """
    The full names of the degrees of freedom the samples give positions of, fixed when
    the first plan starts.
    """

    _plan_name: str = field(default="", init=False)
    """
    The name of the plan the next executor runs.
    """

    _plan_start_time: float = field(default=0.0, init=False)
    """
    When the plan the current executor runs started, in seconds since the trial started.
    """

    _columns: list[int] = field(default_factory=list, init=False)
    """
    The columns of the recorded degrees of freedom in the world's state.
    """

    _current_attachments: dict[str, BodyAttachment] = field(
        default_factory=dict, init=False
    )
    """
    The fixed connection of every body fixed to a parent, by the body's full name.
    """

    _world_model_version: int | None = field(default=None, init=False)
    """
    The version of the world model the fixed connections were last read at.
    """

    def begin_plan(self, *, name: str) -> None:
        """
        Name the plan the next executor runs.

        :param name: The name of the plan, such as the stage of the trial it performs.
        """
        self._plan_name = name

    def after_compile(self, *, executor: StatechartExecutor) -> None:
        """
        Record the state the plan starts in, and at the first plan of a trial which
        degrees of freedom are recorded.
        """
        world = executor.context.world
        if not self.degree_of_freedom_names:
            degrees_of_freedom = list(world.degrees_of_freedom)
            self.degree_of_freedom_names = [str(dof.name) for dof in degrees_of_freedom]
            self._columns = world.state.column_indices(dofs=degrees_of_freedom)
        self._record_changed_attachments(world=world, time=self._plan_start_time)
        self._record_sample(world=world, time=self._plan_start_time)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`after_compile` in only recording the fixed connections the
        changed kinematic structure brought.
        """
        self._record_changed_attachments(
            world=executor.context.world, time=self._time_of(executor=executor)
        )

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        world = executor.context.world
        time = self._time_of(executor=executor)
        self._record_changed_attachments(world=world, time=time)
        if executor.tick_count % self.ticks_per_sample == 0:
            self._record_sample(world=world, time=time)

    def after_run(self, *, executor: StatechartExecutor) -> None:
        time = self._time_of(executor=executor)
        if not self.samples or self.samples[-1].time < time:
            self._record_sample(world=executor.context.world, time=time)
        self.plans.append(
            self._plan_of(
                statechart=executor.statechart,
                tick_duration=executor.context.require_tick_duration(),
                end_tick=executor.tick_count,
            )
        )
        self._plan_start_time = time

    def recorded_trial(
        self, *, number: int, failure: str | None, attributes: list[TrialAttribute]
    ) -> RecordedTrial:
        """
        :param number: The number of the trial in its run.
        :param failure: The type and message of the error the trial ended with, ``None``
            if it completed.
        :param attributes: Properties of the trial, such as its seed and settings.
        :return: The trial as recorded so far.
        """
        return RecordedTrial(
            number=number,
            failure=failure,
            attributes=attributes,
            plans=self.plans,
            degree_of_freedom_names=self.degree_of_freedom_names,
            samples=self.samples,
            attachments=self.attachments,
            ticks_per_sample=self.ticks_per_sample,
            duration=self._plan_start_time,
        )

    def _time_of(self, *, executor: StatechartExecutor) -> float:
        """
        :return: Seconds since the trial started, at the executor's current tick.
        """
        return self._plan_start_time + executor.time

    def _record_sample(self, *, world: World, time: float) -> None:
        """
        Record the positions of the degrees of freedom at the time.
        """
        self.samples.append(
            WorldSample(
                time=time, positions=world.state.positions[self._columns].tolist()
            )
        )

    def _record_changed_attachments(self, *, world: World, time: float) -> None:
        """
        Record every fixed connection that differs from the one last recorded for its
        body, if the world model changed since they were last read.
        """
        version = world.get_world_model_manager().version
        if version == self._world_model_version:
            return
        self._world_model_version = version
        for connection in world.connections:
            if type(connection) is not FixedConnection:
                continue
            attachment = BodyAttachment(
                time=time,
                body_name=str(connection.child.name),
                parent_name=str(connection.parent.name),
                parent_T_body=world.compute_forward_kinematics_np(
                    root=connection.parent, tip=connection.child
                )
                .flatten()
                .tolist(),
            )
            previous = self._current_attachments.get(attachment.body_name)
            if previous is not None and (
                previous.parent_name == attachment.parent_name
                and np.allclose(previous.parent_T_body, attachment.parent_T_body)
            ):
                continue
            self._current_attachments[attachment.body_name] = attachment
            self.attachments.append(attachment)

    def _plan_of(
        self, *, statechart: Statechart, tick_duration: float, end_tick: int
    ) -> RecordedPlan:
        """
        :return: The timeline of the statechart, which ran the plan that just ended.
        """
        return RecordedPlan(
            name=self._plan_name,
            start_time=self._plan_start_time,
            tick_duration=tick_duration,
            end_tick=end_tick,
            nodes=[
                RecordedPlanNode(
                    index=node.index,
                    name=node.name,
                    type_name=type(node).__name__,
                    parent_index=(
                        None if node.parent_node is None else node.parent_node.index
                    ),
                )
                for node in statechart.nodes
            ],
            # The error is kept as text in RecordedTrial.failure, since not every
            # exception can be stored.
            states=[
                NodeStatesAtTick(
                    tick_count=item.tick_count,
                    time=item.time,
                    life_cycle_values=item.life_cycle_state.data.tolist(),
                    observation_values=item.observation_state.data.tolist(),
                    cancelling_node_index=(
                        None if item.cancelled_by is None else item.cancelled_by.index
                    ),
                )
                for item in statechart.state_history.items
            ],
        )


# %% the run and its environment


@dataclass(kw_only=True)
class RecordedRun:
    """
    A run of an experiment, whose trials are recorded in the same database.
    """

    name: str
    """
    The name of the run.
    """

    command_line: str
    """
    The command line that started the run.
    """

    commit: str
    """
    The commit of the code the run ran with, as ``git describe`` names it.
    """

    environment_database: str
    """
    The database holding the world the trials ran in, relative to the directory of the
    run's database.
    """

    environment_name: str
    """
    The name of the environment in :attr:`environment_database`.
    """


@dataclass(kw_only=True)
class RecordedEnvironment:
    """
    A world the trials of one or more runs started from, stored once with its meshes;
    each trial records how its own world differs, see :class:`BodyAttachment`.
    """

    name: str
    """
    A name identifying the world by its bodies and their shapes.
    """

    world: World
    """
    The world.
    """
