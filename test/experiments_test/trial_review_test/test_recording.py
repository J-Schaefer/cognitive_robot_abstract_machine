"""
Recording a trial over its plans, storing it with its run and environment, replaying it
and drawing its timeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cramph.data_types import LifeCycleValue
from cramph.orm.model import NodeStatesAtTick
from experiments.trial_review.database import EnvironmentDatabase, RunDatabase
from experiments.trial_review.recording import (
    RecordedPlan,
    RecordedPlanNode,
    RecordedRun,
)
from experiments.trial_review.replay import TrialReplay
from experiments.trial_review.timeline import TimelineRow
from semantic_digital_twin.robots.daisy import DAiSy

from .conftest import RecordedDaisyTrial

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% recording


def test_samples_are_recorded_every_few_ticks_and_at_the_end_of_every_plan(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    trial = recorded_daisy_trial.trial
    tick_duration = trial.plans[0].tick_duration
    times = [sample.time for sample in trial.samples]
    sample_period = trial.ticks_per_sample * tick_duration

    assert times == sorted(times)
    assert trial.duration == pytest.approx(trial.plans[-1].end_time)
    assert times[-1] == pytest.approx(trial.duration)
    for plan in trial.plans:
        plan_times = [
            time - plan.start_time
            for time in times
            if plan.start_time < time < plan.end_time
        ]
        assert plan_times
        for time in plan_times:
            assert time / sample_period == pytest.approx(round(time / sample_period))


def test_last_sample_holds_the_final_positions(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    world = recorded_daisy_trial.world
    trial = recorded_daisy_trial.trial
    positions = {
        str(dof.name): world.state[dof.id].position for dof in world.degrees_of_freedom
    }

    assert trial.samples[-1].positions == pytest.approx(
        [positions[name] for name in trial.degree_of_freedom_names]
    )


def test_every_plan_is_recorded_with_its_nodes_and_history(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    trial = recorded_daisy_trial.trial

    assert [plan.name for plan in trial.plans] == ["there", "back"]
    assert trial.plans[1].start_time == pytest.approx(trial.plans[0].end_time)
    for plan in trial.plans:
        assert [node.index for node in plan.nodes] == list(range(len(plan.nodes)))
        assert "JointPositionList" in [node.type_name for node in plan.nodes]
        assert plan.states[-1].tick_count <= plan.end_tick


def test_a_body_fixed_to_another_parent_is_recorded_when_its_plan_starts(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    trial = recorded_daisy_trial.trial
    box_name = str(recorded_daisy_trial.box.name)
    box_attachments = [a for a in trial.attachments if a.body_name == box_name]
    world = recorded_daisy_trial.world
    tool_frame = recorded_daisy_trial.box.parent_connection.parent

    assert [(a.time, a.parent_name) for a in box_attachments] == [
        (0.0, str(world.root.name)),
        (pytest.approx(trial.plans[1].start_time), str(tool_frame.name)),
    ]


# %% databases


def test_trial_survives_its_run_database(
    recorded_daisy_trial: RecordedDaisyTrial, tmp_path: Path
):
    database = RunDatabase(path=tmp_path / "trials.sqlite")
    run = RecordedRun(
        name="run",
        command_line="experiment --run",
        commit="abc",
        environment_database="../environments.sqlite",
        environment_name="environment",
    )
    trial = recorded_daisy_trial.trial
    database.store(recorded=run)
    database.store(recorded=trial)

    (overview,) = database.trial_overviews()
    read_back = database.trial(number=trial.number)

    assert database.run() == run
    assert (overview.number, overview.failure, overview.duration) == (
        trial.number,
        trial.failure,
        trial.duration,
    )
    assert overview.attributes == trial.attributes
    assert read_back.samples == trial.samples
    assert read_back.attachments == trial.attachments
    assert [plan.nodes for plan in read_back.plans] == [
        plan.nodes for plan in trial.plans
    ]


def test_an_identical_environment_is_stored_once(
    recorded_daisy_trial: RecordedDaisyTrial, tmp_path: Path
):
    from experiments.orm.ormatic_interface import RecordedEnvironmentDAO
    from sqlalchemy import func, select

    database = EnvironmentDatabase(path=tmp_path / "environments.sqlite")
    environment = recorded_daisy_trial.environment

    first = database.store_once(label="daisy", world=environment)
    second = database.store_once(label="daisy", world=environment)
    with database.session() as session:
        stored = session.scalar(
            select(func.count()).select_from(RecordedEnvironmentDAO)
        )

    assert first == second
    assert stored == 1
    assert {str(body.name) for body in database.world(name=first).bodies} == {
        str(body.name) for body in environment.bodies
    }


# %% replay


def test_replay_puts_the_world_into_a_recorded_sample(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    trial = recorded_daisy_trial.trial
    environment = recorded_daisy_trial.environment
    box_name = str(recorded_daisy_trial.box.name)
    floating = TrialReplay.floating_body_names(world=environment, trial=trial)
    replay = TrialReplay.in_world(world=environment, floating_body_names=floating)
    replay.show_trial(trial=trial)
    sample_index = len(trial.samples) - 1

    replay.show(sample_index=sample_index)

    world = recorded_daisy_trial.world
    entities = {str(entity.name): entity for entity in environment.bodies}
    degrees_of_freedom = {str(dof.name): dof for dof in environment.degrees_of_freedom}
    assert floating == {box_name}
    assert [
        environment.state[degrees_of_freedom[name].id].position
        for name in trial.degree_of_freedom_names
    ] == pytest.approx(trial.samples[sample_index].positions)
    assert environment.compute_forward_kinematics_np(
        root=environment.root, tip=entities[box_name]
    ) == pytest.approx(
        world.compute_forward_kinematics_np(
            root=world.root, tip=recorded_daisy_trial.box
        ),
        abs=1e-6,
    )


def test_replay_finds_the_latest_sample_at_or_before_a_time(
    recorded_daisy_trial: RecordedDaisyTrial,
):
    trial = recorded_daisy_trial.trial
    replay = TrialReplay.in_world(
        world=recorded_daisy_trial.environment, floating_body_names=set()
    )
    replay.show_trial(trial=trial)
    between = (trial.samples[2].time + trial.samples[3].time) / 2

    assert replay.sample_index_at(time=between) == 2
    assert replay.sample_index_at(time=-1.0) == 0
    assert replay.sample_index_at(time=trial.duration + 1.0) == len(trial.samples) - 1


# %% timeline


def test_timeline_rows_follow_the_tree_and_leave_out_nodes_that_never_started():
    plan = RecordedPlan(
        name="plan",
        start_time=10.0,
        tick_duration=0.5,
        end_tick=6,
        nodes=[
            RecordedPlanNode(
                index=0, name="root", type_name="Sequence", parent_index=None
            ),
            RecordedPlanNode(index=1, name="never", type_name="Task", parent_index=0),
            RecordedPlanNode(index=2, name="second", type_name="Task", parent_index=0),
            RecordedPlanNode(index=3, name="late", type_name="Task", parent_index=None),
        ],
        states=[
            NodeStatesAtTick(
                tick_count=0,
                time=0.0,
                life_cycle_values=[LifeCycleValue.RUNNING, 0, LifeCycleValue.RUNNING],
                observation_values=[0.0, 0.0, 0.0],
            ),
            NodeStatesAtTick(
                tick_count=4,
                time=2.0,
                life_cycle_values=[
                    LifeCycleValue.RUNNING,
                    0,
                    LifeCycleValue.SUCCEEDED,
                    LifeCycleValue.RUNNING,
                ],
                observation_values=[0.0, 0.0, 1.0, 0.0],
            ),
        ],
    )

    rows = TimelineRow.rows_of(plan=plan)

    assert [row.label for row in rows] == [
        "root (Sequence)",
        "· second (Task)",
        "late (Task)",
    ]
    assert [
        (span.state, span.start, span.end) for span in rows[1].life_cycle_spans
    ] == [(LifeCycleValue.RUNNING, 0, 4), (LifeCycleValue.SUCCEEDED, 4, 6)]
    assert [
        (span.state, span.start, span.end) for span in rows[2].life_cycle_spans
    ] == [(LifeCycleValue.RUNNING, 4, 6)]
    assert np.isclose(rows[0].plan.end_time, 13.0)
