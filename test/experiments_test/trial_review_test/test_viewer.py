"""
The window reviewing the trials of a recorded run.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from experiments.trial_review.database import (
    DatabaseFileName,
    EnvironmentDatabase,
    RunDatabase,
)
from experiments.trial_review.recording import RecordedRun
from experiments.trial_review.viewer import TrialReviewWindow
from PySide6.QtWidgets import QApplication
from semantic_digital_twin.robots.daisy import DAiSy

from .conftest import RecordedDaisyTrial

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% fixtures


@pytest.fixture()
def window(
    application: QApplication,
    recorded_daisy_trial: RecordedDaisyTrial,
    tmp_path: Path,
) -> Iterator[TrialReviewWindow]:
    """
    The window, reviewing a run of the recorded trial.
    """
    environment_name = EnvironmentDatabase(
        path=tmp_path / DatabaseFileName.ENVIRONMENTS
    ).store_once(label="daisy", world=recorded_daisy_trial.environment)
    database = RunDatabase(path=tmp_path / "run" / DatabaseFileName.TRIALS)
    database.store(
        recorded=RecordedRun(
            name="run",
            command_line="experiment --run",
            commit="abc",
            environment_database=f"../{DatabaseFileName.ENVIRONMENTS}",
            environment_name=environment_name,
        )
    )
    database.store(recorded=recorded_daisy_trial.trial)
    review = TrialReviewWindow(database.path)
    yield review
    review.world_view.rendering.stop()
    review.close()


# %% reviewing


def test_choosing_a_trial_shows_it_from_its_start(
    window: TrialReviewWindow, application: QApplication
):
    trial = window.trial
    deadline = time.monotonic() + 10
    while window.world_view.pixmap().isNull() and time.monotonic() < deadline:
        application.processEvents()

    assert window.table.rowCount() == 1
    assert trial.number == window.table.overviews[0].number
    assert (
        window.slider.minimum(),
        window.slider.maximum(),
        window.slider.value(),
    ) == (
        0,
        len(trial.samples) - 1,
        0,
    )
    assert not window.world_view.pixmap().isNull()


def test_clicking_the_timeline_shows_the_sample_at_that_time(
    window: TrialReviewWindow,
):
    trial = window.trial
    chosen = trial.samples[5].time + 1e-3

    window.timeline.time_chosen.emit(chosen)

    assert window.slider.value() == 5
    assert window.timeline._cursor.get_xdata()[0] == pytest.approx(
        trial.samples[5].time
    )


def test_playing_moves_through_the_trial_and_stops_at_its_end(
    window: TrialReviewWindow, application: QApplication
):
    window.speed.setCurrentIndex(window.play_speeds.index(10.0))
    window.play_button.setChecked(True)
    deadline = time.monotonic() + 30
    while window.play_button.isChecked() and time.monotonic() < deadline:
        application.processEvents()

    assert window.slider.value() == window.slider.maximum()
    assert not window.play_button.isChecked()
