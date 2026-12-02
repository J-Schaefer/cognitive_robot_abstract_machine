"""
The window reviewing the trials of a recorded run.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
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
def run_database(recorded_daisy_trial: RecordedDaisyTrial, tmp_path: Path) -> Path:
    """
    The database of a run of the recorded trial.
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
    return database.path


@pytest.fixture()
def window(
    application: QApplication, run_database: Path
) -> Iterator[TrialReviewWindow]:
    """
    The window, reviewing a run of the recorded trial.
    """
    review = TrialReviewWindow(run_database)
    yield review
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


def test_the_joint_positions_mark_the_sample_shown(window: TrialReviewWindow):
    window.slider.setValue(5)

    assert window.joint_positions._cursor.get_xdata()[0] == pytest.approx(
        window.trial.samples[5].time
    )


def test_clicking_the_joint_positions_shows_the_sample_at_that_time(
    window: TrialReviewWindow,
):
    window.joint_positions.time_chosen.emit(window.trial.samples[5].time + 1e-3)

    assert window.slider.value() == 5


# %% responsiveness


def _wait_for_image(window: TrialReviewWindow, application: QApplication) -> None:
    """
    Process events until the world view shows no image being rendered.
    """
    deadline = time.monotonic() + 10
    while (
        window.world_view._image_pending is not None
        or window.world_view._render_timer.isActive()
    ) and time.monotonic() < deadline:
        application.processEvents()


def test_the_world_is_rendered_outside_the_window_thread(window: TrialReviewWindow):
    rendering = window.world_view.rendering
    viewpoint = window.world_view.viewpoint

    rendering_thread = rendering._render_thread.submit(threading.get_ident).result()
    image = rendering.render(viewpoint, 320, 240)

    assert rendering_thread != threading.get_ident()
    assert image.shape == (240, 320, 3)


def test_an_image_shows_the_world_when_it_was_asked_for(window: TrialReviewWindow):
    rendering = window.world_view.rendering
    viewpoint = window.world_view.viewpoint
    last = len(window.trial.samples) - 1
    window.replay.show(sample_index=0)
    at_start = rendering.render(viewpoint, 320, 240)
    window.replay.show(sample_index=last)
    at_end = rendering.render(viewpoint, 320, 240)

    window.replay.show(sample_index=0)
    pending = rendering.render_in_background(viewpoint=viewpoint, width=320, height=240)
    window.replay.show(sample_index=last)

    assert not np.array_equal(at_start, at_end)
    assert np.array_equal(pending.result(), at_start)


def test_rendering_again_at_the_same_size_keeps_the_renderer(
    window: TrialReviewWindow,
):
    rendering = window.world_view.rendering
    viewpoint = window.world_view.viewpoint
    rendering.render(viewpoint, 320, 240)
    first = rendering._renderer

    rendering.render(viewpoint.orbited(10.0, 0.0), 320, 240)
    same_size = rendering._renderer
    rendering.render(viewpoint, 160, 120)

    assert same_size is first
    assert (rendering._renderer.width, rendering._renderer.height) == (160, 120)


def test_moving_through_the_trial_renders_before_it_stops(
    window: TrialReviewWindow, application: QApplication
):
    _wait_for_image(window, application)
    rendered = []
    window.world_view.image_rendered.connect(rendered.append)
    interval = window.world_view._render_timer.interval() / 1000

    deadline = time.monotonic() + 20 * interval
    sample_index = 0
    while time.monotonic() < deadline:
        sample_index = (sample_index + 1) % len(window.trial.samples)
        window.slider.setValue(sample_index)
        application.processEvents()
        time.sleep(interval / 3)

    assert len(rendered) > 0


def test_moving_the_cursor_does_not_redraw_the_timeline(
    window: TrialReviewWindow, application: QApplication
):
    timeline = window.timeline
    timeline.canvas.draw()
    application.processEvents()
    redraws = []
    timeline.canvas.mpl_connect("draw_event", redraws.append)

    timeline.mark_time(time=window.trial.duration / 2)
    application.processEvents()

    assert redraws == []
    assert timeline._cursor.get_xdata()[0] == window.trial.duration / 2


# %% ending


def test_ctrl_c_ends_the_review(
    application: QApplication, run_database: Path, monkeypatch: pytest.MonkeyPatch
):
    handlers = []
    monkeypatch.setattr(
        QApplication,
        "exec",
        lambda self: handlers.append(signal.getsignal(signal.SIGINT)) or 0,
    )
    previous = signal.getsignal(signal.SIGINT)
    try:
        TrialReviewWindow.run_until_closed(run_database)
    finally:
        signal.signal(signal.SIGINT, previous)

    assert handlers == [signal.SIG_DFL]


def test_closing_the_window_ends_the_review(
    window: TrialReviewWindow, monkeypatch: pytest.MonkeyPatch
):
    quits = []
    monkeypatch.setattr(QApplication, "quit", lambda: quits.append(True))
    rendering = window.world_view.rendering

    window.close()

    assert quits == [True]
    with pytest.raises(RuntimeError):
        rendering.render_in_background(
            viewpoint=window.world_view.viewpoint, width=320, height=240
        )
