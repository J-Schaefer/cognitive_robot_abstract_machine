"""
The plot of the joint positions of a recorded trial, whose lines can be shown or hidden.
"""

from __future__ import annotations

import pytest
from experiments.trial_review.joint_positions import JointPositionPlot
from experiments.trial_review.recording import RecordedTrial
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from semantic_digital_twin.robots.daisy import DAiSy

from .conftest import RecordedDaisyTrial

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% fixtures


@pytest.fixture()
def trial(recorded_daisy_trial: RecordedDaisyTrial) -> RecordedTrial:
    """
    The recorded trial.
    """
    return recorded_daisy_trial.trial


@pytest.fixture()
def plot(application: QApplication, trial: RecordedTrial) -> JointPositionPlot:
    """
    The plot, showing the trial.
    """
    joint_positions = JointPositionPlot()
    joint_positions.show_trial(trial=trial)
    return joint_positions


def _shown_names(plot: JointPositionPlot) -> list[str]:
    """
    :return: The names of the degrees of freedom whose lines are visible.
    """
    return [name for name, line in plot._lines.items() if line.get_visible()]


def _checked_names(plot: JointPositionPlot) -> list[str]:
    """
    :return: The names of the degrees of freedom checked in the list.
    """
    items = [plot.joint_list.item(row) for row in range(plot.joint_list.count())]
    return [item.text() for item in items if item.checkState() == Qt.Checked]


# %% drawing


def test_every_degree_of_freedom_is_drawn_with_its_positions(
    plot: JointPositionPlot, trial: RecordedTrial
):
    names = trial.degree_of_freedom_names

    assert list(plot._lines) == names
    assert _checked_names(plot) == names
    for index, name in enumerate(names):
        line = plot._lines[name]
        assert list(line.get_xdata()) == [sample.time for sample in trial.samples]
        assert list(line.get_ydata()) == [
            sample.positions[index] for sample in trial.samples
        ]


# %% showing and hiding


def test_unchecking_a_joint_hides_its_line(
    plot: JointPositionPlot, trial: RecordedTrial
):
    hidden = trial.degree_of_freedom_names[0]

    plot.joint_list.item(0).setCheckState(Qt.Unchecked)

    assert _shown_names(plot) == trial.degree_of_freedom_names[1:]
    assert hidden not in _checked_names(plot)


def test_hide_all_and_show_all(plot: JointPositionPlot, trial: RecordedTrial):
    plot.hide_all_button.click()
    after_hiding = (_shown_names(plot), _checked_names(plot))
    plot.show_all_button.click()

    assert after_hiding == ([], [])
    assert _shown_names(plot) == trial.degree_of_freedom_names
    assert _checked_names(plot) == trial.degree_of_freedom_names


def test_hidden_joints_stay_hidden_in_the_next_trial(
    plot: JointPositionPlot, trial: RecordedTrial
):
    plot.joint_list.item(0).setCheckState(Qt.Unchecked)

    plot.show_trial(trial=trial)

    assert _shown_names(plot) == trial.degree_of_freedom_names[1:]
    assert _checked_names(plot) == trial.degree_of_freedom_names[1:]
