"""
A plot of the positions of the degrees of freedom a recorded trial sampled, each of
which can be shown or hidden.
"""

from __future__ import annotations

import numpy as np
from experiments.trial_review.recording import RecordedTrial
from experiments.trial_review.time_chart import TimeChart
from krrood.patterns.called_positionally import called_positionally
from matplotlib import colormaps
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.lines import Line2D
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# %% the plot


class JointPositionPlot(TimeChart):
    """
    The position of every degree of freedom over the trial, one line each, next to a
    list that shows or hides each line.
    """

    color_map_name: str = "tab20"
    """
    The colormap the lines are colored from, repeating once its colors run out.
    """

    def __init__(self):
        super().__init__()
        self.figure.set_layout_engine("constrained")
        self._lines: dict[str, Line2D] = {}
        """
        The line of every degree of freedom of the trial drawn, by its full name.
        """
        self._hidden_names: set[str] = set()
        """
        The full names of the degrees of freedom hidden, kept when another trial is
        drawn.
        """
        self.joint_list = QListWidget()
        """
        The degrees of freedom, each checked while its line is shown.
        """
        self.joint_list.itemChanged.connect(self._toggle_joint)
        self.show_all_button = QPushButton("Show all")
        """
        Shows every line.
        """
        self.show_all_button.clicked.connect(lambda: self.set_all_shown(shown=True))
        self.hide_all_button = QPushButton("Hide all")
        """
        Hides every line.
        """
        self.hide_all_button.clicked.connect(lambda: self.set_all_shown(shown=False))
        self._lay_out()

    def show_trial(self, *, trial: RecordedTrial) -> None:
        """
        Draw the positions the trial sampled.
        """
        axis = self._new_axis()
        times = [sample.time for sample in trial.samples]
        positions = np.array([sample.positions for sample in trial.samples]).reshape(
            len(times), len(trial.degree_of_freedom_names)
        )
        colors = colormaps[self.color_map_name]
        self._lines = {
            name: axis.plot(
                times,
                positions[:, index],
                linewidth=1.0,
                color=colors(index % colors.N),
            )[0]
            for index, name in enumerate(trial.degree_of_freedom_names)
        }
        axis.set_xlim(0.0, max(trial.duration, 1e-3))
        axis.set_xlabel("time [s]")
        axis.set_ylabel("position [rad or m]")
        axis.grid(linewidth=0.3)
        self.joint_list.blockSignals(True)
        self.joint_list.clear()
        for name, line in self._lines.items():
            pixmap = QPixmap(12, 12)
            pixmap.fill(QColor.fromRgbF(*line.get_color()))
            item = QListWidgetItem(QIcon(pixmap), name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(
                Qt.Unchecked if name in self._hidden_names else Qt.Checked
            )
            self.joint_list.addItem(item)
        self.joint_list.blockSignals(False)
        self._update_visibility()

    def set_all_shown(self, *, shown: bool) -> None:
        """
        Show every line if `shown`, hide every line otherwise.
        """
        self._hidden_names = set() if shown else set(self._lines)
        self.joint_list.blockSignals(True)
        for row in range(self.joint_list.count()):
            self.joint_list.item(row).setCheckState(
                Qt.Checked if shown else Qt.Unchecked
            )
        self.joint_list.blockSignals(False)
        self._update_visibility()

    @called_positionally
    def _toggle_joint(self, item: QListWidgetItem) -> None:
        """
        Show or hide the line of the degree of freedom as its item is checked.
        """
        if item.checkState() == Qt.Checked:
            self._hidden_names.discard(item.text())
        else:
            self._hidden_names.add(item.text())
        self._update_visibility()

    def _update_visibility(self) -> None:
        """
        Show the lines not hidden, and fit the vertical axis to them.
        """
        for name, line in self._lines.items():
            line.set_visible(name not in self._hidden_names)
        axis = self.figure.axes[0]
        axis.relim(visible_only=True)
        axis.autoscale_view(scalex=False)
        self.canvas.draw_idle()

    def _lay_out(self) -> None:
        """
        Put the list with its buttons left of the plot and its toolbar.
        """
        buttons = QHBoxLayout()
        buttons.addWidget(self.show_all_button)
        buttons.addWidget(self.hide_all_button)
        joints = QWidget()
        joints_layout = QVBoxLayout(joints)
        joints_layout.setContentsMargins(0, 0, 0, 0)
        joints_layout.addLayout(buttons)
        joints_layout.addWidget(self.joint_list)
        plot = QWidget()
        plot_layout = QVBoxLayout(plot)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        plot_layout.addWidget(self.canvas)
        splitter = QSplitter()
        splitter.addWidget(joints)
        splitter.addWidget(plot)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
