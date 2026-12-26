"""
A window reviewing the trials of a recorded run: a table of the trials, the timeline of
the motion plans of the trial chosen and the positions of its joints, and its world
replayed at any moment.
"""

from __future__ import annotations

import re
import signal
import sys
from enum import IntEnum
from pathlib import Path

from experiments.trial_review.database import (
    EnvironmentDatabase,
    RunDatabase,
    TrialOverview,
)
from experiments.trial_review.joint_positions import JointPositionPlot
from experiments.trial_review.recording import RecordedTrial
from experiments.trial_review.replay import TrialReplay
from experiments.trial_review.timeline import PlanTimeline
from experiments.trial_review.world_view import WorldRendering, WorldView
from krrood.patterns.called_positionally import called_positionally
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    QTimer,
)
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from semantic_digital_twin.adapters.package_resolver import RelocatedShareFileResolver
from semantic_digital_twin.world_description.mesh_file_storage import MeshFileSources

# %% table of the trials


class TrialColumn(IntEnum):
    """
    The columns every table of trials starts with, followed by one per attribute.
    """

    NUMBER = 0
    OUTCOME = 1
    DURATION = 2
    FAILURE = 3

    @property
    def header(self) -> str:
        """
        :return: The title of the column.
        """
        match self:
            case TrialColumn.NUMBER:
                return "Trial"
            case TrialColumn.OUTCOME:
                return "Outcome"
            case TrialColumn.DURATION:
                return "Duration [s]"
            case TrialColumn.FAILURE:
                return "Failure"


class TrialTable(QAbstractTableModel):
    """
    The trials of a run, one per row, with their attributes as further columns.
    """

    def __init__(self, overviews: list[TrialOverview]):
        super().__init__()
        self.overviews = overviews
        """
        The trials, one per row.
        """
        self.attribute_names = list(
            dict.fromkeys(
                attribute.name
                for overview in overviews
                for attribute in overview.attributes
            )
        )
        """
        The names of the attributes of any trial, one column each.
        """

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return len(self.overviews)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return len(TrialColumn) + len(self.attribute_names)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole
    ) -> str | None:
        if role != Qt.DisplayRole or orientation != Qt.Horizontal:
            return None
        if section < len(TrialColumn):
            return TrialColumn(section).header
        return self.attribute_names[section - len(TrialColumn)]

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> object:
        if role not in (Qt.DisplayRole, Qt.UserRole, Qt.ToolTipRole):
            return None
        overview = self.overviews[index.row()]
        value = self._value(overview=overview, column=index.column())
        if role == Qt.UserRole:
            return value
        if index.column() == TrialColumn.DURATION:
            return f"{value:.2f}"
        return str(self._text(overview=overview, column=index.column()))

    def _value(self, *, overview: TrialOverview, column: int) -> object:
        """
        :return: What the trial shows in the column, as a number where it is one, so
            the column sorts by it.
        """
        text = self._text(overview=overview, column=column)
        if isinstance(text, str) and re.fullmatch(r"-?\d+(\.\d+)?", text):
            return float(text)
        return text

    def _text(self, *, overview: TrialOverview, column: int) -> object:
        """
        :return: What the trial shows in the column, as it was recorded.
        """
        if column >= len(TrialColumn):
            name = self.attribute_names[column - len(TrialColumn)]
            return next(
                (
                    attribute.value
                    for attribute in overview.attributes
                    if attribute.name == name
                ),
                "",
            )
        match TrialColumn(column):
            case TrialColumn.NUMBER:
                return overview.number
            case TrialColumn.OUTCOME:
                return "completed" if overview.failure is None else "failed"
            case TrialColumn.DURATION:
                return overview.duration
            case TrialColumn.FAILURE:
                return (overview.failure or "").split(":")[0]


# %% the window


class TrialReviewWindow(QMainWindow):
    """
    Lists the trials of a run's database; the trial chosen shows the timeline of its
    plans, the positions of its joints and its world, which a slider, playing and
    clicking either chart move through.
    """

    play_speeds: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    """
    How many times faster than real time playing may run.
    """

    play_interval_in_milliseconds: int = 40
    """
    How often playing moves on.
    """

    def __init__(self, database: Path):
        """
        Open the databases of the run and show its trials.

        :param database: The database of the run to review.
        """
        super().__init__()
        self.setWindowTitle(f"Trials of {database}")
        self.resize(1700, 950)
        self.run_database = RunDatabase(path=database)
        """
        The database of the run reviewed.
        """
        self.run = self.run_database.run()
        """
        The run reviewed.
        """
        self.environment_database = EnvironmentDatabase(
            path=database.parent / self.run.environment_database
        )
        """
        The database of the world the run's trials started from.
        """
        # Recorded mesh paths are absolute and go stale when a workspace is rebuilt.
        MeshFileSources().use(source=RelocatedShareFileResolver())
        self.environment = self.environment_database.world(
            name=self.run.environment_name
        )
        """
        The world the trials started from, left unchanged to compare trials with.
        """
        self.trial: RecordedTrial | None = None
        """
        The trial shown, ``None`` until one is chosen.
        """
        self.replay: TrialReplay | None = None
        """
        The world the trial is shown in; replaced when a trial lets other bodies float.
        """
        self.table = TrialTable(self.run_database.trial_overviews())
        """
        The trials of the run.
        """
        self.view = self._table_view()
        """
        The view of the table.
        """
        self.world_view = WorldView("Choose a trial to see it.")
        """
        The world of the trial at the moment shown.
        """
        self.timeline = PlanTimeline()
        """
        The timeline of the trial's plans.
        """
        self.timeline.time_chosen.connect(self.show_time)
        self.joint_positions = JointPositionPlot()
        """
        The positions of the trial's degrees of freedom.
        """
        self.joint_positions.time_chosen.connect(self.show_time)
        self.charts = QTabWidget()
        """
        Switches between the timeline and the joint positions.
        """
        self.charts.addTab(self.timeline, "Plans")
        self.charts.addTab(self.joint_positions, "Joint positions")
        self.slider = QSlider(Qt.Horizontal)
        """
        Chooses the sample of the trial shown.
        """
        self.slider.valueChanged.connect(self._show_sample)
        self.time_label = QLabel()
        """
        The time of the moment shown.
        """
        self.sampling_label = QLabel()
        """
        How densely the trial was recorded.
        """
        self.details = QLabel()
        """
        The run and the failure of the trial chosen.
        """
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.play_button = QPushButton("Play")
        """
        Starts and stops playing.
        """
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._toggle_playing)
        self.speed = QComboBox()
        """
        How fast playing runs.
        """
        for speed in self.play_speeds:
            self.speed.addItem(f"{speed:g}x", speed)
        self.speed.setCurrentIndex(self.play_speeds.index(1.0))
        self._play_timer = QTimer(self)
        """
        Moves playing on.
        """
        self._play_timer.setInterval(self.play_interval_in_milliseconds)
        self._play_timer.timeout.connect(self._play_on)
        self.setCentralWidget(self._layout())
        self.details.setText(self._run_description())
        if self.table.rowCount() > 0:
            self.view.selectRow(0)

    @classmethod
    def run_until_closed(cls, database: Path) -> int:
        """
        Open the window and run until it is closed.

        :param database: The database of the run to review.
        :return: The exit code of the application.
        """
        # Qt's event loop never hands control back to Python's handler of Ctrl+C.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        application = QApplication.instance() or QApplication(sys.argv)
        window = cls(database)
        window.show()
        return application.exec()

    def show_trial(self, *, number: int) -> None:
        """
        Show the trial's charts and its world at its start.
        """
        self.statusBar().showMessage(f"Loading trial {number} …")
        QApplication.processEvents()
        trial = self.run_database.trial(number=number)
        floating = TrialReplay.floating_body_names(world=self.environment, trial=trial)
        if self.replay is None or self.replay.floating_bodies != floating:
            self._prepare_replay(floating_body_names=floating)
        self.trial = trial
        self.replay.show_trial(trial=trial)
        self.timeline.show_trial(trial=trial)
        self.joint_positions.show_trial(trial=trial)
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(trial.samples) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        tick_duration = trial.plans[0].tick_duration if trial.plans else 0.0
        self.sampling_label.setText(
            f"{len(trial.samples)} samples, recorded every {trial.ticks_per_sample} "
            f"ticks ({trial.ticks_per_sample * tick_duration:.3f} s) and at the start "
            "and end of every plan; the view shows the latest sample at or before the "
            "time chosen"
        )
        self.details.setText(
            f"{self._run_description()}<br><b>Trial {trial.number}</b>: "
            f"{trial.failure or 'completed'}"
        )
        self._show_sample(0)
        self.statusBar().showMessage(f"Trial {number}", 5000)

    def closeEvent(self, event: QCloseEvent) -> None:
        """
        Stop rendering and end the application, even if other windows, such as dialogs
        of the timeline's toolbar, are still open.
        """
        if self.world_view.rendering is not None:
            self.world_view.rendering.stop()
            self.world_view.rendering = None
        super().closeEvent(event)
        QApplication.quit()

    @called_positionally
    def show_time(self, time: float) -> None:
        """
        Show the latest sample of the trial at or before the time.
        """
        if self.replay is not None and self.trial is not None:
            self.slider.setValue(self.replay.sample_index_at(time=time))

    def _prepare_replay(self, *, floating_body_names: set[str]) -> None:
        """
        Build a new world letting the bodies float, and its rendering.
        """
        self.statusBar().showMessage("Preparing the world …")
        QApplication.processEvents()
        if self.world_view.rendering is not None:
            self.world_view.rendering.stop()
        world = self.environment_database.world(name=self.run.environment_name)
        self.replay = TrialReplay.in_world(
            world=world, floating_body_names=floating_body_names
        )
        self.world_view.rendering = WorldRendering(
            world, _simulation=WorldRendering._paused_simulation(world)
        )
        if self.world_view.viewpoint is None:
            self.world_view.viewpoint = self.world_view.rendering.overview()

    @called_positionally
    def _show_sample(self, sample_index: int) -> None:
        """
        Show the sample in the world and mark its time in the charts.
        """
        if self.trial is None:
            return
        self.replay.show(sample_index=sample_index)
        time = self.trial.samples[sample_index].time
        self.time_label.setText(f"{time:7.2f} s / {self.trial.duration:.2f} s")
        self.timeline.mark_time(time=time)
        self.joint_positions.mark_time(time=time)
        self.world_view.request_render()

    @called_positionally
    def _toggle_playing(self, playing: bool) -> None:
        """
        Start or stop playing the trial.
        """
        self.play_button.setText("Pause" if playing else "Play")
        if playing:
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def _play_on(self) -> None:
        """
        Move on by the time one interval stands for at the chosen speed, and stop at the
        end of the trial.
        """
        if self.trial is None or self.slider.value() >= self.slider.maximum():
            self.play_button.setChecked(False)
            return
        time = self.trial.samples[self.slider.value()].time
        step = self.play_interval_in_milliseconds / 1000 * self.speed.currentData()
        next_index = self.replay.sample_index_at(time=time + step)
        self.slider.setValue(max(next_index, self.slider.value() + 1))

    @called_positionally
    def _show_chosen(self, current: QModelIndex, _: QModelIndex) -> None:
        """
        Show the trial of the row chosen.
        """
        if not current.isValid():
            return
        row = self.view.model().mapToSource(current).row()
        self.show_trial(number=self.table.overviews[row].number)

    def _run_description(self) -> str:
        """
        :return: What the window shows of the run.
        """
        return (
            f"<b>{self.run.name}</b> ({self.table.rowCount()} trials, commit "
            f"{self.run.commit})<br><small>{self.run.command_line}</small>"
        )

    def _table_view(self) -> QTableView:
        """
        :return: The sortable view of the table, showing the trial chosen.
        """
        proxy = QSortFilterProxyModel(self)
        proxy.setSourceModel(self.table)
        proxy.setSortRole(Qt.UserRole)
        view = QTableView()
        view.setModel(proxy)
        view.setSortingEnabled(True)
        view.sortByColumn(TrialColumn.NUMBER, Qt.AscendingOrder)
        view.setSelectionBehavior(QAbstractItemView.SelectRows)
        view.setSelectionMode(QAbstractItemView.SingleSelection)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        view.resizeColumnsToContents()
        view.selectionModel().currentRowChanged.connect(self._show_chosen)
        return view

    def _layout(self) -> QWidget:
        """
        :return: The table and the run's details on the left; the world with its
            controls above the charts on the right.
        """
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.view, stretch=1)
        left_layout.addWidget(self.details)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.speed)
        controls.addWidget(self.slider, stretch=1)
        controls.addWidget(self.time_label)
        whole_scene = QPushButton("Whole scene")
        whole_scene.clicked.connect(self.world_view.reset_viewpoint)
        controls.addWidget(whole_scene)
        world = QWidget()
        world_layout = QVBoxLayout(world)
        world_layout.addWidget(self.world_view, stretch=1)
        world_layout.addLayout(controls)
        world_layout.addWidget(self.sampling_label)

        right = QSplitter(Qt.Vertical)
        right.addWidget(world)
        right.addWidget(self.charts)
        right.setSizes([550, 400])

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([550, 1150])
        return splitter
