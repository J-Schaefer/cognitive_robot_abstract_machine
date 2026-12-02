"""
A Gantt chart of the motion plans of a recorded trial: every node that ran, with its
life cycle and observation states over the trial's time.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.plotters.gantt_chart_plotter import StateSpan
from experiments.trial_review.recording import RecordedPlan, RecordedTrial
from krrood.patterns.called_positionally import called_positionally
from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

# %% rows


@dataclass(kw_only=True)
class TimelineRow:
    """
    One row of the chart: a node of a plan with the states it went through.
    """

    label: str
    """
    The node's name and class, after a dot for every level of its depth in the plan.
    """

    life_cycle_spans: list[StateSpan]
    """
    The life cycle states of the node, with the ticks they started and ended at.
    """

    observation_spans: list[StateSpan]
    """
    The observation states of the node, with the ticks they started and ended at.
    """

    plan: RecordedPlan
    """
    The plan the node belongs to.
    """

    @classmethod
    def rows_of(cls, *, plan: RecordedPlan) -> list[TimelineRow]:
        """
        :return: A row for every node of the plan that started, in depth-first order of
            the plan's tree.
        """
        children: dict[int | None, list[int]] = {}
        for node in plan.nodes:
            children.setdefault(node.parent_index, []).append(node.index)
        rows = []
        pending = [(index, 0) for index in reversed(children.get(None, []))]
        while pending:
            index, depth = pending.pop()
            pending.extend(
                (child, depth + 1) for child in reversed(children.get(index, []))
            )
            life_cycle_spans = cls._merged_spans(
                plan=plan,
                recorded=[
                    (states.tick_count, LifeCycleValue(states.life_cycle_values[index]))
                    for states in plan.states
                    if index < len(states.life_cycle_values)
                ],
            )
            if all(
                span.state is LifeCycleValue.NOT_STARTED for span in life_cycle_spans
            ):
                continue
            node = plan.nodes[index]
            rows.append(
                cls(
                    label="· " * depth
                    + (
                        node.name
                        if node.name == node.type_name
                        else f"{node.name} ({node.type_name})"
                    ),
                    life_cycle_spans=life_cycle_spans,
                    observation_spans=cls._merged_spans(
                        plan=plan,
                        recorded=[
                            (
                                states.tick_count,
                                ObservationStateValue(states.observation_values[index]),
                            )
                            for states in plan.states
                            if index < len(states.observation_values)
                        ],
                    ),
                    plan=plan,
                )
            )
        return rows

    @staticmethod
    def _merged_spans(
        *,
        plan: RecordedPlan,
        recorded: list[tuple[int, LifeCycleValue | ObservationStateValue]],
    ) -> list[StateSpan]:
        """
        :param recorded: The tick of every recorded state of a node, with the state.
        :return: One span per run of equal states, the last reaching the end of the
            plan.
        """
        spans: list[StateSpan] = []
        for tick, state in recorded:
            if spans and spans[-1].state == state:
                continue
            if spans:
                spans[-1].end_tick = tick
            spans.append(
                StateSpan(state=state, start_tick=tick, end_tick=plan.end_tick)
            )
        return spans


# %% the chart


class PlanTimeline(QWidget):
    """
    The Gantt chart of the plans of a trial, with a line marking the moment shown;
    clicking the chart chooses a moment.
    """

    time_chosen = Signal(float)
    """
    Emitted with the time, in seconds since the trial started, the user clicked at.
    """

    row_height_in_pixels: int = 14
    """
    How tall one row of the chart is drawn.
    """

    def __init__(self):
        super().__init__()
        self.figure = Figure(dpi=100)
        """
        The figure the chart is drawn in.
        """
        self.canvas = FigureCanvasQTAgg(self.figure)
        """
        The canvas showing the figure.
        """
        self.canvas.mpl_connect("button_press_event", self._choose_time)
        self.canvas.mpl_connect("draw_event", self._keep_background)
        self._cursor = None
        """
        The line marking the moment shown, ``None`` until a trial is drawn.
        """
        self._background = None
        """
        The chart drawn without :attr:`_cursor`, which moving the cursor draws over;
        ``None`` until the chart is drawn.
        """
        self._first_rows: list[tuple[RecordedPlan, int]] = []
        """
        Every plan of the trial drawn, with the index of its first row.
        """
        self._plan_shown: RecordedPlan | None = None
        """
        The plan whose rows were scrolled to last.
        """
        self.scroll_area = QScrollArea()
        """
        Scrolls the chart when it is taller than the widget.
        """
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.canvas)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.scroll_area)

    def show_trial(self, *, trial: RecordedTrial) -> None:
        """
        Draw the plans of the trial.
        """
        rows: list[TimelineRow] = []
        self._first_rows = []
        for plan in trial.plans:
            self._first_rows.append((plan, len(rows)))
            rows.extend(TimelineRow.rows_of(plan=plan))
        self._plan_shown = None
        self._background = None
        self.figure.clear()
        height = max(2.0, len(rows) * self.row_height_in_pixels / self.figure.dpi + 0.8)
        self.canvas.setMinimumHeight(int(height * self.figure.dpi))
        self.figure.set_figheight(height)
        axis = self.figure.add_subplot()
        for row_index, row in enumerate(rows):
            self._draw_spans(
                axis=axis,
                row=row,
                row_index=row_index,
                spans=row.life_cycle_spans,
                top=True,
            )
            self._draw_spans(
                axis=axis,
                row=row,
                row_index=row_index,
                spans=row.observation_spans,
                top=False,
            )
        for plan in trial.plans:
            axis.axvline(plan.start_time, color="black", linewidth=0.8)
            axis.text(
                plan.start_time,
                -0.6,
                f" {plan.name}",
                fontsize=8,
                verticalalignment="bottom",
            )
        axis.set_yticks(range(len(rows)), [row.label for row in rows], fontsize=7)
        axis.set_ylim(len(rows) - 0.5, -1.5)
        axis.set_xlim(0.0, max(trial.duration, 1e-3))
        axis.set_xlabel("time [s]")
        axis.grid(axis="x", linewidth=0.3)
        self._cursor = axis.axvline(0.0, color="red", linewidth=1.2, animated=True)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def mark_time(self, *, time: float) -> None:
        """
        Move the line marking the moment shown to the time.
        """
        if self._cursor is None:
            return
        self._cursor.set_xdata([time, time])
        self._scroll_to_plan_at(time=time)
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        self.figure.draw_artist(self._cursor)
        self.canvas.blit(self.figure.bbox)

    @called_positionally
    def _keep_background(self, event: DrawEvent) -> None:
        """
        Keep the chart just drawn, and draw the cursor over it.
        """
        if self._cursor is None:
            return
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.figure.draw_artist(self._cursor)

    def _scroll_to_plan_at(self, *, time: float) -> None:
        """
        Scroll to the first row of the plan running at the time, once that plan changed.
        """
        plan, first_row = next(
            (
                (plan, first_row)
                for plan, first_row in reversed(self._first_rows)
                if plan.start_time <= time
            ),
            self._first_rows[0],
        )
        if plan is self._plan_shown:
            return
        self._plan_shown = plan
        axis = self.figure.axes[0]
        _, display_y = axis.transData.transform((0.0, first_row - 1.5))
        pixels_from_top = (
            self.canvas.height() - display_y / self.canvas.devicePixelRatioF()
        )
        self.scroll_area.verticalScrollBar().setValue(int(pixels_from_top))

    def _draw_spans(
        self,
        *,
        axis: Axes,
        row: TimelineRow,
        row_index: int,
        spans: list[StateSpan],
        top: bool,
    ) -> None:
        """
        Draw the spans in the upper part of the row if `top`, in the lower part
        otherwise, in the colors of their states.
        """
        start_time, tick_duration = row.plan.start_time, row.plan.tick_duration
        axis.broken_barh(
            [
                (
                    start_time + span.start_tick * tick_duration,
                    (span.end_tick - span.start_tick) * tick_duration,
                )
                for span in spans
            ],
            (row_index - 0.4, 0.5) if top else (row_index + 0.1, 0.3),
            facecolors=[span.state.color.to_rgba() for span in spans],
        )

    @called_positionally
    def _choose_time(self, event: MouseEvent) -> None:
        """
        Announce the time clicked at, unless the toolbar is zooming or panning.
        """
        if event.xdata is None or self.canvas.toolbar.mode:
            return
        self.time_chosen.emit(float(event.xdata))
