"""
A chart over the time of a recorded trial, with a line marking the moment shown.
"""

from __future__ import annotations

from krrood.patterns.called_positionally import called_positionally
from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

# %% the chart


class TimeChart(QWidget):
    """
    A figure whose horizontal axis is the time of a trial, with a line marking the
    moment shown; clicking the figure chooses a moment.
    """

    time_chosen = Signal(float)
    """
    Emitted with the time, in seconds since the trial started, the user clicked at.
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

    def _new_axis(self) -> Axes:
        """
        Clear the figure.

        :return: An axis filling the figure, with the line marking the moment shown at
            the start.
        """
        self._background = None
        self.figure.clear()
        axis = self.figure.add_subplot()
        self._cursor = axis.axvline(0.0, color="red", linewidth=1.2, animated=True)
        return axis

    def mark_time(self, *, time: float) -> None:
        """
        Move the line marking the moment shown to the time.
        """
        if self._cursor is None:
            return
        self._cursor.set_xdata([time, time])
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

    @called_positionally
    def _choose_time(self, event: MouseEvent) -> None:
        """
        Announce the time clicked at, unless the toolbar is zooming or panning.
        """
        if event.xdata is None or self.canvas.toolbar.mode:
            return
        self.time_chosen.emit(float(event.xdata))
