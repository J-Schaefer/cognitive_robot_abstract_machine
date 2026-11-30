"""
The camera of the world view: orbiting, panning and zooming with the mouse.
"""

from __future__ import annotations

import numpy as np
import pytest
from experiments.trial_review.world_view import OrbitViewpoint, WorldView
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

# %% helpers


def _drag(view: WorldView, button: Qt.MouseButton, by: QPoint) -> None:
    """
    Press the button in the middle of the view, move the mouse by `by` and release it.
    """
    start = QPointF(100.0, 100.0)
    end = start + QPointF(by)
    for event_type, position, buttons in (
        (QEvent.MouseButtonPress, start, button),
        (QEvent.MouseMove, end, button),
        (QEvent.MouseButtonRelease, end, Qt.NoButton),
    ):
        QApplication.sendEvent(
            view,
            QMouseEvent(event_type, position, position, button, buttons, Qt.NoModifier),
        )


@pytest.fixture()
def view(application: QApplication) -> WorldView:
    """
    A view with a viewpoint but nothing to render, looking at the origin from 2 m.
    """
    world_view = WorldView("nothing to render")
    world_view.resize(400, 300)
    world_view.viewpoint = OrbitViewpoint(look_at=(0.0, 0.0, 0.0), distance=2.0)
    return world_view


# %% viewpoint


@pytest.mark.parametrize(
    "azimuth, elevation", [(135.0, -25.0), (0.0, 0.0), (90.0, 60.0)]
)
def test_panning_moves_the_point_looked_at_across_the_line_of_sight(
    azimuth: float, elevation: float
):
    viewpoint = OrbitViewpoint(
        look_at=(1.0, 2.0, 3.0), distance=2.0, azimuth=azimuth, elevation=elevation
    )

    panned = viewpoint.panned(0.1, 0.05)

    shift = np.array(panned.look_at) - np.array(viewpoint.look_at)
    forward = np.array(
        [
            np.cos(np.radians(elevation)) * np.cos(np.radians(azimuth)),
            np.cos(np.radians(elevation)) * np.sin(np.radians(azimuth)),
            np.sin(np.radians(elevation)),
        ]
    )
    assert np.linalg.norm(shift) == pytest.approx(2.0 * np.hypot(0.1, 0.05))
    assert shift @ forward == pytest.approx(0.0, abs=1e-12)
    assert (panned.distance, panned.azimuth, panned.elevation) == (
        viewpoint.distance,
        viewpoint.azimuth,
        viewpoint.elevation,
    )


def test_panning_right_and_up_moves_along_the_horizontal_and_up():
    viewpoint = OrbitViewpoint(
        look_at=(0.0, 0.0, 0.0), distance=1.0, azimuth=90.0, elevation=0.0
    )

    assert viewpoint.panned(1.0, 0.0).look_at == pytest.approx((1.0, 0.0, 0.0))
    assert viewpoint.panned(0.0, 1.0).look_at == pytest.approx((0.0, 0.0, 1.0))


# %% mouse


def test_dragging_with_the_left_button_orbits(view: WorldView):
    before = view.viewpoint

    _drag(view, Qt.LeftButton, QPoint(10, 5))

    assert view.viewpoint.look_at == before.look_at
    assert view.viewpoint.distance == before.distance
    assert view.viewpoint.azimuth == pytest.approx(
        before.azimuth - 10 * view.orbit_degrees_per_pixel
    )
    assert view.viewpoint.elevation == pytest.approx(
        before.elevation - 5 * view.orbit_degrees_per_pixel
    )


def test_dragging_with_the_middle_button_pans(view: WorldView):
    before = view.viewpoint

    _drag(view, Qt.MiddleButton, QPoint(10, 5))

    expected = before.panned(-10 * view.pan_per_pixel, 5 * view.pan_per_pixel)
    assert view.viewpoint.look_at == pytest.approx(expected.look_at)
    assert (view.viewpoint.azimuth, view.viewpoint.distance) == (
        before.azimuth,
        before.distance,
    )


def test_dragging_with_the_right_button_zooms(view: WorldView):
    before = view.viewpoint

    _drag(view, Qt.RightButton, QPoint(0, 10))

    assert view.viewpoint.distance == pytest.approx(
        before.distance * view.zoom_per_pixel**10
    )
    assert view.viewpoint.look_at == before.look_at


def test_the_mouse_wheel_zooms(view: WorldView):
    before = view.viewpoint
    position = QPointF(100.0, 100.0)

    QApplication.sendEvent(
        view,
        QWheelEvent(
            position,
            position,
            QPoint(),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        ),
    )

    assert view.viewpoint.distance == pytest.approx(before.distance * 0.9)
