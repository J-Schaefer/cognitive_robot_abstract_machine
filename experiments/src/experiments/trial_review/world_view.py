"""
Rendering a world with MuJoCo next to a Qt window, from a camera the user orbits around
the scene and zooms.

.. note:: Rendering next to a Qt window needs MuJoCo's EGL backend, which MuJoCo
    chooses once, when it is imported; :func:`restart_with_egl_rendering` makes sure of
    it.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np
from krrood.patterns.called_positionally import called_positionally
from physics_simulators.mujoco_simulator import MujocoEnvironmentVariable
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import QLabel, QSizePolicy
from semantic_digital_twin.adapters.multi_sim import MujocoSim, MujocoSynchronizer
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from typing_extensions import Self

# %% the rendering backend


def restart_with_egl_rendering() -> None:
    """
    Run this process's command again with MuJoCo's EGL backend, if no backend was
    chosen; MuJoCo chooses its backend when it is imported, which happens before a
    command line is read, and only EGL renders offscreen next to a Qt window.
    """
    if os.environ.get(MujocoEnvironmentVariable.GRAPHICS_BACKEND):
        return
    os.execve(
        sys.executable,
        [sys.executable, *sys.orig_argv[1:]],
        {**os.environ, MujocoEnvironmentVariable.GRAPHICS_BACKEND: "egl"},
    )


# %% viewpoint


@dataclass(frozen=True)
class OrbitViewpoint:
    """
    Where a camera orbiting a point looks at the scene from.
    """

    look_at: tuple[float, float, float]
    """
    The point the camera looks at and orbits, in the world frame.
    """

    distance: float
    """
    Distance of the camera from the point, in metres.
    """

    azimuth: float = 135.0
    """
    Rotation of the camera about the vertical through the point, in degrees.
    """

    elevation: float = -25.0
    """
    Angle of the camera's line of sight above the horizontal, in degrees.
    """

    def orbited(self, azimuth_change: float, elevation_change: float) -> Self:
        """
        :return: This viewpoint moved around the point by the angles, in degrees,
            looking from at most straight above or below.
        """
        return replace(
            self,
            azimuth=self.azimuth + azimuth_change,
            elevation=float(np.clip(self.elevation + elevation_change, -89.0, 89.0)),
        )

    def focused_on(self, point: np.ndarray, distance: float) -> Self:
        """
        :return: This viewpoint looking at the point from the distance, in metres.
        """
        return replace(
            self,
            look_at=(float(point[0]), float(point[1]), float(point[2])),
            distance=distance,
        )

    def panned(self, rightward: float, upward: float) -> Self:
        """
        :param rightward: How far the camera moves to its right, as a fraction of its
            distance from the point.
        :param upward: How far the camera moves up in its image, as a fraction of its
            distance from the point.
        :return: This viewpoint moved sideways, the point it looks at moving with it.
        """
        azimuth, elevation = np.radians(self.azimuth), np.radians(self.elevation)
        forward = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
        right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        up = np.cross(right, forward)
        look_at = np.array(self.look_at) + self.distance * (
            rightward * right + upward * up
        )
        return self.focused_on(look_at, self.distance)

    def zoomed(self, factor: float) -> Self:
        """
        :return: This viewpoint with its distance multiplied by the factor.
        """
        return replace(self, distance=self.distance * factor)

    def camera(self) -> mujoco.MjvCamera:
        """
        :return: A free MuJoCo camera at this viewpoint.
        """
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.look_at
        camera.distance = self.distance
        camera.azimuth = self.azimuth
        camera.elevation = self.elevation
        return camera


# %% rendering a world


@dataclass
class WorldRendering:
    """
    A headless MuJoCo mirror of a world, rendering the world in its current state.

    Images are rendered in a thread of their own, which owns the OpenGL context, so the
    caller's thread is free while MuJoCo renders.
    """

    world: World
    """
    The world rendered.
    """

    largest_image_width: int = field(default=640, kw_only=True)
    """
    Width of the largest image MuJoCo renders, that of its default offscreen
    framebuffer, in pixels.
    """

    largest_image_height: int = field(default=480, kw_only=True)
    """
    Height of the largest image MuJoCo renders, in pixels.
    """

    _simulation: MujocoSim = field(kw_only=True, repr=False)
    """
    The MuJoCo mirror of the world the images are rendered from.
    """

    _render_thread: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="world-rendering"
        ),
        init=False,
        repr=False,
        compare=False,
    )
    """
    The one thread every image is rendered in, since an OpenGL context is bound to the
    thread it is made current in.
    """

    _renderer: mujoco.Renderer | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """
    The renderer of the size rendered last, used only in :attr:`_render_thread`.
    """

    _render_data: mujoco.MjData | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """
    The state rendered, copied from the mirror so rendering does not race with the world
    changing it; used only in :attr:`_render_thread`.
    """

    @staticmethod
    def _paused_simulation(world: World) -> MujocoSim:
        """
        :return: A headless MuJoCo mirror of the world, paused so that stepping it only
            brings the body poses up to date with the world's state.
        """
        simulation = MujocoSim(world=world, headless=True)
        simulation.synchronizer.sync_rate_hz = (
            MujocoSynchronizer.UNTHROTTLED_SYNC_RATE_HZ
        )
        simulation.simulator.start(simulate_in_thread=False, render_in_thread=False)
        simulation.simulator.pause()
        return simulation

    def overview(self) -> OrbitViewpoint:
        """
        :return: A viewpoint that frames the whole world, looking at the height the
            arms work at rather than at the middle of the table legs.
        """
        bounds = np.asarray(RayTracer(world=self.world).scene.bounds)
        center = bounds.mean(axis=0)
        working_height = bounds[0, 2] + 0.75 * (bounds[1, 2] - bounds[0, 2])
        return OrbitViewpoint(
            look_at=(float(center[0]), float(center[1]), float(working_height)),
            distance=float(np.linalg.norm(bounds[1] - bounds[0])) * 0.9,
        )

    def render(self, viewpoint: OrbitViewpoint, width: int, height: int) -> np.ndarray:
        """
        :param viewpoint: Where the camera looks from.
        :param width: Width of the image, at most :attr:`largest_image_width`.
        :param height: Height of the image, at most :attr:`largest_image_height`.
        :return: An RGB image of the world in its current state.
        """
        return self.render_in_background(
            viewpoint=viewpoint, width=width, height=height
        ).result()

    def render_in_background(
        self, *, viewpoint: OrbitViewpoint, width: int, height: int
    ) -> Future[np.ndarray]:
        """
        Like :meth:`render`, but returns at once; the image is of the world's state at
        the time of the call.
        """
        simulator = self._simulation.simulator
        with simulator._model_lock:
            positions = simulator._mj_data.qpos.copy()
            motion_capture_positions = simulator._mj_data.mocap_pos.copy()
            motion_capture_orientations = simulator._mj_data.mocap_quat.copy()
        return self._render_thread.submit(
            self._draw,
            positions=positions,
            motion_capture_positions=motion_capture_positions,
            motion_capture_orientations=motion_capture_orientations,
            camera=viewpoint.camera(),
            width=width,
            height=height,
        )

    def _draw(
        self,
        *,
        positions: np.ndarray,
        motion_capture_positions: np.ndarray,
        motion_capture_orientations: np.ndarray,
        camera: mujoco.MjvCamera,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Render the state given by the joint and motion capture poses; runs in
        :attr:`_render_thread`.

        :return: An RGB image.
        """
        model = self._simulation.simulator._mj_model
        if self._render_data is None or self._render_data.model is not model:
            self._render_data = mujoco.MjData(model)
        if (
            self._renderer is None
            or self._renderer.model is not model
            or (self._renderer.width, self._renderer.height) != (width, height)
        ):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._render_data.qpos[:] = positions
        self._render_data.mocap_pos[:] = motion_capture_positions
        self._render_data.mocap_quat[:] = motion_capture_orientations
        mujoco.mj_kinematics(model, self._render_data)
        self._renderer.update_scene(self._render_data, camera)
        return self._renderer.render()

    def _close_renderer(self) -> None:
        """
        Free the OpenGL context; runs in :attr:`_render_thread`.
        """
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def stop(self) -> None:
        """
        Stop rendering and the MuJoCo mirror.
        """
        self._render_thread.submit(self._close_renderer)
        self._render_thread.shutdown(wait=True)
        self._simulation.simulator.stop()


# %% the view


class WorldView(QLabel):
    """
    An image of a rendered world: dragging with the left button orbits the camera, with
    the middle button pans it, with the right button zooms, as does the mouse wheel.
    """

    image_rendered = Signal(object)
    """
    Emitted, from the thread rendering, with the future of an image once it is done.
    """

    orbit_degrees_per_pixel: float = 0.4
    """
    How far dragging with the left button orbits the camera.
    """

    pan_per_pixel: float = 0.0015
    """
    How far dragging with the middle button moves the camera, as a fraction of its
    distance from the point it looks at.
    """

    zoom_per_pixel: float = 1.01
    """
    The factor dragging down one pixel with the right button multiplies the camera's
    distance by.
    """

    def __init__(self, placeholder: str):
        """
        :param placeholder: What the view says until it has a world to render.
        """
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        # Ignored, so the rendered pixmap does not grow the view it is rendered for.
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.rendering: WorldRendering | None = None
        """
        The rendering of the world shown, ``None`` until there is one.
        """
        self.viewpoint: OrbitViewpoint | None = None
        """
        Where the camera looks from.
        """
        self._last_mouse_position: QPoint | None = None
        """
        Where the mouse was while dragging, or ``None`` while not dragging.
        """
        self._render_timer = QTimer(self)
        """
        Gathers the render requests that come in while it runs into one rendering.
        """
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(30)
        self._render_timer.timeout.connect(self._render)
        self._image_pending: Future[np.ndarray] | None = None
        """
        The image being rendered, ``None`` while none is.
        """
        self._render_again = False
        """
        Whether the world was asked to be rendered again while an image was pending.
        """
        self.image_rendered.connect(self._show_image)

    def reset_viewpoint(self) -> None:
        """
        Look at the whole scene again.
        """
        self.viewpoint = self.rendering.overview()
        self.request_render()

    def request_render(self) -> None:
        """
        Render the world again soon, in the state it has then.
        """
        if self.rendering is not None and not self._render_timer.isActive():
            self._render_timer.start()

    def _render(self) -> None:
        """
        Start rendering the world at the aspect ratio of the view, at most as large as
        MuJoCo renders, unless an image is pending, after which it is rendered again.
        """
        if self._image_pending is not None:
            self._render_again = True
            return
        scale = min(
            1.0,
            self.rendering.largest_image_width / max(1, self.width()),
            self.rendering.largest_image_height / max(1, self.height()),
        )
        # MuJoCo renders widths that are multiples of four without padding.
        width = max(4, int(self.width() * scale) // 4 * 4)
        height = max(4, int(self.height() * scale))
        self._image_pending = self.rendering.render_in_background(
            viewpoint=self.viewpoint, width=width, height=height
        )
        self._image_pending.add_done_callback(self.image_rendered.emit)

    @called_positionally
    def _show_image(self, rendered: Future[np.ndarray]) -> None:
        """
        Show the image scaled to the view, and render again if asked to meanwhile.
        """
        if rendered is not self._image_pending:
            return
        self._image_pending = None
        if self._render_again:
            self._render_again = False
            self.request_render()
        image = np.ascontiguousarray(rendered.result())
        height, width = image.shape[:2]
        pixmap = QPixmap.fromImage(
            QImage(image.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        )
        self.setPixmap(
            pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse_position = event.position().toPoint()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_mouse_position = None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse_position is None or self.viewpoint is None:
            return
        position = event.position().toPoint()
        movement = position - self._last_mouse_position
        self._last_mouse_position = position
        buttons = event.buttons()
        if buttons & Qt.LeftButton:
            self.viewpoint = self.viewpoint.orbited(
                -self.orbit_degrees_per_pixel * movement.x(),
                -self.orbit_degrees_per_pixel * movement.y(),
            )
        elif buttons & Qt.MiddleButton:
            # The scene follows the mouse, so the camera moves against it.
            self.viewpoint = self.viewpoint.panned(
                -self.pan_per_pixel * movement.x(), self.pan_per_pixel * movement.y()
            )
        elif buttons & Qt.RightButton:
            self.viewpoint = self.viewpoint.zoomed(self.zoom_per_pixel ** movement.y())
        else:
            return
        self.request_render()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.viewpoint is None:
            return
        self.viewpoint = self.viewpoint.zoomed(
            0.9 if event.angleDelta().y() > 0 else 1.1
        )
        self.request_render()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.request_render()
