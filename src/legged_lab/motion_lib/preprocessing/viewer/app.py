"""Viser application for visualizing one robot motion dataset."""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import viser

from ..motion import MotionEpisode
from ..sources import MotionSource
from .dataset import LeRobotViewerDataset, ViewerMotion
from .player import MotionPlayer

if TYPE_CHECKING:
    from viser import ClientHandle, GuiEvent, GuiSliderHandle

logger = logging.getLogger(__name__)

_NO_MOTIONS = "<no matching motions>"
_PLAYBACK_SPEEDS = ("0.25x", "0.5x", "1.0x", "2.0x")


def filter_motion_ids(motion_ids: tuple[str, ...], query: str) -> tuple[str, ...]:
    """Filter motion IDs with a case-insensitive substring query."""
    normalized_query = query.strip().casefold()
    if not normalized_query:
        return motion_ids
    return tuple(motion_id for motion_id in motion_ids if normalized_query in motion_id.casefold())


class MotionViewerApp:
    """Host a Viser 3D page for one loaded motion dataset."""

    def __init__(
        self,
        source: MotionSource | LeRobotViewerDataset,
        *,
        name: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        page_size: int = 50,
    ) -> None:
        if not isinstance(source, (MotionSource, LeRobotViewerDataset)):
            raise TypeError(f"source must be MotionSource or LeRobotViewerDataset, got {type(source).__name__}")
        if not isinstance(host, str) or not host:
            raise ValueError("host must be a non-empty string")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError("page_size must be a positive integer")

        self._source = source
        self._name = name or type(source).__name__
        self._host = host
        self._port = port
        self._page_size = page_size
        self._sessions: dict[int, _ViewerSession] = {}
        self._sessions_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False
        self._server = viser.ViserServer(host=host, port=port, label="Legged Lab Motion Viewer")
        self._server.on_client_connect(self._on_client_connect)
        self._server.on_client_disconnect(self._on_client_disconnect)

    def run(self) -> None:
        """Serve the Viser viewer until interrupted."""
        logger.info("Viser viewer (%s): http://%s:%s", self._name, self._host, self._port)
        try:
            while not self._stop_event.wait(timeout=0.5):
                pass
        except KeyboardInterrupt:
            logger.info("Stopping motion viewer")
        finally:
            self.close()

    def close(self) -> None:
        """Close all sessions and stop the Viser server."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        with self._sessions_lock:
            sessions = tuple(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()
        self._server.stop()

    def _on_client_connect(self, client: ClientHandle) -> None:
        session = _ViewerSession(client, self._source, self._name, self._page_size)
        with self._sessions_lock:
            self._sessions[client.client_id] = session

    def _on_client_disconnect(self, client: ClientHandle) -> None:
        with self._sessions_lock:
            session = self._sessions.pop(client.client_id, None)
        if session is not None:
            session.close()


class _ViewerSession:
    """Per-client UI, robot scene, and playback state."""

    def __init__(
        self,
        client: ClientHandle,
        source: MotionSource | LeRobotViewerDataset,
        name: str,
        page_size: int,
    ) -> None:
        self._client = client
        self._source = source
        self._page_size = page_size
        self._filtered_motion_ids: tuple[str, ...] = ()
        self._page_index = 0
        self._motion: ViewerMotion | None = None
        self._frame_index = 0
        self._player: MotionPlayer | None = None
        self._playing = False
        self._closed = False
        self._state_lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._wake_event = threading.Event()

        client.gui.set_panel_label("Legged Lab Motion Viewer")
        client.scene.add_grid(
            "/motion_viewer/ground",
            width=20.0,
            height=20.0,
            cell_size=0.5,
            section_size=2.0,
            shadow_opacity=0.2,
        )
        client.gui.add_markdown(
            f"## {name}  \n**Robot:** `{source.robot.name}` · **FPS:** `{source.fps}` · **Motions:** `{len(source)}`"
        )
        self._search = client.gui.add_text("Search motions", "")
        self._page_status = client.gui.add_markdown("Page 0 / 0")
        self._previous_page = client.gui.add_button("Previous page")
        self._next_page = client.gui.add_button("Next page")
        self._motion_dropdown = client.gui.add_dropdown("Motion", (_NO_MOTIONS,), disabled=True)
        self._load_button = client.gui.add_button("Load motion", disabled=True)
        self._motion_info = client.gui.add_markdown("No motion loaded.")
        self._frame_slider = client.gui.add_slider("Frame", 0, 1, 1, 0, disabled=True)
        self._play_button = client.gui.add_button("Play", disabled=True)
        self._loop = client.gui.add_checkbox("Loop", True)
        self._speed = client.gui.add_dropdown("Speed", _PLAYBACK_SPEEDS, initial_value="1.0x")
        self._show_bodies = client.gui.add_checkbox("FK body origins", True, disabled=True)
        self._show_axes = client.gui.add_checkbox("FK body axes", False, disabled=True)
        self._show_names = client.gui.add_checkbox("FK body names", False, disabled=True)
        self._status = client.gui.add_markdown("Ready.")

        self._search.on_update(lambda _: self._apply_filter())
        self._previous_page.on_click(lambda _: self._change_page(-1))
        self._next_page.on_click(lambda _: self._change_page(1))
        self._load_button.on_click(lambda _: self._load_selected_motion())
        self._frame_slider.on_update(self._on_frame_slider_update)
        self._play_button.on_click(lambda _: self._toggle_playback())
        self._speed.on_update(lambda _: self._wake_event.set())
        self._show_bodies.on_update(lambda _: self._update_body_visibility())
        self._show_axes.on_update(lambda _: self._update_body_visibility())
        self._show_names.on_update(lambda _: self._update_body_visibility())

        self._playback_thread = threading.Thread(
            target=self._playback_loop,
            name=f"motion-viewer-{client.client_id}",
            daemon=True,
        )
        self._playback_thread.start()
        self._apply_filter()

    def close(self) -> None:
        """Stop playback and release this client's robot geometry."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._playing = False
        self._wake_event.set()
        self._playback_thread.join(timeout=2.0)
        if self._playback_thread.is_alive():
            logger.warning("Playback thread did not exit promptly for client %s", self._client.client_id)
        if self._player is not None:
            self._player.remove()
            self._player = None

    def _apply_filter(self) -> None:
        with self._state_lock:
            self._filtered_motion_ids = filter_motion_ids(self._source.motion_ids, self._search.value)
            self._page_index = 0
        self._refresh_motion_page()

    def _change_page(self, offset: int) -> None:
        num_pages = self._num_pages()
        with self._state_lock:
            self._page_index = min(max(self._page_index + offset, 0), num_pages - 1)
        self._refresh_motion_page()

    def _num_pages(self) -> int:
        return max(1, math.ceil(len(self._filtered_motion_ids) / self._page_size))

    def _refresh_motion_page(self) -> None:
        num_pages = self._num_pages()
        with self._state_lock:
            self._page_index = min(self._page_index, num_pages - 1)
            start = self._page_index * self._page_size
            page_motion_ids = self._filtered_motion_ids[start : start + self._page_size]
            page_number = self._page_index + 1

        has_motions = bool(page_motion_ids)
        self._motion_dropdown.options = page_motion_ids if has_motions else (_NO_MOTIONS,)
        self._motion_dropdown.disabled = not has_motions
        self._load_button.disabled = not has_motions
        self._previous_page.disabled = page_number <= 1
        self._next_page.disabled = page_number >= num_pages
        self._page_status.content = (
            f"Page **{page_number} / {num_pages}** — {len(self._filtered_motion_ids)} matching motions"
        )

    def _load_selected_motion(self) -> None:
        if self._motion_dropdown.value == _NO_MOTIONS:
            return
        with self._load_lock:
            motion_id = self._motion_dropdown.value
            self._pause()
            self._status.content = f"Loading `{motion_id}`..."
            try:
                loaded = self._source.load_motion(motion_id)
                motion = ViewerMotion.from_motion(loaded) if isinstance(loaded, MotionEpisode) else loaded
                with self._state_lock:
                    self._ensure_player()
                    assert self._player is not None
                    self._player.set_motion(motion)
                    self._motion = motion
                    self._frame_index = 0
            except Exception:
                logger.exception("Failed to load or display motion %s", motion_id)
                self._status.content = f"Failed to load `{motion_id}`. See the server log."
                return

            self._frame_slider.max = motion.num_frames - 1
            self._frame_slider.value = 0
            self._frame_slider.disabled = False
            self._play_button.disabled = False
            self._play_button.label = "Play"
            self._motion_info.content = (
                f"**Motion:** `{motion.id}`  \n"
                f"**Frames:** `{motion.num_frames}`  \n"
                f"**Duration:** `{motion.duration_s:.2f} s`  \n"
                f"**Saved FK bodies:** `{len(motion.body_names)}`"
            )
            if motion.body_names:
                self._motion_info.content += "  \nCyan origins: saved FK. Robot mesh: local URDF."
            for control in (self._show_bodies, self._show_axes, self._show_names):
                control.disabled = not motion.body_names
            self._update_body_visibility()
            positions = motion.root_link_position_w
            target = (positions.min(axis=0) + positions.max(axis=0)) / 2
            extent = max(3.0, float((positions.max(axis=0) - positions.min(axis=0)).max()))
            self._client.camera.up_direction = (0.0, 0.0, 1.0)
            self._client.camera.position = target + extent * np.array([1.0, -1.4, 0.8])
            # Viser translates look_at along with position, so set the target last.
            self._client.camera.look_at = target
            self._status.content = f"Loaded `{motion.id}`."

    def _update_body_visibility(self) -> None:
        with self._state_lock:
            if self._player is not None:
                self._player.set_body_visibility(
                    bodies=self._show_bodies.value, axes=self._show_axes.value, names=self._show_names.value
                )

    def _ensure_player(self) -> None:
        if self._player is None:
            self._player = MotionPlayer(self._client, self._source.robot.name, self._source.robot.joint_names)

    def _seek(self, frame_index: int) -> None:
        with self._state_lock:
            motion = self._motion
            player = self._player
            if motion is None or player is None:
                return
            self._playing = False
            self._play_button.label = "Play"
            self._frame_index = min(max(frame_index, 0), motion.num_frames - 1)
            player.render_frame(self._frame_index)
        self._wake_event.set()

    def _on_frame_slider_update(self, event: GuiEvent[GuiSliderHandle[int]]) -> None:
        """Seek only for browser-originated slider updates."""
        if event.client_id is None:
            return
        self._seek(int(event.target.value))

    def _toggle_playback(self) -> None:
        with self._state_lock:
            if self._motion is None:
                return
            self._playing = not self._playing
            self._play_button.label = "Pause" if self._playing else "Play"
        self._wake_event.set()

    def _pause(self) -> None:
        with self._state_lock:
            self._playing = False
            if hasattr(self, "_play_button"):
                self._play_button.label = "Play"
        self._wake_event.set()

    def _playback_loop(self) -> None:
        while True:
            with self._state_lock:
                if self._closed:
                    return
                playing = self._playing
                motion = self._motion
                player = self._player
                frame_index = self._frame_index

            if not playing or motion is None or player is None:
                self._wake_event.wait(timeout=0.25)
                self._wake_event.clear()
                continue

            frame_started_at = time.monotonic()
            next_frame = frame_index + 1
            if next_frame >= motion.num_frames:
                if self._loop.value:
                    next_frame = 0
                else:
                    self._pause()
                    continue

            with self._state_lock:
                if self._motion is not motion or not self._playing:
                    continue
                player.render_frame(next_frame)
                self._frame_index = next_frame
                self._frame_slider.value = next_frame

            speed = float(self._speed.value.removesuffix("x"))
            frame_period = 1.0 / (float(motion.fps) * speed)
            remaining = max(0.0, frame_period - (time.monotonic() - frame_started_at))
            self._wake_event.wait(timeout=remaining)
            self._wake_event.clear()
