"""Viser playback primitives for canonical robot motion episodes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import numpy as np
from viser.extras import ViserUrdf

from legged_lab.paths import ROBOTS_DIR

from .dataset import ViewerMotion

if TYPE_CHECKING:
    from viser import ClientHandle, FrameHandle, LabelHandle


def resolve_robot_urdf_path(robot_name: str) -> Path:
    """Resolve the visualization URDF for a supported robot.

    Args:
        robot_name: Stable robot name stored in the motion source configuration.

    Returns:
        Absolute path to the robot URDF.

    Raises:
        ValueError: If the robot has no visualization model.
        FileNotFoundError: If the configured URDF is missing.
    """
    match robot_name:
        case "g1":
            # Match the local rev_1_0 USD; Unitree unitree_ros revision 7c40519e.
            path = ROBOTS_DIR / "Unitree" / "g1" / "urdf" / "g1_29dof_rev_1_0.urdf"
        case _:
            raise ValueError(f"No visualization URDF is configured for robot {robot_name!r}")

    if not path.is_file():
        raise FileNotFoundError(f"Robot visualization URDF does not exist: {path}")
    return path.resolve()


def joint_order_indices(source_joint_names: tuple[str, ...], target_joint_names: tuple[str, ...]) -> np.ndarray:
    """Return indices that reorder source joint columns into a target order."""
    source_indices = {name: index for index, name in enumerate(source_joint_names)}
    missing = tuple(name for name in target_joint_names if name not in source_indices)
    extra = tuple(name for name in source_joint_names if name not in set(target_joint_names))
    if missing or extra:
        raise ValueError(f"Motion and URDF joints do not match; missing={missing}, extra={extra}")
    return np.asarray([source_indices[name] for name in target_joint_names], dtype=np.int64)


def quaternion_xyzw_to_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Convert one XYZW quaternion to the WXYZ order expected by Viser."""
    value = np.asarray(quaternion)
    if value.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {value.shape}")
    return value[[3, 0, 1, 2]]


class MotionPlayer:
    """Render canonical motion frames using a URDF attached to a Viser client."""

    def __init__(self, client: ClientHandle, robot_name: str, joint_names: tuple[str, ...]) -> None:
        self._client = client
        self._robot_name = robot_name
        self._joint_names = joint_names
        self._motion: ViewerMotion | None = None
        self._body_root: FrameHandle | None = None
        self._body_frames: list[FrameHandle] = []
        self._body_labels: list[LabelHandle] = []
        self._show_bodies = True
        self._show_axes = False
        self._show_names = False
        urdf_path = resolve_robot_urdf_path(robot_name)
        self._link_names = {link.attrib["name"] for link in ElementTree.parse(urdf_path).getroot().findall("link")}

        self._root_frame: FrameHandle = client.scene.add_frame("/motion_viewer/robot", show_axes=False)
        self._urdf = ViserUrdf(
            client,
            urdf_path,
            root_node_name="/motion_viewer/robot",
        )
        urdf_joint_names = self._urdf.get_actuated_joint_names()
        self._joint_indices = joint_order_indices(joint_names, urdf_joint_names)

    @property
    def robot_name(self) -> str:
        """Stable name of the currently rendered robot."""
        return self._robot_name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Canonical joint order accepted by this player."""
        return self._joint_names

    def set_motion(self, motion: ViewerMotion) -> None:
        """Attach a compatible motion and render its first frame."""
        if motion.joint_names != self._joint_names:
            raise ValueError("Motion joint names do not match the player's robot joint order")
        missing = set(motion.body_names) - self._link_names
        if missing:
            raise ValueError(f"Saved FK bodies are absent from the robot URDF: {sorted(missing)}")
        if self._body_root is not None:
            self._body_root.remove()
            self._body_root = None
        self._body_frames.clear()
        self._body_labels.clear()
        if motion.body_names:
            # Saved body poses are already in world axes, not relative to the robot root.
            self._body_root = self._client.scene.add_frame(
                "/motion_viewer/fk", show_axes=False, origin_radius=0.0, visible=self._show_bodies
            )
            for name in motion.body_names:
                frame = self._client.scene.add_frame(
                    f"/motion_viewer/fk/{name}",
                    show_axes=self._show_axes,
                    axes_length=0.08,
                    axes_radius=0.003,
                    origin_radius=0.014,
                    origin_color=(0, 220, 255),
                )
                label = self._client.scene.add_label(
                    f"/motion_viewer/fk/{name}/label", name, visible=self._show_names, font_screen_scale=0.7
                )
                self._body_frames.append(frame)
                self._body_labels.append(label)
        self._motion = motion
        self.render_frame(0)

    def set_body_visibility(self, *, bodies: bool, axes: bool, names: bool) -> None:
        """Toggle saved FK origins, local coordinate axes and body names."""
        self._show_bodies, self._show_axes, self._show_names = bodies, axes, names
        with self._client.atomic():
            if self._body_root is not None:
                self._body_root.visible = bodies
            for frame in self._body_frames:
                frame.show_axes = axes
            for label in self._body_labels:
                label.visible = names

    def render_frame(self, frame_index: int) -> None:
        """Render one frame of the attached motion."""
        motion = self._motion
        if motion is None:
            raise RuntimeError("No motion is attached to the player")
        if isinstance(frame_index, bool) or not isinstance(frame_index, int):
            raise TypeError("frame_index must be an integer")
        if not 0 <= frame_index < motion.num_frames:
            raise IndexError(f"frame_index is out of range: {frame_index}")

        with self._client.atomic():
            self._root_frame.position = motion.root_link_position_w[frame_index]
            self._root_frame.wxyz = quaternion_xyzw_to_wxyz(motion.root_link_quaternion_w[frame_index])
            self._urdf.update_cfg(motion.joint_position[frame_index, self._joint_indices])
            for index, frame in enumerate(self._body_frames):
                frame.position = motion.body_position_w[frame_index, index]
                frame.wxyz = quaternion_xyzw_to_wxyz(motion.body_quaternion_w[frame_index, index])

    def remove(self) -> None:
        """Remove the robot geometry from the client scene."""
        # Removing the root recursively removes all URDF frames and meshes.
        # ViserUrdf.remove() removes both parents and children individually,
        # which emits one warning for every already-removed descendant.
        self._root_frame.remove()
        if self._body_root is not None:
            self._body_root.remove()
            self._body_root = None
        self._body_frames.clear()
        self._body_labels.clear()
