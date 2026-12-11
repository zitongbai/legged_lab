"""Canonical motion episodes and target robot contracts for preprocessing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType

import numpy as np

from legged_lab.robots import G1_29DOF_BODY_ORDER, G1_29DOF_JOINT_ORDER


@dataclass(frozen=True)
class RobotSpec:
    """Joint and body ordering contract for one registered robot."""

    name: str
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    root_com_position_b: tuple[float, float, float]
    """Root rigid body's CoM offset [m] in root link axes."""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Robot name must be non-empty")
        for field_name in ("joint_names", "body_names"):
            names = getattr(self, field_name)
            if not isinstance(names, tuple):
                raise TypeError(f"{field_name} must be a tuple")
            if not names:
                raise ValueError(f"{field_name} must be non-empty")
            if any(not isinstance(name, str) or not name for name in names):
                raise ValueError(f"{field_name} must contain non-empty strings")
            if len(set(names)) != len(names):
                raise ValueError(f"{field_name} must contain unique names")
        offset = np.asarray(self.root_com_position_b, dtype=float)
        if not isinstance(self.root_com_position_b, tuple) or offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("root_com_position_b must be a tuple of three finite meter coordinates")


G1_ROBOT_SPEC = RobotSpec(
    name="g1",
    joint_names=G1_29DOF_JOINT_ORDER,
    body_names=G1_29DOF_BODY_ORDER,
    # physics:centerOfMass on pelvis in the shipped g1_29dof_rev_1_0 USD.
    root_com_position_b=(0.0, 0.0, -0.07603006),
)
"""Motion-library contract for the Unitree G1 with 29 degrees of freedom."""


ROBOT_REGISTRY: Mapping[str, RobotSpec] = MappingProxyType(
    {
        G1_ROBOT_SPEC.name: G1_ROBOT_SPEC,
    }
)
"""Registered robot contracts keyed by their stable names."""


def get_robot_spec(name: str) -> RobotSpec:
    """Return the registered robot contract with the given name.

    Args:
        name: Stable robot name used by motion dataset configurations.

    Returns:
        The corresponding robot contract.

    Raises:
        KeyError: If no robot is registered under ``name``.
    """
    try:
        return ROBOT_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(ROBOT_REGISTRY))
        raise KeyError(f"Unknown robot {name!r}. Available robots: {available}") from None


@dataclass(frozen=True)
class FeetMeasurements:
    """Pre-action foot-center and contact-force measurements for one episode.

    Both arrays use the recorded foot order and world axes. Positions [m]
    have environment origins removed; forces [N] are untranslated vectors.
    Measurements align with the canonical state before the action at the same
    dataset row. The first contact-force sample after reset has no valid physics solve.
    """

    center_position_w: np.ndarray
    normal_force_w: np.ndarray
    foot_names: tuple[str, ...] = ()
    center_offsets_b: np.ndarray | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.center_position_w, np.ndarray)
            or self.center_position_w.ndim != 3
            or self.center_position_w.shape[0] < 1
            or self.center_position_w.shape[1] < 1
            or self.center_position_w.shape[2] != 3
            or self.center_position_w.dtype != np.float32
            or not self.center_position_w.flags.c_contiguous
            or not np.isfinite(self.center_position_w).all()
        ):
            raise ValueError("center_position_w must be finite contiguous float32 [frames, feet, 3]")
        expected = self.center_position_w.shape
        if (
            not isinstance(self.normal_force_w, np.ndarray)
            or self.normal_force_w.shape != expected
            or self.normal_force_w.dtype != np.float32
            or not self.normal_force_w.flags.c_contiguous
            or not np.isfinite(self.normal_force_w).all()
        ):
            raise ValueError("normal_force_w must be finite contiguous float32 [frames, feet, 3]")
        if not isinstance(self.foot_names, tuple):
            raise TypeError("foot_names must be a tuple")
        if self.foot_names and (
            len(self.foot_names) != expected[1]
            or any(not isinstance(name, str) or not name for name in self.foot_names)
            or len(set(self.foot_names)) != len(self.foot_names)
        ):
            raise ValueError("foot_names must be unique nonempty names matching the feet axis")
        if self.center_offsets_b is not None and (
            not isinstance(self.center_offsets_b, np.ndarray)
            or self.center_offsets_b.shape != (expected[1], 3)
            or self.center_offsets_b.dtype != np.float32
            or not self.center_offsets_b.flags.c_contiguous
            or not np.isfinite(self.center_offsets_b).all()
        ):
            raise ValueError("center_offsets_b must be contiguous float32 [feet, 3]")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("feet measurement metadata must be a mapping")


@dataclass(frozen=True)
class MotionEpisode:
    """One robot motion episode in Legged Lab's canonical convention.

    The contract is intentionally storage-agnostic. Source adapters must return
    this representation after resolving source-specific units, coordinate
    conventions, quaternion ordering, and joint ordering.

    Canonical conventions:
    - motion and control arrays are contiguous float32 NumPy arrays;
    - positions are expressed in meters;
    - joint angles are expressed in radians;
    - quaternions use XYZW ordering and are unit length;
    - world-frame quantities use a right-handed, Z-up world frame;
    - root pose describes the link frame, while root velocities are measured at
      the root link origin and expressed in world axes;
    - joint columns follow joint_names exactly.

    Controls are optional for motion-only sources. Action columns follow
    joint_names, while command_velocity columns are vx, vy, yaw_rate in the
    root link frame.
    """

    id: str
    fps: float
    joint_names: tuple[str, ...]
    root_link_position_w: np.ndarray
    root_link_quaternion_w: np.ndarray
    root_link_linear_velocity_w: np.ndarray
    root_link_angular_velocity_w: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    action: np.ndarray | None = None
    command_velocity: np.ndarray | None = None
    feet_measurements: FeetMeasurements | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("id must be a non-empty string")
        if isinstance(self.fps, bool) or not isinstance(self.fps, Real) or not np.isfinite(self.fps):
            raise ValueError("fps must be a positive finite number")
        if self.fps <= 0.0:
            raise ValueError("fps must be positive")
        if not isinstance(self.joint_names, tuple):
            raise TypeError("joint_names must be a tuple")
        if not self.joint_names or any(not isinstance(name, str) or not name for name in self.joint_names):
            raise ValueError("joint_names must contain non-empty strings")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names must be unique")

        num_frames = self.root_link_position_w.shape[0]
        if num_frames < 2:
            raise ValueError("a motion episode must contain at least two frames")

        expected_shapes = {
            "root_link_position_w": (num_frames, 3),
            "root_link_quaternion_w": (num_frames, 4),
            "root_link_linear_velocity_w": (num_frames, 3),
            "root_link_angular_velocity_w": (num_frames, 3),
            "joint_position": (num_frames, len(self.joint_names)),
            "joint_velocity": (num_frames, len(self.joint_names)),
        }
        for name, shape in expected_shapes.items():
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be a NumPy array")
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
            if value.dtype != np.dtype(np.float32):
                raise TypeError(f"{name} must use float32, got {value.dtype}")
            if not value.flags.c_contiguous:
                raise ValueError(f"{name} must be C-contiguous")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains NaN or Inf")

        quaternion_norm = np.linalg.norm(self.root_link_quaternion_w, axis=-1)
        if not np.allclose(quaternion_norm, 1.0, atol=1.0e-5):
            raise ValueError("root_link_quaternion_w must contain unit quaternions")
        for name, shape in (("action", (num_frames, len(self.joint_names))), ("command_velocity", (num_frames, 3))):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, np.ndarray)
                or value.shape != shape
                or value.dtype != np.float32
                or not value.flags.c_contiguous
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"{name} must be finite contiguous float32 with shape {shape}")
        if self.feet_measurements is not None and not isinstance(self.feet_measurements, FeetMeasurements):
            raise TypeError("feet_measurements must be FeetMeasurements or None")
        if self.feet_measurements is not None and self.feet_measurements.center_position_w.shape[0] != num_frames:
            raise ValueError("feet_measurements frame count must match the motion episode")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("episode metadata must be a mapping")

    @property
    def num_frames(self) -> int:
        """Number of frames in this episode."""
        return self.root_link_position_w.shape[0]

    @property
    def duration_s(self) -> float:
        """Episode duration covered by the sampled frames in seconds."""
        return (self.num_frames - 1) / float(self.fps)
