# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Motion canonicalization and NumPy math for preprocessing.

NumPy motion math adapted from Isaac Lab's Torch math utilities.

The quaternion helpers in this module are NumPy adaptations of functions from
``isaaclab.utils.math`` at Isaac Lab commit
``ad5b07e33e56f1e4c62e94e753c6b82f95972611``.
Source repository: https://github.com/isaac-sim/IsaacLab
Source path: ``source/isaaclab/isaaclab/utils/math.py``

Function names, XYZW conventions, multiplication order, and small-angle behavior
follow that source. The current Isaac Lab checkout at commit
``11508e5c80a98e215b20cca842995d3836ff308d`` was checked when maintaining this
module. Its scalar ``quat_slerp`` is vectorized here to support one interpolation
fraction per frame pair. Legged Lab-specific temporal helpers are built from
those NumPy quaternion operations.

Unless stated otherwise, a quaternion describing a frame stores that local
frame's orientation in the world frame. The columns of its rotation matrix are
the local coordinate axes expressed in world coordinates. Under this convention,
``quat_apply`` maps local vector coordinates to world coordinates.
"""

from __future__ import annotations

from numbers import Real
from typing import Literal

import numpy as np

from .motion import MotionEpisode, RobotSpec


def canonicalize_fps(value: float) -> float:
    """Normalize machine rounding near integer sampling frequencies [Hz].

    True fractional rates remain unchanged. A few float64 rounding operations
    may separate a computed reciprocal from its intended integer rate.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError("fps must be a positive finite number")
    fps = float(value)
    nearest = float(round(fps))
    if np.isclose(fps, nearest, rtol=8 * np.finfo(np.float64).eps, atol=0.0):
        return nearest
    return fps


def normalize(value: np.ndarray, eps: float = 1.0e-9) -> np.ndarray:
    """Normalize vectors along their last dimension."""

    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    return value / np.maximum(norm, eps)


def convert_quat(quat: np.ndarray, to: Literal["xyzw", "wxyz"] = "xyzw") -> np.ndarray:
    """Convert quaternions between WXYZ and XYZW conventions."""

    if quat.shape[-1] != 4:
        raise ValueError(f"expected quaternion shape (..., 4), got {quat.shape}")
    if to == "xyzw":
        return np.roll(quat, -1, axis=-1)
    if to == "wxyz":
        return np.roll(quat, 1, axis=-1)
    raise ValueError(f"to must be 'xyzw' or 'wxyz', got {to!r}")


def quat_unique(quat: np.ndarray) -> np.ndarray:
    """Choose the unit-quaternion representation with a non-negative real part."""

    return np.where(quat[..., 3:4] < 0.0, -quat, quat)


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    """Compute quaternion conjugates in XYZW convention."""

    if quat.shape[-1] != 4:
        raise ValueError(f"expected quaternion shape (..., 4), got {quat.shape}")
    result = quat.copy()
    result[..., :3] *= -1.0
    return result


def axis_angle_from_quat(quat: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    """Convert XYZW quaternions to axis-angle vectors."""

    if quat.shape[-1] != 4:
        raise ValueError(f"expected quaternion shape (..., 4), got {quat.shape}")
    quat = quat_unique(quat)
    magnitude = np.linalg.norm(quat[..., :3], axis=-1)
    half_angle = np.arctan2(magnitude, quat[..., 3])
    angle = 2.0 * half_angle

    sin_half_angle_over_angle = np.empty_like(angle)
    use_exact = np.abs(angle) > eps
    sin_half_angle_over_angle[use_exact] = np.sin(half_angle[use_exact]) / angle[use_exact]
    sin_half_angle_over_angle[~use_exact] = 0.5 - angle[~use_exact] * angle[~use_exact] / 48.0
    return quat[..., :3] / sin_half_angle_over_angle[..., None]


def quat_mul(quat1: np.ndarray, quat2: np.ndarray) -> np.ndarray:
    """Multiply equally shaped XYZW quaternions."""

    if quat1.shape != quat2.shape:
        raise ValueError(f"expected matching quaternion shapes, got {quat1.shape} and {quat2.shape}")
    if quat1.shape[-1] != 4:
        raise ValueError(f"expected quaternion shape (..., 4), got {quat1.shape}")

    shape = quat1.shape
    quat1 = quat1.reshape(-1, 4)
    quat2 = quat2.reshape(-1, 4)
    x1, y1, z1, w1 = quat1[:, 0], quat1[:, 1], quat1[:, 2], quat1[:, 3]
    x2, y2, z2, w2 = quat2[:, 0], quat2[:, 1], quat2[:, 2], quat2[:, 3]

    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return np.stack((x, y, z, w), axis=-1).reshape(shape)


def quat_box_minus(quat1: np.ndarray, quat2: np.ndarray) -> np.ndarray:
    """Compute Isaac Lab's quaternion box-minus: ``log(quat1 * inverse(quat2))``."""

    if quat1.shape != quat2.shape:
        raise ValueError(f"expected matching quaternion shapes, got {quat1.shape} and {quat2.shape}")
    if quat1.shape[-1] != 4:
        raise ValueError(f"expected quaternion shape (..., 4), got {quat1.shape}")
    return axis_angle_from_quat(quat_mul(quat1, quat_conjugate(quat2)))


def quat_apply(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Apply XYZW quaternion rotations to vectors.

    For a frame-orientation quaternion, this maps vector coordinates from the
    local frame to the world frame.
    """

    if quat.shape[:-1] != vector.shape[:-1] or quat.shape[-1] != 4 or vector.shape[-1] != 3:
        raise ValueError(
            f"expected matching (..., 4) quaternion and (..., 3) vector shapes, got {quat.shape}, {vector.shape}"
        )
    shape = vector.shape
    quat = quat.reshape(-1, 4)
    vector = vector.reshape(-1, 3)
    xyz = quat[:, :3]
    cross = np.cross(xyz, vector, axis=-1) * 2.0
    return (vector + quat[:, 3:4] * cross + np.cross(xyz, cross, axis=-1)).reshape(shape)


def make_quaternion_continuous(quat: np.ndarray) -> np.ndarray:
    """Flip equivalent quaternion signs to make consecutive frames continuous."""

    if quat.ndim != 2 or quat.shape[1] != 4:
        raise ValueError(f"expected quaternion shape [N, 4], got {quat.shape}")
    result = quat.copy()
    if len(result) < 2:
        return result
    adjacent_dots = np.sum(result[1:] * result[:-1], axis=-1)
    sign_steps = np.where(adjacent_dots < 0.0, -1.0, 1.0).astype(result.dtype)
    signs = np.ones(len(result), dtype=result.dtype)
    signs[1:] = np.cumprod(sign_steps)
    result *= signs[:, None]
    return result


def quat_slerp(start: np.ndarray, end: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Interpolate pairs of XYZW quaternions along their shortest arcs.

    Args:
        start: Start quaternions with shape ``[N, 4]``.
        end: End quaternions with shape ``[N, 4]``.
        fraction: Interpolation fractions with shape ``[N]`` and values in ``[0, 1]``.
    """

    if start.ndim != 2 or start.shape[1] != 4:
        raise ValueError(f"start must have shape [N, 4], got {start.shape}")
    if end.shape != start.shape:
        raise ValueError(f"end must have shape {start.shape}, got {end.shape}")
    if fraction.shape != (len(start),):
        raise ValueError(f"fraction must have shape ({len(start)},), got {fraction.shape}")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or not np.all(np.isfinite(fraction)):
        raise ValueError("quaternion interpolation inputs must be finite")
    if np.any(fraction < 0.0) or np.any(fraction > 1.0):
        raise ValueError("fraction values must be in [0, 1]")

    start_norm = np.linalg.norm(start, axis=-1)
    end_norm = np.linalg.norm(end, axis=-1)
    if np.any(start_norm <= 1.0e-9) or np.any(end_norm <= 1.0e-9):
        raise ValueError("cannot interpolate a zero-norm quaternion")

    start_unit = start / start_norm[:, None]
    end_unit = end / end_norm[:, None]
    dot = np.sum(start_unit * end_unit, axis=-1)
    end_unit = np.where(dot[:, None] < 0.0, -end_unit, end_unit)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    result = np.empty_like(start_unit)
    # Match Isaac Lab's scalar implementation: return the start quaternion when
    # the dot product is indistinguishable from one at the input dtype's precision.
    tolerance = 4.0 * np.finfo(start_unit.dtype).eps
    use_degenerate = (1.0 - dot) < tolerance
    result[use_degenerate] = start_unit[use_degenerate]

    use_spherical = ~use_degenerate
    if np.any(use_spherical):
        theta = np.arccos(dot[use_spherical])
        sin_theta = np.sin(theta)
        alpha = fraction[use_spherical]
        start_weight = np.sin((1.0 - alpha) * theta) / sin_theta
        end_weight = np.sin(alpha * theta) / sin_theta
        result[use_spherical] = (
            start_weight[:, None] * start_unit[use_spherical] + end_weight[:, None] * end_unit[use_spherical]
        )

    # Isaac Lab returns the endpoints verbatim for tau == 0 or tau == 1.
    # Use the shortest-arc-aligned endpoint at tau == 1 to keep temporal signs stable.
    at_start = fraction == 0.0
    at_end = fraction == 1.0
    result[at_start] = start_unit[at_start]
    result[at_end] = end_unit[at_end]

    return normalize(result)


def forward_difference(value: np.ndarray, dt: float) -> np.ndarray:
    """Compute forward-difference velocities and repeat the final valid value."""

    if len(value) < 2:
        raise ValueError("forward_difference requires at least two frames")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    velocity = np.empty_like(value)
    velocity[:-1] = (value[1:] - value[:-1]) / dt
    velocity[-1] = velocity[-2]
    return velocity


def angular_velocity_from_quat_difference(quat: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-frame angular velocity from consecutive XYZW frame orientations.

    Args:
        quat: Local-frame orientations in the world frame, with shape ``[N, 4]``.
        dt: Time between consecutive frames in seconds.
    """

    if quat.ndim != 2 or quat.shape[1] != 4:
        raise ValueError(f"expected quaternion shape [N, 4], got {quat.shape}")
    if len(quat) < 2:
        raise ValueError("angular velocity requires at least two quaternion frames")
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    # Isaac Lab's quat_box_minus is the world-frame orientation difference.
    delta_axis_angle = quat_box_minus(quat[1:], quat[:-1])

    angular_velocity = np.empty((len(quat), 3), dtype=quat.dtype)
    angular_velocity[:-1] = delta_axis_angle / dt
    angular_velocity[-1] = angular_velocity[-2]
    return angular_velocity


LengthUnit = Literal["m", "cm", "mm"]
AngleUnit = Literal["rad", "deg"]
QuaternionOrder = Literal["xyzw", "wxyz"]

_LENGTH_IN_METERS: dict[LengthUnit, float] = {"m": 1.0, "cm": 0.01, "mm": 0.001}
_ANGLE_IN_RADIANS: dict[AngleUnit, float] = {"rad": 1.0, "deg": np.pi / 180.0}


def reorder_joints(
    values: np.ndarray,
    source_joint_names: tuple[str, ...],
    target_joint_names: tuple[str, ...],
) -> np.ndarray:
    """Reorder the last array dimension from a source to a target joint order."""
    _validate_names(source_joint_names, "source_joint_names")
    _validate_names(target_joint_names, "target_joint_names")
    array = _as_float32_array(values, "values")
    if array.ndim == 0 or array.shape[-1] != len(source_joint_names):
        raise ValueError(
            "values must have len(source_joint_names) on its last dimension, "
            f"got shape {array.shape} and {len(source_joint_names)} names"
        )

    source_indices = {name: index for index, name in enumerate(source_joint_names)}
    missing = [name for name in target_joint_names if name not in source_indices]
    if missing:
        raise ValueError(f"source joint order is missing target joints: {missing}")
    indices = [source_indices[name] for name in target_joint_names]
    return np.ascontiguousarray(array[..., indices], dtype=np.float32)


def convert_length_unit(
    values: np.ndarray,
    source_unit: LengthUnit,
    target_unit: LengthUnit = "m",
) -> np.ndarray:
    """Convert length values between supported units."""
    _validate_choice(source_unit, _LENGTH_IN_METERS, "source_unit")
    _validate_choice(target_unit, _LENGTH_IN_METERS, "target_unit")
    array = _as_float32_array(values, "values")
    scale = _LENGTH_IN_METERS[source_unit] / _LENGTH_IN_METERS[target_unit]
    return np.ascontiguousarray(array * np.float32(scale), dtype=np.float32)


def convert_angle_unit(
    values: np.ndarray,
    source_unit: AngleUnit,
    target_unit: AngleUnit = "rad",
) -> np.ndarray:
    """Convert angular values between supported units."""
    _validate_choice(source_unit, _ANGLE_IN_RADIANS, "source_unit")
    _validate_choice(target_unit, _ANGLE_IN_RADIANS, "target_unit")
    array = _as_float32_array(values, "values")
    scale = _ANGLE_IN_RADIANS[source_unit] / _ANGLE_IN_RADIANS[target_unit]
    return np.ascontiguousarray(array * np.float32(scale), dtype=np.float32)


def canonicalize_quaternion(values: np.ndarray, source_order: QuaternionOrder) -> np.ndarray:
    """Convert quaternions to continuous, unit-length XYZW representation."""
    array = _as_float32_array(values, "quaternion")
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"quaternion must have shape [N, 4], got {array.shape}")
    if source_order not in ("xyzw", "wxyz"):
        raise ValueError(f"source_order must be 'xyzw' or 'wxyz', got {source_order!r}")
    if source_order == "wxyz":
        array = convert_quat(array, to="xyzw")
    norm = np.linalg.norm(array, axis=-1)
    if np.any(norm <= 1.0e-9):
        raise ValueError("quaternion contains a zero-norm frame")
    return np.ascontiguousarray(make_quaternion_continuous(normalize(array)), dtype=np.float32)


def root_com_to_link_linear_velocity(
    root_com_linear_velocity_w: np.ndarray,
    root_angular_velocity_w: np.ndarray,
    root_link_quaternion_w: np.ndarray,
    root_com_position_b: tuple[float, float, float],
) -> np.ndarray:
    """Shift world-frame linear velocity from the root CoM to the link origin.

    The rigid-body relation is ``v_link = v_com - omega x R_link * offset``.
    The offset is in meters in root link axes; all velocities use world axes.
    """
    linear = _as_float32_array(root_com_linear_velocity_w, "root_com_linear_velocity_w")
    angular = _as_float32_array(root_angular_velocity_w, "root_angular_velocity_w")
    quaternion = _as_float32_array(root_link_quaternion_w, "root_link_quaternion_w")
    offset = _as_float32_array(np.asarray(root_com_position_b), "root_com_position_b")
    if linear.ndim != 2 or linear.shape[1] != 3 or angular.shape != linear.shape:
        raise ValueError("Root linear and angular velocities must have matching shape [N, 3]")
    if quaternion.shape != (len(linear), 4) or offset.shape != (3,):
        raise ValueError("Root quaternion and CoM offset must have shape [N, 4] and [3]")
    if not np.allclose(np.linalg.norm(quaternion, axis=-1), 1.0, atol=1.0e-5):
        raise ValueError("root_link_quaternion_w must contain unit quaternions")
    offset_w = quat_apply(quaternion, np.broadcast_to(offset, linear.shape))
    return np.ascontiguousarray(linear - np.cross(angular, offset_w), dtype=np.float32)


def convert_motion_episode(
    *,
    motion_id: str,
    fps: float,
    robot: RobotSpec,
    source_joint_names: tuple[str, ...],
    root_link_position_w: np.ndarray,
    root_link_quaternion: np.ndarray,
    joint_position: np.ndarray,
    length_unit: LengthUnit = "m",
    angle_unit: AngleUnit = "rad",
    quaternion_order: QuaternionOrder = "xyzw",
    root_link_linear_velocity_w: np.ndarray | None = None,
    root_link_angular_velocity_w: np.ndarray | None = None,
    joint_velocity: np.ndarray | None = None,
) -> MotionEpisode:
    """Convert one source episode into Legged Lab's canonical motion contract.

    Missing linear velocity is derived at the root link origin. Angular
    velocity is common to the link origin and CoM.
    """
    if not isinstance(robot, RobotSpec):
        raise TypeError(f"robot must be RobotSpec, got {type(robot).__name__}")
    if fps <= 0.0 or not np.isfinite(fps):
        raise ValueError("fps must be a positive finite number")

    root_position = convert_length_unit(root_link_position_w, length_unit)
    root_quaternion = canonicalize_quaternion(root_link_quaternion, quaternion_order)
    joints = convert_angle_unit(joint_position, angle_unit)
    joints = reorder_joints(joints, source_joint_names, robot.joint_names)

    dt = 1.0 / float(fps)
    if root_link_angular_velocity_w is None:
        root_angular_velocity = angular_velocity_from_quat_difference(root_quaternion, dt)
    else:
        root_angular_velocity = convert_angle_unit(root_link_angular_velocity_w, angle_unit)

    if root_link_linear_velocity_w is None:
        root_linear_velocity = forward_difference(root_position, dt)
    else:
        root_linear_velocity = convert_length_unit(root_link_linear_velocity_w, length_unit)

    if joint_velocity is None:
        canonical_joint_velocity = forward_difference(joints, dt)
    else:
        canonical_joint_velocity = convert_angle_unit(joint_velocity, angle_unit)
        canonical_joint_velocity = reorder_joints(
            canonical_joint_velocity,
            source_joint_names,
            robot.joint_names,
        )

    return MotionEpisode(
        id=motion_id,
        fps=float(fps),
        joint_names=robot.joint_names,
        root_link_position_w=np.ascontiguousarray(root_position, dtype=np.float32),
        root_link_quaternion_w=np.ascontiguousarray(root_quaternion, dtype=np.float32),
        root_link_linear_velocity_w=np.ascontiguousarray(root_linear_velocity, dtype=np.float32),
        root_link_angular_velocity_w=np.ascontiguousarray(root_angular_velocity, dtype=np.float32),
        joint_position=np.ascontiguousarray(joints, dtype=np.float32),
        joint_velocity=np.ascontiguousarray(canonical_joint_velocity, dtype=np.float32),
    )


def _validate_names(names: tuple[str, ...], field_name: str) -> None:
    if not isinstance(names, tuple):
        raise TypeError(f"{field_name} must be a tuple")
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{field_name} must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{field_name} must contain unique names")


def _validate_choice(value: str, choices: dict[str, float], field_name: str) -> None:
    if value not in choices:
        raise ValueError(f"{field_name} must be one of {tuple(choices)}, got {value!r}")


def _as_float32_array(values: np.ndarray, field_name: str) -> np.ndarray:
    try:
        array = np.ascontiguousarray(values, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{field_name} must be a numeric array") from error
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field_name} contains NaN or Inf")
    return array
