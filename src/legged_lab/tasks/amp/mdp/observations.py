# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task-specific observations for the AMP locomotion policy and critic."""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import height_scan
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from legged_lab.envs import ManagerBasedAmpEnv


def height_scan_image(env: ManagerBasedAmpEnv, sensor_cfg: SceneEntityCfg, offset: float) -> torch.Tensor:
    """Return a finite grid scan as [batch, channel=1, y, x], raising on NaN/Inf."""
    pattern = env.scene.sensors[sensor_cfg.name].cfg.pattern_cfg
    # Match grid_pattern's half-open arange(-size/2, size/2 + 1e-9, resolution).
    nx, ny = (ceil((size / 2 + 1.0e-9 + size / 2) / pattern.resolution) for size in pattern.size)
    scan = height_scan(env, sensor_cfg, offset)
    invalid = ~torch.isfinite(scan)
    if invalid.any():
        locations = invalid.nonzero()[:8].tolist()
        raise RuntimeError(
            f"Height scan '{sensor_cfg.name}' contains NaN/Inf; first invalid (env_id, ray_index) entries: {locations}"
        )
    if pattern.ordering == "xy":
        return scan.reshape(scan.shape[0], 1, ny, nx)
    return scan.reshape(scan.shape[0], 1, nx, ny).transpose(-1, -2)


def root_local_rot_tan_norm(env: ManagerBasedAmpEnv, asset_name: str = "robot") -> torch.Tensor:
    """Return the root orientation without yaw as tangent and normal vectors."""
    return yaw_free_orientation(env.scene[asset_name].data.root_quat_w.torch)


def yaw_free_orientation(quaternion: torch.Tensor) -> torch.Tensor:
    """Encode XYZW orientations as yaw-free tangent/normal vectors, preserving leading dimensions."""
    local_quaternion = math_utils.quat_mul(math_utils.quat_conjugate(math_utils.yaw_quat(quaternion)), quaternion)
    rotation = math_utils.matrix_from_quat(local_quaternion)
    return torch.cat((rotation[..., 0], rotation[..., 2]), dim=-1)
