# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable environment events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import math as math_utils
from isaaclab.utils.math import sample_uniform_from_ranges

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def follow_camera(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    env_index: int = 0,
    eye_offset: tuple[float, float, float] = (1.8, -1.8, 1.1),
    lookat_offset: tuple[float, float, float] = (0.0, 0.0, 0.2),
) -> None:
    """Follow an asset's position with camera offsets fixed in world axes.

    Args:
        env: Environment containing the tracked asset and active visualizers.
        env_ids: Event-selected environments; the camera tracks ``env_index``.
        asset_name: Scene asset whose root position supplies the camera origin.
        env_index: Environment instance to track.
        eye_offset: Camera position relative to the asset root [m].
        lookat_offset: Look-at target relative to the asset root [m].
    """
    position = env.scene[asset_name].data.root_pos_w.torch[env_index].tolist()
    eye = tuple(value + offset for value, offset in zip(position, eye_offset, strict=True))
    target = tuple(value + offset for value, offset in zip(position, lookat_offset, strict=True))
    env.sim.set_camera_view(eye, target)


def push_by_setting_link_velocity(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    velocity_range: dict[str, tuple[float, float]],
    asset_name: str = "robot",
) -> None:
    """Add sampled world-frame root link velocity increments to simulate a push.

    Missing XYZ/RPY range entries add zero; the existing velocity is retained.
    """
    asset = env.scene[asset_name]
    velocity = asset.data.root_link_vel_w.torch[env_ids].clone()
    velocity += sample_uniform_from_ranges(
        velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), velocity.shape[:-1], device=asset.device
    )
    asset.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def reset_root_state_uniform_link(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_name: str = "robot",
) -> None:
    """Reset an asset pose and root-link velocity from uniform ranges.

    Isaac Lab stores the configured default root velocity at the root CoM.  The
    default is converted to the root link origin first; sampled velocity ranges
    then apply as link-origin velocity increments.
    """
    asset = env.scene[asset_name]
    default_root_pose = asset.data.default_root_pose.torch[env_ids]
    default_root_vel = asset.data.default_root_vel.torch[env_ids]
    count = default_root_pose.shape[0]

    pose_samples = sample_uniform_from_ranges(pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), count, asset.device)
    positions = default_root_pose[:, :3] + env.scene.env_origins[env_ids] + pose_samples[:, :3]
    orientation_delta = math_utils.quat_from_euler_xyz(*pose_samples[:, 3:].unbind(dim=-1))
    orientations = math_utils.quat_mul(default_root_pose[:, 3:7], orientation_delta)

    com_offset_b = asset.data.body_com_pos_b.torch[env_ids, 0]
    com_offset_w = math_utils.quat_apply(orientations, com_offset_b)
    link_linear_velocity = default_root_vel[:, :3] - torch.cross(default_root_vel[:, 3:], com_offset_w, dim=-1)
    velocities = torch.cat((link_linear_velocity, default_root_vel[:, 3:]), dim=-1)
    velocities += sample_uniform_from_ranges(
        velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), count, asset.device
    )
    asset.write_root_pose_to_sim_index(root_pose=torch.cat((positions, orientations), dim=-1), env_ids=env_ids)
    asset.write_root_link_velocity_to_sim_index(root_velocity=velocities, env_ids=env_ids)
