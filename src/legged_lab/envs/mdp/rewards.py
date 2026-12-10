# Copyright (c) 2022-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared velocity and foot-contact rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def link_lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Penalize the root link's local vertical linear velocity."""
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_b.torch[:, 2])


def track_link_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg | None = None
) -> torch.Tensor:
    """Reward XY command tracking after removing root link roll and pitch."""
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    velocity_yaw = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w.torch), asset.data.root_link_lin_vel_w.torch)
    error = env.command_manager.get_command(command_name)[:, :2] - velocity_yaw[:, :2]
    return torch.exp(-torch.square(error).sum(dim=-1) / std**2)


def feet_link_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize contact feet sliding using link-origin linear velocity."""
    contact_sensor = env.scene[sensor_cfg.name]
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    body_ids = slice(None) if asset_cfg is None else asset_cfg.body_ids
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
        > 1.0
    )
    body_velocity = asset.data.body_link_lin_vel_w.torch[:, body_ids, :2]
    return torch.sum(body_velocity.norm(dim=-1) * contacts, dim=1)


def feet_contact_yaw_rate(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize world-Z spinning of feet while in ground contact."""
    contact_sensor = env.scene[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
        > threshold
    )
    yaw_rate = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids, 2].abs()
    return torch.sum(yaw_rate * contacts, dim=1)
