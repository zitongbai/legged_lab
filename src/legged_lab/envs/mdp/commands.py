# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands whose metrics and visualizations use the root link origin."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def velocity_arrow(
    xy_velocity: torch.Tensor, root_quat_w: torch.Tensor, marker_scale: tuple[float, float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert body-frame XY velocity to an Isaac Lab world-frame arrow."""
    scale = xy_velocity.new_tensor(marker_scale).repeat(xy_velocity.shape[0], 1)
    scale[:, 0] *= torch.linalg.vector_norm(xy_velocity, dim=-1) * 3.0
    heading = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
    zeros = torch.zeros_like(heading)
    return scale, quat_mul(root_quat_w, quat_from_euler_xyz(zeros, zeros, heading))


class LinkVelocityCommand(UniformVelocityCommand):
    """Uniform or stratified velocity command measuring root link velocity."""

    cfg: LinkVelocityCommandCfg

    def __init__(self, cfg: LinkVelocityCommandCfg, env: ManagerBasedEnv):
        rel_turn = getattr(cfg, "rel_in_place_turn_envs", 0.0)
        rel_low = getattr(cfg, "rel_low_speed_envs", 0.0)
        probabilities = (cfg.rel_standing_envs, rel_turn, rel_low)
        if not all(0.0 <= p <= 1.0 for p in probabilities) or sum(probabilities) > 1.0:
            raise ValueError("Standing, turn and low-speed probabilities must be nonnegative and sum to at most one.")
        if rel_turn:
            minimum, maximum = cfg.in_place_turn_ang_vel_z_range
            yaw_min, yaw_max = cfg.ranges.ang_vel_z
            if not (0 < minimum <= maximum <= min(-yaw_min, yaw_max) and math.isfinite(maximum)):
                raise ValueError("In-place turn magnitudes must be positive, ordered and within both yaw limits.")
        if rel_low:
            for limits in (cfg.low_speed_lin_vel_x, cfg.low_speed_lin_vel_y, cfg.low_speed_ang_vel_z):
                if limits is not None and not (-math.inf < limits[0] <= limits[1] < math.inf):
                    raise ValueError("Low-speed command ranges must be finite and ordered.")
        super().__init__(cfg, env)
        self.is_low_speed_env = torch.zeros_like(self.is_standing_env)
        self.is_in_place_turn_env = torch.zeros_like(self.is_standing_env)

    def __str__(self) -> str:
        msg = super().__str__()
        rel_turn = getattr(self.cfg, "rel_in_place_turn_envs", 0.0)
        rel_low = getattr(self.cfg, "rel_low_speed_envs", 0.0)
        if rel_turn or rel_low:
            msg += f"\n\tIn-place turn probability: {rel_turn}\n\tLow-speed probability: {rel_low}"
        return msg

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return velocity_arrow(
            xy_velocity, self.robot.data.root_quat_w.torch, self.goal_vel_visualizer.cfg.markers["arrow"].scale
        )

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        super()._resample_command(env_ids)
        rel_turn = getattr(self.cfg, "rel_in_place_turn_envs", 0.0)
        rel_low = getattr(self.cfg, "rel_low_speed_envs", 0.0)
        if not rel_turn and not rel_low:
            return
        command = self.vel_command_b[env_ids].clone()
        draw = torch.rand_like(command[:, 0])
        stand_end = self.cfg.rel_standing_envs
        turn_end = stand_end + rel_turn
        standing = draw < stand_end
        turning = (draw >= stand_end) & (draw < turn_end)
        low_speed = (draw >= turn_end) & (draw < turn_end + rel_low)
        self.is_standing_env[env_ids] = standing
        self.is_in_place_turn_env[env_ids] = turning
        self.is_low_speed_env[env_ids] = low_speed
        self.is_heading_env[env_ids] &= ~turning

        if rel_low:
            ranges = (self.cfg.low_speed_lin_vel_x, self.cfg.low_speed_lin_vel_y, self.cfg.low_speed_ang_vel_z)
            for axis, limits in enumerate(ranges):
                if limits is not None:
                    value = torch.empty_like(draw).uniform_(*limits)
                    command[:, axis] = torch.where(low_speed, value, command[:, axis])
        if rel_turn:
            magnitude = torch.empty_like(draw).uniform_(*self.cfg.in_place_turn_ang_vel_z_range)
            yaw_rate = torch.where(torch.rand_like(draw) < 0.5, magnitude, -magnitude)
            command[:, :2] = torch.where(turning[:, None], 0.0, command[:, :2])
            command[:, 2] = torch.where(turning, yaw_rate, command[:, 2])
        self.vel_command_b[env_ids] = torch.where(standing[:, None], 0.0, command)

    def _update_command(self) -> None:
        super()._update_command()
        if (
            self.cfg.heading_command
            and getattr(self.cfg, "rel_low_speed_envs", 0.0)
            and self.cfg.low_speed_ang_vel_z is not None
        ):
            yaw_rate = self.vel_command_b[:, 2]
            yaw_rate.copy_(torch.where(self.is_low_speed_env, yaw_rate.clamp(*self.cfg.low_speed_ang_vel_z), yaw_rate))

    def _update_metrics(self) -> None:
        self._error_xy_sum += torch.linalg.vector_norm(
            self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b.torch[:, :2], dim=-1
        )
        self._error_yaw_sum += torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b.torch[:, 2])
        self._step_count += 1.0

    def _debug_vis_callback(self, event) -> None:
        if not self.robot.is_initialized:
            return
        position = self.robot.data.root_link_pos_w.torch.clone()
        position += position.new_tensor(self.cfg.marker_pos_offset)
        desired_scale, desired_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        actual_scale, actual_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_link_lin_vel_b.torch[:, :2])
        environment_ids = self._env.scene._ALL_INDICES
        self.goal_vel_visualizer.visualize(position, desired_quat, desired_scale, environment_ids=environment_ids)
        self.current_vel_visualizer.visualize(position, actual_quat, actual_scale, environment_ids=environment_ids)


@configclass
class LinkVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity command with link-origin tracking metrics and optional stratified modes."""

    class_type: type = LinkVelocityCommand
    rel_in_place_turn_envs: float = 0.0
    rel_low_speed_envs: float = 0.0
    in_place_turn_ang_vel_z_range: tuple[float, float] = (0.25, 1.55)
    """Absolute yaw-rate bounds for turns, sampled equally in either direction."""
    low_speed_lin_vel_x: tuple[float, float] = (-0.4, 0.4)
    low_speed_lin_vel_y: tuple[float, float] = (-0.3, 0.3)
    low_speed_ang_vel_z: tuple[float, float] | None = (-0.8, 0.8)
    """Optional yaw-rate bounds for direct and heading-controlled low-speed commands."""
