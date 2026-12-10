# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reference motion reset events for AMP environments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

    from legged_lab.envs import ManagerBasedAmpEnv


def reset_robot_from_motion(
    env: ManagerBasedAmpEnv,
    env_ids: torch.Tensor | slice,
    term_name: str,
    root_position_w_field: str,
    root_quaternion_w_field: str,
    root_linear_velocity_w_field: str,
    root_angular_velocity_w_field: str,
    joint_position_field: str,
    joint_velocity_field: str,
    use_motion_root_position: bool = True,
    use_motion_root_quaternion: bool = True,
    pose_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg | None = None,
    height_offset: float = 0.0,
    default_pose_probability: float = 0.0,
) -> None:
    """Reset selected robots from independent reference frames.

    The motion root position is centered horizontally on each environment
    origin when selected. Otherwise, position and orientation are sampled as
    offsets from the robot's default root pose, as in Isaac Lab's uniform root
    reset event. For motion resets, root velocities and joint state come from the same frame.

    Args:
        env: AMP environment containing the motion data manager.
        env_ids: Environment indices or a positive-step slice to reset.
        term_name: Name of the single-frame motion data term.
        root_position_w_field: Dataset field for world-frame root position [m].
        root_quaternion_w_field: Dataset field for world-frame root orientation, in XYZW order.
        root_linear_velocity_w_field: Dataset field for world-frame root link linear velocity [m/s].
        root_angular_velocity_w_field: Dataset field for world-frame root link angular velocity [rad/s].
        joint_position_field: Dataset field for joint positions [rad], in articulation order.
        joint_velocity_field: Dataset field for joint velocities [rad/s], in articulation order.
        use_motion_root_position: Use the sampled motion's root position.
        use_motion_root_quaternion: Use the sampled motion's root orientation.
        pose_range: Uniform offset ranges for ``x``, ``y``, ``z``, ``roll``,
            ``pitch``, and ``yaw`` when the corresponding motion pose is not used.
            Missing axes default to zero offset. Angles are in radians.
        asset_cfg: Robot articulation to reset. Defaults to ``robot``.
        height_offset: Additional world-z clearance applied to motion resets.
        default_pose_probability: Fraction of robots reset to their configured default state.
    """
    if not 0.0 <= default_pose_probability <= 1.0:
        raise ValueError("default_pose_probability must be in [0, 1].")
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    if env_ids.numel() == 0:
        return

    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    motion_data_manager = env.motion_data_manager
    if motion_data_manager is None:
        raise RuntimeError("reference motion reset requires a configured MotionDataManager")
    term = motion_data_manager.get_term(term_name)
    if any(offsets != (0.0,) for offsets in term.cfg.read.offsets.values()):
        raise ValueError(f"reference reset term {term_name!r} must return single frames")

    robot: Articulation = env.scene[asset_cfg.name]
    if default_pose_probability:
        use_default = torch.rand(len(env_ids), device=env.device) < default_pose_probability
        default_ids = env_ids[use_default]
        if default_ids.numel():
            pose = robot.data.default_root_pose.torch[default_ids].clone()
            pose[:, :3] += env.scene.env_origins[default_ids]
            robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=default_ids)
            robot.write_root_velocity_to_sim_index(
                root_velocity=robot.data.default_root_vel.torch[default_ids], env_ids=default_ids
            )
            robot.write_joint_position_to_sim_index(
                position=robot.data.default_joint_pos.torch[default_ids], env_ids=default_ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=robot.data.default_joint_vel.torch[default_ids], env_ids=default_ids
            )
        env_ids = env_ids[~use_default]
        if not env_ids.numel():
            return

    batch = {
        key: value[:, 0]
        for key, value in term.sample(len(env_ids), device=env.device).items()
        if key in term.cfg.read.offsets
    }
    if not use_motion_root_position or not use_motion_root_quaternion:
        pose_range = pose_range or {}
        pose_keys = ("x", "y", "z", "roll", "pitch", "yaw")
        ranges = torch.tensor([pose_range.get(key, (0.0, 0.0)) for key in pose_keys], device=robot.device)
        offsets = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=robot.device)
        default_root_pose = robot.data.default_root_pose.torch[env_ids]

    if use_motion_root_position:
        root_position = batch[root_position_w_field].clone()
        root_position[:, :2] = 0.0
        root_position += env.scene.env_origins[env_ids]
    else:
        root_position = default_root_pose[:, :3] + env.scene.env_origins[env_ids] + offsets[:, :3]
    root_position[:, 2] += height_offset

    if use_motion_root_quaternion:
        root_quaternion = batch[root_quaternion_w_field]
    else:
        orientation_delta = math_utils.quat_from_euler_xyz(offsets[:, 3], offsets[:, 4], offsets[:, 5])
        root_quaternion = math_utils.quat_mul(default_root_pose[:, 3:7], orientation_delta)

    root_pose = torch.cat((root_position, root_quaternion), dim=-1)
    root_velocity = torch.cat((batch[root_linear_velocity_w_field], batch[root_angular_velocity_w_field]), dim=-1)
    # Preprocessing writes the joint axes in the target articulation's configured order.
    joint_position = batch[joint_position_field]
    joint_velocity = batch[joint_velocity_field]

    robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
    robot.write_joint_position_to_sim_index(position=joint_position, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)
