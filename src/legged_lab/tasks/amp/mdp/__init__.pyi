# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    "AmpDemoSampler",
    "FootSupportPenalty",
    "LocalTerrainHeightTermination",
    "LinkVelocityCommand",
    "LinkVelocityCommandCfg",
    "base_link_lin_vel",
    "body_lin_acc_l1",
    "contact_force_excess_l2",
    "excessive_yaw_rate",
    "feet_air_time_positive_biped",
    "feet_contact_yaw_rate",
    "feet_link_slide",
    "feet_flight_penalty",
    "feet_stumble",
    "height_scan_image",
    "joint_pos_target_l2",
    "link_lin_vel_z_l2",
    "push_by_setting_link_velocity",
    "reset_robot_from_motion",
    "root_local_rot_tan_norm",
    "stand_still_joint_deviation_l1",
    "stand_still_stability",
    "terrain_bounds",
    "track_ang_vel_z_world_exp",
    "track_link_lin_vel_xy_yaw_frame_exp",
]

# Forward stable MDP terms lazily, then override with environment-specific terms below.
from isaaclab.envs.mdp import *  # noqa: F401, F403

from isaaclab_tasks.core.velocity.mdp.rewards import track_ang_vel_z_world_exp

from legged_lab.envs.mdp import (
    LinkVelocityCommand,
    LinkVelocityCommandCfg,
    base_link_lin_vel,
    feet_link_slide,
    link_lin_vel_z_l2,
    push_by_setting_link_velocity,
    track_link_lin_vel_xy_yaw_frame_exp,
)

from .demonstrations import AmpDemoSampler
from .events import reset_robot_from_motion
from .observations import height_scan_image, root_local_rot_tan_norm
from .rewards import (
    FootSupportPenalty,
    body_lin_acc_l1,
    contact_force_excess_l2,
    excessive_yaw_rate,
    feet_air_time_positive_biped,
    feet_contact_yaw_rate,
    feet_flight_penalty,
    feet_stumble,
    joint_pos_target_l2,
    stand_still_joint_deviation_l1,
    stand_still_stability,
)
from .terminations import LocalTerrainHeightTermination, terrain_bounds
