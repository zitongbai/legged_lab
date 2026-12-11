# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task feature encoding for the G1 AMP discriminator's expert windows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from legged_lab.envs import ManagerBasedAmpEnv
    from legged_lab.managers import MotionDataTerm


class AmpDemoSampler:
    """Encode motion-term windows for the AMP discriminator.

    The term and runtime own sampling, epoch progress and device transfer.
    This adapter only validates and encodes task-specific discriminator features.
    """

    def __init__(
        self,
        env: ManagerBasedAmpEnv,
        device: str | torch.device,
        term_name: str,
        root_quaternion_w_field: str,
        root_angular_velocity_w_field: str,
        joint_position_field: str,
        joint_velocity_field: str,
        asset_name: str = "robot",
    ):
        """Bind a motion term whose joint axes were aligned during preprocessing.

        Args:
            env: Environment owning the motion data manager.
            device: Device for the encoded expert windows.
            term_name: Motion term providing the expert windows.
            root_quaternion_w_field: Dataset field for world-frame root orientation, in XYZW order.
            root_angular_velocity_w_field: Dataset field for world-frame root angular velocity [rad/s].
            joint_position_field: Dataset field for joint positions [rad], in articulation order.
            joint_velocity_field: Dataset field for joint velocities [rad/s], in articulation order.
            asset_name: Articulation defining the discriminator frame size.
        """
        motion_manager = env.motion_data_manager
        if motion_manager is None:
            raise RuntimeError("AMP demonstrations require a MotionDataManager")
        self._term: MotionDataTerm = motion_manager.get_term(term_name)
        self._device = torch.device(device)
        self._root_quaternion_w_field = root_quaternion_w_field
        self._root_angular_velocity_w_field = root_angular_velocity_w_field
        self._joint_position_field = joint_position_field
        self._joint_velocity_field = joint_velocity_field

        fields = (root_quaternion_w_field, root_angular_velocity_w_field, joint_position_field, joint_velocity_field)
        timestamps = self._term.cfg.read.offsets
        if timestamps is None or any(feature not in timestamps for feature in fields):
            raise ValueError(f"AMP expert term {term_name!r} must provide all discriminator window features")
        offsets = tuple(timestamps[root_quaternion_w_field])
        if not offsets or any(tuple(timestamps[feature]) != offsets for feature in fields[1:]):
            raise ValueError("AMP expert window features must share the same nonempty timestamp offsets")
        self._history_length = len(offsets)

        robot = env.scene[asset_name]
        self._frame_dim = 3 + 2 * robot.num_joints

        if not self._term.cfg.repeat:
            raise ValueError("AMP expert sampling must repeat after dataset exhaustion")

    @property
    def history_length(self) -> int:
        """Number of chronological frames in each expert window."""
        return self._history_length

    @property
    def frame_dim(self) -> int:
        """Number of discriminator features in each frame."""
        return self._frame_dim

    def sample(self, count: int) -> torch.Tensor:
        """Encode expert windows supplied by the term's batch sampler."""
        return self._encode_batch(self._term.sample(count=count, device=self._device))

    def _encode_batch(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Pack a LeRobot batch in the simulator's discriminator feature order."""
        root_quaternion = batch[self._root_quaternion_w_field]
        if root_quaternion.ndim != 3 or root_quaternion.shape[1] != self._history_length:
            raise ValueError("AMP expert dataset returned an unexpected window shape")
        root_angular_velocity_b = math_utils.quat_apply_inverse(
            root_quaternion, batch[self._root_angular_velocity_w_field]
        )
        # Match DiscriminatorCfg's term order: base_ang_vel, joint_pos, joint_vel.
        windows = torch.cat(
            (root_angular_velocity_b, batch[self._joint_position_field], batch[self._joint_velocity_field]), dim=-1
        )
        if windows.shape[2] != self._frame_dim:
            raise ValueError("AMP expert frame dimension does not match the robot articulation")
        return windows
