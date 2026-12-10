# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration objects for the Legged Lab RSL-RL AMP implementation."""

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass


@configclass
class RslRlAmpDiscriminatorCfg:
    """Configuration for the AMP discriminator network and style reward."""

    hidden_dims: list[int] = MISSING
    """Hidden layer widths of the discriminator MLP."""

    activation: str = "elu"
    """Activation function used by the discriminator MLP."""

    style_reward_scale: float = 1.0
    """Scale applied to the discriminator-derived style reward."""

    task_reward_lerp: float = 0.0
    """Task-reward fraction in the blended reward, in the closed interval ``[0, 1]``."""

    normalization_until: int = 100_000_000
    """Number of discriminator frames used to update observation normalization statistics."""


@configclass
class RslRlAmpDemoSamplerCfg:
    """Task-specific provider for reference discriminator windows."""

    class_name: str = MISSING
    """Qualified name of a sampler accepting ``env`` and ``device`` arguments."""

    term_name: str = MISSING
    """Environment-owned motion data term containing LeRobot temporal windows."""

    root_quaternion_w_field: str = MISSING
    """Dataset field for world-frame root orientation in XYZW order."""

    root_angular_velocity_w_field: str = MISSING
    """Dataset field for world-frame root angular velocity [rad/s]."""

    joint_position_field: str = MISSING
    """Dataset field for joint positions [rad], in articulation order."""

    joint_velocity_field: str = MISSING
    """Dataset field for joint velocities [rad/s], in articulation order."""

    asset_name: str = "robot"
    """Articulation whose joint order defines the discriminator frame."""


@configclass
class RslRlAmpCfg:
    """Configuration for Adversarial Motion Priors training."""

    history_length: int = 5
    """Number of chronological agent frames in each discriminator input."""

    replay_buffer_length: int | None = None
    """Replay length in environment steps.

    When ``None``, the replay buffer stores exactly one PPO rollout.
    """

    grad_penalty_scale: float = 10.0
    """Scale of the discriminator gradient penalty."""

    discriminator_trunk_weight_decay: float = 1.0e-4
    """Weight decay applied to the discriminator hidden layers."""

    discriminator_head_weight_decay: float = 1.0e-2
    """Weight decay applied to the discriminator output layer."""

    discriminator_learning_rate: float = 1.0e-5
    """Learning rate of the discriminator optimizer."""

    discriminator_max_grad_norm: float = 1.0
    """Maximum discriminator gradient norm."""

    discriminator_update_interval: int = 1
    """Number of discriminator mini-batches between optimizer steps."""

    discriminator_batch_size: int = 2048
    """Maximum expert and agent windows per discriminator update.

    The actual batch is capped by one rollout and the agent replay capacity.
    """

    demo_sampler: RslRlAmpDemoSamplerCfg = RslRlAmpDemoSamplerCfg()
    """Reference-window provider constructed from the environment's motion manager."""

    loss_type: Literal["GAN", "LSGAN", "WGAN"] = "LSGAN"
    """Discriminator objective."""

    discriminator: RslRlAmpDiscriminatorCfg = RslRlAmpDiscriminatorCfg()
    """Discriminator network and reward configuration."""
