# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Discriminator model and live-observation validation for RSL-RL AMP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

import torch
import torch.nn as nn
from rsl_rl.env import VecEnv
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict
from torch import autograd


class LossType(StrEnum):
    """Supported AMP discriminator objectives."""

    GAN = "GAN"
    LSGAN = "LSGAN"
    WGAN = "WGAN"


def concatenate_observation_groups(
    observations: TensorDict | Mapping[str, torch.Tensor],
    group_names: Sequence[str],
    expected_ndim: int,
) -> torch.Tensor:
    """Concatenate observation groups along their feature dimension.

    Args:
        observations: Observation mapping containing tensor-valued groups.
        group_names: Groups to concatenate in discriminator feature order.
        expected_ndim: Required rank of every group tensor.

    Returns:
        Concatenated observations.

    Raises:
        ValueError: If no groups are configured or their leading shapes are incompatible.
        KeyError: If a configured group is absent.
        TypeError: If a configured group is not tensor-valued.
    """
    if not group_names:
        raise ValueError("At least one discriminator observation group is required.")

    tensors = []
    leading_shape: tuple[int, ...] | None = None
    for group_name in group_names:
        if group_name not in observations:
            raise KeyError(f"Observation group {group_name!r} is not present.")
        tensor = observations[group_name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Observation group {group_name!r} must be a tensor, got {type(tensor).__name__}.")
        if tensor.ndim != expected_ndim:
            raise ValueError(
                f"Observation group {group_name!r} must have rank {expected_ndim}, got shape {tuple(tensor.shape)}."
            )
        if leading_shape is None:
            leading_shape = tuple(tensor.shape[:-1])
        elif tuple(tensor.shape[:-1]) != leading_shape:
            raise ValueError(
                f"Observation group {group_name!r} has leading shape {tuple(tensor.shape[:-1])}, "
                f"expected {leading_shape}."
            )
        tensors.append(tensor)
    return torch.cat(tensors, dim=-1)


class AmpDiscriminator(nn.Module):
    """Score chronological motion windows and produce AMP style rewards."""

    def __init__(
        self,
        frame_dim: int,
        history_length: int,
        loss_type: LossType,
        hidden_dims: Sequence[int],
        activation: str = "elu",
        style_reward_scale: float = 1.0,
        task_reward_lerp: float = 0.0,
        normalization_until: int = 100_000_000,
    ):
        """Initialize the discriminator.

        Args:
            frame_dim: Feature dimension of one discriminator frame.
            history_length: Number of chronological frames per input window.
            loss_type: Discriminator objective.
            hidden_dims: Hidden layer widths.
            activation: Hidden-layer activation name.
            style_reward_scale: Scale applied to the style reward.
            task_reward_lerp: Task-reward fraction in the blended reward.
            normalization_until: Number of frames used to update normalization statistics.

        Raises:
            ValueError: If a dimension, scale, or interpolation value is invalid.
        """
        super().__init__()
        if frame_dim < 1 or history_length < 1:
            raise ValueError("frame_dim and history_length must be positive.")
        if not hidden_dims or any(hidden_dim < 1 for hidden_dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive layer widths.")
        if style_reward_scale < 0.0:
            raise ValueError("style_reward_scale must be non-negative.")
        if not 0.0 <= task_reward_lerp <= 1.0:
            raise ValueError("task_reward_lerp must be in the closed interval [0, 1].")

        self.frame_dim = frame_dim
        self.history_length = history_length
        self.loss_type = loss_type
        self.style_reward_scale = style_reward_scale
        self.task_reward_lerp = task_reward_lerp

        layers: list[nn.Module] = []
        input_dim = frame_dim * history_length
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), resolve_nn_activation(activation)))
            input_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, 1)

        self.observation_normalizer = EmpiricalNormalization(shape=frame_dim, until=normalization_until)
        self.output_normalizer: nn.Module
        if loss_type == LossType.WGAN:
            self.output_normalizer = EmpiricalNormalization(shape=1, until=normalization_until)
        else:
            self.output_normalizer = nn.Identity()

    def forward(self, normalized_windows: torch.Tensor) -> torch.Tensor:
        """Return discriminator scores for normalized temporal windows."""
        self._validate_windows(normalized_windows)
        flattened = normalized_windows.reshape(normalized_windows.shape[0], -1)
        return self.head(self.trunk(flattened))

    def normalize(self, windows: torch.Tensor) -> torch.Tensor:
        """Normalize windows per frame feature without updating running statistics."""
        self._validate_windows(windows)
        flattened = windows.reshape(-1, self.frame_dim)
        return self.observation_normalizer(flattened).reshape_as(windows)

    def update_normalization(self, windows: torch.Tensor):
        """Update observation-normalization statistics from unnormalized windows."""
        self._validate_windows(windows)
        self.observation_normalizer.update(windows.reshape(-1, self.frame_dim))

    def predict_style_reward(self, windows: torch.Tensor, step_dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute style rewards and raw discriminator scores for agent windows.

        Args:
            windows: Unnormalized agent windows.
            step_dt: Environment step duration [s].

        Returns:
            Style rewards and raw discriminator scores, each shaped ``(batch_size,)``.
        """
        was_training = self.training
        with torch.no_grad():
            self.eval()
            scores = self(self.normalize(windows))
            if self.loss_type == LossType.GAN:
                probability = torch.sigmoid(scores)
                rewards = -torch.log(torch.clamp(1.0 - probability, min=1.0e-6))
            elif self.loss_type == LossType.LSGAN:
                rewards = torch.clamp(1.0 - 0.25 * torch.square(scores - 1.0), min=0.0)
            else:
                rewards = self.output_normalizer(scores)

            style_rewards = step_dt * self.style_reward_scale * rewards
            if was_training:
                self.train()
                if self.loss_type == LossType.WGAN:
                    self.output_normalizer.update(scores)  # type: ignore[attr-defined]
        return style_rewards.squeeze(-1), scores.squeeze(-1)

    def blend_rewards(self, task_rewards: torch.Tensor, style_rewards: torch.Tensor) -> torch.Tensor:
        """Blend task and style rewards using the configured task fraction."""
        return self.task_reward_lerp * task_rewards + (1.0 - self.task_reward_lerp) * style_rewards

    def compute_gradient_penalty(self, normalized_demo_windows: torch.Tensor, scale: float) -> torch.Tensor:
        """Compute the demonstration gradient penalty used by AMP."""
        self._validate_windows(normalized_demo_windows)
        demo_copy = normalized_demo_windows.detach().clone().requires_grad_(True)
        scores = self(demo_copy)
        gradients = autograd.grad(
            outputs=scores,
            inputs=demo_copy,
            grad_outputs=torch.ones_like(scores),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return scale * gradients.flatten(1).square().sum(dim=1).mean()

    """
    Internal helpers.
    """

    def _validate_windows(self, windows: torch.Tensor):
        expected_tail = (self.history_length, self.frame_dim)
        if windows.ndim != 3 or tuple(windows.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected discriminator windows with shape (batch_size, {expected_tail[0]}, {expected_tail[1]}), "
                f"got {tuple(windows.shape)}."
            )


def resolve_amp_config(
    algorithm_cfg: dict,
    observations: TensorDict,
    observation_groups: dict[str, list[str]],
    env: VecEnv,
) -> dict:
    """Validate live AMP observations and add derived dimensions to an algorithm config.

    The agent discriminator groups must contain single frames with shape
    ``(num_envs, frame_dim)``. Expert windows come from an independent sampler.

    Args:
        algorithm_cfg: Resolved PPOAMP constructor configuration.
        observations: Initial environment observations.
        observation_groups: Resolved RSL-RL observation-set mapping.
        env: Wrapped RSL-RL environment.

    Returns:
        The input configuration with runtime dimensions added to ``amp_cfg``.

    Raises:
        ValueError: If AMP configuration or observation sets are incompatible.
    """
    amp_cfg = algorithm_cfg.get("amp_cfg")
    if not isinstance(amp_cfg, dict):
        raise ValueError("PPOAMP requires an 'amp_cfg' mapping.")
    history_length = amp_cfg.get("history_length")
    if not isinstance(history_length, int) or history_length < 1:
        raise ValueError("amp_cfg.history_length must be a positive integer.")

    required_sets = ("discriminator",)
    missing_sets = [set_name for set_name in required_sets if set_name not in observation_groups]
    if missing_sets:
        raise ValueError(f"PPOAMP is missing observation sets: {missing_sets}.")

    agent_frames = concatenate_observation_groups(
        observations,
        observation_groups["discriminator"],
        expected_ndim=2,
    )
    amp_cfg["frame_dim"] = agent_frames.shape[1]
    amp_cfg["step_dt"] = float(env.unwrapped.step_dt)  # type: ignore[attr-defined]
    return algorithm_cfg
