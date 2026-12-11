# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO extended with an Adversarial Motion Priors objective."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import reduce_gradients_in_buckets, resolve_class, resolve_obs_groups
from tensordict import TensorDict

from .discriminator import (
    AmpDiscriminator,
    LossType,
    concatenate_observation_groups,
    resolve_amp_config,
)
from .storage import AmpReplayBuffer, DiscriminatorHistory


class _AmpDemoSampler(Protocol):
    """Reference-window interface required by the AMP algorithm."""

    @property
    def history_length(self) -> int: ...

    @property
    def frame_dim(self) -> int: ...

    def sample(self, count: int) -> torch.Tensor: ...


class PPOAMP(PPO):
    """Train PPO with discriminator-derived style rewards and motion demonstrations."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        initial_discriminator_frame: torch.Tensor,
        demo_sampler: _AmpDemoSampler,
        num_envs: int,
        num_steps_per_env: int,
        amp_cfg: dict,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        use_mixed_precision: bool = False,
        device: str = "cpu",
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        multi_gpu_cfg: dict | None = None,
        grad_reduce_bucket_mb: float = 25,
    ):
        """Initialize PPO and its AMP-specific components."""
        super().__init__(
            actor=actor,
            critic=critic,
            storage=storage,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            clip_param=clip_param,
            gamma=gamma,
            lam=lam,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            optimizer=optimizer,
            use_clipped_value_loss=use_clipped_value_loss,
            schedule=schedule,
            desired_kl=desired_kl,
            normalize_advantage_per_mini_batch=normalize_advantage_per_mini_batch,
            use_mixed_precision=use_mixed_precision,
            device=device,
            rnd_cfg=rnd_cfg,
            symmetry_cfg=symmetry_cfg,
            multi_gpu_cfg=multi_gpu_cfg,
            grad_reduce_bucket_mb=grad_reduce_bucket_mb,
        )

        self.amp_cfg = amp_cfg
        self.discriminator_observation_groups = amp_cfg["observation_groups"]["discriminator"]
        self.demo_sampler = demo_sampler
        self.step_dt = amp_cfg["step_dt"]
        self.loss_type = LossType(amp_cfg["loss_type"])

        discriminator_cfg = amp_cfg["discriminator"]
        self.discriminator = AmpDiscriminator(
            frame_dim=amp_cfg["frame_dim"],
            history_length=amp_cfg["history_length"],
            loss_type=self.loss_type,
            **discriminator_cfg,
        ).to(device)
        self.discriminator_history = DiscriminatorHistory(
            initial_discriminator_frame.to(device),
            history_length=amp_cfg["history_length"],
        )

        replay_buffer_length = amp_cfg.get("replay_buffer_length") or num_steps_per_env
        self.agent_replay = AmpReplayBuffer(replay_buffer_length, num_envs, device)

        if num_mini_batches < 1 or num_learning_epochs < 1:
            raise ValueError("AMP requires positive num_mini_batches and num_learning_epochs")
        rollout_size = num_envs * num_steps_per_env
        if rollout_size % num_mini_batches != 0:
            raise ValueError("AMP rollout size must be divisible by num_mini_batches")
        configured_batch_size = amp_cfg["discriminator_batch_size"]
        if (
            isinstance(configured_batch_size, bool)
            or not isinstance(configured_batch_size, int)
            or configured_batch_size < 1
        ):
            raise ValueError("discriminator_batch_size must be a positive integer")
        self.discriminator_batch_size = min(configured_batch_size, rollout_size, replay_buffer_length * num_envs)

        self.discriminator_optimizer = torch.optim.Adam(
            [
                {
                    "params": self.discriminator.trunk.parameters(),
                    "weight_decay": amp_cfg["discriminator_trunk_weight_decay"],
                },
                {
                    "params": self.discriminator.head.parameters(),
                    "weight_decay": amp_cfg["discriminator_head_weight_decay"],
                },
            ],
            lr=amp_cfg["discriminator_learning_rate"],
        )
        self.discriminator_max_grad_norm = amp_cfg["discriminator_max_grad_norm"]
        self.discriminator_update_interval = amp_cfg["discriminator_update_interval"]
        if self.discriminator_update_interval < 1:
            raise ValueError("discriminator_update_interval must be positive.")

        self.style_rewards: torch.Tensor | None = None
        self.discriminator_scores: torch.Tensor | None = None
        self.blended_rewards: torch.Tensor | None = None

    """
    Operations.
    """

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
    ):
        """Build AMP windows, blend rewards, and record one environment transition."""
        returned_frame = concatenate_observation_groups(
            obs,
            self.discriminator_observation_groups,
            expected_ndim=2,
        )
        done_mask = dones.bool()
        final_frame = None
        if bool(torch.any(done_mask).item()):
            final_observations = extras.get("final_obs")
            if final_observations is None:
                raise RuntimeError(
                    "PPOAMP requires extras['final_obs'] for done environments. "
                    "Set ManagerBasedRLEnvCfg.compute_final_obs = True."
                )
            final_frame = concatenate_observation_groups(
                final_observations,
                self.discriminator_observation_groups,
                expected_ndim=2,
            ).to(self.device)

        agent_windows = self.discriminator_history.advance(returned_frame, done_mask, final_frame)
        self.style_rewards, self.discriminator_scores = self.discriminator.predict_style_reward(
            agent_windows,
            step_dt=self.step_dt,
        )
        self.blended_rewards = self.discriminator.blend_rewards(rewards, self.style_rewards)

        self.agent_replay.append(agent_windows)
        super().process_env_step(obs, self.blended_rewards, dones, extras)

    def update(self) -> dict[str, float]:
        """Update PPO and the AMP discriminator."""
        ppo_losses = super().update()
        discriminator_losses = self._update_discriminator()
        return {**ppo_losses, **discriminator_losses}

    def train_mode(self):
        """Set all learnable models to training mode."""
        super().train_mode()
        self.discriminator.train()

    def eval_mode(self):
        """Set all learnable models to evaluation mode."""
        super().eval_mode()
        self.discriminator.eval()

    def save(self) -> dict:
        """Return PPO and AMP state for checkpointing."""
        saved = super().save()
        saved["amp_discriminator_state_dict"] = self.discriminator.state_dict()
        saved["amp_discriminator_optimizer_state_dict"] = self.discriminator_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load PPO and optional AMP state from a checkpoint."""
        load_all = load_cfg is None
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        load_discriminator = load_all or bool(load_cfg and load_cfg.get("amp_discriminator", True))
        load_optimizer = load_all or bool(load_cfg and load_cfg.get("optimizer", True))
        if load_discriminator and "amp_discriminator_state_dict" in loaded_dict:
            self.discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
        if load_optimizer and "amp_discriminator_optimizer_state_dict" in loaded_dict:
            self.discriminator_optimizer.load_state_dict(loaded_dict["amp_discriminator_optimizer_state_dict"])
        return load_iteration

    """
    Operations: Construction and distributed training.
    """

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOAMP:
        """Construct PPOAMP from an RSL-RL runner configuration."""
        algorithm_class, algorithm_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])

        default_sets = ["actor", "critic", "discriminator"]
        if algorithm_cfg.get("rnd_cfg") is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
        algorithm_cfg = resolve_rnd_config(algorithm_cfg, obs, cfg["obs_groups"], env)
        algorithm_cfg = resolve_symmetry_config(algorithm_cfg, env)
        algorithm_cfg = resolve_amp_config(algorithm_cfg, obs, cfg["obs_groups"], env)
        algorithm_cfg["amp_cfg"]["observation_groups"] = cfg["obs_groups"]

        sampler_class, sampler_cfg = resolve_class(algorithm_cfg["amp_cfg"]["demo_sampler"])
        demo_sampler: _AmpDemoSampler = sampler_class(env=env.unwrapped, device=device, **sampler_cfg)
        if demo_sampler.history_length != algorithm_cfg["amp_cfg"]["history_length"]:
            raise ValueError("AMP demonstration history length does not match the discriminator")
        if demo_sampler.frame_dim != algorithm_cfg["amp_cfg"]["frame_dim"]:
            raise ValueError("AMP demonstration frame dimension does not match the discriminator")

        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg).to(device)
        print(f"Actor Model: {actor}")
        if algorithm_cfg.pop("share_cnn_encoders", None):
            critic_cfg["cnns"] = actor.cnns
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")

        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        initial_frame = concatenate_observation_groups(
            obs,
            cfg["obs_groups"]["discriminator"],
            expected_ndim=2,
        )
        algorithm: PPOAMP = algorithm_class(
            actor,
            critic,
            storage,
            initial_discriminator_frame=initial_frame,
            demo_sampler=demo_sampler,
            num_envs=env.num_envs,
            num_steps_per_env=cfg["num_steps_per_env"],
            device=device,
            **algorithm_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        algorithm.compile(cfg.get("torch_compile_mode"))
        return algorithm

    def broadcast_parameters(self):
        """Broadcast PPO and AMP parameters from the primary distributed rank."""
        super().broadcast_parameters()
        for tensor in self.discriminator.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)

    """
    Internal helpers.
    """

    def _update_discriminator(self) -> dict[str, float]:
        total_loss = 0.0
        total_gradient_penalty = 0.0
        total_agent_score = 0.0
        total_demonstration_score = 0.0
        num_optimizer_steps = 0

        num_candidate_batches = self.num_mini_batches * self.num_learning_epochs
        for _ in range(0, num_candidate_batches, self.discriminator_update_interval):
            agent_batch = self.agent_replay.sample(self.discriminator_batch_size)
            demonstration_batch = self.demo_sampler.sample(self.discriminator_batch_size)
            with torch.no_grad():
                normalized_agent = self.discriminator.normalize(agent_batch)
                normalized_demonstration = self.discriminator.normalize(demonstration_batch)

            agent_scores = self.discriminator(normalized_agent)
            demonstration_scores = self.discriminator(normalized_demonstration)
            discriminator_loss = self._compute_discriminator_loss(agent_scores, demonstration_scores)
            gradient_penalty = self.discriminator.compute_gradient_penalty(
                normalized_demonstration,
                scale=self.amp_cfg["grad_penalty_scale"],
            )

            self.discriminator_optimizer.zero_grad()
            (discriminator_loss + gradient_penalty).backward()
            if self.is_multi_gpu:
                reduce_gradients_in_buckets(
                    self.discriminator.parameters(),
                    self.gpu_world_size,
                    self.grad_reduce_bucket_mb,
                )
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.discriminator_max_grad_norm)
            self.discriminator_optimizer.step()
            self.discriminator.update_normalization(agent_batch)
            total_loss += discriminator_loss.item()
            total_gradient_penalty += gradient_penalty.item()

            total_agent_score += agent_scores.mean().item()
            total_demonstration_score += demonstration_scores.mean().item()
            num_optimizer_steps += 1

        return {
            "amp/discriminator_loss": total_loss / num_optimizer_steps,
            "amp/gradient_penalty": total_gradient_penalty / num_optimizer_steps,
            "amp/agent_score": total_agent_score / num_optimizer_steps,
            "amp/demonstration_score": total_demonstration_score / num_optimizer_steps,
        }

    def _compute_discriminator_loss(
        self,
        agent_scores: torch.Tensor,
        demonstration_scores: torch.Tensor,
    ) -> torch.Tensor:
        if self.loss_type == LossType.GAN:
            binary_cross_entropy = nn.BCEWithLogitsLoss()
            return 0.5 * (
                binary_cross_entropy(agent_scores, torch.zeros_like(agent_scores))
                + binary_cross_entropy(demonstration_scores, torch.ones_like(demonstration_scores))
            )
        if self.loss_type == LossType.LSGAN:
            mean_squared_error = nn.MSELoss()
            return 0.5 * (
                mean_squared_error(agent_scores, -torch.ones_like(agent_scores))
                + mean_squared_error(demonstration_scores, torch.ones_like(demonstration_scores))
            )
        return -demonstration_scores.mean() + agent_scores.mean()
