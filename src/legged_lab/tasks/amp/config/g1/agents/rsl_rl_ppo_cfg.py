# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlSymmetryCfg

from legged_lab.algorithms.rsl_rl import (
    RslRlAmpCfg,
    RslRlAmpDemoSamplerCfg,
    RslRlAmpDiscriminatorCfg,
    RslRlPpoAmpAlgorithmCfg,
)
from legged_lab.tasks.amp.mdp.perceptive import compute_perceptive_symmetric_states
from legged_lab.tasks.amp.mdp.symmetry import compute_symmetric_states

from ..env_cfg import AMP_EXPERT_FIELDS, AMP_HISTORY_STEPS


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50_000
    save_interval = 200
    experiment_name = "g1_amp_flat"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["critic"],
        "discriminator": ["disc"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAmpAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        amp_cfg=RslRlAmpCfg(
            history_length=AMP_HISTORY_STEPS,
            grad_penalty_scale=40.0,
            discriminator_trunk_weight_decay=1.0e-4,
            discriminator_head_weight_decay=1.0e-1,
            discriminator_learning_rate=1.0e-5,
            discriminator_max_grad_norm=1.0,
            discriminator_update_interval=5,
            discriminator_batch_size=2048,
            demo_sampler=RslRlAmpDemoSamplerCfg(
                class_name="legged_lab.tasks.amp.mdp.demonstrations:AmpDemoSampler",
                term_name="expert",
                **AMP_EXPERT_FIELDS,
            ),
            discriminator=RslRlAmpDiscriminatorCfg(
                hidden_dims=[1024, 512],
                style_reward_scale=2.0,
                task_reward_lerp=0.5,
            ),
            loss_type="LSGAN",
        ),
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            data_augmentation_func=compute_symmetric_states,
            use_mirror_loss=True,
            mirror_loss_coeff=0.1,
        ),
    )


@configclass
class PerceptivePPORunnerCfg(PPORunnerCfg):
    """Separate actor/critic CNNs with slower AMP discriminator updates."""

    experiment_name = "g1_amp_perceptive"
    obs_groups = {
        "actor": ["policy", "terrain"],
        "critic": ["critic", "terrain"],
        "discriminator": ["disc"],
    }

    def __post_init__(self) -> None:
        self.algorithm.amp_cfg.discriminator_update_interval = 8
        for name in ("actor", "critic"):
            model = getattr(self, name)
            setattr(
                self,
                name,
                RslRlCNNModelCfg(
                    hidden_dims=model.hidden_dims.copy(),
                    activation=model.activation,
                    obs_normalization=model.obs_normalization,
                    distribution_cfg=model.distribution_cfg,
                    cnn_cfg=RslRlCNNModelCfg.CNNCfg(
                        output_channels=[16, 32, 32],
                        kernel_size=3,
                        stride=[2, 2, 2],
                        padding="zeros",
                        norm="none",
                        activation="elu",
                        global_pool="none",
                        flatten=True,
                    ),
                ),
            )
        self.algorithm.symmetry_cfg.data_augmentation_func = compute_perceptive_symmetric_states


@configclass
class WGANPPORunnerCfg(PPORunnerCfg):
    """G1 AMP training with the Wasserstein discriminator objective."""

    experiment_name = "g1_amp_flat_wgan"

    def __post_init__(self) -> None:
        self.algorithm.amp_cfg.loss_type = "WGAN"
