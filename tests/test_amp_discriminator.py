# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for AMP observation and discriminator contracts."""

import pytest
import torch
from tensordict import TensorDict

from legged_lab.algorithms.rsl_rl import RslRlAmpCfg, RslRlAmpDiscriminatorCfg, RslRlPpoAmpAlgorithmCfg
from legged_lab.algorithms.rsl_rl.amp import (
    PPOAMP,
    AmpDiscriminator,
    LossType,
    concatenate_observation_groups,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_concatenate_observation_groups_preserves_group_order():
    """Configured discriminator group order defines the feature layout."""
    observations = {
        "joint": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "velocity": torch.tensor([[5.0], [6.0]]),
    }

    result = concatenate_observation_groups(observations, ["velocity", "joint"], expected_ndim=2)

    torch.testing.assert_close(result, torch.tensor([[5.0, 1.0, 2.0], [6.0, 3.0, 4.0]]))


def test_amp_discriminator_accepts_temporal_windows():
    """The discriminator consumes three-dimensional windows and returns one score per sample."""
    discriminator = AmpDiscriminator(
        frame_dim=4,
        history_length=5,
        loss_type=LossType.LSGAN,
        hidden_dims=[16, 8],
    )
    windows = torch.randn(7, 5, 4)

    scores = discriminator(discriminator.normalize(windows))
    rewards, reward_scores = discriminator.predict_style_reward(windows, step_dt=0.02)

    assert scores.shape == (7, 1)
    assert rewards.shape == (7,)
    assert reward_scores.shape == (7,)
    assert torch.all(rewards >= 0.0)


def test_amp_algorithm_cfg_resolves_to_new_package():
    """Task agent configs can select PPOAMP without importing task-specific modules."""
    cfg = RslRlPpoAmpAlgorithmCfg()

    assert cfg.class_name == "legged_lab.algorithms.rsl_rl.amp.ppo_amp:PPOAMP"
    assert cfg.amp_cfg.history_length == 5


def test_ppo_amp_constructs_and_processes_final_observations():
    """The current RSL-RL factory contract builds PPOAMP and preserves a terminal discriminator frame."""
    num_envs = 2
    history_length = 3
    initial_obs = TensorDict(
        {
            "policy": torch.zeros(num_envs, 4),
            "disc": torch.tensor([[0.0, 1.0], [10.0, 11.0]]),
        },
        batch_size=[num_envs],
    )
    cfg = {
        "num_steps_per_env": 2,
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
            "discriminator": ["disc"],
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [8],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [8],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": None,
        },
        "algorithm": RslRlPpoAmpAlgorithmCfg(
            num_learning_epochs=1,
            num_mini_batches=1,
            learning_rate=1.0e-3,
            schedule="fixed",
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.0,
            desired_kl=0.01,
            max_grad_norm=1.0,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            amp_cfg=RslRlAmpCfg(
                history_length=history_length,
                discriminator=RslRlAmpDiscriminatorCfg(hidden_dims=[8]),
            ),
        ).to_dict(),
        "multi_gpu": None,
        "torch_compile_mode": None,
    }
    cfg["algorithm"]["amp_cfg"]["demo_sampler"] = {"class_name": _FakeDemoSampler}

    algorithm = PPOAMP.construct_algorithm(initial_obs, _FakeRslRlEnv(num_envs), cfg, device="cpu")
    saved = algorithm.save()
    assert "amp_demo_sampler_state_dict" not in saved
    assert "amp_discriminator_state_dict" in saved
    assert "amp_discriminator_optimizer_state_dict" in saved
    algorithm.load(saved, load_cfg=None, strict=True)
    algorithm.act(initial_obs)
    returned_obs = TensorDict(
        {
            "policy": torch.ones(num_envs, 4),
            "disc": torch.tensor([[100.0, 101.0], [12.0, 13.0]]),
        },
        batch_size=[num_envs],
    )
    algorithm.process_env_step(
        returned_obs,
        rewards=torch.ones(num_envs),
        dones=torch.tensor([True, False]),
        extras={"final_obs": {"disc": torch.tensor([[2.0, 3.0], [12.0, 13.0]])}},
    )

    assert algorithm.agent_replay.length == 1
    torch.testing.assert_close(
        algorithm.discriminator_history.frames,
        torch.tensor(
            [
                [[100.0, 101.0], [100.0, 101.0], [100.0, 101.0]],
                [[10.0, 11.0], [10.0, 11.0], [12.0, 13.0]],
            ]
        ),
    )


class _FakeRslRlEnv:
    """Minimal environment surface consumed by ``PPOAMP.construct_algorithm``."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.num_actions = 2
        self.step_dt = 0.02

    @property
    def unwrapped(self) -> "_FakeRslRlEnv":
        """Return the environment carrying the Isaac Lab timing contract."""
        return self


class _FakeDemoSampler:
    """Minimal expert source used by the AMP construction contract."""

    history_length = 3
    frame_dim = 2

    def __init__(self, env: _FakeRslRlEnv, device: str):
        self.device = device

    def sample(self, count: int) -> torch.Tensor:
        return torch.zeros(count, self.history_length, self.frame_dim, device=self.device)
