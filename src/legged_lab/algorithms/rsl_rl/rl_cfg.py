# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL algorithm configurations maintained by Legged Lab."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from .amp.config import RslRlAmpCfg


@configclass
class RslRlPpoAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Configuration for PPO with an Adversarial Motion Priors discriminator."""

    class_name: str = "legged_lab.algorithms.rsl_rl.amp.ppo_amp:PPOAMP"
    """Fully-qualified RSL-RL algorithm implementation."""

    amp_cfg: RslRlAmpCfg = RslRlAmpCfg()
    """AMP discriminator, reward, temporal-history, and replay settings."""
