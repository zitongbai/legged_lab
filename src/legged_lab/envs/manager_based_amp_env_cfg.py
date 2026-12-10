# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for manager-based environments with reference motion data."""

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from legged_lab.managers import MotionDataManagerCfg


@configclass
class ManagerBasedAmpEnvCfg(ManagerBasedRLEnvCfg):
    """Add a motion data manager to the standard manager-based RL environment."""

    motion_data: MotionDataManagerCfg | None = None
    """Optional reference motion datasets available to reset terms and learning adapters."""

    compute_final_obs: bool = True
    """Capture true terminal observations before same-step autoreset for AMP history."""
