# Copyright (c) 2022-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Project-wide observations with explicit link-origin velocity semantics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def base_link_lin_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Return the root link linear velocity in the root link frame.

    Isaac Lab's upstream ``base_lin_vel`` is a compatibility alias for the
    root CoM velocity.  Legged Lab uses the root link origin consistently for
    observations and velocity rewards, so callers must use this project term.
    """
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    return asset.data.root_link_lin_vel_b.torch
