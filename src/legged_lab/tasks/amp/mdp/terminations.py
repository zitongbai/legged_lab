# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain boundaries and local ground-clearance terminations for AMP tasks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class LocalTerrainHeightTermination(ManagerTermBase):
    """Detect low roots above the highest valid hit in the heightmap's central 0.4 m square.

    Reuses the torso-yaw ``heightmap`` sensor without another ray cast. A window
    with no valid hits also terminates because it no longer supplies ground support.
    This clearance test targets continuous rough terrain, not stones over deep pits.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._sensor = env.scene["heightmap"]
        pattern = self._sensor.cfg.pattern_cfg
        starts, _ = pattern.func(pattern, env.device)
        # Include the +/-0.2 m boundary despite float32 grid-rounding error.
        self._ray_indices = torch.nonzero((starts[:, :2].abs() <= 0.2 + 1.0e-6).all(dim=-1)).flatten()

    def __call__(self, env: ManagerBasedRLEnv, minimum_height: float) -> torch.Tensor:
        hits = self._sensor.data.ray_hits_w.torch[:, self._ray_indices]
        ground_z = hits[..., 2].masked_fill(~hits.isfinite().all(dim=-1), -torch.inf).amax(dim=-1)
        root_z = env.scene["robot"].data.root_pos_w.torch[:, 2]
        return ~ground_z.isfinite() | (root_z - ground_z < minimum_height)


class terrain_bounds(ManagerTermBase):
    """End an episode when the root reaches the margin of its assigned terrain tile.

    Requires a centered Isaac Lab terrain generator and ``use_terrain_origins=True``.
    The terrain row and column are captured on reset, never inferred from the moving
    root. Tile bounds follow the generator layout, independently of its spawn origins
    (which need not be tile centers). Multiple environments may share the same tile.

    This checks the root XY position at the control rate, not the whole robot or
    intermediate physics substeps. Configure this term with ``time_out=True`` to
    report a collection truncation instead of a task failure.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._terrain = env.scene.terrain
        terrain_cfg = self._terrain.cfg
        if terrain_cfg.terrain_type != "generator" or not terrain_cfg.use_terrain_origins:
            raise ValueError("terrain_bounds requires generated terrain with use_terrain_origins=True.")
        generator = terrain_cfg.terrain_generator
        margin = cfg.params.get("margin", 0.5)
        if not math.isfinite(margin) or not 0.0 <= margin < min(generator.size) / 2.0:
            raise ValueError("terrain_bounds margin must be finite, nonnegative, and smaller than half the tile size.")
        asset_cfg = cfg.params.get("asset_cfg") or SceneEntityCfg("robot")
        self._asset = env.scene[asset_cfg.name]
        self._size = torch.tensor(generator.size, device=env.device)
        self._grid_shape = torch.tensor((generator.num_rows, generator.num_cols), device=env.device)
        self._centers = torch.empty((env.num_envs, 2), device=env.device)
        self.reset()

    def __call__(
        self, env: ManagerBasedRLEnv, margin: float = 0.5, asset_cfg: SceneEntityCfg | None = None
    ) -> torch.Tensor:
        displacement = self._asset.data.root_pos_w.torch[:, :2] - self._centers
        return torch.any(displacement.abs() >= self._size / 2.0 - margin, dim=-1)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Bind resetting environments to their assigned tiles after curriculum updates."""
        if env_ids is None:
            env_ids = slice(None)
        indices = torch.stack((self._terrain.terrain_levels[env_ids], self._terrain.terrain_types[env_ids]), dim=-1)
        self._centers[env_ids] = (indices + 0.5 - self._grid_shape / 2.0) * self._size
