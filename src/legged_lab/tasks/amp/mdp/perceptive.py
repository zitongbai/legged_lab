"""Terrain symmetry and curricula for the perceptive AMP baseline."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from .symmetry import compute_symmetric_states


@torch.no_grad()
def compute_perceptive_symmetric_states(
    env, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Mirror AMP proprioception/actions and reflect the heightmap across y=0."""
    mirrored_obs, mirrored_actions = compute_symmetric_states(env, obs, actions)
    if obs is not None:
        terrain = obs["terrain"]
        if terrain.ndim != 4 or terrain.shape[1] != 1:
            raise ValueError("Terrain symmetry requires [batch, 1, y, x]")
        mirrored_obs["terrain"][obs.batch_size[0] :] = terrain.flip(-2)
    return mirrored_obs, mirrored_actions


def completed_episode_terrain_levels(env, env_ids) -> torch.Tensor:
    """Grade actual episodes, never the articulation pose before its first reset."""
    from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel

    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = ids[env.episode_length_buf[ids] > 0]
    if len(ids):
        return terrain_levels_vel(env, ids)
    return env.scene.terrain.terrain_levels.float().mean()
