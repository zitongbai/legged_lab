# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry for the flat G1 walking policy and value function."""

from __future__ import annotations

from functools import lru_cache
from math import prod
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv


@torch.no_grad()
def compute_symmetric_states(
    env: VecEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Append reflected observations and actions for RSL-RL symmetry training.

    The PPO actor and critic consume ``policy`` and ``critic``. Other observation
    groups are repeated unchanged because PPO does not use them for its symmetry
    losses. Joint mappings follow the articulation's public joint order rather
    than fixed indices from the older G1 asset.
    """
    unwrapped = env.unwrapped
    joint_names = tuple(unwrapped.scene["robot"].joint_names)
    source_indices, signs = _joint_mirror_map(joint_names)

    mirrored_obs = None
    if obs is not None:
        mirrored_obs = obs.repeat(2)
        batch_size = obs.batch_size[0]
        for group_name in ("policy", "critic"):
            if group_name in obs:
                mirrored_obs[group_name][batch_size:] = _mirror_group(
                    unwrapped, group_name, obs[group_name], source_indices, signs
                )

    mirrored_actions = None
    if actions is not None:
        action_term = unwrapped.action_manager.get_term("joint_pos")
        if action_term.action_dim != len(joint_names) or actions.shape[-1] != len(joint_names):
            raise ValueError("G1 symmetry requires one action per articulation joint in public joint order")
        reflected = _mirror_joints(actions, source_indices, signs)
        mirrored_actions = torch.cat((actions, reflected), dim=0)

    return mirrored_obs, mirrored_actions


def _mirror_group(
    env,
    group_name: str,
    observations: torch.Tensor,
    source_indices: tuple[int, ...],
    signs: tuple[float, ...],
) -> torch.Tensor:
    """Reflect each flattened history term using ObservationManager's live layout."""
    term_names = env.observation_manager.active_terms[group_name]
    term_shapes = env.observation_manager.group_obs_term_dim[group_name]
    if observations.ndim != 2 or len(term_names) != len(term_shapes):
        raise ValueError(f"unexpected {group_name!r} observation layout")

    mirrored = observations.clone()
    offset = 0
    for term_name, shape in zip(term_names, term_shapes, strict=True):
        width = prod(shape)
        values = observations[:, offset : offset + width]
        if term_name in ("base_ang_vel", "base_lin_vel", "velocity_commands"):
            component_signs = {
                "base_ang_vel": (-1.0, 1.0, -1.0),
                "base_lin_vel": (1.0, -1.0, 1.0),
                "velocity_commands": (1.0, -1.0, -1.0),
            }[term_name]
            reflected = _mirror_components(values, component_signs)
        elif term_name == "root_local_rot_tan_norm":
            reflected = _mirror_components(values, (1.0, -1.0, 1.0, 1.0, -1.0, 1.0))
        elif term_name in ("joint_pos", "joint_vel", "actions"):
            if width % len(source_indices) != 0:
                raise ValueError(f"{group_name}.{term_name} width {width} is incompatible with G1 joints")
            joint_values = values.reshape(values.shape[0], -1, len(source_indices))
            reflected = _mirror_joints(joint_values, source_indices, signs).reshape_as(values)
        else:
            raise ValueError(f"no G1 symmetry transform for observation term {group_name}.{term_name}")
        mirrored[:, offset : offset + width] = reflected
        offset += width

    if offset != observations.shape[-1]:
        raise ValueError(f"{group_name!r} observation width differs from its configured term widths")
    return mirrored


def _mirror_components(values: torch.Tensor, signs: tuple[float, ...]) -> torch.Tensor:
    if values.shape[-1] % len(signs) != 0:
        raise ValueError(f"observation width {values.shape[-1]} is incompatible with component signs {signs}")
    history = values.reshape(values.shape[0], -1, len(signs))
    sign_tensor = torch.as_tensor(signs, dtype=values.dtype, device=values.device)
    return (history * sign_tensor).reshape_as(values)


def _mirror_joints(values: torch.Tensor, source_indices: tuple[int, ...], signs: tuple[float, ...]) -> torch.Tensor:
    indices = torch.as_tensor(source_indices, dtype=torch.long, device=values.device)
    sign_tensor = torch.as_tensor(signs, dtype=values.dtype, device=values.device)
    return values.index_select(-1, indices) * sign_tensor


@lru_cache(maxsize=4)
def _joint_mirror_map(joint_names: tuple[str, ...]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Map each G1 joint to its mirrored source joint and reflection sign."""
    if len(joint_names) != 29 or len(set(joint_names)) != len(joint_names):
        raise ValueError("G1 symmetry requires 29 unique articulation joints")
    name_to_index = {name: index for index, name in enumerate(joint_names)}
    source_indices = []
    signs = []
    for name in joint_names:
        if name.startswith("left_"):
            source_name = "right_" + name[len("left_") :]
        elif name.startswith("right_"):
            source_name = "left_" + name[len("right_") :]
        elif name.startswith("waist_"):
            source_name = name
        else:
            raise ValueError(f"unsupported G1 joint for symmetry: {name!r}")
        if source_name not in name_to_index:
            raise ValueError(f"missing mirrored G1 joint {source_name!r}")
        source_indices.append(name_to_index[source_name])
        signs.append(-1.0 if "_roll_" in name or "_yaw_" in name else 1.0)

    return tuple(source_indices), tuple(signs)
