# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP gait and contact rewards.

Penalty terms return nonnegative costs and use negative reward weights.

Sources referenced in individual docstrings:
    [Parkour]: ANYmal Parkour, supplementary Tables S1-S2.
        https://arxiv.org/html/2306.14874
    [Risky]: Learning Agile Locomotion on Risky Terrains, Table IV.
        https://arxiv.org/html/2311.10484
    [AME2]: AME-2, Sec. IV-D, Eqs. 1-5 and Table I.
        https://arxiv.org/html/2601.08485v2
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply, wrap_to_pi

from legged_lab.envs.mdp.rewards import feet_contact_yaw_rate  # noqa: F401

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Detect feet hitting vertical surfaces using the classic legged_gym force ratio.

    Args:
        env: Environment supplying the contact sensor.
        sensor_cfg: Contact sensor and foot body selection. Forces are the current
            aggregate normal contact forces in world axes [N].

    Returns:
        Float indicator of shape ``(num_envs,)``: one if any selected foot's horizontal
        force norm exceeds five times its absolute vertical force, otherwise zero.
        Use a negative reward weight to penalize the indicator.
    """
    contact_sensor: ContactSensor = env.scene[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w.torch[:, sensor_cfg.body_ids]
    return torch.any(torch.linalg.vector_norm(forces[..., :2], dim=-1) > 5.0 * forces[..., 2].abs(), dim=-1).float()


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    command_threshold: float = 0.1,
    angular_command_threshold: float = 0.2,
) -> torch.Tensor:
    """Reward time in single support during translation or turning, capped at threshold seconds."""
    sensor: ContactSensor = env.scene[sensor_cfg.name]
    air_time = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    single_support = in_contact.sum(dim=1) == 1
    duration = torch.where(in_contact, contact_time, air_time).amin(dim=1)
    command = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold) | (
        command[:, 2].abs() > angular_command_threshold
    )
    return torch.where(single_support & moving, duration.clamp(max=threshold), 0.0)


def _standing_command_mask(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    angular_command_threshold: float = 0.06,
) -> torch.Tensor:
    """Return a boolean mask of environments with near-zero planar linear and yaw commands."""
    command = env.command_manager.get_command(command_name)
    return (torch.linalg.vector_norm(command[:, :2], dim=-1) < command_threshold) & (
        torch.abs(command[:, 2]) < angular_command_threshold
    )


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    angular_command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize joint deviation only when linear and yaw commands are small."""
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    standing = _standing_command_mask(env, command_name, command_threshold, angular_command_threshold)
    return lab_mdp.joint_deviation_l1(env, asset_cfg) * standing


def stand_still_stability(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 10.0,
    linear_velocity_std: float = 0.15,
    angular_velocity_std: float = 0.3,
    command_threshold: float = 0.06,
    angular_command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward full foot support with low 3-D root velocity during standing commands.

    Returns ``exp(-(||v_root|| / linear_velocity_std)**2 - (||omega_root|| / angular_velocity_std)**2)``
    in ``[0, 1]`` when planar linear and yaw commands are near zero and every selected foot exceeds
    ``contact_threshold`` [N] in positive world-Z normal force over the contact-sensor history;
    otherwise returns zero. Use with a positive reward weight.
    """
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    asset: Articulation = env.scene[asset_cfg.name]
    forces = env.scene[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, 2]
    all_supported = (forces.amax(dim=1) > contact_threshold).all(dim=-1)
    lin_cost = (asset.data.root_link_lin_vel_w.torch / linear_velocity_std).square().sum(dim=-1)
    ang_cost = (asset.data.root_link_ang_vel_w.torch / angular_velocity_std).square().sum(dim=-1)
    standing = _standing_command_mask(env, command_name, command_threshold, angular_command_threshold)
    return torch.exp(-(lin_cost + ang_cost)) * (standing & all_supported)


class FootSupportPenalty(ManagerTermBase):
    """Mean worst-decile scan-to-sole cost, gated by vertical load and stance onset.

    Scan names, articulation bodies and contact bodies must have matching foot order.
    The highest-cost 10% of rays (rounded up) have equal weight in each foot's mean.
    Missing hits incur the maximum per-ray cost.
    The sole point and normal are expressed in each foot link's local frame and
    cached at construction. Recreate the term after changing these geometry parameters.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        """Cache fixed sole geometry and initialize per-foot contact state.

        Args:
            cfg: Reward configuration containing the parameters of :meth:`__call__`.
            env: Environment supplying the batch size and tensor device.
        """
        super().__init__(cfg, env)
        shape = (env.num_envs, len(cfg.params["scan_names"]))
        self._support = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self._support_time = torch.zeros(shape, device=env.device)
        self._sole_position = torch.tensor(cfg.params["sole_position"], dtype=torch.float32, device=env.device).expand(
            *shape, 3
        )
        normal = torch.tensor(cfg.params["sole_normal"], dtype=torch.float32, device=env.device)
        self._sole_normal = (normal / torch.linalg.vector_norm(normal)).expand(*shape, 3)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        scan_names: tuple[str, ...],
        sole_position: tuple[float, float, float],
        sole_normal: tuple[float, float, float],
        distance_tolerance: float,
        distance_ramp: float,
        contact_on_force: float,
        contact_off_force: float,
        support_ramp_time: float,
    ) -> torch.Tensor:
        """Return a nonnegative cost for use with a negative reward weight.

        Args:
            env: Environment supplying world-frame link poses and the control step [s].
            asset_cfg: Robot and ordered foot links; poses use link frames, not CoM frames.
            sensor_cfg: Contact sensor and matching ordered foot bodies. Support uses the
                positive world-z component of the net normal contact force.
            scan_names: Ordered foot ray casters returning world-frame hit points [m].
            sole_position: Point on the sole plane in the foot link frame [m]. Read from
                ``cfg.params`` at initialization; the call argument does not update the cache.
            sole_normal: Nonzero sole-plane normal in the foot link frame. Normalized and
                cached at initialization, with the same lifetime as ``sole_position``.
            distance_tolerance: Nonnegative point-to-plane distance allowed without cost [m].
            distance_ramp: Positive additional distance over which point cost reaches one [m].
            contact_on_force: Vertical normal force needed to enter support [N]; must exceed
                ``contact_off_force``.
            contact_off_force: Nonnegative vertical normal force at or below which support ends [N].
            support_ramp_time: Positive duration over which cost ramps in after contact [s].

        Returns:
            Per-environment cost with shape ``(num_envs,)``, bounded between zero and
            the number of feet. The reward manager applies the weight and control-step duration.
        """
        asset = env.scene[asset_cfg.name]
        positions = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
        rotations = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]
        sole_positions = positions + quat_apply(rotations, self._sole_position)
        sole_normals = quat_apply(rotations, self._sole_normal)

        hits = torch.stack([env.scene[name].data.ray_hits_w.torch for name in scan_names], dim=1)
        valid = hits.isfinite().all(dim=-1)
        # Replace invalid coordinates before arithmetic: inf * a zero normal yields NaN.
        offsets = torch.where(valid[..., None], hits, sole_positions[:, :, None]) - sole_positions[:, :, None]
        distances = (offsets * sole_normals[:, :, None]).sum(dim=-1).abs()
        point_costs = ((distances - distance_tolerance) / distance_ramp).clamp(0.0, 1.0)
        point_costs = torch.where(valid, point_costs, 1.0)
        worst_ray_count = math.ceil(point_costs.shape[-1] * 0.1)
        foot_costs = point_costs.topk(worst_ray_count, dim=-1, sorted=False).values.mean(dim=-1)

        forces = env.scene[sensor_cfg.name].data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2]
        self._support[:] = torch.where(self._support, forces > contact_off_force, forces > contact_on_force)
        self._support_time[:] = torch.where(self._support, self._support_time + env.step_dt, 0.0)
        onset_weight = (self._support_time / support_ramp_time).clamp(0.0, 1.0)
        load_weight = ((forces - contact_off_force) / (contact_on_force - contact_off_force)).clamp(0.0, 1.0)
        return (foot_costs * onset_weight * load_weight).sum(dim=-1)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear contact hysteresis and onset timing for selected environments.

        Args:
            env_ids: Environment indices to reset. ``None`` resets all environments.
        """
        ids = slice(None) if env_ids is None else env_ids
        self._support[ids] = False
        self._support_time[ids] = 0.0


# Isaac Lab sums the per-body acceleration magnitudes before applying the reward weight.
body_lin_acc_l1 = lab_mdp.body_lin_acc_l2


def contact_force_excess_l2(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    excess_clip: float | None = None,
) -> torch.Tensor:
    """Penalize squared excess total contact-force magnitudes on selected links.

    Source: [Parkour] Table S2, [Risky] Table IV, [AME2] Table I.
    Cost is sum(max(||F||-threshold, 0)**2), optionally clipping the excess
    before squaring as in Risky Terrains. Threshold and excess_clip are in N.
    Adaptation: maxima over sensor history, following the upstream contact_forces
    reduction, but using total force (normal plus friction) as in the papers.
    """
    forces = env.scene[sensor_cfg.name].data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    excess = (torch.linalg.vector_norm(forces, dim=-1).amax(dim=1) - threshold).clamp_min(0.0)
    if excess_clip is not None:
        excess = excess.clamp_max(excess_clip)
    return excess.square().sum(dim=-1)


def excessive_yaw_rate(env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return a unit cost when any selected link spins too fast about world Z.

    Source: [AME2] Sec. IV-D1, undesired spinning. Select root, torso or head
    explicitly with asset_cfg.body_names; threshold is in rad/s. Adaptation:
    world-Z angular velocity, which approximates heading rate when upright.
    Multiple violating links still produce one penalty per environment.
    """
    rates = env.scene[asset_cfg.name].data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids, 2]
    return (rates.abs() > threshold).any(dim=-1).float()


# [AME2] Sec. IV-D1, undesired leaping. Use only in tasks that disallow flight;
# its terrain-elevation mask is deliberately not inferred here. The upstream
# desired_contacts returns 1 when no selected foot exceeds threshold [N] over
# normal-force history, so a brief contact dropout is tolerated. It is a cost,
# not a positive foot-contact reward; sensor_cfg must select the feet.
feet_flight_penalty = lab_mdp.desired_contacts
