# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Unitree robot configurations and actuator models.

The actuator model is exercised the way :class:`~isaaclab.actuators.ActuatorCollection` uses it: the
group is constructed from its configuration with the joint names of the group, and its public
:meth:`~legged_lab.robots.unitree_actuators.UnitreeActuator.compute` is queried for the effort it
applies. No articulation and no simulator is involved.
"""

import pytest
import torch

from isaaclab.actuators import DelayedPDActuator, ImplicitActuatorCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.utils.string import resolve_matching_names, string_to_callable
from isaaclab.utils.types import ArticulationActions
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from legged_lab.paths import ROBOTS_DIR
from legged_lab.robots import unitree, unitree_actuators

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

G1_JOINT_NAMES = [
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "left_elbow_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "right_elbow_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
]
"""Joints authored by the G1 USD file vendored under ``data/Robots/Unitree/g1``."""

DEPRECATED_LIMIT_ALIASES = ("effort_limit_sim", "velocity_limit_sim", "effort_limit", "velocity_limit")
"""Limit fields that Isaac Lab 3.x still accepts as aliases but removes in 4.0."""


def _make_actuator(cfg_class, joint_names: list[str], **cfg_kwargs):
    """Construct an actuator group over the given joints, as the articulation would.

    Args:
        cfg_class: The actuator configuration class to use. Its torque-speed curve parameters,
            :attr:`~legged_lab.robots.unitree_actuators.UnitreeActuatorCfg.X1` and
            :attr:`~legged_lab.robots.unitree_actuators.UnitreeActuatorCfg.X2` among them, are kept.
        joint_names: The joint names of the group, in articulation order.
        cfg_kwargs: Configuration fields overriding the ones of ``cfg_class``.

    Returns:
        The constructed actuator group.
    """
    cfg = cfg_class(joint_names_expr=[".*"], stiffness=0.0, damping=0.0, **cfg_kwargs)
    return cfg.class_type(cfg, joint_names, slice(None), 1, "cpu")


def _applied_effort(actuator, joint_vel: torch.Tensor, effort: float) -> torch.Tensor:
    """Return the effort the actuator applies for a feed-forward command at the given velocities.

    The group is built with zero gains, so the command is the only contribution to the computed
    effort and the returned values isolate the actuator model under test.
    """
    zeros = torch.zeros_like(joint_vel)
    control_action = ArticulationActions(
        joint_positions=zeros, joint_velocities=zeros, joint_efforts=torch.full_like(joint_vel, effort)
    )
    return actuator.compute(control_action, zeros, joint_vel).joint_efforts


@pytest.mark.parametrize(
    ("joint_vel", "effort", "expected"),
    [
        # at standstill the "same direction" test is false, so Y2 is the governing limit
        (0.0, 1000.0, 23.4),
        (0.0, -1000.0, -23.4),
        # torque and speed in the same direction: Y1, below the knee point
        (5.0, 1000.0, 20.2),
        (-5.0, -1000.0, -20.2),
        # torque and speed in opposite directions: Y2, below the knee point
        (5.0, -1000.0, -23.4),
        (-5.0, 1000.0, 23.4),
        # past the knee point the limit falls off linearly towards the no-load speed
        (25.0, 1000.0, 20.2 * (1.0 - (25.0 - 13.5) / (30.0 - 13.5))),
        (25.0, -1000.0, -23.4 * (1.0 - (25.0 - 13.5) / (30.0 - 13.5))),
        # at and past the no-load speed no torque can be produced, and it never reverses sign
        (30.0, 1000.0, 0.0),
        (45.0, 1000.0, 0.0),
        (-45.0, -1000.0, 0.0),
    ],
)
def test_torque_speed_curve_clips_effort(joint_vel: float, effort: float, expected: float):
    """The applied effort follows the Go2HV torque-speed curve, which is asymmetric in velocity."""
    actuator = _make_actuator(unitree_actuators.UnitreeActuatorCfg_Go2HV, ["FL_hip_joint"])
    applied = _applied_effort(actuator, torch.tensor([[joint_vel]]), effort)
    assert applied.item() == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(("joint_vel", "expected"), [(0.5, 8.32), (-0.5, 11.68)])
def test_friction_opposes_motion(joint_vel: float, expected: float):
    """The friction model adds a static and a dynamic term that always opposes the joint motion.

    The N7520-14.3 model is used because it is one of the geared models with a non-zero friction
    coefficient. A command of 10 N·m is well inside the torque-speed curve, so only friction acts.
    """
    actuator = _make_actuator(unitree_actuators.UnitreeActuatorCfg_N7520_14p3, ["left_knee_joint"])
    applied = _applied_effort(actuator, torch.tensor([[joint_vel]]), 10.0)
    # 1.6 N·m of static friction (fully activated well inside Va) plus 0.16 N·m·s/rad of damping
    assert applied.item() == pytest.approx(expected, abs=1e-4)


def test_joint_name_dicts_resolve_per_joint():
    """A dictionary parameter is resolved against each joint of the group.

    The fallback from :attr:`UnitreeActuatorCfg.Y2` to :attr:`UnitreeActuatorCfg.Y1` also has to
    resolve per joint: with ``Y2`` unset, the hip joints must keep their own lower limit.
    """
    joint_names = ["FL_hip_joint", "FR_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
    actuator = _make_actuator(
        unitree_actuators.UnitreeActuatorCfg_Go2HV,
        joint_names,
        Y1={".*_hip_joint": 5.0, ".*_thigh_joint": 20.2, ".*_calf_joint": 20.2},
        Y2=None,
    )
    applied = _applied_effort(actuator, torch.full((1, len(joint_names)), 1.0), 1000.0)
    assert applied.flatten().tolist() == pytest.approx([5.0, 5.0, 20.2, 20.2], abs=1e-4)


def test_actuator_class_is_resolved_from_the_configuration():
    """The ``{DIR}`` class path must resolve to the actuator model shipped with the package."""
    cfg = unitree_actuators.UnitreeActuatorCfg_Go2HV(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)
    resolved = string_to_callable(str(cfg.class_type))
    assert resolved is unitree_actuators.UnitreeActuator
    assert issubclass(resolved, DelayedPDActuator)


def test_g1_actuator_groups_partition_the_robot_joints():
    """Every G1 joint is driven by exactly one actuator group."""
    counts = dict.fromkeys(G1_JOINT_NAMES, 0)
    for group_name, group_cfg in unitree.UNITREE_G1_29DOF_CFG.actuators.items():
        _, matched = resolve_matching_names(group_cfg.joint_names_expr, G1_JOINT_NAMES)
        assert matched, f"Actuator group '{group_name}' matches no joint."
        for joint_name in matched:
            counts[joint_name] += 1
    assert all(count == 1 for count in counts.values()), counts


def test_actuator_cfgs_use_the_canonical_limit_fields():
    """The groups must not rely on the limit aliases that Isaac Lab removes in 4.0."""
    for group_name, group_cfg in unitree.UNITREE_G1_29DOF_CFG.actuators.items():
        for alias in DEPRECATED_LIMIT_ALIASES:
            assert getattr(group_cfg, alias) is None, f"'{group_name}' sets the deprecated '{alias}'."
        # explicit models are bounded by their torque-speed curve, implicit ones by the solver limit
        if isinstance(group_cfg, unitree_actuators.UnitreeActuatorCfg):
            assert group_cfg.Y1 is not None, f"'{group_name}' has no torque-speed curve."
        else:
            assert isinstance(group_cfg, ImplicitActuatorCfg), f"'{group_name}' has an unknown actuator model."
            assert group_cfg.joint_effort_limit is not None, f"'{group_name}' has no effort limit."


@pytest.mark.parametrize(
    ("cfg", "expected_usd_path"),
    [
        (
            unitree.UNITREE_G1_29DOF_CFG,
            ROBOTS_DIR / "Unitree" / "g1" / "usd" / "g1_29dof_rev_1_0" / "g1_29dof_rev_1_0.usd",
        ),
    ],
)
def test_robot_assets_are_anchored_on_the_package_data_dir(cfg, expected_usd_path):
    """The spawn configuration points into the package's robot assets, not at Isaac Lab's."""
    assert cfg.spawn.usd_path == str(expected_usd_path)
    assert str(expected_usd_path).startswith(f"{ROBOTS_DIR}/Unitree/")


@pytest.mark.parametrize("cfg", [unitree.UNITREE_G1_29DOF_CFG])
def test_spawn_schema_fragments_preserve_physics_and_self_collision(cfg):
    """The GA schema fragments preserve the Unitree spawn physics contract on both backends."""
    rigid_props = cfg.spawn.rigid_props
    assert isinstance(rigid_props, list)
    assert any(isinstance(prop, UsdPhysicsRigidBodyCfg) for prop in rigid_props)
    physx_rigid_props = next(prop for prop in rigid_props if isinstance(prop, PhysxRigidBodyCfg))
    assert physx_rigid_props.disable_gravity is False
    assert physx_rigid_props.retain_accelerations is False
    assert physx_rigid_props.linear_damping == 0.0
    assert physx_rigid_props.angular_damping == 0.0
    assert physx_rigid_props.max_linear_velocity == 1000.0
    assert physx_rigid_props.max_angular_velocity == 1000.0
    assert physx_rigid_props.max_depenetration_velocity == 1.0

    articulation_props = cfg.spawn.articulation_props
    assert isinstance(articulation_props, list)
    physx_props = next(prop for prop in articulation_props if isinstance(prop, PhysxArticulationCfg))
    newton_props = next(prop for prop in articulation_props if isinstance(prop, NewtonArticulationCfg))
    assert physx_props.enabled_self_collisions is True
    assert physx_props.solver_position_iteration_count == 8
    assert physx_props.solver_velocity_iteration_count == 4
    assert newton_props.self_collision_enabled is True


def test_vendored_g1_asset_is_present():
    """The G1 USD file the configuration points at is shipped with the package."""
    assert (ROBOTS_DIR / "Unitree" / "g1" / "usd" / "g1_29dof_rev_1_0" / "g1_29dof_rev_1_0.usd").is_file()
