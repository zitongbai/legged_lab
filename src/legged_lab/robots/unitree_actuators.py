# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actuator models of the Unitree robots configured in :mod:`legged_lab.robots.unitree`.

Reference: https://github.com/unitreerobotics/unitree_rl_lab
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg, resolve_joint_parameter
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class UnitreeActuator(DelayedPDActuator):
    """Unitree actuator class that implements a torque-speed curve for the actuators.

    The torque-speed curve is defined as follows:

            Torque Limit, N·m
                ^
    Y2──────────|
                |──────────────Y1
                |              │\
                |              │ \
                |              │  \
                |              |   \
    ------------+--------------|------> velocity: rad/s
                              X1   X2

    - Y1: Peak Torque Test (Torque and Speed in the Same Direction)
    - Y2: Peak Torque Test (Torque and Speed in the Opposite Direction)
    - X1: Maximum Speed at Full Torque (T-N Curve Knee Point)
    - X2: No-Load Speed Test

    - Fs: Static friction coefficient
    - Fd: Dynamic friction coefficient
    - Va: Velocity at which the friction is fully activated
    """

    cfg: UnitreeActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: UnitreeActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        self._effort_y1 = self._resolve_parameter(cfg.Y1, 1e9)
        # fall back to Y1 joint-wise, so that a joint-name dictionary for Y1 is resolved like Y1 itself
        self._effort_y2 = self._effort_y1 if cfg.Y2 is None else self._resolve_parameter(cfg.Y2, 1e9)
        self._velocity_x1 = self._resolve_parameter(cfg.X1, 1e9)
        self._velocity_x2 = self._resolve_parameter(cfg.X2, 1e9)
        self._friction_static = self._resolve_parameter(cfg.Fs, 0.0)
        self._friction_dynamic = self._resolve_parameter(cfg.Fd, 0.0)
        self._activation_vel = self._resolve_parameter(cfg.Va, 0.01)

    """
    Operations.
    """

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # calculate the desired joint torques
        control_action = super().compute(control_action, joint_pos, joint_vel)

        # apply friction model on the torque
        self.applied_effort -= (
            self._friction_static * torch.tanh(joint_vel / self._activation_vel) + self._friction_dynamic * joint_vel
        )

        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort

        return control_action

    """
    Helper functions.
    """

    def _clip_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        # check if the effort is the same direction as the joint velocity
        same_direction = (joint_vel * effort) > 0
        max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
        # check if the joint velocity is less than the max speed at full torque
        max_effort = torch.where(
            joint_vel.abs() < self._velocity_x1, max_effort, self._compute_effort_limit(max_effort, joint_vel)
        )
        return torch.clip(effort, -max_effort, max_effort)

    def _compute_effort_limit(self, max_effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        k = -max_effort / (self._velocity_x2 - self._velocity_x1)
        limit = k * (joint_vel.abs() - self._velocity_x1) + max_effort
        return limit.clip(min=0.0)

    def _resolve_parameter(self, value: float | dict[str, float] | None, default: float | None) -> torch.Tensor:
        """Resolve one joint parameter of the group.

        Args:
            value: The configured value, a scalar or a joint-name-pattern dictionary.
            default: The value used when ``value`` is None.

        Returns:
            The resolved parameter of shape (num_envs, num_joints).
        """
        return resolve_joint_parameter(value, default, self._joint_names, self._num_envs, self._device)


@configclass
class UnitreeActuatorCfg(DelayedPDActuatorCfg):
    """Configuration for Unitree actuators.

    Every torque-speed curve and friction parameter accepts either a scalar applied to all
    joints of the group or a dictionary keyed by joint-name patterns.

    .. note::
        Groups using this configuration run on the Isaac Lab actuator execution path. The
        Newton-native actuator path only authors the stock Isaac Lab actuator classes, so an
        environment using them must set ``sim.use_newton_actuators = False`` or select a
        non-Newton physics preset. :class:`~isaaclab.actuators.DCMotorCfg` is the Newton-native
        alternative, at the cost of its symmetric torque-speed curve.
    """

    class_type: type[UnitreeActuator] | str = "{DIR}.unitree_actuators:UnitreeActuator"

    X1: float | dict[str, float] = 1e9
    """Maximum Speed at Full Torque (T-N Curve Knee Point) Unit: rad/s"""

    X2: float | dict[str, float] = 1e9
    """No-Load Speed Test Unit: rad/s"""

    Y1: float | dict[str, float] = MISSING
    """Peak Torque Test (Torque and Speed in the Same Direction) Unit: N*m"""

    Y2: float | dict[str, float] | None = None
    """Peak Torque Test (Torque and Speed in the Opposite Direction) Unit: N*m

    Defaults to :attr:`Y1`, which makes the curve symmetric about the velocity axis.
    """

    Fs: float | dict[str, float] = 0.0
    """Static friction coefficient"""

    Fd: float | dict[str, float] = 0.0
    """Dynamic friction coefficient"""

    Va: float | dict[str, float] = 0.01
    """Velocity at which the friction is fully activated"""


@configclass
class UnitreeActuatorCfg_M107_15(UnitreeActuatorCfg):
    X1 = 14.0
    X2 = 25.6
    Y1 = 150.0
    Y2 = 182.8

    armature = 0.063259741


@configclass
class UnitreeActuatorCfg_M107_24(UnitreeActuatorCfg):
    X1 = 8.8
    X2 = 16
    Y1 = 240
    Y2 = 292.5

    armature = 0.160478022


@configclass
class UnitreeActuatorCfg_Go2HV(UnitreeActuatorCfg):
    X1 = 13.5
    X2 = 30
    Y1 = 20.2
    Y2 = 23.4


@configclass
class UnitreeActuatorCfg_N7520_14p3(UnitreeActuatorCfg):
    # Decimal point cannot be used as variable name, use `p` instead
    X1 = 22.63
    X2 = 35.52
    Y1 = 71
    Y2 = 83.3

    Fs = 1.6
    Fd = 0.16

    """
    | rotor  | 0.489e-4 kg·m²
    | gear_1 | 0.098e-4 kg·m² | ratio | 4.5
    | gear_2 | 0.533e-4 kg·m² | ratio | 48/22+1
    """
    armature = 0.01017752


@configclass
class UnitreeActuatorCfg_N7520_22p5(UnitreeActuatorCfg):
    # Decimal point cannot be used as variable name, use `p` instead
    X1 = 14.5
    X2 = 22.7
    Y1 = 111.0
    Y2 = 131.0

    Fs = 2.4
    Fd = 0.24

    """
    | rotor  | 0.489e-4 kg·m²
    | gear_1 | 0.109e-4 kg·m² | ratio | 4.5
    | gear_2 | 0.738e-4 kg·m² | ratio | 5.0
    """
    armature = 0.025101925


@configclass
class UnitreeActuatorCfg_N5010_16(UnitreeActuatorCfg):
    X1 = 27.0
    X2 = 41.5
    Y1 = 9.5
    Y2 = 17.0

    """
    | rotor  | 0.084e-4 kg·m²
    | gear_1 | 0.015e-4 kg·m² | ratio | 4
    | gear_2 | 0.068e-4 kg·m² | ratio | 4
    """
    armature = 0.0021812


@configclass
class UnitreeActuatorCfg_N5020_16(UnitreeActuatorCfg):
    X1 = 30.86
    X2 = 40.13
    Y1 = 24.8
    Y2 = 31.9

    Fs = 0.6
    Fd = 0.06

    """
    | rotor  | 0.139e-4 kg·m²
    | gear_1 | 0.017e-4 kg·m² | ratio | 46/18+1
    | gear_2 | 0.169e-4 kg·m² | ratio | 56/16+1
    """
    armature = 0.003609725


@configclass
class UnitreeActuatorCfg_W4010_25(UnitreeActuatorCfg):
    X1 = 15.3
    X2 = 24.76
    Y1 = 4.8
    Y2 = 8.6

    Fs = 0.6
    Fd = 0.06

    """
    | rotor  | 0.068e-4 kg·m²
    | gear_1 |                | ratio | 5
    | gear_2 |                | ratio | 5
    """
    armature = 0.00425
