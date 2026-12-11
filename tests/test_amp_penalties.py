"""Contract tests for AMP acceleration, yaw and contact penalties."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from legged_lab.tasks.amp.mdp.rewards import (
    body_lin_acc_l1,
    contact_force_excess_l2,
    excessive_yaw_rate,
    feet_flight_penalty,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


class _Scene(dict):
    def __init__(self, robot, feet):
        super().__init__(robot=robot, feet=feet)
        self.sensors = {"feet": feet}


def test_force_acceleration_yaw_and_flight_terms_use_declared_data_contracts():
    asset = SimpleNamespace(
        data=SimpleNamespace(
            body_lin_acc_w=SimpleNamespace(torch=torch.zeros(3, 3, 3)),
            body_link_ang_vel_w=SimpleNamespace(torch=torch.zeros(3, 3, 3)),
        )
    )
    feet = SimpleNamespace(
        data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=torch.zeros(3, 2, 2, 3)))
    )
    env = SimpleNamespace(scene=_Scene(asset, feet))
    asset.data.body_lin_acc_w.torch[:] = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [1.0, 0.0, 0.0]]] * 3)
    asset.data.body_link_ang_vel_w.torch[:] = torch.tensor([[[10.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 4.0]]] * 3)
    force_history = torch.tensor([[[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]]).repeat(
        3, 1, 1, 1
    )
    feet.data.net_forces_w_history = SimpleNamespace(torch=force_history)
    torch.testing.assert_close(body_lin_acc_l1(env, SceneEntityCfg("robot", body_ids=[1])), torch.full((3,), 5.0))
    torch.testing.assert_close(
        contact_force_excess_l2(env, threshold=3.0, sensor_cfg=SceneEntityCfg("feet", body_ids=[0, 1])),
        torch.full((3,), 4.0),
    )
    torch.testing.assert_close(
        contact_force_excess_l2(
            env, threshold=3.0, excess_clip=0.5, sensor_cfg=SceneEntityCfg("feet", body_ids=[0, 1])
        ),
        torch.full((3,), 0.25),
    )
    asset.data.body_link_ang_vel_w.torch[:, 1, 2] = 2.0
    torch.testing.assert_close(
        excessive_yaw_rate(env, threshold=1.0, asset_cfg=SceneEntityCfg("robot", body_ids=[1, 2])),
        torch.ones(3),
    )
    flight = feet.data.net_normal_forces_w_history.torch
    flight[:, :, 1, 2] = 2.0
    torch.testing.assert_close(
        feet_flight_penalty(env, SceneEntityCfg("feet", body_ids=[0, 1]), threshold=1.0), torch.zeros(3)
    )
    flight[:, :, 1, 2] = 0.0
    torch.testing.assert_close(
        feet_flight_penalty(env, SceneEntityCfg("feet", body_ids=[0, 1]), threshold=1.0), torch.ones(3)
    )
