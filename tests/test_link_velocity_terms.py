"""Unit tests for Legged Lab's explicit link-origin velocity terms."""

from types import SimpleNamespace

import pytest
import torch

from legged_lab.envs.mdp.events import reset_root_state_uniform_link
from legged_lab.envs.mdp.observations import base_link_lin_vel
from legged_lab.envs.mdp.rewards import feet_link_slide, link_lin_vel_z_l2, track_link_lin_vel_xy_yaw_frame_exp

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


class _Proxy:
    def __init__(self, value: torch.Tensor):
        self.torch = value


def _env() -> SimpleNamespace:
    link_local = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, -2.0]])
    com_local = link_local + 10.0
    link_world = link_local.clone()
    quaternion = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_lin_vel_b=_Proxy(link_local),
            root_com_lin_vel_b=_Proxy(com_local),
            root_link_lin_vel_w=_Proxy(link_world),
            root_link_quat_w=_Proxy(quaternion),
        )
    )
    command = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.5, 0.0]])
    return SimpleNamespace(
        scene={"robot": robot},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


def test_base_link_velocity_ignores_com_alias() -> None:
    env = _env()

    torch.testing.assert_close(base_link_lin_vel(env), torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, -2.0]]))


def test_link_velocity_rewards_use_link_origin() -> None:
    env = _env()

    torch.testing.assert_close(link_lin_vel_z_l2(env), torch.tensor([9.0, 4.0]))
    torch.testing.assert_close(
        track_link_lin_vel_xy_yaw_frame_exp(env, command_name="velocity", std=0.5), torch.ones(2)
    )


def test_reset_link_velocity_uses_default_com_velocity_not_previous_state() -> None:
    written = {}
    robot = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(
            default_root_pose=_Proxy(torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])),
            default_root_vel=_Proxy(torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 2.0]])),
            root_link_vel_w=_Proxy(torch.full((1, 6), 99.0)),
            body_com_pos_b=_Proxy(torch.tensor([[[0.0, 1.0, 0.0]]])),
        ),
        write_root_pose_to_sim_index=lambda **kwargs: written.update(pose=kwargs["root_pose"]),
        write_root_link_velocity_to_sim_index=lambda **kwargs: written.update(velocity=kwargs["root_velocity"]),
    )

    class _Scene(dict):
        env_origins = torch.zeros(1, 3)

    env = SimpleNamespace(scene=_Scene(robot=robot), device="cpu")

    reset_root_state_uniform_link(
        env,
        torch.tensor([0]),
        pose_range={key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        velocity_range={**{key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch")}, "yaw": (2.0, 2.0)},
    )

    torch.testing.assert_close(written["velocity"], torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0, 4.0]]))


def test_feet_slide_uses_link_velocity() -> None:
    sensor = SimpleNamespace(
        data=SimpleNamespace(net_normal_forces_w_history=_Proxy(torch.tensor([[[[0.0, 0.0, 2.0]]]])))
    )
    robot = SimpleNamespace(data=SimpleNamespace(body_link_lin_vel_w=_Proxy(torch.tensor([[[1.0, 0.0, 0.0]]]))))
    env = SimpleNamespace(scene={"contact_forces": sensor, "robot": robot})
    sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=torch.tensor([0]))
    asset_cfg = SimpleNamespace(name="robot", body_ids=torch.tensor([0]))

    torch.testing.assert_close(feet_link_slide(env, sensor_cfg, asset_cfg), torch.ones(1))


def test_single_support_reward_for_turning_walking_and_standing():
    from legged_lab.tasks.amp.mdp import feet_air_time_positive_biped

    command = torch.tensor([[0, 0, 0], [0.05, 0, 0.1], [0, 0, -0.5], [0.5, 0, 0], [0, 0, 1], [0, 0, 1]])
    contact = torch.tensor([[0.3, 0], [0.3, 0], [0.3, 0], [0, 0.6], [0.3, 0.3], [0, 0]])
    air = torch.tensor([[0, 0.25], [0, 0.25], [0, 0.25], [0.5, 0], [0, 0], [0.25, 0.25]])
    data = SimpleNamespace(current_contact_time=_Proxy(contact), current_air_time=_Proxy(air))
    env = SimpleNamespace(
        scene={"feet": SimpleNamespace(data=data)}, command_manager=SimpleNamespace(get_command=lambda _: command)
    )
    result = feet_air_time_positive_biped(env, "velocity", 0.35, SimpleNamespace(name="feet", body_ids=slice(None)))
    torch.testing.assert_close(result, torch.tensor([0, 0, 0.25, 0.35, 0, 0]))


def test_feet_contact_yaw_rate_penalizes_only_grounded_spinning_feet() -> None:
    from legged_lab.tasks.amp.mdp import feet_contact_yaw_rate

    # Shape (num_envs=3, history=2, bodies=2, 3): env0 both grounded, env1 left grounded only, env2 airborne.
    forces = torch.tensor(
        [
            [[[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 2.0], [0.0, 0.0, 0.5]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        ]
    )
    ang_vel = torch.tensor(
        [
            [[0.1, 0.2, -1.5], [0.0, 0.0, 0.5]],
            [[0.0, 0.0, 1.2], [0.0, 0.0, 3.0]],
            [[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
        ]
    )
    sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w_history=_Proxy(forces)))
    robot = SimpleNamespace(data=SimpleNamespace(body_link_ang_vel_w=_Proxy(ang_vel)))
    env = SimpleNamespace(scene={"contact_forces": sensor, "robot": robot})
    sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=slice(None))
    asset_cfg = SimpleNamespace(name="robot", body_ids=slice(None))

    torch.testing.assert_close(
        feet_contact_yaw_rate(env, sensor_cfg, asset_cfg, threshold=1.0), torch.tensor([2.0, 1.2, 0.0])
    )


def test_stand_still_stability_rewards_double_support_and_low_speed_when_standing() -> None:
    from legged_lab.tasks.amp.mdp import stand_still_stability

    # env0: standing, both feet loaded (>10N), zero velocity -> 1.0
    # env1: standing, both feet loaded (>10N), lin=0.15 & ang=0.3 -> exp(-2)
    # env2: standing, only one foot loaded -> 0.0
    # env3: moving command, both feet loaded, zero velocity -> 0.0
    forces = torch.tensor(
        [
            [[[0.0, 0.0, 20.0], [0.0, 0.0, 15.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 12.0], [0.0, 0.0, 18.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 20.0], [0.0, 0.0, 5.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]]],
            [[[0.0, 0.0, 25.0], [0.0, 0.0, 25.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        ]
    )
    lin_vel = torch.tensor([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ang_vel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    command = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, -0.02], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w_history=_Proxy(forces)))
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_lin_vel_w=_Proxy(lin_vel),
            root_link_ang_vel_w=_Proxy(ang_vel),
        )
    )
    env = SimpleNamespace(
        scene={"contact_forces": sensor, "robot": robot},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=slice(None))

    expected = torch.tensor([1.0, float(torch.exp(torch.tensor(-2.0))), 0.0, 0.0])
    torch.testing.assert_close(
        stand_still_stability(
            env,
            "base_velocity",
            sensor_cfg,
            contact_threshold=10.0,
            linear_velocity_std=0.15,
            angular_velocity_std=0.3,
        ),
        expected,
    )
