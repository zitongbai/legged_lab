"""Link-origin command metrics and velocity impulses at their public boundaries."""

from types import SimpleNamespace

import pytest
import torch

from legged_lab.envs.mdp.commands import LinkVelocityCommand, LinkVelocityCommandCfg
from legged_lab.envs.mdp.events import push_by_setting_link_velocity

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_command_episode_metrics_measure_link_velocity():
    data = SimpleNamespace(
        root_link_lin_vel_b=SimpleNamespace(torch=torch.tensor([[1.0, 0.0, 0.0]])),
        root_link_ang_vel_b=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.2]])),
        root_lin_vel_b=SimpleNamespace(torch=torch.tensor([[8.0, 0.0, 0.0]])),
    )
    env = SimpleNamespace(
        device="cpu",
        num_envs=1,
        extras={},
        scene={"robot": SimpleNamespace(data=data)},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None)),
    )
    cfg = LinkVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
        ranges=LinkVelocityCommandCfg.Ranges(lin_vel_x=(1.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.2, 0.2)),
    )
    command = LinkVelocityCommand(cfg, env)
    command.reset()
    command.compute(0.02)
    data.root_link_lin_vel_b.torch[0, 0] = 0.4
    command.compute(0.02)
    metrics = command.reset()
    assert metrics["error_vel_xy"] == pytest.approx(0.3)
    assert metrics["error_vel_yaw"] == pytest.approx(0.0)


def test_push_preserves_unspecified_link_velocity_and_input_buffer():
    initial = torch.tensor([[0.2, 0.3, 0.4, 0.1, 0.2, 0.3]])
    written = {}
    robot = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(root_link_vel_w=SimpleNamespace(torch=initial.clone())),
        write_root_link_velocity_to_sim_index=lambda **kwargs: written.update(kwargs),
    )
    env = SimpleNamespace(scene={"robot": robot})
    push_by_setting_link_velocity(env, slice(None), {"x": (1.0, 1.0), "yaw": (0.25, 0.25)})
    torch.testing.assert_close(written["root_velocity"], torch.tensor([[1.2, 0.3, 0.4, 0.1, 0.2, 0.55]]))
    torch.testing.assert_close(robot.data.root_link_vel_w.torch, initial)


def test_stratified_commands_hold_turn_rate_and_bound_low_speed_heading():
    from legged_lab.tasks.amp.config.g1.env_cfg import AmpEnvCfg

    cfg = AmpEnvCfg().commands.base_velocity
    # Disjoint linear ranges identify each mode from the commands seen by the policy.
    cfg.ranges.lin_vel_x = (1.0, 1.0)
    cfg.low_speed_lin_vel_x = (0.1, 0.2)
    cfg.ranges.heading = (1.5, 1.5)
    count = 4096
    heading = torch.zeros(count)
    velocity = SimpleNamespace(torch=torch.zeros(count, 3))
    data = SimpleNamespace(
        heading_w=SimpleNamespace(torch=heading), root_link_lin_vel_b=velocity, root_link_ang_vel_b=velocity
    )
    env = SimpleNamespace(
        device="cpu",
        num_envs=count,
        extras={},
        scene={"robot": SimpleNamespace(data=data)},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None)),
    )
    term = cfg.class_type(cfg, env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        term.reset()
        term.compute(0.02)
        initial = term.command.clone()
        standing = (initial == 0).all(dim=1)
        turn = (initial[:, :2] == 0).all(dim=1) & ~standing
        low = (initial[:, 0] >= 0.1) & (initial[:, 0] <= 0.2)
        walking = initial[:, 0] == 1.0
        for mask, probability in zip((standing, turn, low, walking), (0.15, 0.17, 0.23, 0.45), strict=True):
            assert mask.float().mean().item() == pytest.approx(probability, abs=0.03)
        turn_rate = initial[turn, 2]
        assert (turn_rate.abs() >= 0.25).all() and (turn_rate.abs() <= 1.55).all()
        assert turn_rate.min() < 0 < turn_rate.max()
        assert (initial[low, 1].abs() <= 0.3).all()
        torch.testing.assert_close(initial[low, 2], torch.full_like(initial[low, 2], 0.8))
        heading.fill_(1.5)
        term.compute(0.02)
        torch.testing.assert_close(term.command[turn], initial[turn])
        assert (term.command[low | walking, 2] == 0).all()
        before = term.command.clone()
        term.reset(torch.arange(0, count, 2))
        torch.testing.assert_close(term.command[1::2], before[1::2])
        assert (term.command[::2] != before[::2]).any()


@pytest.mark.parametrize(
    "override",
    [
        {"rel_low_speed_envs": 1.0},
        {"rel_standing_envs": -0.1},
        {"rel_in_place_turn_envs": float("nan")},
        {"in_place_turn_ang_vel_z_range": (0.0, 1.0)},
        {"in_place_turn_ang_vel_z_range": (0.25, 2.0)},
        {"low_speed_lin_vel_y": (0.3, -0.3)},
    ],
)
def test_invalid_stratified_configuration(override):
    from legged_lab.tasks.amp.config.g1.env_cfg import CommandsCfg

    cfg = CommandsCfg().base_velocity.replace(**override)
    with pytest.raises(ValueError, match="probabilities|magnitudes|ranges"):
        cfg.class_type(cfg, None)
