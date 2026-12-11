"""Foot-plane geometry, missing rays, stance gating and shared task wiring."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from legged_lab.tasks.amp.config.g1.env_cfg import AmpEnvCfg
from legged_lab.tasks.amp.config.g1.perceptive_env_cfg import (
    FootSupportRewardsCfg,
    G1FootScanCfg,
    PerceptiveAmpEnvCfg,
)
from legged_lab.tasks.amp.mdp.rewards import FootSupportPenalty

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _foot_env():
    cfg = FootSupportRewardsCfg().foot_support
    cfg.params["asset_cfg"] = SceneEntityCfg("robot", body_ids=[2, 0])
    cfg.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_ids=[1, 2])
    positions = torch.zeros(2, 3, 3)
    positions[..., 2] = 0.035
    rotations = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(2, 3, 1)
    forces = torch.zeros(2, 3, 3)
    forces[:, 1:, 2] = 100.0
    scene = {
        "robot": SimpleNamespace(
            data=SimpleNamespace(
                body_link_pos_w=SimpleNamespace(torch=positions), body_link_quat_w=SimpleNamespace(torch=rotations)
            )
        ),
        "contact_forces": SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=SimpleNamespace(torch=forces))),
    }
    scan_cfg = G1FootScanCfg()
    starts, _ = scan_cfg.pattern_cfg.func(scan_cfg.pattern_cfg, "cpu")
    hits = starts.repeat(2, 1, 1)
    hits[..., 0] += scan_cfg.offset.pos[0]
    hits[..., 2] = 0.0
    for name in cfg.params["scan_names"]:
        scene[name] = SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits.clone())))
    env = SimpleNamespace(scene=scene, device="cpu", num_envs=2, step_dt=0.02)
    return env, cfg, FootSupportPenalty(cfg, env)


@pytest.mark.parametrize("slope", [0.0, 0.4, -0.4])
def test_matching_sloped_plane_is_free_under_world_translation(slope):
    env, cfg, term = _foot_env()
    angle = -math.atan(slope)
    positions = env.scene["robot"].data.body_link_pos_w.torch
    rotations = env.scene["robot"].data.body_link_quat_w.torch
    rotations[:] = torch.tensor([0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)])
    positions[..., 2] = 0.035 / math.cos(angle)
    translation = torch.tensor([7.0, -4.0, 2.0])
    positions += translation
    for name in cfg.params["scan_names"]:
        hits = env.scene[name].data.ray_hits_w.torch
        hits[..., 2] = slope * hits[..., 0]
        hits += translation
    term(env, **cfg.params)
    torch.testing.assert_close(term(env, **cfg.params), torch.zeros(2))


def test_worst_decile_caps_deep_gaps_and_missing_hits_without_nan():
    env, cfg, term = _foot_env()
    hits = env.scene["left_foot_scan"].data.ray_hits_w.torch
    assert hits.shape[1] == 198
    hits[0, :99, 2] = -2.0
    hits[1, :99] = float("inf")
    hits[1, :10] = float("nan")
    # More than 20 rays are unsupported; this foot saturates while the other is free.
    torch.testing.assert_close(term(env, **cfg.params), torch.full((2,), 0.5))
    torch.testing.assert_close(term(env, **cfg.params), torch.ones(2))


@pytest.mark.parametrize("bad_rays, expected", [(1, 0.05), (9, 0.45), (19, 0.95), (20, 1.0), (21, 1.0)])
def test_small_overhangs_are_not_diluted_by_supported_rays(bad_rays, expected):
    env, cfg, term = _foot_env()
    hits = env.scene["left_foot_scan"].data.ray_hits_w.torch
    hits[0, -bad_rays:, 2] = -2.0
    hits[1, -bad_rays:] = float("inf")
    hits[1, -1] = float("nan")
    term(env, **cfg.params)
    torch.testing.assert_close(term(env, **cfg.params), torch.full((2,), expected))


def test_worst_decile_averages_mixed_costs_per_foot():
    env, cfg, term = _foot_env()
    hits = env.scene["left_foot_scan"].data.ray_hits_w.torch
    hits[:, :9, 2] = -2.0
    hits[:, -11:, 2] = -(cfg.params["distance_tolerance"] + cfg.params["distance_ramp"] / 2)
    term(env, **cfg.params)
    # Nine full-cost rays and eleven half-cost rays; the right foot contributes zero.
    torch.testing.assert_close(term(env, **cfg.params), torch.full((2,), 0.725))


def test_tolerance_and_ramp_measure_normal_distance_on_both_sides():
    env, cfg, term = _foot_env()
    tolerance, ramp = cfg.params["distance_tolerance"], cfg.params["distance_ramp"]
    env.scene["left_foot_scan"].data.ray_hits_w.torch[0, :, 2] = tolerance / 2
    env.scene["left_foot_scan"].data.ray_hits_w.torch[1, :, 2] = tolerance + ramp / 2
    env.scene["right_foot_scan"].data.ray_hits_w.torch[1, :, 2] = -tolerance - ramp / 2
    term(env, **cfg.params)
    torch.testing.assert_close(term(env, **cfg.params), torch.tensor([0.0, 1.0]))


def test_contact_hysteresis_unloading_and_partial_reset():
    env, cfg, term = _foot_env()
    for name in cfg.params["scan_names"]:
        env.scene[name].data.ray_hits_w.torch[..., 2] = -2.0
    forces = env.scene["contact_forces"].data.net_normal_forces_w.torch
    forces[:, 1:, 2] = 15.0
    assert term(env, **cfg.params).eq(0).all()
    forces[:, 1:, 2] = 100.0
    torch.testing.assert_close(term(env, **cfg.params), torch.ones(2))
    torch.testing.assert_close(term(env, **cfg.params), torch.full((2,), 2.0))
    forces[:, 1:, 2] = 15.0
    torch.testing.assert_close(term(env, **cfg.params), torch.ones(2))
    term.reset([0])
    torch.testing.assert_close(term(env, **cfg.params), torch.tensor([0.0, 1.0]))
    forces[:, 1:, 2] = 0.0
    # Large sideways force must not count as supporting vertical load.
    forces[:, 1:, 0] = 1000.0
    assert term(env, **cfg.params).eq(0).all()
    term.reset()
    assert term._support_time.eq(0).all()


def test_configured_sole_normal_is_rotated_and_normalized():
    env, cfg, _ = _foot_env()
    cfg.params["sole_position"] = (0.0, 0.0, 0.0)
    cfg.params["sole_normal"] = (0.0, 2.0, 0.0)
    # Local +y rotated 90 degrees about x is world +z.
    env.scene["robot"].data.body_link_quat_w.torch[:] = torch.tensor([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    env.scene["robot"].data.body_link_pos_w.torch[:] = 0.0
    term = FootSupportPenalty(cfg, env)
    assert term(env, **cfg.params).eq(0).all()


def test_amp_perceptive_uses_independent_identical_foot_scans():
    cfg = PerceptiveAmpEnvCfg()
    assert cfg.scene.num_envs == 4096
    assert cfg.rewards.foot_support.weight == -0.5
    params = cfg.rewards.foot_support.params
    assert params["asset_cfg"].preserve_order and params["sensor_cfg"].preserve_order
    for name, body in zip(params["scan_names"], params["asset_cfg"].body_names, strict=True):
        scan = getattr(cfg.scene, name)
        starts, directions = scan.pattern_cfg.func(scan.pattern_cfg, "cpu")
        assert scan.prim_path.endswith("/" + body)
        assert starts.shape == directions.shape == (198, 3)
        assert starts[:, 2].eq(0.2).all()
        assert directions[:, 2].eq(-1.0).all()
        assert scan.offset.pos == params["sole_position"]
        assert scan.ray_alignment == "yaw" and scan.global_world_only
        assert scan.update_period == cfg.sim.dt * cfg.decimation
    cfg.scene.left_foot_scan.pattern_cfg.size = (0.1, 0.1)
    assert cfg.scene.right_foot_scan.pattern_cfg.size == (0.21, 0.08)
    assert PerceptiveAmpEnvCfg().scene.left_foot_scan.pattern_cfg.size == (0.21, 0.08)
    assert not hasattr(AmpEnvCfg().rewards, "foot_support")
