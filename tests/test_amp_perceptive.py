"""Inheritance, terrain conventions and reflection for perceptive AMP."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from tensordict import TensorDict

from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import patterns
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

from legged_lab.robots import G1_29DOF_JOINT_ORDER, G1_STANDING_TORSO_HEIGHT
from legged_lab.tasks.amp.config.g1.agents.rsl_rl_ppo_cfg import PerceptivePPORunnerCfg, PPORunnerCfg
from legged_lab.tasks.amp.config.g1.env_cfg import AmpEnvCfg
from legged_lab.tasks.amp.config.g1.perceptive_env_cfg import PerceptiveAmpEnvCfg
from legged_lab.tasks.amp.mdp.observations import height_scan_image
from legged_lab.tasks.amp.mdp.perceptive import compute_perceptive_symmetric_states
from legged_lab.tasks.amp.mdp.rewards import feet_stumble
from legged_lab.tasks.amp.mdp.terminations import LocalTerrainHeightTermination
from legged_lab.terrains import AmpTerrainGenerator

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_inherits_amp_without_mutating_original():
    base, new = AmpEnvCfg(), PerceptiveAmpEnvCfg()
    for name in ("events", "commands", "motion_data", "actions"):
        assert getattr(base, name).to_dict() == getattr(new, name).to_dict()
    rewards = new.rewards.to_dict()
    assert rewards.pop("foot_support")["weight"] == -0.5
    assert rewards.pop("feet_stumble")["weight"] == -1.0
    assert new.rewards.feet_stumble.func is feet_stumble
    assert new.rewards.feet_stumble.params["sensor_cfg"].body_names == ["left_ankle_roll_link", "right_ankle_roll_link"]
    assert rewards == base.rewards.to_dict()
    assert new.scene.num_envs == 4096
    assert new.observations.terrain.scan.func is height_scan_image
    assert new.observations.terrain.scan.params == {
        "sensor_cfg": SceneEntityCfg("heightmap"),
        "offset": G1_STANDING_TORSO_HEIGHT,
    }
    assert new.terminations.terrain_bounds is None
    assert new.sim.physics.newton_mjwarp.solver_cfg.njmax == 300
    assert new.sim.physics.default.solver_cfg.njmax == 300
    assert new.terminations.base_height.func is LocalTerrainHeightTermination
    assert new.terminations.base_height.params == {"minimum_height": 0.2}
    assert base.terminations.base_height.func is not LocalTerrainHeightTermination
    assert new.observations.policy.enable_corruption
    assert new.compute_final_obs
    assert new.scene.terrain.use_terrain_origins
    assert new.scene.terrain.terrain_generator.curriculum
    assert new.scene.terrain.max_init_terrain_level == 0
    assert new.scene.terrain.terrain_generator.difficulty_range == (0.0, 1.0)
    assert gym.spec("LeggedLab-Amp-Perceptive-G1").entry_point == "legged_lab.envs:ManagerBasedAmpEnv"
    assert "bc_weight" not in PerceptivePPORunnerCfg().algorithm.to_dict()
    original = PPORunnerCfg().to_dict()
    derived = PerceptivePPORunnerCfg().to_dict()
    for cfg in (original, derived):
        cfg["algorithm"]["symmetry_cfg"].pop("data_augmentation_func")
    assert original["algorithm"]["amp_cfg"].pop("discriminator_update_interval") == 5
    assert derived["algorithm"]["amp_cfg"].pop("discriminator_update_interval") == 8
    assert original["algorithm"] == derived["algorithm"]
    assert derived["actor"]["class_name"] == derived["critic"]["class_name"] == "CNNModel"
    new.commands.base_velocity.ranges.lin_vel_x = (0, 0)
    assert AmpEnvCfg().commands.base_velocity.ranges.lin_vel_x == (-1.25, 1.65)
    assert AmpEnvCfg().terminations.terrain_bounds is None


def test_play_preserves_commands_and_rough_terrain_with_tile_spawn_origins():
    cfg = PerceptiveAmpEnvCfg()
    commands = cfg.commands.to_dict()
    terrain = cfg.scene.terrain.terrain_generator.to_dict()
    cfg.play_mode()
    # Playback changes command visualization, while preserving sampling and ranges.
    commands["base_velocity"].update(debug_vis=True, marker_pos_offset=(0.0, 0.0, 1.1))
    assert cfg.commands.to_dict() == commands
    terrain.update(num_rows=5, num_cols=5, curriculum=False, difficulty_range=(0.85, 0.85))
    assert cfg.scene.terrain.terrain_generator.to_dict() == terrain
    assert cfg.scene.num_envs == 1
    assert cfg.scene.terrain.use_terrain_origins
    assert cfg.curriculum.terrain_levels is None
    assert cfg.events.reset_from_motion is None
    assert cfg.terminations.terrain_bounds is None
    assert PerceptiveAmpEnvCfg().terminations.terrain_bounds is None


def test_official_rough_terrain_generation_without_boxes_or_preset_mutation():
    upstream = ROUGH_TERRAINS_CFG.to_dict()
    generator_cfg = PerceptiveAmpEnvCfg().scene.terrain.terrain_generator
    assert set(generator_cfg.sub_terrains) == {
        "flat",
        "random_rough",
        "hf_pyramid_slope",
        "hf_pyramid_slope_inv",
    }
    assert generator_cfg.sub_terrains["flat"].proportion == 0.25
    for name, terrain in generator_cfg.sub_terrains.items():
        assert terrain.convert_to_heightfield is False
        if name != "flat":
            assert terrain.proportion == 0.25
    assert "boxes" in ROUGH_TERRAINS_CFG.sub_terrains
    assert ROUGH_TERRAINS_CFG.sub_terrains["hf_pyramid_slope"].proportion == 0.1
    generator = AmpTerrainGenerator(generator_cfg.replace(num_rows=2, num_cols=5, border_width=1.0), device="cpu")
    assert set(generator.terrain_mesh.faces.flatten()) == set(range(len(generator.terrain_mesh.vertices)))
    assert generator.terrain_origins.shape == (2, 5, 3)
    assert torch.as_tensor(generator.terrain_mesh.vertices).isfinite().all()
    # Stair and slope center platforms have elevated origins; playback must use these.
    assert abs(generator.terrain_origins[..., 2]).max() > 0.2
    assert ROUGH_TERRAINS_CFG.to_dict() == upstream


@pytest.mark.parametrize("ordering", ["xy", "yx"])
def test_local_clearance_uses_only_nearby_valid_maximum_and_world_height(ordering):
    pattern = patterns.GridPatternCfg(resolution=0.1, size=(3.2, 2.0), ordering=ordering)
    starts, _ = pattern.func(pattern, "cpu")
    near = (starts[:, :2].abs() < 0.21).all(dim=-1)
    hits = starts.unsqueeze(0).repeat(4, 1, 1)
    hits[..., 2] = 100.0  # Distant high stairs must not affect local clearance.
    hits[:, near, 2] = 5.0
    nearby = near.nonzero().flatten()
    hits[0, nearby[0], 2] = 5.5  # Maximum, rather than mean, triggers a low-root termination.
    hits[1, nearby[0], 2] = torch.inf
    hits[1, nearby[1], 2] = torch.nan
    hits[1, nearby[2], 0] = torch.nan
    hits[1, nearby[2], 2] = 100.0
    hits[2, near] = torch.inf  # No local support is a failure.
    hits[3, near, 2] = -5.0  # A negative world elevation is still valid terrain.
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(pattern_cfg=pattern), data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits))
    )
    robot = SimpleNamespace(
        data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 5.6]] * 3 + [[0.0, 0.0, -4.4]])))
    )
    env = SimpleNamespace(scene={"heightmap": sensor, "robot": robot}, device="cpu")
    term = LocalTerrainHeightTermination(TerminationTermCfg(func=LocalTerrainHeightTermination), env)
    assert term._ray_indices.numel() == 25
    assert term(env, minimum_height=0.2).tolist() == [True, False, True, False]
    hits[0, nearby[0], 2] = 5.0
    assert not term(env, minimum_height=0.2)[0]


def test_scan_and_symmetry_preserve_spatial_axes_single_channel():
    pattern = patterns.GridPatternCfg(resolution=0.1, size=(0.3, 0.2), ordering="yx")
    starts, _ = pattern.func(pattern, "cpu")
    hits = starts[None].clone()
    hits[..., 2] = 5 + 2 * starts[:, 0] + starts[:, 1] / 100
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(pattern_cfg=pattern),
        data=SimpleNamespace(
            pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 5.0]])),
            ray_hits_w=SimpleNamespace(torch=hits),
        ),
    )
    robot = SimpleNamespace(joint_names=G1_29DOF_JOINT_ORDER)

    class Scene(dict):
        sensors = {"heightmap": sensor}

    scene = Scene(robot=robot)
    env = SimpleNamespace(
        scene=scene,
        device="cpu",
    )
    scan = height_scan_image(env, SceneEntityCfg("heightmap"), 0.0)
    assert scan.shape == (1, 1, 3, 4)
    expected = (-2 * starts[:, 0] - starts[:, 1] / 100).reshape(1, 4, 3).transpose(-1, -2)
    torch.testing.assert_close(scan, expected.unsqueeze(1), rtol=0, atol=1e-6)
    obs = TensorDict({"terrain": scan}, batch_size=[1])
    wrapped = SimpleNamespace(unwrapped=env)
    mirrored, _ = compute_perceptive_symmetric_states(wrapped, obs)
    torch.testing.assert_close(mirrored["terrain"][1], scan[0].flip(-2))
    twice, _ = compute_perceptive_symmetric_states(wrapped, mirrored[1:])
    torch.testing.assert_close(twice["terrain"][1], scan[0])


def test_curriculum_skips_initial_reset_and_grades_completed_episodes():
    from legged_lab.tasks.amp.mdp.perceptive import completed_episode_terrain_levels

    updates = []
    terrain = SimpleNamespace(
        terrain_levels=torch.zeros(3, dtype=torch.long),
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0))),
        update_env_origins=lambda ids, up, down: updates.append((ids.clone(), up.clone(), down.clone())),
    )

    class Scene(dict):
        env_origins = torch.zeros(3, 3)

    scene = Scene(
        robot=SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=SimpleNamespace(torch=torch.tensor([[100.0, 0.0, 1.0], [4.1, 0.0, 1.0], [0.2, 0.0, 1.0]]))
            )
        )
    )
    scene.terrain = terrain
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        scene=scene,
        episode_length_buf=torch.zeros(3),
        max_episode_length_s=20.0,
        command_manager=SimpleNamespace(get_command=lambda name: torch.ones(3, 3)),
    )
    for env_ids in (slice(None), slice(0, 3, 2), slice(1, 1), torch.tensor([2, 0])):
        completed_episode_terrain_levels(env, env_ids)
    assert not updates
    env.episode_length_buf[1:] = 100
    completed_episode_terrain_levels(env, [0, 1, 2])
    ids, up, down = updates[0]
    assert ids.tolist() == [1, 2]
    assert up.tolist() == [True, False]
    assert down.tolist() == [False, True]


def _scan_fixture(size: tuple[float, float], resolution: float, ordering: str, batch_size: int = 2):
    pattern = patterns.GridPatternCfg(resolution=resolution, size=size, ordering=ordering)
    starts, _ = pattern.func(pattern, "cpu")
    sensor_z = torch.arange(batch_size, dtype=torch.float32) + 6.0
    terrain = 2 * starts[:, 0] + starts[:, 1] / 100
    terrain = terrain.unsqueeze(0) + torch.arange(batch_size, dtype=torch.float32).unsqueeze(1)
    hits = starts.unsqueeze(0).repeat(batch_size, 1, 1)
    hits[..., 2] = sensor_z[:, None] - 0.25 - terrain
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(pattern_cfg=pattern),
        data=SimpleNamespace(
            pos_w=SimpleNamespace(torch=torch.cat((torch.zeros(batch_size, 2), sensor_z[:, None]), dim=-1)),
            ray_hits_w=SimpleNamespace(torch=hits),
        ),
    )
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"heightmap": sensor}), device="cpu")
    return env, sensor, SceneEntityCfg("heightmap"), terrain


@pytest.mark.parametrize(
    "size,resolution,expected_shape",
    [
        ((3.2, 2.0), 0.1, (21, 33)),
        ((0.3, 0.2), 0.1, (3, 4)),
        ((0.5, 0.3), 0.1, (4, 6)),
        ((0.35, 0.25), 0.1, (3, 4)),
        ((1.6, 1.0), 0.2, (6, 9)),
    ],
)
@pytest.mark.parametrize("ordering", ["xy", "yx"])
def test_online_scanner_supports_grid_order_and_scalar_float_counts(size, resolution, expected_shape, ordering):
    env, sensor, sensor_cfg, terrain = _scan_fixture(size, resolution, ordering)
    output = height_scan_image(env, sensor_cfg, 0.25)
    assert output.shape == (2, 1, *expected_shape)
    if ordering == "xy":
        expected = terrain.reshape(2, *expected_shape)
    else:
        expected = terrain.reshape(2, expected_shape[1], expected_shape[0]).transpose(-1, -2)
    torch.testing.assert_close(output[:, 0], expected, atol=1e-6, rtol=0)

    sensor.data.pos_w.torch[:, 2] += 10.0
    sensor.data.ray_hits_w.torch[..., 2] += 10.0
    torch.testing.assert_close(height_scan_image(env, sensor_cfg, 0.25), output, atol=1e-6, rtol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_height_scan_image_rejects_nonfinite_hits(value):
    env, sensor, sensor_cfg, _ = _scan_fixture((0.3, 0.2), 0.1, "xy")
    sensor.data.ray_hits_w.torch[1, 2, 2] = value
    with pytest.raises(RuntimeError, match="Height scan 'heightmap' contains NaN/Inf") as error:
        height_scan_image(env, sensor_cfg, 0.25)
    assert "[1, 2]" in str(error.value)


@pytest.mark.parametrize("size,expected_shape", [((0.3, 0.2), (3, 4)), ((0.5, 0.3), (4, 6))])
def test_xy_and_yx_scans_have_the_same_spatial_values(size, expected_shape):
    xy_env, _, xy_cfg, _ = _scan_fixture(size, 0.1, "xy")
    yx_env, _, yx_cfg, _ = _scan_fixture(size, 0.1, "yx")
    xy = height_scan_image(xy_env, xy_cfg, 0.25)
    yx = height_scan_image(yx_env, yx_cfg, 0.25)
    assert xy.shape == yx.shape == (2, 1, *expected_shape)
    torch.testing.assert_close(xy, yx, atol=1e-6, rtol=0)
