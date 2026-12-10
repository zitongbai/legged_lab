"""Task orchestration and AMP consumers over real LeRobot reference data."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("lerobot")

from legged_lab.managers import (
    MotionDataManager,
    MotionDataManagerCfg,
    MotionDataTermCfg,
)
from legged_lab.motion_lib.preprocessing.conversion import convert_motion_episode
from legged_lab.motion_lib.preprocessing.lerobot import (
    JOINT_POSITION,
    JOINT_VELOCITY,
    ROOT_LINK_ANGULAR_VELOCITY_W,
    ROOT_LINK_QUATERNION_W,
    LeRobotMotionWriter,
)
from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, MotionEpisode
from legged_lab.motion_lib.runtime.config import (
    LeRobotSourceCfg,
    MotionLibraryCfg,
    MotionReadCfg,
    MotionSamplingCfg,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


class _Environment:
    num_envs = 2
    device = "cpu"
    sim = SimpleNamespace(is_playing=lambda: True)
    scene = {"robot": SimpleNamespace(num_joints=len(G1_ROBOT_SPEC.joint_names))}

    def __init__(self, seed=42):
        self.cfg = SimpleNamespace(seed=seed)


@pytest.fixture(autouse=True)
def single_process_context(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


@pytest.fixture(scope="module")
def source_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("g1_motion") / "dataset"
    _write_source(root)
    return root


def _write_source(root: Path) -> None:
    example = _test_motion_episode(0)
    with LeRobotMotionWriter(
        repo_id="legged-lab/g1", root=root, robot=G1_ROBOT_SPEC, fps=10, example=example
    ) as writer:
        for ep in range(2):
            writer.add_episode(_test_motion_episode(ep))


def _test_motion_episode(episode: int) -> MotionEpisode:
    joints = np.arange(5, dtype=np.float32)[:, None] + np.arange(29, dtype=np.float32)[None, :] + episode * 100
    positions = np.zeros((5, 3), dtype=np.float32)
    positions[:, 0] = episode * 100 + np.arange(5)
    return convert_motion_episode(
        motion_id=f"motion-{episode}",
        fps=10,
        robot=G1_ROBOT_SPEC,
        source_joint_names=tuple(reversed(G1_ROBOT_SPEC.joint_names)),
        root_link_position_w=positions,
        root_link_quaternion=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (5, 1)),
        quaternion_order="wxyz",
        root_link_linear_velocity_w=np.zeros((5, 3), dtype=np.float32),
        root_link_angular_velocity_w=np.zeros((5, 3), dtype=np.float32),
        joint_position=joints[:, ::-1],
        joint_velocity=np.zeros_like(joints),
    )


def _manager(root, terms, env=None):
    return MotionDataManager(
        MotionDataManagerCfg(
            sources={"motion": LeRobotSourceCfg("legged-lab/g1", str(root))},
            library=MotionLibraryCfg(),
            terms=terms,
        ),
        env or _Environment(),
    )


def test_manager_shares_library_and_projects_independent_views(source_root):
    manager = _manager(
        source_root,
        {
            "reset": MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({JOINT_POSITION: (0.0,)})),
            "expert": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (-0.1, 0.0)}),
                batch_size=3,
            ),
        },
    )
    try:
        reset, expert = manager.get_term("reset"), manager.get_term("expert")
        assert reset.library is expert.library is manager.library
        assert reset.sample(2)[JOINT_POSITION].shape == (2, 1, 29)
        assert expert.sample()[JOINT_POSITION].shape == (3, 2, 29)
        assert manager.active_terms == ["reset", "expert"]
        assert manager.get_active_iterable_terms(0) == [("reset", (10.0, 2.0)), ("expert", (10.0, 2.0))]
    finally:
        manager.close()
    with pytest.raises(RuntimeError, match="closed"):
        expert.sample()


def test_sampling_reproducibility_and_consumer_isolation(source_root):
    cfg = MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({JOINT_POSITION: (0.0,)}), batch_size=7)
    with ExitStack() as stack:

        def create(terms, seed=42):
            env = _Environment(seed)
            manager = _manager(source_root, terms, env)
            stack.callback(manager.close)
            return manager, env

        baseline, _ = create({"expert": cfg, "reset": cfg})
        reordered, env = create({"extra": cfg, "reset": cfg, "expert": cfg})
        first, second = baseline.get_term("expert"), reordered.get_term("expert")
        direct = first.sample(32)[JOINT_POSITION]
        torch.testing.assert_close(direct, second.sample(32)[JOINT_POSITION])
        assert not torch.equal(direct, reordered.get_term("reset").sample(32)[JOINT_POSITION])
        # Consuming reset data cannot alter the expert stream.
        reordered.get_term("reset").sample(51)
        expected = first.sample(32)[JOINT_POSITION]
        torch.testing.assert_close(expected, second.sample(32)[JOINT_POSITION])
        assert not torch.equal(direct, expected)
        torch.testing.assert_close(first.sample(11)[JOINT_POSITION], second.sample(11)[JOINT_POSITION])
        assert cfg.sampling.seed is None
        assert cfg.sampling.rank == 0 and cfg.sampling.world_size == 1
        assert first.cfg.sampling.seed == 42
        assert "base_seed=42, rank=0, world_size=1" in str(baseline)


def test_episode_selection_is_local_to_one_consumer(source_root):
    cfg = MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({JOINT_POSITION: (0.0,)}), batch_size=32)
    manager = _manager(source_root, {"train": cfg, "all": cfg})
    try:
        train = manager.get_term("train")
        all_data = manager.get_term("all")
        train.select_episodes({"motion": (1,)})
        assert train.sample()["episode_index"].tolist() == [1] * 32
        assert set(all_data.sample(128)["episode_index"].tolist()) == {0, 1}
    finally:
        manager.close()


@pytest.mark.parametrize("explicit_seed", [None, 17])
def test_environment_seed_and_override(source_root, explicit_seed):
    cfg = MotionDataTermCfg(
        sources=("motion",),
        read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
        sampling=MotionSamplingCfg(seed=explicit_seed),
    )
    samples = []
    for env_seed in (42, 43, None if explicit_seed is not None else 42):
        manager = _manager(source_root, {"expert": cfg}, _Environment(env_seed))
        try:
            samples.append(manager.get_term("expert").sample(32)[JOINT_POSITION])
        finally:
            manager.close()
    assert torch.equal(samples[0], samples[1]) == (explicit_seed is not None)
    torch.testing.assert_close(samples[0], samples[2])


@pytest.mark.parametrize("mode", ["uniform_frame", "uniform_episode", "sequential", "shuffle"])
def test_manager_global_rank_sampling(source_root, monkeypatch, mode):
    cfg = MotionDataTermCfg(
        sources=("motion",),
        read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
        sampling=MotionSamplingCfg(mode=mode, seed=17),
    )
    samples = []
    for rank in range(3):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("WORLD_SIZE", "3")
        monkeypatch.setenv("LOCAL_RANK", "0")
        manager = _manager(source_root, {"expert": cfg})
        try:
            term = manager.get_term("expert")
            assert term.cfg.sampling.rank == rank and term.cfg.sampling.world_size == 3
            count = len(range(rank, 10, 3)) if mode == "sequential" else 32
            samples.append(term.sample(count)[JOINT_POSITION][:, 0, 0])
        finally:
            manager.close()
    if mode in ("sequential", "shuffle"):
        assert sorted(torch.cat(samples).tolist()) == [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]
    else:
        assert all(not torch.equal(samples[a], samples[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    assert cfg.sampling.rank == 0 and cfg.sampling.world_size == 1


@pytest.mark.parametrize("seed", [None, -1, 1.5, True])
def test_manager_rejects_unresolved_or_invalid_seed(source_root, seed):
    cfg = MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({JOINT_POSITION: (0.0,)}))
    with pytest.raises(ValueError, match="seed"):
        _manager(source_root, {"expert": cfg}, _Environment(seed))


@pytest.mark.parametrize("rank,world_size", [("invalid", "2"), ("-1", "2"), ("2", "2"), ("0", "0")])
def test_manager_rejects_invalid_process_context(source_root, monkeypatch, rank, world_size):
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setenv("WORLD_SIZE", world_size)
    cfg = MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({JOINT_POSITION: (0.0,)}))
    with pytest.raises(ValueError):
        _manager(source_root, {"expert": cfg})


def test_amp_encoding_uses_term_batches_without_a_second_stream(source_root):
    from legged_lab.tasks.amp.config.g1.env_cfg import AMP_EXPERT_FIELDS
    from legged_lab.tasks.amp.mdp.demonstrations import AmpDemoSampler

    fields = (ROOT_LINK_QUATERNION_W, ROOT_LINK_ANGULAR_VELOCITY_W, JOINT_POSITION, JOINT_VELOCITY)
    env = _Environment()
    manager = _manager(
        source_root,
        {
            "expert": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({key: (-0.1, 0.0) for key in fields}),
                sampling=MotionSamplingCfg(mode="sequential"),
                batch_size=3,
            )
        },
        env,
    )
    env.motion_data_manager = manager
    try:
        sampler = AmpDemoSampler(env, "cpu", "expert", **AMP_EXPERT_FIELDS)
        encoded = sampler.sample(2)
        assert encoded.shape == (2, 2, 61)
        # Raw input axes were reversed; preprocessing establishes the task's joint order.
        torch.testing.assert_close(encoded[..., 4:32] - encoded[..., 3:31], torch.ones(2, 2, 28))
        encoded = sampler.sample(7)
        assert encoded.shape == (7, 2, 61)
        assert torch.isfinite(encoded).all()
    finally:
        manager.close()


def test_source_contract_rejected_during_manager_construction(source_root):
    with pytest.raises(ValueError, match="missing required feature"):
        _manager(source_root, {"bad": MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({"missing": (0.0,)}))})


def test_task_curriculum_can_set_weights_before_sampling(source_root):
    manager = _manager(
        source_root,
        {
            "expert": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
                batch_size=3,
            )
        },
    )
    try:
        term = manager.get_term("expert")
        term.update_sampling_weights(episode_weights={"motion": np.array([0.0, 1.0])})
        assert term.sample()["episode_index"].tolist() == [1] * 3
        assert term.sample(4)["episode_index"].tolist() == [1] * 4
    finally:
        manager.close()


def test_complete_window_term_applies_to_direct_sampling(source_root):
    manager = _manager(
        source_root,
        {
            "prediction": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (-0.1, 0.0, 0.2)}, boundary="error"),
                batch_size=3,
            )
        },
    )
    try:
        term = manager.get_term("prediction")
        batch = term.sample(16)
        assert not batch[f"{JOINT_POSITION}_is_pad"].any()
        assert set(batch["timestamp"].tolist()) == {0.1, 0.2}
        term.update_sampling_weights(episode_weights={"motion": np.array([0.0, 1.0])})
        batch = term.sample(8)
        assert batch["episode_index"].tolist() == [1] * 8
        assert not batch[f"{JOINT_POSITION}_is_pad"].any()
    finally:
        manager.close()


def test_bc_term_consumes_a_finite_epoch_without_crossing_into_the_next(source_root):
    manager = _manager(
        source_root,
        {
            "bc": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
                sampling=MotionSamplingCfg(mode="sequential", seed=5),
                batch_size=3,
                repeat=False,
                drop_last=False,
            )
        },
    )
    try:
        term = manager.get_term("bc")
        batches = []
        while True:
            try:
                batches.append(term.sample()["episode_index"])
            except StopIteration:
                break
        assert [len(batch) for batch in batches] == [3, 3, 3, 1]
        assert sorted(torch.cat(batches).tolist()) == [0] * 5 + [1] * 5
        with pytest.raises(StopIteration):
            term.sample()
    finally:
        manager.close()


@pytest.mark.parametrize("drop_last", [False, True])
def test_bc_shuffle_epoch_survives_environment_reset_and_handles_tail(source_root, drop_last):
    manager = _manager(
        source_root,
        {
            "bc": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
                sampling=MotionSamplingCfg(mode="shuffle", seed=5),
                batch_size=3,
                repeat=True,
                drop_last=drop_last,
            )
        },
    )
    try:
        term = manager.get_term("bc")
        first = term.sample()[JOINT_POSITION][:, 0, 0]
        manager.reset()
        batches = [first, *(term.sample()[JOINT_POSITION][:, 0, 0] for _ in range(2))]
        assert len(torch.cat(batches).unique()) == 9
        assert term.epoch == 0
        tail = term.sample()[JOINT_POSITION][:, 0, 0]
        if drop_last:
            assert len(tail) == 3
            assert term.epoch == 1
        else:
            assert len(tail) == 1
            assert len(torch.cat([*batches, tail]).unique()) == 10
            assert term.epoch == 0
            assert len(term.sample()["episode_index"]) == 3
            assert term.epoch == 1
    finally:
        manager.close()


def test_adaptive_bin_weights_are_external_and_stay_inside_selected_bin(source_root):
    manager = _manager(
        source_root,
        {
            "expert": MotionDataTermCfg(
                sources=("motion",),
                read=MotionReadCfg({JOINT_POSITION: (0.0,)}),
                sampling=MotionSamplingCfg(mode="adaptive", seed=7, bin_duration_s=0.2, uniform_ratio=0.0),
                batch_size=32,
            )
        },
    )
    try:
        term = manager.get_term("expert")
        bins = term.sampling_bins["motion"]
        for episode_id, bounds in bins.items():
            length = manager.library.source("motion").lengths[episode_id]
            assert bounds.ndim == 2 and bounds.shape[1] == 2
            assert np.all(bounds[:, 0] >= 0)
            assert np.all(bounds[:, 0] < bounds[:, 1])
            assert np.all(bounds[:, 1] <= length)

        target = bins[1][-1]
        weights = np.zeros(len(bins[1]), dtype=np.float64)
        weights[-1] = 1.0
        term.update_sampling_weights(
            episode_weights={"motion": np.array([0.0, 1.0])}, bin_weights={"motion": {1: weights}}
        )
        batch = term.sample(256)
        frames = np.rint(batch["timestamp"].numpy() * 10.0).astype(np.int64)
        assert set(batch["episode_index"].tolist()) == {1}
        assert np.all((frames >= target[0]) & (frames < target[1]))
    finally:
        manager.close()


def test_environment_motion_reset_order():
    from legged_lab.envs import ManagerBasedAmpEnv

    calls = []
    env = object.__new__(ManagerBasedAmpEnv)
    env._is_closed = True  # no simulator was constructed
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.005), decimation=4)
    env._sim_step_counter = 12
    env.extras = {}
    env.episode_length_buf = torch.tensor([3, 7])
    env.motion_data_manager = SimpleNamespace(
        reset=lambda ids: calls.append(("motion_reset", list(ids))) or {"motion": 1},
    )
    env.curriculum_manager = SimpleNamespace(
        compute=lambda env_ids: calls.append(("curriculum", list(env_ids))), reset=lambda ids: {}
    )
    env.scene = SimpleNamespace(reset=lambda ids: calls.append(("scene_reset", list(ids))))
    env.event_manager = SimpleNamespace(
        active_terms={"reset": ["reset_from_motion"]},
        apply=lambda **kwargs: calls.append(("reset_events", kwargs["global_env_step_count"])),
        reset=lambda ids: {},
    )
    for name in ("observation", "action", "reward", "command", "termination", "recorder"):
        setattr(env, name + "_manager", SimpleNamespace(reset=lambda ids: {}))
    env._reset_idx(torch.tensor([1]))
    assert calls == [
        ("curriculum", [1]),
        ("motion_reset", [1]),
        ("scene_reset", [1]),
        ("reset_events", 3),
    ]
    assert env.episode_length_buf.tolist() == [3, 0]
    assert env.extras["log"] == {"motion": 1}


@pytest.mark.parametrize(
    "obsolete_field",
    ["motion.root_com_linear_velocity_w", "motion.body_com_linear_velocity_w", "motion.root_com_angular_velocity_w"],
)
def test_runtime_rejects_obsolete_com_velocity_schema(source_root, tmp_path, obsolete_field):
    import shutil

    from legged_lab.motion_lib.runtime.config import LeRobotSourceCfg
    from legged_lab.motion_lib.runtime.dataset import MotionDataset

    isolated = tmp_path / "obsolete"
    shutil.copytree(source_root, isolated)
    info_path = isolated / "meta/info.json"
    info = json.loads(info_path.read_text())
    if obsolete_field.startswith("motion.root_"):
        info["features"][obsolete_field] = info["features"].pop(obsolete_field.replace("_com_", "_link_"))
    else:
        info["features"][obsolete_field] = {"dtype": "float32", "shape": [1, 3], "names": ["body", "x", "y"]}
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Obsolete CoM velocity fields"):
        MotionDataset(LeRobotSourceCfg(repo_id="legged-lab/test", root=str(isolated)))


@pytest.mark.parametrize(
    "env_ids",
    [slice(None), slice(1, 2), slice(1, 1), torch.tensor([1, 0])],
)
def test_reset_consumes_preprocessed_joint_axes_without_robot_name_lookup(source_root, env_ids):
    from legged_lab.tasks.amp.config.g1.env_cfg import MOTION_STATE_FIELDS
    from legged_lab.tasks.amp.mdp.events import reset_robot_from_motion

    written = {}
    robot = SimpleNamespace(
        write_root_link_pose_to_sim_index=lambda **kwargs: written.update(pose=kwargs["root_pose"]),
        write_root_link_velocity_to_sim_index=lambda **kwargs: written.update(velocity=kwargs["root_velocity"]),
        write_joint_position_to_sim_index=lambda **kwargs: written.update(joints=kwargs["position"]),
        write_joint_velocity_to_sim_index=lambda **kwargs: written.update(joint_velocity=kwargs["velocity"]),
    )

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 3.0, 0.0]])

    env = _Environment()
    env.scene = Scene(robot=robot)
    fields = (
        "motion.root_link_position_w",
        "motion.root_link_quaternion_w",
        "motion.root_link_linear_velocity_w",
        "motion.root_link_angular_velocity_w",
        "motion.joint_position",
        "motion.joint_velocity",
    )
    manager = _manager(
        source_root,
        {"reset": MotionDataTermCfg(sources=("motion",), read=MotionReadCfg({key: (0.0,) for key in fields}))},
        env,
    )
    env.motion_data_manager = manager
    try:
        reset_robot_from_motion(env, env_ids, "reset", **MOTION_STATE_FIELDS)
        selected = torch.arange(env.num_envs)[env_ids]
        if selected.numel() == 0:
            assert not written
            return
        torch.testing.assert_close(written["joints"].diff(dim=-1), torch.ones(len(selected), 28))
        torch.testing.assert_close(written["pose"][:, :3], env.scene.env_origins[selected])
        torch.testing.assert_close(written["pose"][:, 3:], torch.tensor([[0.0, 0.0, 0.0, 1.0]] * len(selected)))
    finally:
        manager.close()


def test_amp_consumers_accept_task_configured_field_names():
    from legged_lab.tasks.amp.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
    from legged_lab.tasks.amp.config.g1.env_cfg import AMP_EXPERT_FIELDS
    from legged_lab.tasks.amp.mdp.demonstrations import AmpDemoSampler
    from legged_lab.tasks.amp.mdp.events import reset_robot_from_motion

    sampler_cfg = PPORunnerCfg().algorithm.amp_cfg.demo_sampler
    sampler_cfg.validate()
    assert {key: getattr(sampler_cfg, key) for key in AMP_EXPERT_FIELDS} == AMP_EXPERT_FIELDS

    fields = {
        "root_position_w_field": "reference.position",
        "root_quaternion_w_field": "reference.orientation",
        "root_linear_velocity_w_field": "reference.linear_velocity",
        "root_angular_velocity_w_field": "reference.angular_velocity",
        "joint_position_field": "reference.q",
        "joint_velocity_field": "reference.dq",
    }
    batch = {
        "reference.position": torch.tensor([[[3.0, 4.0, 0.8]]]),
        "reference.orientation": torch.tensor([[[0.0, 0.0, 2**-0.5, 2**-0.5]]]),
        "reference.linear_velocity": torch.tensor([[[1.0, 2.0, 3.0]]]),
        "reference.angular_velocity": torch.tensor([[[1.0, 0.0, 0.0]]]),
        "reference.q": torch.arange(29, dtype=torch.float32).reshape(1, 1, 29),
        "reference.dq": -torch.arange(29, dtype=torch.float32).reshape(1, 1, 29),
    }
    written = {}
    robot = SimpleNamespace(
        num_joints=29,
        write_root_link_pose_to_sim_index=lambda **kwargs: written.update(pose=kwargs["root_pose"]),
        write_root_link_velocity_to_sim_index=lambda **kwargs: written.update(velocity=kwargs["root_velocity"]),
        write_joint_position_to_sim_index=lambda **kwargs: written.update(joints=kwargs["position"]),
        write_joint_velocity_to_sim_index=lambda **kwargs: written.update(joint_velocity=kwargs["velocity"]),
    )

    class Scene(dict):
        env_origins = torch.tensor([[10.0, 20.0, 0.0]])

    term = SimpleNamespace(
        cfg=SimpleNamespace(
            read=MotionReadCfg({key: (0.0,) for key in batch}),
            batch_size=1,
            repeat=True,
            drop_last=False,
        ),
        sample=lambda count=None, device=None: {key: value.to(device or "cpu") for key, value in batch.items()},
    )
    env = SimpleNamespace(
        scene=Scene(robot=robot), device="cpu", motion_data_manager=SimpleNamespace(get_term=lambda name: term)
    )
    sampler = AmpDemoSampler(env, "cpu", "expert", **{key: fields[key] for key in AMP_EXPERT_FIELDS})
    encoded = sampler.sample(1)
    assert encoded.shape == (1, 1, 61)
    torch.testing.assert_close(encoded[..., :3], torch.tensor([[[0.0, -1.0, 0.0]]]))
    torch.testing.assert_close(encoded[..., 3:32], batch["reference.q"])
    torch.testing.assert_close(encoded[..., 32:], batch["reference.dq"])

    reset_robot_from_motion(env, torch.tensor([0]), "reset", **fields)
    torch.testing.assert_close(written["pose"][:, :3], torch.tensor([[10.0, 20.0, 0.8]]))
    torch.testing.assert_close(written["pose"][:, 3:], batch["reference.orientation"][:, 0])
    torch.testing.assert_close(written["velocity"], torch.tensor([[1.0, 2.0, 3.0, 1.0, 0.0, 0.0]]))
    torch.testing.assert_close(written["joints"], batch["reference.q"][:, 0])
    torch.testing.assert_close(written["joint_velocity"], batch["reference.dq"][:, 0])


def test_training_imports_are_independent_of_preprocessing(tmp_path):
    import subprocess
    import sys

    code = """
import sys
import legged_lab.motion_lib.runtime.loading
from legged_lab.tasks.amp.config.g1.env_cfg import AmpMotionDataCfg
from legged_lab.tasks.amp.mdp.demonstrations import AmpDemoSampler
from legged_lab.tasks.amp.mdp.events import reset_robot_from_motion
AmpMotionDataCfg().validate()
assert not any(name.startswith('legged_lab.motion_lib.preprocessing') for name in sys.modules)
"""
    # LeRobot imports Transformers, whose distribution metadata scan is slow on DolphinFS.
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("probability", [0.5, 1.0])
def test_mixed_motion_reset_assigns_each_selected_robot_once(probability):
    from legged_lab.tasks.amp.config.g1.env_cfg import MOTION_STATE_FIELDS
    from legged_lab.tasks.amp.mdp.events import reset_robot_from_motion

    count = 32
    ids = torch.arange(1, count, 2)

    class Scene(dict):
        env_origins = torch.arange(count * 3).reshape(count, 3).float()

    # Distinct heights and velocities expose accidental cross-writes or a motion clearance on standing robots.
    written = {}

    def record(name, env_ids, value):
        written.setdefault(name, []).append((env_ids.clone(), value.clone()))

    data = SimpleNamespace(
        default_root_pose=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]).repeat(count, 1)),
        default_root_vel=SimpleNamespace(torch=torch.zeros(count, 6)),
        default_joint_pos=SimpleNamespace(torch=torch.zeros(count, 29)),
        default_joint_vel=SimpleNamespace(torch=torch.zeros(count, 29)),
    )
    robot = SimpleNamespace(
        data=data,
        write_root_link_pose_to_sim_index=lambda env_ids, root_pose: record("pose", env_ids, root_pose),
        write_root_velocity_to_sim_index=lambda env_ids, root_velocity: record("velocity", env_ids, root_velocity),
        write_root_link_velocity_to_sim_index=lambda env_ids, root_velocity: record("velocity", env_ids, root_velocity),
        write_joint_position_to_sim_index=lambda env_ids, position: record("joints", env_ids, position),
        write_joint_velocity_to_sim_index=lambda env_ids, velocity: record("joint_velocity", env_ids, velocity),
    )
    sizes = dict(zip(MOTION_STATE_FIELDS.values(), (3, 4, 3, 3, 29, 29), strict=True))
    sampled = []

    def sample(n, device):
        sampled.append(n)
        return {key: torch.ones(n, 1, width, device=device) for key, width in sizes.items()}

    term = SimpleNamespace(cfg=SimpleNamespace(read=MotionReadCfg({key: (0.0,) for key in sizes})), sample=sample)
    env = SimpleNamespace(
        scene=Scene(robot=robot), device="cpu", motion_data_manager=SimpleNamespace(get_term=lambda _: term)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reset_robot_from_motion(
            env, ids, "reset", **MOTION_STATE_FIELDS, default_pose_probability=probability, height_offset=0.2
        )
    if probability == 1.0:
        assert not sampled
    else:
        assert 0 < sum(sampled) < len(ids)
    for entries in written.values():
        torch.testing.assert_close(torch.cat([indices for indices, _ in entries]).sort().values, ids)
    motion_ids = torch.zeros(count, dtype=torch.bool)
    for indices, values in written["pose"]:
        local_pos = values[:, :3] - env.scene.env_origins[indices]
        torch.testing.assert_close(local_pos[:, :2], torch.zeros_like(local_pos[:, :2]))
        motion_ids[indices] = local_pos[:, 2] > 1.1
        torch.testing.assert_close(local_pos[:, 2], 1.0 + 0.2 * motion_ids[indices])
    assert motion_ids.sum().item() == sum(sampled)
    for name in ("velocity", "joints", "joint_velocity"):
        for indices, values in written[name]:
            torch.testing.assert_close(values, motion_ids[indices, None].expand_as(values).float())


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_motion_reset_rejects_invalid_pose_probability(probability):
    from legged_lab.tasks.amp.config.g1.env_cfg import MOTION_STATE_FIELDS
    from legged_lab.tasks.amp.mdp.events import reset_robot_from_motion

    with pytest.raises(ValueError, match="default_pose_probability"):
        reset_robot_from_motion(None, slice(None), "reset", **MOTION_STATE_FIELDS, default_pose_probability=probability)
