"""Focused contracts for projected motion reading and sampling policies."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

pytest.importorskip("lerobot")
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from legged_lab.motion_lib.runtime.config import LeRobotSourceCfg, MotionReadCfg, MotionSamplingCfg
from legged_lab.motion_lib.runtime.dataset import _numeric_column
from legged_lab.motion_lib.runtime.library import MotionLibrary
from legged_lab.motion_lib.runtime.loading import MotionTrajectoryReader
from legged_lab.motion_lib.runtime.sampling import MotionSampler

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("motion_source") / "dataset"
    dataset = LeRobotDataset.create(
        "legged-lab/test",
        root=root,
        fps=10,
        robot_type="test",
        features={
            "motion.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
            "motion.quaternion": {"dtype": "float32", "shape": (4,), "names": ["x", "y", "z", "w"]},
            "action": {"dtype": "float32", "shape": (2,), "names": None},
            "observation.command_velocity": {"dtype": "float32", "shape": (3,), "names": None},
            "observation.heightmap": {"dtype": "float32", "shape": (2, 3), "names": ["y", "x"]},
            "observation.heightmap_valid": {"dtype": "bool", "shape": (2, 3), "names": ["y", "x"]},
        },
        use_videos=False,
        video_backend="pyav",
    )
    for episode, count in enumerate((5, 4, 7)):
        for frame in range(count):
            angle = frame * np.pi / 12
            grid = np.full((2, 3), episode * 10 + frame, dtype=np.float32)
            valid = np.ones((2, 3), dtype=bool)
            grid[0, 0], valid[0, 0] = 0, False
            dataset.add_frame(
                {
                    "motion.state": np.array([episode * 100 + frame, -frame], dtype=np.float32),
                    "motion.quaternion": np.array([0, 0, np.sin(angle), np.cos(angle)], dtype=np.float32),
                    "task": "move",
                    "action": np.array([episode * 100 + frame, -frame], dtype=np.float32),
                    "observation.command_velocity": np.array([frame, episode, frame / 10], dtype=np.float32),
                    "observation.heightmap": grid,
                    "observation.heightmap_valid": valid,
                }
            )
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    return root


@pytest.fixture
def library(dataset_root):
    motion = MotionLibrary({"motion": LeRobotSourceCfg("legged-lab/test", str(dataset_root))})
    yield motion
    motion.close()


def test_projected_reader_matches_official_windows_for_selected_episodes(dataset_root):
    from lerobot.datasets import LeRobotDataset

    official = LeRobotDataset(
        "legged-lab/test",
        root=dataset_root,
        episodes=[0, 2],
        video_backend="pyav",
        delta_timestamps={"motion.state": [-0.2, 0, 0.3]},
    )
    library = MotionLibrary({"motion": LeRobotSourceCfg("legged-lab/test", str(dataset_root), episodes=(0, 2))})
    try:
        source = library.source("motion")
        anchors = np.array([11, 0, 5, 3, 5, 8])
        episodes = np.array([2, 0, 2, 0, 2, 2], dtype=np.int64)
        times = np.array([6, 0, 0, 3, 0, 3], dtype=np.float64) / source.fps
        batch = library.read_windows("motion", episodes, times, MotionReadCfg({"motion.state": (-0.2, 0, 0.3)}))
        for index, anchor in enumerate(anchors):
            expected = official[int(anchor)]
            torch.testing.assert_close(batch["motion.state"][index], expected["motion.state"])
            torch.testing.assert_close(batch["motion.state_is_pad"][index], expected["motion.state_is_pad"])
    finally:
        library.close()


def test_projected_reader_requests_only_selected_fields(library, monkeypatch):
    source = library.source("motion")
    original = source.read_frames
    requested = []

    def read_frames(episodes, frames, features):
        requested.append(features)
        return original(episodes, frames, features)

    monkeypatch.setattr(source, "read_frames", read_frames)
    result = library.read_windows("motion", [0, 2], [0.1, 0.2], MotionReadCfg({"motion.state": (0.0,)}))
    assert requested == [("motion.state",)]
    assert result["motion.state"].shape == (2, 1, 2)


def test_fractional_queries_use_linear_and_xyzw_slerp(library):
    read = MotionReadCfg(
        {"motion.state": (0.0,), "motion.quaternion": (0.0,)},
        {"motion.state": "linear", "motion.quaternion": "slerp"},
    )
    batch = library.read_windows("motion", [0, 2], [0.15, 0.25], read)
    torch.testing.assert_close(batch["motion.state"][:, 0], torch.tensor([[1.5, -1.5], [202.5, -2.5]]))
    angles = np.array([1.5, 2.5]) * np.pi / 12
    expected = torch.tensor(
        np.stack([np.zeros(2), np.zeros(2), np.sin(angles), np.cos(angles)], -1), dtype=torch.float32
    )
    torch.testing.assert_close(batch["motion.quaternion"][:, 0], expected)


def test_feature_projection_preserves_offsets_masks_and_previous_sampling(library):
    keys = ("observation.heightmap", "observation.heightmap_valid", "observation.command_velocity", "frame_index")
    read = MotionReadCfg(
        offsets={**{key: (-0.1, 0.0) for key in keys}, "action": (0.0, 0.1)},
        interpolation={key: "previous" for key in (*keys, "action")},
    )
    batch = library.read_windows("motion", [0, 2], [0.2 - 1e-15, 0.251], read)
    assert batch["observation.heightmap"].shape == (2, 2, 2, 3)
    assert batch["observation.heightmap_valid"].dtype == torch.bool
    assert batch["action"][:, :, 0].tolist() == [[2, 3], [202, 203]]
    assert batch["frame_index"][:, :, 0].tolist() == [[1, 2], [1, 2]]
    assert not batch["observation.heightmap_valid"][:, :, 0, 0].any()
    torch.testing.assert_close(batch["action_timestamp"], torch.tensor([[0.2, 0.3], [0.2, 0.3]], dtype=torch.float64))
    with pytest.raises(ValueError, match="boundaries"):
        library.read_windows("motion", [0], [0.0], replace(read, boundary="error"))


@pytest.mark.parametrize(
    ("state_method", "quaternion_method"),
    [("nearest", "nearest"), ("previous", "previous"), ("linear", "linear"), ("nearest", "slerp")],
)
@pytest.mark.parametrize("segment_frames", [2, 1024], ids=["segmented", "whole-clips"])
def test_trajectory_reader_matches_projected_windows_across_segments(
    library, state_method, quaternion_method, segment_frames
):
    read = MotionReadCfg(
        {"motion.state": (-0.1, 0.0, 0.15), "motion.quaternion": (0.0,)},
        {"motion.state": state_method, "motion.quaternion": quaternion_method},
    )
    reader = MotionTrajectoryReader(library, "motion", read, segment_frames=segment_frames, resident_bytes=4096)
    try:
        episodes = np.array([2, 0, 2, 1, 2, 0, 2, 0], dtype=np.int64)
        stamps = np.array([0.55, 0.05, 0.35, 0.2, 0.1, 0.25, 0.8, 0.0], dtype=np.float64)
        expected = library.read_windows("motion", episodes, stamps, read)
        actual = reader.read_windows(episodes, stamps)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])

        rows = np.array([4, 0, 4, 2], dtype=np.int64)
        selected = torch.from_numpy(rows)
        actual = reader.read_windows(episodes, stamps, rows=rows)
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value.index_select(0, selected))
        assert reader.size_bytes <= reader.capacity_bytes
    finally:
        reader.close()
    assert reader.size_bytes == 0


def test_trajectory_reader_protects_active_working_set_and_reloads_evicted_segments(library):
    read = MotionReadCfg({"motion.state": (0.0,)})
    reader = MotionTrajectoryReader(library, "motion", read, segment_frames=2, resident_bytes=24)
    try:
        with pytest.raises(MemoryError, match="Active tracking segments"):
            reader.read_windows(
                np.array([0, 2], dtype=np.int64),
                np.array([0.0, 0.0], dtype=np.float64),
                rows=np.array([0], dtype=np.int64),
            )

        for episode, timestamp in ((0, 0.0), (1, 0.0), (2, 0.0), (0, 0.3), (0, 0.0)):
            expected = library.read_windows("motion", [episode], [timestamp], read)
            actual = reader.read_windows(np.array([episode]), np.array([timestamp]))
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key])
            assert reader.size_bytes <= reader.capacity_bytes
    finally:
        reader.close()

    # Keep two segments active while differently sized old segments are replaced.
    reader = MotionTrajectoryReader(library, "motion", read, segment_frames=2, resident_bytes=72)
    try:
        for episodes, stamps in (
            ([0, 2, 1, 2], [0.4, 0.0, 0.2, 0.2]),
            ([2, 2, 0], [0.0, 0.2, 0.0]),
            ([2, 2, 0], [0.0, 0.2, 0.15]),
            ([0, 1, 2], [0.3, 0.1, 0.6]),
        ):
            expected = library.read_windows("motion", episodes, stamps, read)
            actual = reader.read_windows(np.array(episodes), np.array(stamps))
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key])
            assert reader.size_bytes <= reader.capacity_bytes
    finally:
        reader.close()


def test_sequential_sampler_exposes_each_eligible_frame_once_and_restarts(library):
    read = MotionReadCfg({"motion.state": (0.0,)}, boundary="error")
    sampler = MotionSampler(library, ("motion",), MotionSamplingCfg(seed=17, mode="sequential"), read)
    source_ids, episodes, times = sampler.sample(16)
    assert set(source_ids.tolist()) == {0}
    assert sorted(zip(episodes.tolist(), np.rint(times * 10).astype(int).tolist(), strict=True)) == [
        (episode, frame) for episode, count in enumerate((5, 4, 7)) for frame in range(count)
    ]
    with pytest.raises(StopIteration):
        sampler.sample(1)
    sampler.restart_epoch()
    assert sampler.sample(2)[1].shape == (2,)


def test_adaptive_sampler_reports_bin_bounds_and_accepts_external_weights(library):
    read = MotionReadCfg({"motion.state": (0.0,)})
    sampler = MotionSampler(
        library,
        ("motion",),
        MotionSamplingCfg(mode="adaptive", seed=3, bin_duration_s=0.2, uniform_ratio=0.0),
        read,
    )
    bins = sampler.sampling_bins["motion"]
    for episode_id, bounds in bins.items():
        length = library.source("motion").lengths[episode_id]
        assert bounds.shape[1] == 2
        assert np.all((bounds[:, 0] >= 0) & (bounds[:, 0] < bounds[:, 1]) & (bounds[:, 1] <= length))
    # Episode 2 has a non-tail bin of length two; adaptive sampling must keep
    # both legal starts instead of collapsing the bin to one fixed frame.
    target = bins[2][1]
    weights = np.zeros(len(bins[2]), dtype=np.float64)
    weights[1] = 1.0
    sampler.update_weights(
        episode_weights={"motion": np.array([0.0, 0.0, 1.0])},
        bin_weights={"motion": {2: weights}},
    )
    _, episodes, times = sampler.sample(256)
    frames = np.rint(times * 10.0).astype(np.int64)
    assert set(episodes.tolist()) == {2}
    assert set(frames.tolist()) == {int(target[0]), int(target[0]) + 1}

    # A zeroed adaptive priority vector falls back to the frame-uniform bin
    # distribution instead of producing an invalid multinomial distribution.
    sampler.update_weights(bin_weights={"motion": {2: np.zeros(len(bins[2]), dtype=np.float64)}})
    _, episodes, times = sampler.sample(512)
    frames = np.rint(times * 10.0).astype(np.int64)
    assert set(episodes.tolist()) == {2}
    assert np.any(~np.isin(frames, [int(target[0]), int(target[0]) + 1]))


def test_arrow_matrix_projection_owns_decoded_values():
    values = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    inner = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 3)
    outer = pa.FixedSizeListArray.from_arrays(inner, 2)
    decoded = _numeric_column(outer.slice(1, 2), {"dtype": "float32", "shape": (2, 3)}, "grid")
    np.testing.assert_array_equal(decoded, values[1:3])
    assert decoded.flags.c_contiguous
    assert not np.shares_memory(decoded, values)
    assert decoded.nbytes == 2 * 2 * 3 * 4


@pytest.mark.parametrize("broken", ["ragged", "null_pixel", "null_row", "nonfinite"])
def test_arrow_rejects_broken_dense_matrix_contract(broken):
    values = [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]]
    if broken == "ragged":
        values[1] = [[6, 7], [8, 9, 10, 11]]
    elif broken == "null_pixel":
        values[0][0][0] = None
    elif broken == "null_row":
        values[0] = None
    else:
        values[0][0][0] = float("nan")
    array = pa.array(values, type=pa.list_(pa.list_(pa.float32())))
    with pytest.raises(ValueError):
        _numeric_column(array, {"dtype": "float32", "shape": (2, 3)}, "grid")


@pytest.fixture(scope="module")
def video_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("motion_video") / "dataset"
    features = {
        "motion.state": {"dtype": "float32", "shape": (1,), "names": ["position"]},
        **{
            key: {"dtype": "video", "shape": (16, 16, 3), "names": ["height", "width", "channels"]}
            for key in ("observation.images.front", "observation.images.side")
        },
    }
    dataset = LeRobotDataset.create(
        "legged-lab/video",
        root=root,
        fps=10,
        robot_type="test",
        features=features,
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    for episode in range(2):
        for frame in range(4):
            dataset.add_frame(
                {
                    "motion.state": np.array([episode * 10 + frame], dtype=np.float32),
                    "observation.images.front": np.full((16, 16, 3), 30 + episode * 80 + frame * 10, dtype=np.uint8),
                    "observation.images.side": np.full((16, 16, 3), 200 - frame * 10, dtype=np.uint8),
                    "task": "move",
                }
            )
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    return root


def test_video_projection_keeps_numeric_requests_out_of_decoder(video_root, monkeypatch):
    import legged_lab.motion_lib.runtime.library as module

    calls = []
    original = module.decode_video_frames

    def decode(path, times, *args, **kwargs):
        calls.append((str(path), times))
        return original(path, times, *args, **kwargs)

    monkeypatch.setattr(module, "decode_video_frames", decode)
    library = MotionLibrary({"video": LeRobotSourceCfg("legged-lab/video", str(video_root))})
    try:
        numeric = library.read_windows("video", [1, 0], [0.1, 0.2], MotionReadCfg({"motion.state": (0.0,)}))
        assert calls == []
        assert numeric["motion.state"].flatten().tolist() == [11, 2]
        key = "observation.images.front"
        batch = library.read_windows("video", [1, 0], [0.1, 0.0], MotionReadCfg({key: (0.0,), "motion.state": (0.0,)}))
        assert batch[key].shape == (2, 1, 3, 16, 16)
        assert batch[key].dtype == torch.uint8
        assert all("front" in path for path, _ in calls)
    finally:
        library.close()
