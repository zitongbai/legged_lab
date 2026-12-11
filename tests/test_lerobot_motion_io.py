"""Tests for canonical motion export to LeRobot."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import legged_lab.motion_lib.preprocessing.lerobot as lerobot_io
from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, FeetMeasurements, MotionEpisode


def _make_motion(motion_id: str = "walk", fps: float = 30.0) -> MotionEpisode:
    num_frames = 2
    zeros_3 = np.zeros((num_frames, 3), dtype=np.float32)
    root_quaternion = np.zeros((num_frames, 4), dtype=np.float32)
    root_quaternion[:, 3] = 1.0
    joints = np.zeros((num_frames, len(G1_ROBOT_SPEC.joint_names)), dtype=np.float32)
    return MotionEpisode(
        id=motion_id,
        fps=fps,
        joint_names=G1_ROBOT_SPEC.joint_names,
        root_link_position_w=zeros_3.copy(),
        root_link_quaternion_w=root_quaternion,
        root_link_linear_velocity_w=zeros_3.copy(),
        root_link_angular_velocity_w=zeros_3.copy(),
        joint_position=joints.copy(),
        joint_velocity=joints.copy(),
    )


class _FakeLeRobotDataset:
    created_kwargs = None
    last_instance = None

    @classmethod
    def create(cls, **kwargs):
        cls.created_kwargs = kwargs
        cls.last_instance = cls()
        return cls.last_instance

    def __init__(self):
        self.episodes = []
        self.finalized = False

    @property
    def num_episodes(self):
        return len(self.episodes)

    def save_episode(self, episode_data):
        self.episodes.append(episode_data)

    def finalize(self):
        self.finalized = True


def test_motion_features_preserve_semantic_names() -> None:
    features = lerobot_io.motion_features(G1_ROBOT_SPEC)

    assert features[lerobot_io.MOTION_ID]["dtype"] == "string"
    assert features[lerobot_io.ROOT_LINK_QUATERNION_W]["names"] == ["x", "y", "z", "w"]
    assert features[lerobot_io.JOINT_POSITION]["shape"] == (len(G1_ROBOT_SPEC.joint_names),)
    assert features[lerobot_io.JOINT_POSITION]["names"] == list(G1_ROBOT_SPEC.joint_names)


def test_writer_emits_one_lerobot_episode_buffer_per_motion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda: _FakeLeRobotDataset)
    motion = _make_motion()

    writer = lerobot_io.LeRobotMotionWriter(
        repo_id="test/motions",
        root=tmp_path / "dataset",
        robot=G1_ROBOT_SPEC,
        fps=30.0,
    )
    writer.add_episode(motion)
    writer.finalize()

    dataset = _FakeLeRobotDataset.last_instance
    assert dataset is not None
    assert _FakeLeRobotDataset.created_kwargs["use_videos"] is False
    assert len(dataset.episodes) == 1
    assert dataset.finalized
    episode = dataset.episodes[0]
    assert episode["size"] == motion.num_frames
    assert episode[lerobot_io.MOTION_ID] == ["walk", "walk"]
    assert episode["task"] == ["motion", "motion"]
    np.testing.assert_array_equal(episode[lerobot_io.JOINT_POSITION], motion.joint_position)


def test_writer_preserves_pre_action_foot_measurements(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda: _FakeLeRobotDataset)
    motion = replace(
        _make_motion(),
        feet_measurements=FeetMeasurements(
            center_position_w=np.arange(12, dtype=np.float32).reshape(2, 2, 3),
            normal_force_w=np.arange(12, dtype=np.float32).reshape(2, 2, 3) + 100.0,
            foot_names=("left_foot", "right_foot"),
            center_offsets_b=np.zeros((2, 3), dtype=np.float32),
            metadata={"timing": "before_action", "state_time_offset_s": 0.0},
        ),
    )
    with lerobot_io.LeRobotMotionWriter(
        repo_id="test/feet", root=tmp_path / "dataset", robot=G1_ROBOT_SPEC, fps=30, example=motion
    ) as writer:
        writer.add_episode(motion)

    features = _FakeLeRobotDataset.created_kwargs["features"]
    for key, units in (
        (lerobot_io.FEET_CENTER_POSITION_W, "m"),
        (lerobot_io.FEET_NORMAL_FORCE_W, "N"),
    ):
        assert features[key]["shape"] == (2, 3)
        assert features[key]["names"]["foot"] == ["left_foot", "right_foot"]
        assert features[key]["info"]["timing"] == "before_action"
        assert features[key]["info"]["state_time_offset_s"] == 0.0
        assert features[key]["info"]["units"] == units
    episode = _FakeLeRobotDataset.last_instance.episodes[0]
    np.testing.assert_array_equal(
        episode[lerobot_io.FEET_CENTER_POSITION_W], motion.feet_measurements.center_position_w
    )
    np.testing.assert_array_equal(episode[lerobot_io.FEET_NORMAL_FORCE_W], motion.feet_measurements.normal_force_w)


@pytest.mark.parametrize("fps", [60.0, 29.99999])
def test_writer_rejects_mixed_fps(tmp_path: Path, monkeypatch, fps: float) -> None:
    monkeypatch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda: _FakeLeRobotDataset)
    writer = lerobot_io.LeRobotMotionWriter(
        repo_id="test/motions",
        root=tmp_path / "dataset",
        robot=G1_ROBOT_SPEC,
        fps=30.0,
    )

    with pytest.raises(ValueError, match="must share FPS"):
        writer.add_episode(_make_motion(fps=fps))


@pytest.mark.parametrize("fps", [29.97, 59.99999])
def test_writer_requires_integer_dataset_fps(tmp_path: Path, monkeypatch, fps: float) -> None:
    monkeypatch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda: _FakeLeRobotDataset)

    with pytest.raises(ValueError, match="integer dataset FPS"):
        lerobot_io.LeRobotMotionWriter(
            repo_id="test/motions",
            root=tmp_path / "dataset",
            robot=G1_ROBOT_SPEC,
            fps=fps,
        )


def test_writer_rejects_mixed_optional_features(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda: _FakeLeRobotDataset)
    motion = replace(_make_motion(), action=np.zeros((2, 29), np.float32))
    with lerobot_io.LeRobotMotionWriter(
        repo_id="test/controls", root=tmp_path / "dataset", robot=G1_ROBOT_SPEC, fps=30, example=motion
    ) as writer:
        writer.add_episode(motion)
        with pytest.raises(ValueError, match="share feature"):
            writer.add_episode(_make_motion("no_controls"))


@pytest.mark.parametrize("rollover", [False, True])
@pytest.mark.parametrize("with_controls", [False, True])
def test_numeric_fast_path_matches_upstream(tmp_path: Path, monkeypatch, rollover: bool, with_controls: bool) -> None:
    import json

    pytest.importorskip("lerobot.datasets")
    import pyarrow.parquet as pq
    from lerobot.datasets import LeRobotDataset, dataset_writer

    optimized_cls = lerobot_io._get_lerobot_dataset_class()
    motion = _make_motion()
    if with_controls:
        motion = replace(
            motion,
            action=np.arange(2 * 29, dtype=np.float32).reshape(2, 29),
            command_velocity=np.ones((2, 3), np.float32),
        )

    def reject_embedding(*args, **kwargs):
        raise AssertionError("numeric Parquet must not invoke image embedding")

    for name, dataset_cls in (("original", LeRobotDataset), ("optimized", optimized_cls)):
        with monkeypatch.context() as patch:
            patch.setattr(lerobot_io, "_get_lerobot_dataset_class", lambda dataset_cls=dataset_cls: dataset_cls)
            if name == "optimized":
                patch.setattr(dataset_writer, "embed_images", reject_embedding)
            with lerobot_io.LeRobotMotionWriter(
                repo_id="test/parity", root=tmp_path / name, robot=G1_ROBOT_SPEC, fps=30, example=motion
            ) as writer:
                if rollover:
                    writer._dataset.meta.info.data_files_size_in_mb = 0.000001
                    writer._dataset.meta.info.chunks_size = 1
                writer.add_episode(motion)
                writer.add_episode(replace(motion, id="second", joint_position=motion.joint_position + 1))

    original = tmp_path / "original"
    optimized = tmp_path / "optimized"
    for pattern in ("*.parquet", "*.json", "*.jsonl"):
        paths = sorted(path.relative_to(original) for path in original.rglob(pattern))
        assert paths == sorted(path.relative_to(optimized) for path in optimized.rglob(pattern))
        for path in paths:
            if path.suffix == ".parquet":
                left, right = pq.read_table(original / path), pq.read_table(optimized / path)
                assert left.schema.equals(right.schema)
                assert left.equals(right)
            elif path.suffix == ".json":
                assert json.loads((original / path).read_text()) == json.loads((optimized / path).read_text())
            else:
                assert (original / path).read_text() == (optimized / path).read_text()
    features = json.loads((optimized / "meta/info.json").read_text())["features"]
    assert features[lerobot_io.ROOT_LINK_ANGULAR_VELOCITY_W]["info"] == {
        "units": "rad/s",
        "frame": "world",
        "rigid_body": "root_link",
    }
    assert features[lerobot_io.ROOT_LINK_LINEAR_VELOCITY_W]["info"]["reference_point"] == "root_link_origin"
    data_files = list((optimized / "data").rglob("*.parquet"))
    assert len(data_files) == (2 if rollover else 1)


def test_image_schema_keeps_upstream_embedding(tmp_path: Path) -> None:
    pytest.importorskip("lerobot.datasets")
    from lerobot.datasets.dataset_writer import DatasetWriter

    dataset_cls = lerobot_io._get_lerobot_dataset_class()
    root = tmp_path / "images"
    dataset = dataset_cls.create(
        repo_id="test/images",
        root=root,
        fps=30,
        features={"observation.image": {"dtype": "image", "shape": (3, 16, 16), "names": ["c", "h", "w"]}},
        use_videos=False,
    )
    assert dataset.writer._save_episode_data.__func__ is DatasetWriter._save_episode_data
    pixels = np.full((16, 16, 3), 127, np.uint8)
    dataset.add_frame({"observation.image": pixels, "task": "motion"})
    dataset.save_episode()
    dataset.finalize()

    import pyarrow.parquet as pq

    table = pq.read_table(next((root / "data").rglob("*.parquet")))
    assert table["observation.image"][0].as_py()["bytes"]
