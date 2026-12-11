"""Tests for the configured robot motion viewer's pure helpers."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, MotionEpisode
from legged_lab.motion_lib.preprocessing.sources import load_motion_source
from legged_lab.motion_lib.preprocessing.viewer.app import _ViewerSession, filter_motion_ids
from legged_lab.motion_lib.preprocessing.viewer.dataset import LeRobotViewerDataset, ViewerMotion
from legged_lab.motion_lib.preprocessing.viewer.player import (
    joint_order_indices,
    quaternion_xyzw_to_wxyz,
    resolve_robot_urdf_path,
)


def _write_viewer_dataset(root: Path, *, body: bool = True, timestamp_offset: float = 0.0) -> Path:
    lerobot = pytest.importorskip("lerobot.datasets")
    body_names = ("torso_link", "pelvis")
    features = {
        "motion.id": {"dtype": "string", "shape": (1,), "names": None},
        "motion.root_link_position_w": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "motion.root_link_quaternion_w": {
            "dtype": "float32",
            "shape": (4,),
            "names": ["x", "y", "z", "w"],
        },
        "motion.joint_position": {
            "dtype": "float32",
            "shape": (len(G1_ROBOT_SPEC.joint_names),),
            "names": list(G1_ROBOT_SPEC.joint_names),
        },
    }
    if body:
        features.update(
            {
                "motion.body_link_position_w": {
                    "dtype": "float32",
                    "shape": (len(body_names), 3),
                    "names": {"body": list(body_names), "component": ["x", "y", "z"]},
                },
                "motion.body_link_quaternion_w": {
                    "dtype": "float32",
                    "shape": (len(body_names), 4),
                    "names": {"body": list(body_names), "component": ["x", "y", "z", "w"]},
                },
            }
        )
    dataset = lerobot.LeRobotDataset.create(
        repo_id="test/viewer",
        fps=50,
        features=features,
        root=root,
        robot_type=G1_ROBOT_SPEC.name,
        use_videos=False,
        encoder_threads=2,
    )
    try:
        for episode_index, motion_id in enumerate(("motion_a", "motion_b")):
            num_frames = 3
            positions = np.arange(num_frames * 3, dtype=np.float32).reshape(num_frames, 3)
            positions += episode_index * 10
            quaternions = np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, 1))
            joints = np.zeros((num_frames, len(G1_ROBOT_SPEC.joint_names)), dtype=np.float32)
            values = {
                "size": num_frames,
                "task": ["motion"] * num_frames,
                "timestamp": np.arange(num_frames, dtype=np.float32) / 50.0 + timestamp_offset,
                "frame_index": np.arange(num_frames, dtype=np.int64),
                "episode_index": episode_index,
                "index": [],
                "task_index": [],
                "motion.id": [motion_id] * num_frames,
                "motion.root_link_position_w": positions,
                "motion.root_link_quaternion_w": quaternions,
                "motion.joint_position": joints,
            }
            if body:
                values["motion.body_link_position_w"] = positions[:, None] + np.array(
                    [[0.5, 0, 0], [0, 0, 0]], dtype=np.float32
                )
                values["motion.body_link_quaternion_w"] = np.tile(
                    np.asarray([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32),
                    (num_frames, 1, 1),
                )
            dataset.save_episode(values)
    finally:
        dataset.finalize()
    return root


def test_load_motion_source_rejects_unknown_source_type(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported configured motion source type"):
        load_motion_source("unknown", tmp_path / "g1.yaml")


def test_filter_motion_ids_is_case_insensitive_and_preserves_order():
    motion_ids = ("Walk/Forward", "Dance/Spin", "walk/Backward")

    assert filter_motion_ids(motion_ids, " WALK ") == ("Walk/Forward", "walk/Backward")
    assert filter_motion_ids(motion_ids, "") is motion_ids


@pytest.mark.parametrize(("client_id", "expected_frames"), [(None, []), (7, [12])])
def test_frame_slider_only_seeks_for_browser_updates(monkeypatch, client_id, expected_frames):
    session = object.__new__(_ViewerSession)
    sought_frames = []
    monkeypatch.setattr(session, "_seek", sought_frames.append)
    event = SimpleNamespace(client_id=client_id, target=SimpleNamespace(value=12))

    session._on_frame_slider_update(event)

    assert sought_frames == expected_frames


def test_resolve_robot_urdf_path_supports_g1():
    path = resolve_robot_urdf_path("g1")

    assert path.name == "g1_29dof_rev_1_0.urdf"
    assert path.is_file()


def test_resolve_robot_urdf_path_rejects_unknown_robot():
    with pytest.raises(ValueError, match="No visualization URDF"):
        resolve_robot_urdf_path("unknown")


def test_joint_order_indices_reorders_by_name():
    indices = joint_order_indices(("joint_c", "joint_a", "joint_b"), ("joint_a", "joint_b", "joint_c"))

    np.testing.assert_array_equal(indices, np.asarray([1, 2, 0]))


@pytest.mark.parametrize(
    ("source_names", "target_names"),
    [
        (("joint_a",), ("joint_a", "joint_b")),
        (("joint_a", "joint_b"), ("joint_a",)),
    ],
)
def test_joint_order_indices_rejects_mismatched_names(source_names, target_names):
    with pytest.raises(ValueError, match="Motion and URDF joints do not match"):
        joint_order_indices(source_names, target_names)


def test_quaternion_xyzw_to_wxyz():
    result = quaternion_xyzw_to_wxyz(np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    np.testing.assert_array_equal(result, np.asarray([4.0, 1.0, 2.0, 3.0], dtype=np.float32))


def test_quaternion_xyzw_to_wxyz_rejects_wrong_shape():
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        quaternion_xyzw_to_wxyz(np.zeros((1, 4), dtype=np.float32))


def test_viewer_motion_from_motion_keeps_robot_fields_without_bodies():
    zeros_3 = np.zeros((2, 3), dtype=np.float32)
    quaternions = np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, 1))
    joints = np.zeros((2, len(G1_ROBOT_SPEC.joint_names)), dtype=np.float32)
    motion = MotionEpisode(
        id="source_motion",
        fps=50.0,
        joint_names=G1_ROBOT_SPEC.joint_names,
        root_link_position_w=zeros_3,
        root_link_quaternion_w=quaternions,
        root_link_linear_velocity_w=zeros_3,
        root_link_angular_velocity_w=zeros_3,
        joint_position=joints,
        joint_velocity=joints,
    )

    result = ViewerMotion.from_motion(motion)

    assert result.id == "source_motion"
    assert result.num_frames == 2
    assert result.duration_s == 1.0 / 50.0
    assert result.body_names == ()
    assert result.body_position_w is None
    assert result.body_quaternion_w is None
    np.testing.assert_array_equal(result.joint_position, joints)


def test_lerobot_viewer_dataset_loads_one_episode_and_fk_bodies(tmp_path: Path):
    root = _write_viewer_dataset(tmp_path / "with_bodies")

    dataset = LeRobotViewerDataset(root, repo_id="test/viewer")

    assert dataset.robot == G1_ROBOT_SPEC
    assert dataset.fps == 50.0
    assert dataset.motion_ids == ("motion_a", "motion_b")
    assert len(dataset) == 2
    motion = dataset.load_motion("motion_b")
    assert motion.id == "motion_b"
    assert motion.num_frames == 3
    assert motion.body_names == ("torso_link", "pelvis")
    assert motion.body_position_w is not None
    assert motion.body_quaternion_w is not None
    assert motion.body_position_w.shape == (3, 2, 3)
    assert motion.body_quaternion_w.shape == (3, 2, 4)
    np.testing.assert_array_equal(motion.root_link_position_w[0], [10, 11, 12])
    np.testing.assert_array_equal(motion.body_position_w[1], [[13.5, 14, 15], [13, 14, 15]])
    np.testing.assert_array_equal(motion.body_quaternion_w[1], [[0, 0, 1, 0], [0, 0, 0, 1]])


def test_lerobot_viewer_dataset_supports_motion_only_dataset(tmp_path: Path):
    root = _write_viewer_dataset(tmp_path / "motion_only", body=False)

    motion = LeRobotViewerDataset(root).load_motion("motion_a")

    assert motion.body_names == ()
    assert motion.body_position_w is None
    assert motion.body_quaternion_w is None


def test_lerobot_viewer_dataset_rejects_timestamp_mismatch(tmp_path: Path):
    root = _write_viewer_dataset(tmp_path / "bad_timestamps", timestamp_offset=0.01)
    dataset = LeRobotViewerDataset(root)

    with pytest.raises(ValueError, match="timestamps disagree"):
        dataset.load_motion("motion_a")


def test_lerobot_viewer_dataset_rejects_partial_body_features(tmp_path: Path):
    root = _write_viewer_dataset(tmp_path / "partial_body", body=False)
    # Rebuild metadata with one body feature removed to exercise the boundary check.
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["motion.body_link_position_w"] = {
        "dtype": "float32",
        "shape": [len(G1_ROBOT_SPEC.body_names), 3],
        "names": {"body": list(G1_ROBOT_SPEC.body_names), "component": ["x", "y", "z"]},
    }
    info_path.write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ValueError, match="body position and quaternion"):
        LeRobotViewerDataset(root)
