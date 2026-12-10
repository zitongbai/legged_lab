"""Tests for the motion resampling preprocessing tool."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import legged_lab.motion_lib.preprocessing.transforms.resample as resample
from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, MotionEpisode


def _make_motion(num_frames: int = 4, fps: float = 30.0) -> MotionEpisode:
    time = np.arange(num_frames, dtype=np.float32) / np.float32(fps)
    root_position = np.zeros((num_frames, 3), dtype=np.float32)
    root_position[:, 0] = 2.0 * time
    angle = np.float32(np.pi) * time
    root_quaternion = np.zeros((num_frames, 4), dtype=np.float32)
    root_quaternion[:, 2] = np.sin(angle / 2.0)
    root_quaternion[:, 3] = np.cos(angle / 2.0)
    joints = np.repeat(time[:, None], len(G1_ROBOT_SPEC.joint_names), axis=1)
    zeros_3 = np.zeros((num_frames, 3), dtype=np.float32)
    zeros_joints = np.zeros_like(joints)
    return MotionEpisode(
        id="walk",
        fps=fps,
        joint_names=G1_ROBOT_SPEC.joint_names,
        root_link_position_w=root_position,
        root_link_quaternion_w=root_quaternion,
        root_link_linear_velocity_w=zeros_3.copy(),
        root_link_angular_velocity_w=zeros_3.copy(),
        joint_position=np.ascontiguousarray(joints, dtype=np.float32),
        joint_velocity=zeros_joints,
    )


def test_resample_30_to_50_uses_exact_time_grid_and_recomputes_velocity() -> None:
    result = resample.resample_motion_episode(_make_motion(num_frames=4, fps=30.0), 50, G1_ROBOT_SPEC)

    assert result.num_frames == 6
    np.testing.assert_allclose(result.root_link_position_w[:, 0], np.arange(6) * 2.0 / 50.0, atol=1.0e-7)
    np.testing.assert_allclose(result.root_link_linear_velocity_w[:, 0], 2.0, atol=1.0e-5)
    np.testing.assert_allclose(result.joint_velocity, 1.0, atol=1.0e-5)
    np.testing.assert_allclose(result.root_link_angular_velocity_w[:, 2], np.pi, atol=1.0e-4)


def test_resample_keeps_link_velocity_zero_for_pitch_rotation_at_fixed_origin() -> None:
    motion = _make_motion(num_frames=4, fps=30.0)
    angle = np.arange(4, dtype=np.float32) / 30.0
    quaternion = np.zeros((4, 4), dtype=np.float32)
    quaternion[:, 1], quaternion[:, 3] = np.sin(angle / 2), np.cos(angle / 2)
    motion = replace(motion, root_link_position_w=np.zeros((4, 3), dtype=np.float32), root_link_quaternion_w=quaternion)
    result = resample.resample_motion_episode(motion, 50, G1_ROBOT_SPEC)
    np.testing.assert_allclose(result.root_link_linear_velocity_w, 0.0, atol=2e-6)


def test_central_velocities_and_clip_endpoints() -> None:
    motion = _make_motion()
    displacement = np.array([0, 1, 4, 9], dtype=np.float32) / 30
    # World yaw composed with a fixed 90-degree roll makes world and local angular axes distinct.
    s, c = np.sin(displacement / 2), np.cos(displacement / 2)
    motion = replace(
        motion,
        root_link_position_w=np.column_stack((displacement, displacement, displacement)),
        root_link_quaternion_w=np.column_stack((c, s, s, c)) / np.sqrt(np.float32(2)),
        joint_position=np.broadcast_to(displacement[:, None], motion.joint_position.shape).copy(),
    )
    result = resample.resample_motion_episode(motion, 30, G1_ROBOT_SPEC, velocity_mode="central")
    np.testing.assert_allclose(result.root_link_linear_velocity_w[:, 0], [1, 2, 4, 5], atol=1e-5)
    np.testing.assert_allclose(result.joint_velocity[:, 0], [1, 2, 4, 5], atol=1e-5)
    expected_omega = np.zeros((4, 3))
    expected_omega[:, 2] = [2, 2, 4, 4]
    np.testing.assert_allclose(result.root_link_angular_velocity_w, expected_omega, atol=1e-5)


def test_resample_120_to_50_does_not_extrapolate() -> None:
    result = resample.resample_motion_episode(_make_motion(num_frames=13, fps=120.0), 50, G1_ROBOT_SPEC)

    assert result.num_frames == 6
    assert result.duration_s == pytest.approx(0.1)
    assert result.duration_s <= _make_motion(num_frames=13, fps=120.0).duration_s


def test_resample_treats_opposite_quaternion_signs_as_same_rotation() -> None:
    motion = _make_motion(num_frames=2, fps=30.0)
    quaternion = motion.root_link_quaternion_w.copy()
    quaternion[1] = -quaternion[0]
    motion = MotionEpisode(
        id=motion.id,
        fps=motion.fps,
        joint_names=motion.joint_names,
        root_link_position_w=motion.root_link_position_w,
        root_link_quaternion_w=quaternion,
        root_link_linear_velocity_w=motion.root_link_linear_velocity_w,
        root_link_angular_velocity_w=motion.root_link_angular_velocity_w,
        joint_position=motion.joint_position,
        joint_velocity=motion.joint_velocity,
    )

    result = resample.resample_motion_episode(motion, 60, G1_ROBOT_SPEC)

    expected = np.repeat(quaternion[0][None, :], result.num_frames, axis=0)
    np.testing.assert_allclose(result.root_link_quaternion_w, expected, atol=1.0e-6)
    np.testing.assert_allclose(result.root_link_angular_velocity_w, 0.0, atol=1.0e-6)


def test_resample_same_fps_preserves_pose_samples() -> None:
    motion = _make_motion()
    result = resample.resample_motion_episode(motion, 30, G1_ROBOT_SPEC)

    np.testing.assert_array_equal(result.root_link_position_w, motion.root_link_position_w)
    np.testing.assert_allclose(result.root_link_quaternion_w, motion.root_link_quaternion_w)
    np.testing.assert_array_equal(result.joint_position, motion.joint_position)


def test_resample_rejects_episode_too_short_at_target_fps() -> None:
    with pytest.raises(ValueError, match="too short"):
        resample.resample_motion_episode(_make_motion(num_frames=2, fps=120.0), 30, G1_ROBOT_SPEC)


def test_resolve_dataset_path_anchors_relative_paths(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(resample, "DATASETS_DIR", tmp_path)

    assert resample.resolve_dataset_path("input/data") == (tmp_path / "input/data").resolve()
    assert resample.resolve_dataset_path(tmp_path / "absolute") == (tmp_path / "absolute").resolve()


def test_dataset_paths_require_new_output(tmp_path: Path) -> None:
    input_path = tmp_path / "input"
    output_path = tmp_path / "output"
    input_path.mkdir()
    output_path.mkdir()

    with pytest.raises(ValueError, match="already exists"):
        resample._validate_paths(input_path, output_path)
