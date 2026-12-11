"""Tests for the MotionDecode source adapter."""

from pathlib import Path

import numpy as np
import pytest

from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC
from legged_lab.motion_lib.preprocessing.sources import load_motion_source
from legged_lab.motion_lib.preprocessing.sources import motiondecode as motiondecode_module
from legged_lab.motion_lib.preprocessing.sources.motiondecode import (
    MotionDecodeDatasetConfig,
    MotionDecodeMotionSource,
)

_ROOT_COLUMNS = (
    "root_pos_x(m)",
    "root_pos_y(m)",
    "root_pos_z(m)",
    "root_rot_w",
    "root_rot_x",
    "root_rot_y",
    "root_rot_z",
)


def _write_motion(path: Path, source_joint_names: tuple[str, ...]) -> None:
    root_position = np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.8]], dtype=np.float32)
    root_quaternion_wxyz = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    joint_position = np.stack(
        (
            np.arange(len(source_joint_names), dtype=np.float32),
            np.arange(len(source_joint_names), dtype=np.float32) + 0.5,
        )
    )
    values = np.concatenate((root_position, root_quaternion_wxyz, joint_position), axis=1)
    header = _ROOT_COLUMNS + tuple(f"dof_{name}(rad)" for name in source_joint_names)
    np.savetxt(path, values, delimiter=",", header=",".join(header), comments="")


def test_load_motiondecode_motion(tmp_path: Path, monkeypatch) -> None:
    source_joint_names = tuple(reversed(G1_ROBOT_SPEC.joint_names))
    motion_path = tmp_path / "samples" / "category" / "action" / "walk.csv"
    motion_path.parent.mkdir(parents=True)
    _write_motion(motion_path, source_joint_names)
    config_path = tmp_path / "motiondecode.yaml"
    config_path.write_text(
        "\n".join(
            (
                f"root: {tmp_path}",
                "robot: g1",
                "fps: 10.0",
                "joint_names:",
                *(f"  - {name}" for name in source_joint_names),
                "motions:",
                "  - samples/category/action/walk.csv",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(motiondecode_module, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(motion_path.parent)
    config = MotionDecodeDatasetConfig.from_yaml(config_path.name)
    source = load_motion_source("motiondecode", config_path.name)

    motion = source[0]

    assert source.config == config
    assert motion.id == "samples/category/action/walk"
    assert motion.fps == 10.0
    assert motion.joint_names == G1_ROBOT_SPEC.joint_names
    np.testing.assert_array_equal(motion.root_link_position_w[1], np.array([0.1, 0.0, 0.8], dtype=np.float32))
    np.testing.assert_array_equal(motion.root_link_quaternion_w, np.array([[0.0, 0.0, 0.0, 1.0]] * 2))
    np.testing.assert_allclose(motion.root_link_linear_velocity_w, np.array([[1.0, 0.0, 0.0]] * 2))
    np.testing.assert_array_equal(
        motion.joint_position[0],
        np.arange(len(source_joint_names) - 1, -1, -1, dtype=np.float32),
    )
    np.testing.assert_allclose(motion.joint_velocity, np.full_like(motion.joint_velocity, 5.0))


def test_motion_patterns_expand_in_order_and_deduplicate(tmp_path: Path) -> None:
    motion_root = tmp_path / "samples" / "category"
    motion_root.mkdir(parents=True)
    _write_motion(motion_root / "run.csv", G1_ROBOT_SPEC.joint_names)
    _write_motion(motion_root / "walk.csv", G1_ROBOT_SPEC.joint_names)
    source = MotionDecodeMotionSource.from_parameters(
        tmp_path,
        robot_name="g1",
        source_joint_names=G1_ROBOT_SPEC.joint_names,
        fps=120.0,
        motions=("samples/category/walk.csv", "samples/category/.*[.]csv"),
    )

    motions = tuple(source)

    assert source.motion_ids == ("samples/category/walk", "samples/category/run")
    assert tuple(motion.id for motion in motions) == source.motion_ids


def test_load_rejects_unexpected_header(tmp_path: Path) -> None:
    motion_path = tmp_path / "samples" / "category" / "motion.csv"
    motion_path.parent.mkdir(parents=True)
    motion_path.write_text("wrong,header\n0,0\n", encoding="utf-8")
    source = MotionDecodeMotionSource.from_parameters(
        tmp_path,
        robot_name="g1",
        source_joint_names=G1_ROBOT_SPEC.joint_names,
        fps=120.0,
        motions=("samples/category/motion.csv",),
    )

    with pytest.raises(ValueError, match="unexpected MotionDecode CSV header"):
        source[0]


def test_constructor_rejects_pattern_without_matches(tmp_path: Path) -> None:
    (tmp_path / "samples").mkdir()

    with pytest.raises(FileNotFoundError, match="did not match a CSV"):
        MotionDecodeMotionSource.from_parameters(
            tmp_path,
            robot_name="g1",
            source_joint_names=G1_ROBOT_SPEC.joint_names,
            fps=120.0,
            motions=("samples/missing.*[.]csv",),
        )
