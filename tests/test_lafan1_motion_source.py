"""Tests for the LAFAN1 source adapter."""

from pathlib import Path

import numpy as np
import pytest

from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC
from legged_lab.motion_lib.preprocessing.sources import lafan1 as lafan1_module
from legged_lab.motion_lib.preprocessing.sources import load_motion_source
from legged_lab.motion_lib.preprocessing.sources.lafan1 import Lafan1DatasetConfig, Lafan1MotionSource


def _write_motion(path: Path, source_joint_names: tuple[str, ...]) -> None:
    root_position = np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.8]], dtype=np.float32)
    root_quaternion = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], dtype=np.float32)
    joint_position = np.stack(
        (
            np.arange(len(source_joint_names), dtype=np.float32),
            np.arange(len(source_joint_names), dtype=np.float32) + 0.5,
        )
    )
    values = np.concatenate((root_position, root_quaternion, joint_position), axis=1)
    np.savetxt(path, values, delimiter=",")


def test_load_lafan1_motion(tmp_path: Path, monkeypatch) -> None:
    source_joint_names = tuple(reversed(G1_ROBOT_SPEC.joint_names))
    motion_root = tmp_path / "g1"
    motion_root.mkdir()
    _write_motion(motion_root / "walk.csv", source_joint_names)
    config_path = tmp_path / "lafan1.yaml"
    config_path.write_text(
        "\n".join(
            (
                f"root: {tmp_path}",
                "robot: g1",
                "fps: 10.0",
                "joint_names:",
                *(f"  - {name}" for name in source_joint_names),
                "motions:",
                "  - 'g1/walk[.]csv'",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lafan1_module, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(motion_root)
    config = Lafan1DatasetConfig.from_yaml(config_path.name)
    source = load_motion_source("lafan1", config_path.name)

    motion = source[0]

    assert source.config == config
    assert motion.id == "walk"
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


def test_constructor_rejects_wrong_config_type(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="config must be Lafan1DatasetConfig"):
        Lafan1MotionSource(tmp_path)  # type: ignore[arg-type]


def test_constructor_rejects_pattern_without_csv_matches(tmp_path: Path) -> None:
    motion_root = tmp_path / "g1"
    motion_root.mkdir()
    (motion_root / "motion.txt").write_text("not a CSV", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="did not match a CSV"):
        Lafan1MotionSource.from_parameters(
            tmp_path,
            robot_name="g1",
            source_joint_names=G1_ROBOT_SPEC.joint_names,
            fps=30.0,
            motions=("g1/motion[.]txt",),
        )


def test_load_rejects_wrong_column_count(tmp_path: Path) -> None:
    motion_root = tmp_path / "g1"
    motion_root.mkdir()
    np.savetxt(motion_root / "motion.csv", np.zeros((2, 7), dtype=np.float32), delimiter=",")
    source = Lafan1MotionSource.from_parameters(
        tmp_path,
        robot_name="g1",
        source_joint_names=G1_ROBOT_SPEC.joint_names,
        fps=30.0,
        motions=("g1/motion[.]csv",),
    )

    with pytest.raises(ValueError, match="must contain 36 columns"):
        source[0]


def test_motion_patterns_expand_in_order_and_deduplicate(tmp_path: Path) -> None:
    motion_root = tmp_path / "g1"
    motion_root.mkdir()
    _write_motion(motion_root / "run.csv", G1_ROBOT_SPEC.joint_names)
    _write_motion(motion_root / "walk.csv", G1_ROBOT_SPEC.joint_names)
    source = Lafan1MotionSource.from_parameters(
        tmp_path,
        robot_name="g1",
        source_joint_names=G1_ROBOT_SPEC.joint_names,
        fps=30.0,
        motions=("g1/walk[.]csv", "g1/.*[.]csv"),
    )

    motions = tuple(source)

    assert source.motion_ids == ("walk", "run")
    assert tuple(motion.id for motion in motions) == ("walk", "run")


def test_constructor_rejects_invalid_motion_pattern(tmp_path: Path) -> None:
    motion_root = tmp_path / "g1"
    motion_root.mkdir()

    with pytest.raises(ValueError, match="invalid LAFAN1 motion regular expression"):
        Lafan1MotionSource.from_parameters(
            tmp_path,
            robot_name="g1",
            source_joint_names=G1_ROBOT_SPEC.joint_names,
            fps=30.0,
            motions=("[",),
        )
