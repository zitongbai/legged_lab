"""Resample a canonical motion-only LeRobot dataset to a new frame rate."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from legged_lab.paths import DATASETS_DIR

from ..conversion import (
    angular_velocity_from_quat_difference,
    forward_difference,
    make_quaternion_continuous,
    quat_box_minus,
    quat_slerp,
)
from ..lerobot import (
    FEET_CENTER_POSITION_W,
    FEET_NORMAL_FORCE_W,
    JOINT_POSITION,
    JOINT_VELOCITY,
    MOTION_ID,
    ROOT_LINK_ANGULAR_VELOCITY_W,
    ROOT_LINK_LINEAR_VELOCITY_W,
    ROOT_LINK_POSITION_W,
    ROOT_LINK_QUATERNION_W,
    LeRobotMotionWriter,
    motion_features,
)
from ..motion import G1_ROBOT_SPEC, MotionEpisode, RobotSpec

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset

_LOCAL_REPO_ID = "legged-lab/local-motion"
_TASK = "motion"
_DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,)},
    "frame_index": {"dtype": "int64", "shape": (1,)},
    "episode_index": {"dtype": "int64", "shape": (1,)},
    "index": {"dtype": "int64", "shape": (1,)},
    "task_index": {"dtype": "int64", "shape": (1,)},
}


def resolve_dataset_path(value: str | Path) -> Path:
    """Resolve absolute paths directly and relative paths below ``DATASETS_DIR``."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = DATASETS_DIR / path
    return path.resolve()


def resample_motion_episode(
    motion: MotionEpisode,
    target_fps: int,
    robot: RobotSpec,
    *,
    velocity_mode: Literal["forward", "central"] = "forward",
) -> MotionEpisode:
    """Resample link poses and recompute link and joint velocities on the new time grid."""
    if not isinstance(motion, MotionEpisode):
        raise TypeError(f"motion must be MotionEpisode, got {type(motion).__name__}")
    if not isinstance(robot, RobotSpec) or motion.joint_names != robot.joint_names:
        raise ValueError("Resampling requires a RobotSpec matching the motion joint order")
    if motion.feet_measurements is not None:
        raise ValueError("Resampling foot measurements is unsupported; regenerate them at the target FPS")
    source_fps = _integer_fps(motion.fps, "motion.fps")
    target_fps = _integer_fps(target_fps, "target_fps")

    last_target_index = ((motion.num_frames - 1) * target_fps) // source_fps
    num_target_frames = last_target_index + 1
    if num_target_frames < 2:
        raise ValueError(f"motion {motion.id!r} is too short to produce two frames at {target_fps} FPS")

    target_indices = np.arange(num_target_frames, dtype=np.int64)
    source_coordinates = target_indices.astype(np.float64) * source_fps / target_fps
    left = np.floor(source_coordinates).astype(np.int64)
    right = np.minimum(left + 1, motion.num_frames - 1)
    fraction = np.asarray(source_coordinates - left, dtype=np.float32)

    root_position = _linear_interpolate(motion.root_link_position_w, left, right, fraction)
    joint_position = _linear_interpolate(motion.joint_position, left, right, fraction)
    root_quaternion = quat_slerp(
        motion.root_link_quaternion_w[left],
        motion.root_link_quaternion_w[right],
        fraction,
    )
    root_quaternion = np.ascontiguousarray(make_quaternion_continuous(root_quaternion), dtype=np.float32)

    dt = 1.0 / target_fps
    if velocity_mode == "central":
        if num_target_frames < 3:
            raise ValueError(
                f"Central differences for angular velocity require three target frames in motion {motion.id!r}"
            )
        link_velocity = np.gradient(root_position, dt, axis=0)
        joint_velocity = np.gradient(joint_position, dt, axis=0)
        # The official SO(3) derivative uses world axes and repeats the nearest interior rate at each end.
        interior = quat_box_minus(root_quaternion[2:], root_quaternion[:-2]) / (2 * dt)
        angular_velocity = np.concatenate((interior[:1], interior, interior[-1:]))
    elif velocity_mode == "forward":
        angular_velocity = angular_velocity_from_quat_difference(root_quaternion, dt)
        link_velocity = forward_difference(root_position, dt)
        joint_velocity = forward_difference(joint_position, dt)
    else:
        raise ValueError(f"Unknown velocity mode: {velocity_mode!r}")
    return MotionEpisode(
        id=motion.id,
        fps=float(target_fps),
        joint_names=motion.joint_names,
        root_link_position_w=root_position,
        root_link_quaternion_w=root_quaternion,
        root_link_linear_velocity_w=link_velocity,
        root_link_angular_velocity_w=np.ascontiguousarray(angular_velocity, dtype=np.float32),
        joint_position=joint_position,
        joint_velocity=np.ascontiguousarray(joint_velocity, dtype=np.float32),
    )


def resample_dataset(
    input_root: str | Path,
    output_root: str | Path,
    target_fps: int,
    *,
    velocity_mode: Literal["forward", "central"] = "forward",
) -> Path:
    """Rewrite a canonical G1 LeRobot dataset at ``target_fps``."""
    input_path = resolve_dataset_path(input_root)
    output_path = resolve_dataset_path(output_root)
    target_fps = _integer_fps(target_fps, "target_fps")
    _validate_paths(input_path, output_path)

    dataset_cls = _get_lerobot_dataset_class()
    source: LeRobotDataset = dataset_cls(
        repo_id=_LOCAL_REPO_ID,
        root=input_path,
        download_videos=False,
        video_backend="pyav",
    )
    robot = _validate_source_dataset(source)

    with LeRobotMotionWriter(
        repo_id=_LOCAL_REPO_ID,
        root=output_path,
        robot=robot,
        fps=target_fps,
        task=_TASK,
    ) as writer:
        for motion in _iter_motion_episodes(source, robot):
            writer.add_episode(resample_motion_episode(motion, target_fps, robot, velocity_mode=velocity_mode))

    _validate_output_dataset(
        dataset_cls=dataset_cls,
        root=output_path,
        target_fps=target_fps,
        expected_episodes=source.num_episodes,
    )
    return output_path


def _linear_interpolate(
    values: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    fraction: np.ndarray,
) -> np.ndarray:
    alpha = fraction[:, None]
    result = (1.0 - alpha) * values[left] + alpha * values[right]
    return np.ascontiguousarray(result, dtype=np.float32)


def _integer_fps(value: float, field_name: str) -> int:
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    integer = int(round(float(value)))
    if not np.isclose(float(value), integer, atol=1.0e-6):
        raise ValueError(f"{field_name} must be a positive integer, got {value}")
    return integer


def _validate_paths(input_path: Path, output_path: Path) -> None:
    if not input_path.is_dir():
        raise ValueError(f"input dataset directory does not exist: {input_path}")
    if output_path.exists():
        raise ValueError(f"output path already exists: {output_path}")
    if input_path == output_path:
        raise ValueError("input and output paths must be different")


def _validate_source_dataset(dataset: LeRobotDataset) -> RobotSpec:
    robot_type = dataset.meta.info.robot_type
    if robot_type != G1_ROBOT_SPEC.name:
        raise ValueError(f"resample currently supports robot_type={G1_ROBOT_SPEC.name!r}, got {robot_type!r}")
    if dataset.num_episodes == 0:
        raise ValueError("input dataset must contain at least one episode")
    _integer_fps(dataset.fps, "dataset fps")

    expected = {**motion_features(G1_ROBOT_SPEC), **_DEFAULT_FEATURES}
    actual = dataset.features
    if {FEET_CENTER_POSITION_W, FEET_NORMAL_FORCE_W}.intersection(actual):
        raise ValueError("Resampling datasets with foot measurements is unsupported")
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"input feature schema is not canonical motion-only; missing={missing}, extra={extra}")
    for name, expected_feature in expected.items():
        actual_feature = actual[name]
        if actual_feature["dtype"] != expected_feature["dtype"]:
            raise ValueError(
                f"feature {name!r} has dtype {actual_feature['dtype']!r}, expected {expected_feature['dtype']!r}"
            )
        if tuple(actual_feature["shape"]) != tuple(expected_feature["shape"]):
            raise ValueError(
                f"feature {name!r} has shape {actual_feature['shape']!r}, expected {expected_feature['shape']!r}"
            )
        if "names" in expected_feature and actual_feature.get("names") != expected_feature.get("names"):
            raise ValueError(f"feature {name!r} has incompatible semantic names")

    tasks = dataset.meta.tasks
    if tasks is None:
        task_names: set[str] = set()
    elif "task" in tasks.columns:
        task_names = set(tasks["task"].tolist())
    else:
        task_names = set(tasks.index.tolist())
    if task_names != {_TASK}:
        raise ValueError(f"input dataset must use only the {_TASK!r} task")
    return G1_ROBOT_SPEC


def _iter_motion_episodes(dataset: LeRobotDataset, robot: RobotSpec) -> Iterator[MotionEpisode]:
    episodes = dataset.meta.episodes
    if episodes is None:
        raise ValueError("input dataset has no episode metadata")
    frames = dataset.hf_dataset
    for episode in episodes:
        start = int(episode["dataset_from_index"])
        stop = int(episode["dataset_to_index"])
        data = frames[start:stop]
        motion_ids = data[MOTION_ID]
        if not motion_ids or len(set(motion_ids)) != 1:
            raise ValueError(f"episode {episode['episode_index']} must contain exactly one motion.id")
        yield MotionEpisode(
            id=motion_ids[0],
            fps=float(dataset.fps),
            joint_names=robot.joint_names,
            root_link_position_w=_float32_array(data, ROOT_LINK_POSITION_W),
            root_link_quaternion_w=_float32_array(data, ROOT_LINK_QUATERNION_W),
            root_link_linear_velocity_w=_float32_array(data, ROOT_LINK_LINEAR_VELOCITY_W),
            root_link_angular_velocity_w=_float32_array(data, ROOT_LINK_ANGULAR_VELOCITY_W),
            joint_position=_float32_array(data, JOINT_POSITION),
            joint_velocity=_float32_array(data, JOINT_VELOCITY),
        )


def _float32_array(data: dict[str, Any], key: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(data[key]), dtype=np.float32)


def _validate_output_dataset(
    *,
    dataset_cls: type[LeRobotDataset],
    root: Path,
    target_fps: int,
    expected_episodes: int,
) -> None:
    output = dataset_cls(
        repo_id=_LOCAL_REPO_ID,
        root=root,
        download_videos=False,
        video_backend="pyav",
    )
    _validate_source_dataset(output)
    if output.fps != target_fps:
        raise RuntimeError(f"output dataset has FPS {output.fps}, expected {target_fps}")
    if output.num_episodes != expected_episodes:
        raise RuntimeError(f"output dataset has {output.num_episodes} episodes, expected {expected_episodes}")
    if output.num_frames <= 0:
        raise RuntimeError("output dataset contains no frames")


def _get_lerobot_dataset_class():
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as error:
        raise ImportError(
            "Resampling requires the 'lerobot[dataset]' dependency. "
            "Install Legged Lab with its motion-data dependencies first."
        ) from error
    return LeRobotDataset
