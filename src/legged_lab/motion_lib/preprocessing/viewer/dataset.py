"""LeRobot motion datasets used by the interactive motion viewer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from legged_lab.paths import DATASETS_DIR

from ..motion import MotionEpisode, RobotSpec, get_robot_spec

_LOCAL_REPO_ID = "legged-lab/local-motion"

_MOTION_ID = "motion.id"
_ROOT_POSITION = "motion.root_link_position_w"
_ROOT_QUATERNION = "motion.root_link_quaternion_w"
_JOINT_POSITION = "motion.joint_position"
_BODY_POSITION = "motion.body_link_position_w"
_BODY_QUATERNION = "motion.body_link_quaternion_w"
_TIMESTAMP = "timestamp"
_FRAME_INDEX = "frame_index"
_INDEX = "index"


@dataclass(frozen=True)
class ViewerMotion:
    """One canonical motion episode exposed to the viewer."""

    id: str
    fps: float
    joint_names: tuple[str, ...]
    root_link_position_w: np.ndarray
    root_link_quaternion_w: np.ndarray
    joint_position: np.ndarray
    body_names: tuple[str, ...] = ()
    body_position_w: np.ndarray | None = None
    body_quaternion_w: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return self.root_link_position_w.shape[0]

    @property
    def duration_s(self) -> float:
        return (self.num_frames - 1) / float(self.fps)

    @classmethod
    def from_motion(cls, motion: MotionEpisode) -> Self:
        """Adapt a canonical source motion for the viewer."""
        return cls(
            id=motion.id,
            fps=float(motion.fps),
            joint_names=motion.joint_names,
            root_link_position_w=motion.root_link_position_w,
            root_link_quaternion_w=motion.root_link_quaternion_w,
            joint_position=motion.joint_position,
        )


@dataclass(frozen=True)
class _Episode:
    index: int
    length: int
    start: int
    stop: int


class LeRobotViewerDataset:
    """List local LeRobot episodes and load their saved robot/body poses on demand."""

    def __init__(self, root: str | Path, *, repo_id: str = _LOCAL_REPO_ID):
        root_path = Path(root).expanduser()
        if not root_path.is_absolute():
            root_path = DATASETS_DIR / root_path
        self._repo_id = repo_id
        self._root = root_path.resolve()
        info_path = self._root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"LeRobot metadata is missing: {info_path}")

        from lerobot.datasets import LeRobotDatasetMetadata

        self._metadata = LeRobotDatasetMetadata(repo_id, root=self._root)
        self._robot = get_robot_spec(self._metadata.robot_type)
        self._fps = float(self._metadata.fps)
        self._features = self._metadata.features
        self._body_names = self._validate_features()
        self._episodes = self._load_episodes()
        self._motion_ids = self._read_motion_ids()
        self._episode_by_id = dict(zip(self._motion_ids, self._episodes, strict=True))

    @property
    def robot(self) -> RobotSpec:
        return self._robot

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def motion_ids(self) -> tuple[str, ...]:
        """Stable motion IDs in episode order."""
        return self._motion_ids

    def __len__(self) -> int:
        return len(self._episodes)

    def load_motion(self, motion_id: str) -> ViewerMotion:
        """Read one episode and validate its temporal alignment."""
        episode = self._episode_by_id[motion_id]
        from lerobot.datasets import LeRobotDataset

        dataset = LeRobotDataset(
            self._repo_id,
            root=self._root,
            episodes=[episode.index],
            download_videos=False,
            video_backend="pyav",
            encoder_threads=2,
        )
        if len(dataset) != episode.length:
            raise ValueError(f"episode {episode.index} length disagrees with metadata")
        rows = dataset.hf_dataset.with_format("numpy")[:]
        del dataset

        frame_index = np.asarray(rows[_FRAME_INDEX], dtype=np.int64)
        expected_frames = np.arange(episode.length, dtype=np.int64)
        if not np.array_equal(frame_index, expected_frames):
            raise ValueError(f"episode {episode.index} frame_index is not contiguous")
        timestamps = np.asarray(rows[_TIMESTAMP], dtype=np.float64)
        if not np.allclose(timestamps, frame_index / self._fps, atol=1.0e-4, rtol=0.0):
            raise ValueError(f"episode {episode.index} timestamps disagree with metadata FPS")
        if tuple(rows[_MOTION_ID]) != (motion_id,) * episode.length:
            raise ValueError(f"episode {episode.index} contains inconsistent motion.id values")

        root_position = _array(rows[_ROOT_POSITION], np.float32, (episode.length, 3))
        root_quaternion = _array(rows[_ROOT_QUATERNION], np.float32, (episode.length, 4))
        joints = _array(rows[_JOINT_POSITION], np.float32, (episode.length, len(self.robot.joint_names)))
        _validate_quaternions(root_quaternion, "root_link_quaternion_w")

        body_position = body_quaternion = None
        if self._body_names:
            body_position = _array(rows[_BODY_POSITION], np.float32, (episode.length, len(self._body_names), 3))
            body_quaternion = _array(rows[_BODY_QUATERNION], np.float32, (episode.length, len(self._body_names), 4))
            _validate_quaternions(body_quaternion, "body_quaternion_w")
        return ViewerMotion(
            id=motion_id,
            fps=self._fps,
            joint_names=self.robot.joint_names,
            root_link_position_w=root_position,
            root_link_quaternion_w=root_quaternion,
            joint_position=joints,
            body_names=self._body_names,
            body_position_w=body_position,
            body_quaternion_w=body_quaternion,
        )

    def _validate_features(self) -> tuple[str, ...]:
        required = (_MOTION_ID, _ROOT_POSITION, _ROOT_QUATERNION, _JOINT_POSITION, _TIMESTAMP, _FRAME_INDEX)
        missing = [key for key in required if key not in self._features]
        if missing:
            raise ValueError(f"LeRobot viewer dataset is missing required features: {missing}")
        _feature(self._features[_MOTION_ID], (1,), "string", _MOTION_ID)
        _feature(self._features[_ROOT_POSITION], (3,), "float32", _ROOT_POSITION, ("x", "y", "z"))
        _feature(self._features[_ROOT_QUATERNION], (4,), "float32", _ROOT_QUATERNION, ("x", "y", "z", "w"))
        joint_names = tuple(self._features[_JOINT_POSITION]["names"])
        if joint_names != self._robot.joint_names:
            raise ValueError(f"{_JOINT_POSITION} names do not match robot {self._robot.name!r}")
        _feature(self._features[_JOINT_POSITION], (len(joint_names),), "float32", _JOINT_POSITION, joint_names)
        _feature(self._features[_TIMESTAMP], (1,), "float32", _TIMESTAMP)
        _feature(self._features[_FRAME_INDEX], (1,), "int64", _FRAME_INDEX)

        has_position = _BODY_POSITION in self._features
        has_quaternion = _BODY_QUATERNION in self._features
        if has_position != has_quaternion:
            raise ValueError("body position and quaternion features must be provided together")
        if not has_position:
            if any(key.startswith("motion.body_") for key in self._features):
                raise ValueError("body features are incomplete")
            return ()
        body_names = _body_names(self._features[_BODY_POSITION], _BODY_POSITION)
        if not body_names or len(set(body_names)) != len(body_names) or set(body_names) - set(self._robot.body_names):
            raise ValueError(f"body names must be a unique subset of robot {self._robot.name!r}")
        if _body_names(self._features[_BODY_QUATERNION], _BODY_QUATERNION) != body_names:
            raise ValueError("body position and quaternion features must use the same body order")
        _feature(
            self._features[_BODY_POSITION],
            (len(body_names), 3),
            "float32",
            _BODY_POSITION,
            {"body": body_names, "component": ("x", "y", "z")},
        )
        _feature(
            self._features[_BODY_QUATERNION],
            (len(body_names), 4),
            "float32",
            _BODY_QUATERNION,
            {"body": body_names, "component": ("x", "y", "z", "w")},
        )
        return body_names

    def _load_episodes(self) -> tuple[_Episode, ...]:
        episodes = self._metadata.episodes
        if episodes is None or not len(episodes):
            raise ValueError("LeRobot viewer dataset must contain at least one episode")
        columns = ("episode_index", "length", "dataset_from_index", "dataset_to_index")
        table = episodes.select_columns(columns).with_format("numpy")[:]
        result = tuple(
            _Episode(int(index), int(length), int(start), int(stop))
            for index, length, start, stop in zip(
                table["episode_index"],
                table["length"],
                table["dataset_from_index"],
                table["dataset_to_index"],
                strict=True,
            )
        )
        if any(item.length <= 1 or item.stop - item.start != item.length for item in result):
            raise ValueError("LeRobot episode lengths and frame boundaries are inconsistent")
        return result

    def _read_motion_ids(self) -> tuple[str, ...]:
        import pyarrow.parquet as parquet

        ids = []
        for episode in self._episodes:
            path = self._metadata.root / self._metadata.get_data_file_path(episode.index)
            parquet_file = parquet.ParquetFile(path)
            value = None
            for group in range(parquet_file.num_row_groups):
                table = parquet_file.read_row_group(group, columns=[_INDEX, _MOTION_ID])
                indices = table.column(_INDEX).to_numpy(zero_copy_only=False)
                matches = np.flatnonzero(indices == episode.start)
                if matches.size:
                    value = table.column(_MOTION_ID)[int(matches[0])].as_py()
                    break
            if not isinstance(value, str) or not value:
                raise ValueError(f"episode {episode.index} has an invalid motion.id")
            ids.append(value)
        if len(set(ids)) != len(ids):
            raise ValueError(f"motion.id values must be unique per episode, got {ids}")
        return tuple(ids)


def _feature(feature: Mapping[str, Any], shape: tuple[int, ...], dtype: str, key: str, names: object = None) -> None:
    if feature["dtype"] != dtype or tuple(feature["shape"]) != shape:
        raise ValueError(f"feature {key!r} has incompatible dtype or shape")
    if names is not None:
        expected = {name: list(values) for name, values in names.items()} if isinstance(names, Mapping) else list(names)
        if feature.get("names") != expected:
            raise ValueError(f"feature {key!r} has incompatible semantic names")


def _body_names(feature: Mapping[str, Any], key: str) -> tuple[str, ...]:
    names = feature.get("names")
    if not isinstance(names, Mapping) or "body" not in names or "component" not in names:
        raise ValueError(f"feature {key!r} must declare body and component names")
    return tuple(names["body"])


def _array(values: Any, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"LeRobot frame data has invalid shape or non-finite values: expected {shape}")
    return array


def _validate_quaternions(values: np.ndarray, name: str) -> None:
    if not np.allclose(np.linalg.norm(values, axis=-1), 1.0, atol=1.0e-5):
        raise ValueError(f"{name} must contain unit XYZW quaternions")
