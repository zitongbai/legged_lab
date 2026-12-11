# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LeRobot v3 writer for canonical Legged Lab motion episodes."""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from itertools import chain
from pathlib import Path
from time import perf_counter
from types import MethodType
from typing import TYPE_CHECKING, Any

import numpy as np

from legged_lab.paths import DATASETS_DIR

from .conversion import canonicalize_fps
from .motion import FeetMeasurements, MotionEpisode, RobotSpec
from .sources.base import MotionSource

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_writer import DatasetWriter

logger = logging.getLogger(__name__)

MOTION_ID = "motion.id"
ROOT_LINK_POSITION_W = "motion.root_link_position_w"
ROOT_LINK_QUATERNION_W = "motion.root_link_quaternion_w"
ROOT_LINK_LINEAR_VELOCITY_W = "motion.root_link_linear_velocity_w"
ROOT_LINK_ANGULAR_VELOCITY_W = "motion.root_link_angular_velocity_w"
JOINT_POSITION = "motion.joint_position"
JOINT_VELOCITY = "motion.joint_velocity"
ACTION = "action"
COMMAND_VELOCITY = "observation.command_velocity"
FEET_CENTER_POSITION_W = "measurement.feet_center_position_w"
FEET_NORMAL_FORCE_W = "measurement.feet_normal_force_w"


def motion_features(robot: RobotSpec) -> dict[str, dict[str, Any]]:
    """Return the canonical LeRobot feature schema for one robot."""
    if not isinstance(robot, RobotSpec):
        raise TypeError(f"robot must be RobotSpec, got {type(robot).__name__}")
    joint_names = list(robot.joint_names)
    return {
        MOTION_ID: {"dtype": "string", "shape": (1,), "names": None},
        ROOT_LINK_POSITION_W: {
            "dtype": "float32",
            "shape": (3,),
            "names": ["x", "y", "z"],
            "info": {"units": "m", "frame": "world", "reference_point": "root_link_origin"},
        },
        ROOT_LINK_QUATERNION_W: {
            "dtype": "float32",
            "shape": (4,),
            "names": ["x", "y", "z", "w"],
            "info": {"frame": "world", "orientation": "root_link", "quaternion_order": "xyzw"},
        },
        ROOT_LINK_LINEAR_VELOCITY_W: {
            "dtype": "float32",
            "shape": (3,),
            "names": ["x", "y", "z"],
            "info": {"units": "m/s", "frame": "world", "reference_point": "root_link_origin"},
        },
        ROOT_LINK_ANGULAR_VELOCITY_W: {
            "dtype": "float32",
            "shape": (3,),
            "names": ["x", "y", "z"],
            "info": {"units": "rad/s", "frame": "world", "rigid_body": "root_link"},
        },
        JOINT_POSITION: {"dtype": "float32", "shape": (len(joint_names),), "names": joint_names},
        JOINT_VELOCITY: {"dtype": "float32", "shape": (len(joint_names),), "names": joint_names},
    }


class LeRobotMotionWriter:
    """Write canonical motion episodes into a LeRobot v3 dataset.

    LeRobot requires a task string on every frame. Legged Lab uses "motion"
    by default and stores stable episode identity separately in motion.id.
    An optional example declares controls and sensor features before writing;
    all subsequent episodes must match that schema and calibration.
    """

    def __init__(
        self,
        *,
        repo_id: str,
        root: str | Path,
        robot: RobotSpec,
        fps: float,
        task: str = "motion",
        example: MotionEpisode | None = None,
    ) -> None:
        if not isinstance(repo_id, str) or not repo_id:
            raise ValueError("repo_id must be a non-empty string")
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        self._robot = robot
        self._fps = _lerobot_fps(fps)
        self._task = task
        self._motion_ids: set[str] = set()
        self._finalized = False
        if example is not None:
            _validate_motion_for_dataset(example, robot, self._fps)
        self._features = _episode_features(robot, example)

        root_path = Path(root).expanduser()
        if not root_path.is_absolute():
            root_path = DATASETS_DIR / root_path
        self._root = root_path.resolve()

        dataset_cls = _get_lerobot_dataset_class()
        self._dataset: LeRobotDataset = dataset_cls.create(
            repo_id=repo_id,
            root=self._root,
            fps=self._fps,
            robot_type=robot.name,
            features=deepcopy(self._features),
            use_videos=False,
            video_backend="pyav",
        )

    @property
    def root(self) -> Path:
        return self._root

    def __enter__(self) -> LeRobotMotionWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.finalize()

    def add_episode(self, motion: MotionEpisode) -> None:
        """Append one canonical episode to the dataset."""
        if self._finalized:
            raise RuntimeError("cannot add an episode after the writer is finalized")
        _validate_motion_for_dataset(motion, self._robot, self._fps)
        if motion.id in self._motion_ids:
            raise ValueError(f"motion IDs must be unique, got {motion.id!r}")
        if _episode_features(self._robot, motion) != self._features:
            raise ValueError("all episodes must share feature shapes, control contracts and sensor calibration")

        num_frames = motion.num_frames
        columns = {
            MOTION_ID: [motion.id] * num_frames,
            ROOT_LINK_POSITION_W: motion.root_link_position_w,
            ROOT_LINK_QUATERNION_W: motion.root_link_quaternion_w,
            ROOT_LINK_LINEAR_VELOCITY_W: motion.root_link_linear_velocity_w,
            ROOT_LINK_ANGULAR_VELOCITY_W: motion.root_link_angular_velocity_w,
            JOINT_POSITION: motion.joint_position,
            JOINT_VELOCITY: motion.joint_velocity,
        }
        if motion.action is not None:
            columns[ACTION] = motion.action
        if motion.command_velocity is not None:
            columns[COMMAND_VELOCITY] = motion.command_velocity
        if motion.feet_measurements is not None:
            columns[FEET_CENTER_POSITION_W] = motion.feet_measurements.center_position_w
            columns[FEET_NORMAL_FORCE_W] = motion.feet_measurements.normal_force_w
        self._dataset.save_episode(
            {
                "size": num_frames,
                "task": [self._task] * num_frames,
                "timestamp": np.arange(num_frames, dtype=np.float32) / np.float32(self._fps),
                "frame_index": np.arange(num_frames, dtype=np.int64),
                "episode_index": self._dataset.num_episodes,
                "index": [],
                "task_index": [],
                **columns,
            }
        )
        self._motion_ids.add(motion.id)

    def finalize(self) -> None:
        """Flush LeRobot metadata and Parquet footers."""
        if self._finalized:
            return
        self._dataset.finalize()
        self._finalized = True


def write_lerobot_dataset(
    source: MotionSource,
    *,
    repo_id: str,
    root: str | Path,
    task: str = "motion",
) -> Path:
    """Convert all episodes from a MotionSource into a LeRobot dataset."""
    if not isinstance(source, MotionSource):
        raise TypeError(f"source must be MotionSource, got {type(source).__name__}")
    started = perf_counter()
    total = len(source)
    total_frames = 0
    logger.info("Converting %d motions to %s", total, root)
    logger.info("Loading first reference motion")
    motions = iter(source)
    try:
        first = next(motions)
    except StopIteration:
        raise ValueError("source must contain at least one motion") from None

    logger.info("Initializing LeRobot writer")
    with LeRobotMotionWriter(
        repo_id=repo_id,
        root=root,
        robot=source.robot,
        fps=first.fps,
        task=task,
        example=first,
    ) as writer:
        motions = chain((first,), motions)
        del first
        for index, motion in enumerate(motions, start=1):
            logger.info(
                "[%d/%d] Writing %s: %d frames",
                index,
                total,
                motion.id,
                motion.num_frames,
            )
            write_started = perf_counter()
            writer.add_episode(motion)
            total_frames += motion.num_frames
            logger.info(
                "[%d/%d] Saved %s (write %.2fs, elapsed %.2fs, %d frames total)",
                index,
                total,
                motion.id,
                perf_counter() - write_started,
                perf_counter() - started,
                total_frames,
            )
            del motion
            if index < total:
                logger.info("[%d/%d] Loading %s", index + 1, total, source.motion_ids[index])
        logger.info("Finalizing dataset metadata and Parquet files")
    logger.info("Conversion complete: %d motions, %d frames in %.2fs", total, total_frames, perf_counter() - started)
    return writer.root


def _episode_features(robot: RobotSpec, motion: MotionEpisode | None) -> dict[str, dict[str, Any]]:
    """Describe canonical fields independently of any native source format."""
    features = motion_features(robot)
    if motion is None:
        return features
    if motion.metadata:
        features[MOTION_ID]["info"] = dict(motion.metadata)
    if motion.action is not None:
        features[ACTION] = {
            "dtype": "float32",
            "shape": (len(robot.joint_names),),
            "names": list(robot.joint_names),
            "info": dict(motion.metadata.get("action", {})),
        }
    if motion.command_velocity is not None:
        features[COMMAND_VELOCITY] = {
            "dtype": "float32",
            "shape": (3,),
            "names": ["vx", "vy", "yaw_rate"],
            "info": dict(motion.metadata.get("command_velocity", {})),
        }
    if motion.feet_measurements is not None:
        features.update(_feet_measurement_features(motion.feet_measurements))
    # Fail before creating files if metadata cannot be persisted faithfully.
    json.dumps(features, allow_nan=False)
    return features


def _feet_measurement_features(measurements: FeetMeasurements) -> dict[str, dict[str, Any]]:
    """Build the LeRobot schema for paired foot measurement fields."""
    foot_names = list(measurements.foot_names) or [
        f"foot_{index}" for index in range(measurements.center_position_w.shape[1])
    ]
    info = {
        **dict(measurements.metadata),
        "timing": "before_action",
        "state_time_offset_s": 0.0,
        "foot_names": foot_names,
        "array_axes": "frame,foot,component",
        "component_names": ["x", "y", "z"],
    }
    if measurements.center_offsets_b is not None:
        info["center_offsets_b"] = measurements.center_offsets_b.tolist()
    names = {"foot": foot_names, "component": ["x", "y", "z"]}
    return {
        FEET_CENTER_POSITION_W: {
            "dtype": "float32",
            "shape": measurements.center_position_w.shape[1:],
            "names": names,
            "info": {**info, "value": "foot_center_position", "units": "m"},
        },
        FEET_NORMAL_FORCE_W: {
            "dtype": "float32",
            "shape": measurements.normal_force_w.shape[1:],
            "names": names,
            "info": {**info, "value": "foot_normal_force", "units": "N"},
        },
    }


def _save_numeric_episode_data(self: DatasetWriter, episode_buffer: dict) -> dict:
    """Save one numeric episode to a Parquet shard without image embedding."""
    import pyarrow.parquet as pq
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    from lerobot.datasets.io_utils import get_file_size_in_mb
    from lerobot.datasets.utils import update_chunk_file_indices

    import datasets

    hf_features = get_hf_features_from_features(self._meta.features)
    ep_dict = {key: episode_buffer[key] for key in hf_features}
    ep_dataset = datasets.Dataset.from_dict(ep_dict, features=hf_features, split="train")
    ep_num_frames = len(ep_dataset)

    if self._latest_episode is None:
        chunk_idx, file_idx = 0, 0
        global_frame_index = 0
        self._current_file_start_frame = 0
        if self._meta.episodes is not None and len(self._meta.episodes) > 0:
            latest_ep = self._meta.episodes[-1]
            global_frame_index = latest_ep["dataset_to_index"]
            chunk_idx = latest_ep["data/chunk_index"]
            file_idx = latest_ep["data/file_index"]
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self._meta.chunks_size)
            self._current_file_start_frame = global_frame_index
    else:
        latest_ep = self._latest_episode
        chunk_idx = latest_ep["data/chunk_index"]
        file_idx = latest_ep["data/file_index"]
        global_frame_index = latest_ep["index"][-1] + 1
        latest_path = self._root / self._meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        latest_size_in_mb = get_file_size_in_mb(latest_path)
        frames_in_current_file = global_frame_index - self._current_file_start_frame
        average_size = latest_size_in_mb / frames_in_current_file if frames_in_current_file > 0 else 0
        if latest_size_in_mb + average_size * ep_num_frames >= self._meta.data_files_size_in_mb:
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self._meta.chunks_size)
            self.close_writer()
            self._current_file_start_frame = global_frame_index

    ep_dict["data/chunk_index"] = chunk_idx
    ep_dict["data/file_index"] = file_idx
    path = self._root / self._meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = ep_dataset.with_format("arrow")[:]
    if not self._pq_writer:
        self._pq_writer = pq.ParquetWriter(path, schema=table.schema, compression="snappy", use_dictionary=True)
    self._pq_writer.write_table(table)
    metadata = {
        "data/chunk_index": chunk_idx,
        "data/file_index": file_idx,
        "dataset_from_index": global_frame_index,
        "dataset_to_index": global_frame_index + ep_num_frames,
    }
    self._latest_episode = {**ep_dict, **metadata}
    self._recorded_frames += ep_num_frames
    return metadata


def _lerobot_fps(value: float) -> int:
    canonical = canonicalize_fps(value)
    fps = int(round(canonical))
    if canonical != fps:
        raise ValueError(
            f"LeRobot datasets require one integer dataset FPS; got {value}. Resample the source before export."
        )
    return fps


def _validate_motion_for_dataset(motion: MotionEpisode, robot: RobotSpec, fps: int) -> None:
    if not isinstance(motion, MotionEpisode):
        raise TypeError(f"motion must be MotionEpisode, got {type(motion).__name__}")
    if motion.joint_names != robot.joint_names:
        raise ValueError(f"motion {motion.id!r} joint order does not match robot {robot.name!r}")
    if canonicalize_fps(motion.fps) != fps:
        raise ValueError(
            f"all episodes in one LeRobot dataset must share FPS {fps}, but motion {motion.id!r} uses {motion.fps}"
        )


def _get_lerobot_dataset_class():
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as error:
        raise ImportError(
            "LeRobot dataset export requires the 'lerobot[dataset]' dependency. "
            "Install Legged Lab with its motion-data dependencies before exporting."
        ) from error

    class MotionLeRobotDataset(LeRobotDataset):
        """Keep upstream recording and encoding, skipping embedding for numeric tables."""

        @classmethod
        def create(cls, *args, **kwargs) -> MotionLeRobotDataset:
            dataset = super().create(*args, **kwargs)
            if not any(feature["dtype"] == "image" for feature in dataset.meta.features.values()):
                # LeRobot has no writer factory hook. Bind only this instance's method;
                # videos live outside Parquet and still use the original encoder.
                dataset.writer._save_episode_data = MethodType(_save_numeric_episode_data, dataset.writer)
            return dataset

    return MotionLeRobotDataset
