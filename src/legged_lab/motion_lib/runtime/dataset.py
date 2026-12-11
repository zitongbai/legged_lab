# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Metadata-first, projected LeRobot v3 sources.

LeRobot resolves the format, episode/file relationships and media timestamps.
Numeric queries project fields and gather rows from memory-mapped Arrow files.
No per-frame Python transformation or video decoding runs on the numeric path.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from huggingface_hub import hf_hub_download
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import get_hf_features_from_features

from datasets import Dataset
from legged_lab.paths import DATASETS_DIR

from .config import LeRobotSourceCfg


class MotionDataset:
    """Immutable source metadata and compact selected-episode indexing.

    Episode IDs always refer to the original source. Logical frame indices
    refer to the selected episodes in ascending source order.
    """

    def __init__(self, cfg: LeRobotSourceCfg):
        self.cfg = copy.deepcopy(cfg)
        if not cfg.repo_id:
            raise ValueError("repo_id must be non-empty")
        root = None if cfg.root is None else Path(cfg.root).expanduser()
        if root is not None:
            root = (root if root.is_absolute() else DATASETS_DIR / root).resolve()
            if not (root / "meta/info.json").is_file():
                raise FileNotFoundError(f"Local LeRobot metadata is missing: {root / 'meta/info.json'}")
        self.meta = LeRobotDatasetMetadata(cfg.repo_id, root=root, revision=cfg.revision)
        if str(self.meta.info.codebase_version) != "v3.0":
            raise ValueError(f"Expected LeRobot v3.0, got {self.meta.info.codebase_version}")
        obsolete = set(self.meta.features).intersection(
            {
                "motion.root_com_linear_velocity_w",
                "motion.body_com_linear_velocity_w",
                "motion.root_com_angular_velocity_w",
            }
        )
        if obsolete:
            raise ValueError(
                f"Obsolete CoM velocity fields: {sorted(obsolete)}. "
                "Regenerate or explicitly migrate to link velocity fields. "
                "Linear velocities require a point conversion; "
                "world-frame angular velocities only require a field rename."
            )
        if self.meta.episodes is None:
            raise ValueError("Motion source has no episodes")
        table = self.meta.episodes.select_columns(
            ["episode_index", "dataset_from_index", "dataset_to_index"]
        ).with_format("numpy")[:]
        ids = np.asarray(table["episode_index"], dtype=np.int64)
        starts = np.asarray(table["dataset_from_index"], dtype=np.int64)
        ends = np.asarray(table["dataset_to_index"], dtype=np.int64)
        if not np.array_equal(ids, np.arange(len(ids))) or np.any(ends <= starts):
            raise ValueError("Invalid LeRobot episode IDs or boundaries")
        if np.any(starts[1:] != ends[:-1]) or starts[0] != 0:
            raise ValueError("LeRobot episodes must partition the source frame index")
        if cfg.episodes is not None:
            selected = np.asarray(cfg.episodes)
            if selected.dtype.kind not in "iu" or selected.ndim != 1 or len(selected) == 0:
                raise ValueError("episodes must be a non-empty sequence of integer episode IDs")
            if len(np.unique(selected)) != len(selected) or np.any((selected < 0) | (selected >= len(ids))):
                raise ValueError("episodes contains duplicate or unknown IDs")
            ids = np.sort(selected).astype(np.int64)
        self.episode_ids = ids
        self._starts = starts[ids]
        self.lengths = ends[ids] - self._starts
        self._frame_ends = np.cumsum(self.lengths)
        self._features = self.meta.features
        self._table = None
        self._projections = {}

    @property
    def features(self) -> dict[str, dict[str, Any]]:
        """Official feature schema, including joint names and camera shapes."""
        return self._features

    @property
    def fps(self) -> float:
        """Source frame rate [Hz]."""
        return float(self.meta.fps)

    @property
    def num_frames(self) -> int:
        return int(self._frame_ends[-1])

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ids)

    def episode_positions(self, episode_ids: np.ndarray) -> np.ndarray:
        """Resolve original episode IDs to selected catalog positions."""
        if episode_ids.dtype.kind not in "iu":
            raise TypeError("episode IDs must be integers")
        positions = np.searchsorted(self.episode_ids, episode_ids)
        if np.any(positions >= len(self.episode_ids)):
            raise ValueError("Episode is not present in this source selection")
        if not np.array_equal(self.episode_ids[positions], episode_ids):
            raise ValueError("Episode is not present in this source selection")
        return positions

    def resolve_file(self, relative_path: Path) -> Path:
        """Resolve a local shard or lazily download one requested Hub shard."""
        path = self.meta.root / relative_path
        if path.is_file():
            return path
        if self.cfg.root is not None:
            raise FileNotFoundError(f"Missing local LeRobot shard: {path}")
        return Path(
            hf_hub_download(self.cfg.repo_id, str(relative_path), repo_type="dataset", revision=self.meta.revision)
        )

    def read_frames(
        self,
        episode_ids: np.ndarray,
        frame_indices: np.ndarray,
        features: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        """Gather requested numeric fields, validating original source identities.

        The full source table keeps original row positions even when this catalog
        selects only some episodes. Only selected rows are combined and decoded.
        """
        positions = self.episode_positions(episode_ids)
        if np.any((frame_indices < 0) | (frame_indices >= self.lengths[positions])):
            raise IndexError("Frame outside its episode")
        absolute = self._starts[positions] + frame_indices
        columns = tuple(dict.fromkeys((*features, "index", "episode_index", "frame_index", "timestamp")))
        if self._table is None:
            layout = self.meta.episodes.select_columns(["data/chunk_index", "data/file_index"]).with_format("numpy")[:]
            shards = sorted(set(zip(layout["data/chunk_index"], layout["data/file_index"], strict=True)))
            paths = [
                str(self.resolve_file(Path(self.meta.data_path.format(chunk_index=int(chunk), file_index=int(file)))))
                for chunk, file in shards
            ]
            self._table = Dataset.from_parquet(paths, features=get_hf_features_from_features(self.features)).data
        if columns not in self._projections:
            self._projections[columns] = self._table.select(columns)
        selected = self._projections[columns].fast_gather(absolute)
        result = {key: _numeric_column(selected[key].combine_chunks(), self.features.get(key), key) for key in columns}
        if not np.array_equal(result["index"], absolute):
            raise ValueError("Parquet rows do not match source frame indices")
        if not np.array_equal(result["episode_index"], episode_ids):
            raise ValueError("Parquet rows cross episode boundaries")
        if not np.array_equal(result["frame_index"], frame_indices):
            raise ValueError("Parquet frame_index disagrees with episode metadata")
        if not np.allclose(result["timestamp"], frame_indices / self.fps, atol=1e-4, rtol=0):
            raise ValueError("Motion queries require regular episode timestamps at metadata FPS")
        return {key: result[key] for key in features}

    def close(self) -> None:
        """Release source-owned Arrow mappings; returned arrays remain valid."""
        self._projections.clear()
        self._table = None


def _numeric_column(column: pa.Array, feature: dict[str, Any] | None, key: str) -> np.ndarray:
    """Decode dense numeric Arrow storage without creating per-pixel Python objects.

    List lengths are checked at every dimension before reshaping. This also
    handles sliced fixed-size lists and Hugging Face ArrayND extension storage.
    Scalar LeRobot columns retain their one-dimensional Arrow representation.
    """
    rows = len(column)
    shape = tuple(feature["shape"]) if feature is not None else ()
    if isinstance(column, pa.ExtensionArray):
        column = column.storage
    dimension = 0
    while True:
        if column.null_count:
            raise ValueError(f"Null data in numeric feature: {key}")
        if pa.types.is_fixed_size_list(column.type):
            lengths_match = dimension < len(shape) and column.type.list_size == shape[dimension]
        elif pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            lengths_match = dimension < len(shape) and np.all(
                column.value_lengths().to_numpy(zero_copy_only=False) == shape[dimension]
            )
        else:
            break
        if not lengths_match:
            raise ValueError(f"Stored list shape disagrees with schema: {key}")
        dimension += 1
        column = column.flatten()
    if dimension != len(shape) and not (dimension == 0 and shape in ((), (1,))):
        raise ValueError(f"Stored shape disagrees with schema: {key}")
    value = column.to_numpy(zero_copy_only=False)
    if value.dtype.kind not in "biuf":
        raise TypeError(f"Expected a numeric feature: {key}")
    dtype = feature["dtype"] if feature is not None else value.dtype
    # Returned arrays own their memory independently of the mapped Arrow table.
    value = np.array(value, dtype=dtype, copy=True, order="C")
    if not np.isfinite(value).all():
        raise ValueError(f"Non-finite data in numeric feature: {key}")
    return value.reshape((rows, *shape)) if dimension else value
