# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Motion anchor sampling policies independent of data decoding."""

from __future__ import annotations

import copy
from numbers import Integral

import numpy as np

from .config import SAMPLING_MODES, MotionReadCfg, MotionSamplingCfg
from .library import MotionLibrary


class _MotionIndex:
    """Index complete windows with episode-sized metadata only."""

    def __init__(
        self,
        library: MotionLibrary,
        sources: tuple[str, ...],
        cfg: MotionSamplingCfg,
        read: MotionReadCfg,
        episodes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        self.library = library
        self.sources = sources
        self.starts: dict[str, np.ndarray] = {}
        self.counts: dict[str, np.ndarray] = {}
        self.episodes: dict[str, np.ndarray] = {}
        self.episode_positions: dict[str, dict[int, int]] = {}
        self.episode_ends: dict[str, np.ndarray] = {}
        self.bins: dict[str, dict[int, np.ndarray]] = {}
        if episodes is not None and set(episodes).difference(sources):
            raise ValueError("Episode selection contains unknown sources")
        source_counts = []
        for source in sources:
            library.validate_read(source, read)
            dataset = library.source(source)
            offsets = np.concatenate(tuple(np.asarray(values, dtype=float) for values in read.offsets.values()))
            first = future = 0
            if read.boundary == "error":
                first = max(0, int(np.ceil(-offsets.min() * dataset.fps - 1e-7)))
                future = max(0, int(np.ceil(offsets.max() * dataset.fps - 1e-7)))
            selected = (
                dataset.episode_ids if episodes is None or source not in episodes else np.asarray(episodes[source])
            )
            positions = dataset.episode_positions(selected)
            if len(np.unique(selected)) != len(selected):
                raise ValueError("Episode selection contains duplicate IDs")
            selected = dataset.episode_ids[positions]
            starts = np.full(len(selected), first, dtype=np.int64)
            counts = np.maximum(dataset.lengths[positions] - first - future, 0).astype(np.int64)
            self.starts[source] = starts
            self.counts[source] = counts
            self.episodes[source] = selected.copy()
            self.episode_positions[source] = {int(episode): position for position, episode in enumerate(selected)}
            self.episode_ends[source] = np.cumsum(counts)
            source_counts.append(int(counts.sum()))
            if cfg.mode == "adaptive":
                width = max(1, int(round(float(cfg.bin_duration_s) * dataset.fps)))
                source_bins: dict[int, np.ndarray] = {}
                for position, episode in enumerate(selected):
                    legal_start, legal_stop = int(starts[position]), int(starts[position] + counts[position])
                    grid_start = np.arange(0, int(dataset.lengths[positions[position]]), width, dtype=np.int64)
                    bounds = (
                        np.column_stack(
                            (
                                np.maximum(grid_start, legal_start),
                                np.minimum(grid_start + width, legal_stop),
                            )
                        )
                        if len(grid_start)
                        else np.empty((0, 2), dtype=np.int64)
                    )
                    source_bins[int(episode)] = bounds[bounds[:, 0] < bounds[:, 1]]
                self.bins[source] = source_bins
        self.source_counts = np.asarray(source_counts, dtype=np.int64)
        self.source_ends = np.cumsum(self.source_counts)
        self.total_frames = int(self.source_ends[-1]) if len(self.source_ends) else 0
        if self.total_frames < 1:
            raise ValueError("No complete windows in the selected motion episodes")

    def anchors(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source_ids = np.searchsorted(self.source_ends, rows, side="right").astype(np.int64)
        source_starts = np.concatenate(([0], self.source_ends[:-1]))
        episodes = np.empty(len(rows), dtype=np.int64)
        frames = np.empty(len(rows), dtype=np.int64)
        times = np.empty(len(rows), dtype=np.float64)
        for source_id in np.unique(source_ids):
            selected = source_ids == source_id
            source = self.sources[int(source_id)]
            local = rows[selected] - source_starts[int(source_id)]
            positions = np.searchsorted(self.episode_ends[source], local, side="right")
            ends = self.episode_ends[source][positions]
            counts = self.counts[source][positions]
            frames[selected] = self.starts[source][positions] + local - (ends - counts)
            episodes[selected] = self.episodes[source][positions]
            times[selected] = frames[selected] / self.library.source(source).fps
        return source_ids, episodes, times

    def validate_episode_request(
        self, sources: tuple[str, ...], source_indices: np.ndarray, episode_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate explicit IDs against this consumer's selected windows."""
        source_indices = np.asarray(source_indices)
        episode_ids = np.asarray(episode_ids)
        if (
            source_indices.ndim != 1
            or episode_ids.ndim != 1
            or not len(source_indices)
            or source_indices.shape != episode_ids.shape
            or source_indices.dtype.kind not in "iu"
            or episode_ids.dtype.kind not in "iu"
            or np.any((source_indices < 0) | (source_indices >= len(sources)))
        ):
            raise ValueError("source_indices and episode_ids must be equally sized integer vectors")
        for source_id in np.unique(source_indices):
            source = sources[int(source_id)]
            positions = self.episode_positions[source]
            selected = episode_ids[source_indices == source_id]
            if any(int(episode) not in positions for episode in selected):
                raise ValueError(f"Episode IDs are not selected in source {source!r}")
            selected_positions = np.array([positions[int(episode)] for episode in selected], dtype=np.int64)
            if np.any(self.counts[source][selected_positions] <= 0):
                raise ValueError(f"Episode IDs in source {source!r} have no legal sampling windows")
        return source_indices.astype(np.int64, copy=False), episode_ids.astype(np.int64, copy=False)

    @staticmethod
    def validate_sampling_cfg(cfg: MotionSamplingCfg) -> None:
        if not np.isfinite(cfg.episode_uniform_ratio) or not 0 <= float(cfg.episode_uniform_ratio) <= 1:
            raise ValueError("episode_uniform_ratio must be between zero and one")
        if cfg.episode_base not in (None, "uniform", "length"):
            raise ValueError("episode_base must be uniform, length, or None")


class _RandomSampler:
    """Apply replacement sampling and task-provided priorities."""

    def __init__(self, library: MotionLibrary, sources: tuple[str, ...], cfg: MotionSamplingCfg, index: _MotionIndex):
        self.library, self.sources, self.cfg, self.index = library, sources, cfg, index
        self.rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, cfg.rank]))
        self.source_weights = (
            None
            if cfg.source_weights is None
            else self._validate_vector(cfg.source_weights, len(sources), "source_weights")
        )
        self.episode_weights: dict[str, np.ndarray] = {}
        self.bin_weights: dict[str, dict[int, np.ndarray]] = {}

    def select_episode_ids(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Select source positions and original episode IDs with replacement."""
        source_ids = self.rng.choice(len(self.sources), count, p=self._source_distribution()).astype(np.int64)
        episodes = np.empty(count, dtype=np.int64)
        for source_id in np.unique(source_ids):
            selected = source_ids == source_id
            source = self.sources[int(source_id)]
            positions = self.rng.choice(
                len(self.index.episodes[source]), int(selected.sum()), p=self._episode_distribution(source)
            )
            episodes[selected] = self.index.episodes[source][positions]
        return source_ids, episodes

    @staticmethod
    def validate_count(count: int) -> int:
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("Sample count must be a positive integer")
        return int(count)

    def sample_start_times(self, source_ids: np.ndarray, episodes: np.ndarray) -> np.ndarray:
        """Select legal episode-relative start times for explicit episode IDs."""
        frames = np.empty(len(episodes), dtype=np.int64)
        for source_id in np.unique(source_ids):
            selected = source_ids == source_id
            source = self.sources[int(source_id)]
            rows = np.flatnonzero(selected)
            source_episodes = episodes[selected]
            for episode in np.unique(source_episodes):
                selected_rows = rows[source_episodes == episode]
                position = self.index.episode_positions[source][int(episode)]
                if self.cfg.mode == "adaptive":
                    bounds = self.index.bins[source][int(episode)]
                    bins = self.rng.choice(
                        len(bounds), len(selected_rows), p=self._bin_distribution(source, int(episode))
                    )
                    frames[selected_rows] = self.rng.integers(bounds[bins, 0], bounds[bins, 1])
                else:
                    start = self.index.starts[source][position]
                    frames[selected_rows] = start + self.rng.integers(
                        0, int(self.index.counts[source][position]), size=len(selected_rows)
                    )
        times = np.empty(len(episodes), dtype=np.float64)
        for source_id in np.unique(source_ids):
            rows = source_ids == source_id
            times[rows] = frames[rows] / self.library.source(self.sources[int(source_id)]).fps
        return times

    def update_weights(
        self,
        source_weights: tuple[float, ...] | np.ndarray | None,
        episode_weights: dict[str, np.ndarray] | None,
        bin_weights: dict[str, dict[int, np.ndarray]] | None,
    ) -> None:
        if self.cfg.mode in ("sequential", "shuffle") and any(
            value is not None for value in (source_weights, episode_weights, bin_weights)
        ):
            raise ValueError(f"{self.cfg.mode} sampling does not accept weights")
        if source_weights is not None:
            self.source_weights = self._validate_vector(source_weights, len(self.sources), "source_weights")
        if episode_weights is not None:
            for source, weights in episode_weights.items():
                if source not in self.sources:
                    raise ValueError(f"Unknown sampled source: {source}")
                self.episode_weights[source] = self._validate_vector(
                    weights, len(self.index.episodes[source]), f"episode_weights[{source!r}]"
                )
        if bin_weights is not None:
            if self.cfg.mode != "adaptive":
                raise ValueError("bin_weights are only valid for adaptive sampling")
            for source, episodes in bin_weights.items():
                if source not in self.sources:
                    raise ValueError(f"Unknown sampled source: {source}")
                self.bin_weights.setdefault(source, {})
                for episode, weights in episodes.items():
                    if int(episode) not in self.index.bins[source]:
                        raise ValueError(f"Episode {episode} is not selected in source {source!r}")
                    bounds = self.index.bins[source][int(episode)]
                    self.bin_weights[source][int(episode)] = self._validate_vector(
                        weights, len(bounds), f"bin_weights[{source!r}][{episode}]", allow_zero=True
                    )
        self._source_distribution()

    def _source_distribution(self) -> np.ndarray:
        base = self.source_weights if self.source_weights is not None else self.index.source_counts.astype(float)
        masses = np.array([self._episode_distribution(source, normalize=False).sum() for source in self.sources])
        return self._probabilities(base * (masses > 0), len(self.sources), "source_weights")

    def _episode_distribution(self, source: str, *, normalize: bool = True) -> np.ndarray:
        counts = self.index.counts[source].astype(float)
        eligible = counts > 0
        base_name = self.cfg.episode_base
        if base_name is None:
            base_name = "uniform" if self.cfg.mode == "uniform_episode" else "length"
        base = eligible.astype(float) if base_name == "uniform" else counts
        values = self.episode_weights.get(source, np.ones(len(counts))) * base
        if not eligible.any():
            return np.zeros(len(values)) if not normalize else self._probabilities(values, len(values), "episodes")
        if self.cfg.episode_uniform_ratio:
            exploration = eligible.astype(float)
            if values.sum() <= 0:
                if self.cfg.episode_uniform_ratio < 1:
                    raise ValueError(f"episode_weights[{source!r}] have no eligible mass")
                values = exploration
            else:
                weighted = self._probabilities(values, len(values), f"episode_weights[{source!r}]")
                uniform = self._probabilities(exploration, len(exploration), "eligible episodes")
                values = (1 - self.cfg.episode_uniform_ratio) * weighted + self.cfg.episode_uniform_ratio * uniform
        return self._probabilities(values, len(values), f"episode_weights[{source!r}]") if normalize else values

    def _bin_distribution(self, source: str, episode: int) -> np.ndarray:
        bounds = self.index.bins[source][episode]
        base = self._probabilities((bounds[:, 1] - bounds[:, 0]).astype(float), len(bounds), "sampling bins")
        hard = self.bin_weights.get(source, {}).get(episode)
        if hard is None or not hard.sum():
            return base
        ratio = float(self.cfg.uniform_ratio)
        return (1 - ratio) * self._probabilities(hard, len(hard), "bin_weights") + ratio * base

    @staticmethod
    def _validate_vector(
        values: np.ndarray | tuple[float, ...], size: int, name: str, *, allow_zero: bool = False
    ) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"{name} must have shape ({size},) and finite non-negative values")
        if not allow_zero and array.sum() <= 0:
            raise ValueError(f"{name} must have positive total mass")
        return array.copy()

    @staticmethod
    def _probabilities(values: np.ndarray, size: int, name: str) -> np.ndarray:
        if values.shape != (size,) or not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
            raise ValueError(f"{name} require finite non-negative positive total mass")
        return values / values.sum()


class MotionSampler:
    """Sample source, episode and episode-relative anchor times."""

    def __init__(
        self,
        library: MotionLibrary,
        sources: tuple[str, ...],
        cfg: MotionSamplingCfg,
        read: MotionReadCfg,
        *,
        episodes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("sources must contain distinct source names")
        if cfg.mode not in SAMPLING_MODES:
            raise ValueError(f"Unknown sampling mode: {cfg.mode}")
        if cfg.seed is None or isinstance(cfg.seed, bool) or not isinstance(cfg.seed, Integral):
            raise ValueError("Sampler seed must be a resolved non-negative integer")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (cfg.rank, cfg.world_size)):
            raise ValueError("Sampler rank and world_size must be resolved integers")
        if cfg.seed < 0 or cfg.world_size < 1 or not 0 <= cfg.rank < cfg.world_size:
            raise ValueError("Invalid sampler seed or rank/world_size")
        if not 0 <= float(cfg.uniform_ratio) <= 1:
            raise ValueError("uniform_ratio must be between zero and one")
        _MotionIndex.validate_sampling_cfg(cfg)
        if cfg.mode == "adaptive" and (not np.isfinite(cfg.bin_duration_s) or cfg.bin_duration_s <= 0):
            raise ValueError("bin_duration_s must be positive and finite")
        if cfg.mode in ("sequential", "shuffle") and cfg.source_weights is not None:
            raise ValueError("Traversal modes do not use source weights")
        self.sources, self.cfg = sources, copy.deepcopy(cfg)
        self._index = _MotionIndex(library, sources, cfg, read, episodes)
        self._random = _RandomSampler(library, sources, self.cfg, self._index)
        self._epoch = 0
        self._cursor = 0
        self._local_order = np.empty(0, dtype=np.int64)
        self._reset_local_order()

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def local_frames(self) -> int:
        if self.cfg.mode == "sequential":
            return max(0, (self._index.total_frames - self.cfg.rank + self.cfg.world_size - 1) // self.cfg.world_size)
        return len(self._local_order) if self.cfg.mode == "shuffle" else self._index.total_frames

    @property
    def sampling_bins(self) -> dict[str, dict[int, np.ndarray]]:
        return {
            source: {episode: bounds.copy() for episode, bounds in values.items()}
            for source, values in self._index.bins.items()
        }

    @property
    def sampling_episode_ids(self) -> dict[str, np.ndarray]:
        """Original episode IDs in the order used by ``episode_weights``."""
        return {source: episodes.copy() for source, episodes in self._index.episodes.items()}

    def restart_epoch(self) -> None:
        """Start a new finite pass and regenerate a global shuffle order."""
        self._epoch += 1
        self._cursor = 0
        self._reset_local_order()

    def sample(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return source positions, original episode IDs and anchor times [s]."""
        count = _RandomSampler.validate_count(count)
        if self.cfg.mode not in ("sequential", "shuffle"):
            source_ids, episodes = self._random.select_episode_ids(count)
            times = self._random.sample_start_times(source_ids, episodes)
            self._cursor += count
            return source_ids, episodes, times
        remaining = self.local_frames - self._cursor
        if remaining <= 0:
            raise StopIteration
        count = min(int(count), remaining)
        if self.cfg.mode == "sequential":
            rows = self.cfg.rank + np.arange(self._cursor, self._cursor + count) * self.cfg.world_size
        else:
            rows = self._local_order[self._cursor : self._cursor + count]
        self._cursor += count
        return self._index.anchors(rows)

    def sample_episode_ids(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Select source positions and original episode IDs, retaining draw order."""
        if self.cfg.mode in ("sequential", "shuffle"):
            raise ValueError(f"{self.cfg.mode} sampling does not support split random sampling")
        count = _RandomSampler.validate_count(count)
        result = self._random.select_episode_ids(count)
        self._cursor += count
        return result

    def sample_start_times(self, source_indices: np.ndarray, episode_ids: np.ndarray) -> np.ndarray:
        """Sample legal start times for explicit source positions and episode IDs."""
        if self.cfg.mode in ("sequential", "shuffle"):
            raise ValueError(f"{self.cfg.mode} sampling does not support split random sampling")
        source_indices, episode_ids = self._index.validate_episode_request(self.sources, source_indices, episode_ids)
        times = self._random.sample_start_times(source_indices, episode_ids)
        self._cursor += len(episode_ids)
        return times

    def update_weights(
        self,
        *,
        source_weights: tuple[float, ...] | np.ndarray | None = None,
        episode_weights: dict[str, np.ndarray] | None = None,
        bin_weights: dict[str, dict[int, np.ndarray]] | None = None,
    ) -> None:
        """Replace priorities; episode weights follow ``sampling_episode_ids`` order."""
        self._random.update_weights(source_weights, episode_weights, bin_weights)

    def _reset_local_order(self) -> None:
        if self.cfg.mode == "shuffle":
            rng = np.random.default_rng(np.random.SeedSequence([self.cfg.seed, self._epoch]))
            order = rng.permutation(self._index.total_frames)
            self._local_order = order[self.cfg.rank :: self.cfg.world_size].copy()
