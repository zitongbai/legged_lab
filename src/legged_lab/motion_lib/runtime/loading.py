# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resident trajectory segments over one motion library."""

from __future__ import annotations

import copy
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .config import MotionReadCfg
from .library import MotionLibrary, frame_window, interpolate


@dataclass
class _Segment:
    first_frame: int
    rows: np.ndarray


class MotionTrajectoryReader:
    """Budgeted field buffers with asynchronous segment loading and batched gathers."""

    def __init__(
        self,
        library: MotionLibrary,
        source: str,
        read: MotionReadCfg,
        *,
        segment_frames: int = 256,
        resident_bytes: int = 256 * 1024**2,
        device: str = "cpu",
    ):
        library.validate_read(source, read)
        self.library, self.source, self.read = library, source, copy.deepcopy(read)
        self.segment_frames, self.capacity_bytes, self.device = segment_frames, resident_bytes, device
        if segment_frames < 2 or resident_bytes < 1:
            raise ValueError("segment_frames >= 2 and positive resident_bytes are required")
        dataset = library.source(source)
        if any(dataset.features[key]["dtype"] == "video" for key in read.offsets):
            raise ValueError("Resident tracking segments require numeric features")
        self._frame_bytes = sum(
            int(np.prod(dataset.features[key]["shape"])) * np.dtype(dataset.features[key]["dtype"]).itemsize
            for key in read.offsets
        )
        self._halo_first = int(np.floor(min(min(offsets) for offsets in read.offsets.values()) * dataset.fps))
        self._halo_last = int(np.ceil(max(max(offsets) for offsets in read.offsets.values()) * dataset.fps)) + 1
        internal_boundaries = int(((dataset.lengths - 1) // segment_frames).sum())
        halo = max(0, -self._halo_first) + max(0, self._halo_last)
        pool_frames = min(resident_bytes // self._frame_bytes, dataset.num_frames + internal_boundaries * halo)
        self._values = {
            key: torch.empty(
                (pool_frames, *dataset.features[key]["shape"]),
                dtype=torch.from_numpy(np.empty((), dtype=dataset.features[key]["dtype"])).dtype,
                device=device,
            )
            for key in read.offsets
        }
        self._free_rows = np.arange(pool_frames, dtype=np.int64)
        self._free_count = pool_frames
        # When the full catalogue fits as one segment per clip, loaded segments never move.
        self._episode_bases = (
            np.full(len(dataset.lengths), -1, dtype=np.int64)
            if internal_boundaries == 0 and pool_frames == dataset.num_frames
            else None
        )
        self._groups: dict[tuple[tuple[float, ...], str], list[str]] = {}
        for key, offsets in read.offsets.items():
            method = read.interpolation.get(key, "nearest")
            mode = "interpolate" if method in ("linear", "slerp") else method
            self._groups.setdefault((tuple(offsets), mode), []).append(key)
        self._entries: OrderedDict[tuple[int, int], tuple[Future, _Segment]] = OrderedDict()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-segments")
        self.size_bytes = 0
        self._closed = False

    def read_windows(
        self, episodes: np.ndarray, times: np.ndarray, *, rows: np.ndarray | None = None
    ) -> dict[str, torch.Tensor]:
        """Read selected rows while budgeting and protecting the complete active batch.

        ``episodes`` and ``times`` describe all active references. ``rows`` selects
        returned entries in caller order; omitted selectors return the whole batch.
        Motion fields retain shape [selected_rows, time, ...].
        """
        if self._closed:
            raise RuntimeError("Motion trajectory reader is closed")
        dataset = self.library.source(self.source)
        episodes, times = np.asarray(episodes), np.asarray(times, dtype=np.float64)
        if episodes.ndim != 1 or times.shape != episodes.shape or not len(episodes) or not np.isfinite(times).all():
            raise ValueError("Tracking queries require equally sized non-empty finite vectors")
        selection = np.arange(len(episodes)) if rows is None else np.asarray(rows)
        if (
            selection.ndim != 1
            or selection.dtype.kind not in "iu"
            or not len(selection)
            or np.any((selection < 0) | (selection >= len(episodes)))
        ):
            raise ValueError("rows must select valid entries from the complete active batch")
        positions = dataset.episode_positions(episodes)
        last = dataset.lengths[positions] - 1
        if self.library.batch_bytes(self.source, self.read, len(selection)) > self.library.cfg.max_batch_bytes:
            raise MemoryError("Tracking output exceeds max_batch_bytes")
        selected_episodes, selected_times = episodes[selection], times[selection]
        if self._episode_bases is not None:
            for position in np.unique(positions[self._episode_bases[positions] < 0]):
                key = (int(dataset.episode_ids[position]), 0)
                self._ensure_segment(key, set())
                future, segment = self._entries[key]
                future.result()
                self._episode_bases[position] = segment.rows[0]
            bases = self._episode_bases[positions[selection], None]
        else:
            coordinates = np.clip(times * dataset.fps, 0, last)
            blocks = (np.floor(coordinates).astype(np.int64) // self.segment_frames) * self.segment_frames
            keys = list(dict.fromkeys(zip(episodes.tolist(), blocks.tolist(), strict=True)))
            active = set(keys)
            if sum(self._segment_bounds(key)[2] for key in keys) > self.capacity_bytes:
                raise MemoryError("Active tracking segments exceed resident_bytes")
            for key in keys:
                self._ensure_segment(key, active)
            for key in keys:
                self._entries[key][0].result()
                self._entries.move_to_end(key)
            selected_blocks = blocks[selection]
            selected_keys = dict.fromkeys(zip(selected_episodes.tolist(), selected_blocks.tolist(), strict=True))
            segments = [
                (
                    np.flatnonzero((selected_episodes == episode) & (selected_blocks == block)),
                    self._entries[(episode, block)][1],
                )
                for episode, block in selected_keys
            ]
        result = {
            "episode_index": torch.as_tensor(selected_episodes, device=self.device),
            "timestamp": torch.as_tensor(selected_times, device=self.device),
        }
        for (offsets, mode), features in self._groups.items():
            first, second, coordinate, padding, sampled_time = frame_window(
                selected_times, last[selection], offsets, mode, dataset.fps
            )
            if self.read.boundary == "error" and padding.any():
                raise ValueError(f"Window for {features!r} exceeds episode boundaries")
            discrete = mode in ("nearest", "previous")
            if self._episode_bases is not None:
                first_slots = bases + first
                second_slots = first_slots if discrete else bases + second
            else:
                first_slots = np.empty(first.shape, dtype=np.int64)
                second_slots = first_slots if discrete else np.empty(second.shape, dtype=np.int64)
                for selected, segment in segments:
                    first_slots[selected] = segment.rows[first[selected] - segment.first_frame]
                    if not discrete:
                        second_slots[selected] = segment.rows[second[selected] - segment.first_frame]
            first_index = torch.as_tensor(first_slots, device=self.device)
            second_index = first_index if discrete else torch.as_tensor(second_slots, device=self.device)
            fraction = None if discrete else torch.as_tensor(coordinate - first, device=self.device)
            pad_tensor = torch.as_tensor(padding, device=self.device)
            time_tensor = torch.as_tensor(sampled_time, device=self.device)
            for feature in features:
                values = self._values[feature]
                sampled = values[first_index]
                if not discrete:
                    sampled = interpolate(sampled, values[second_index], fraction, self.read.interpolation[feature])
                result[feature] = sampled
                result[f"{feature}_is_pad"] = pad_tensor.clone()
                result[f"{feature}_timestamp"] = time_tensor.clone()
        if self._episode_bases is None:
            for episode, block in keys:
                next_key = (episode, block + self.segment_frames)
                length = dataset.lengths[dataset.episode_positions(np.array([episode]))[0]]
                if next_key[1] < length and next_key not in self._entries:
                    required = self._segment_bounds(next_key)[2]
                    if self.size_bytes + required <= self.capacity_bytes:
                        self._ensure_segment(next_key, active)
        return result

    def close(self) -> None:
        """Join pending prefetch and release the shared field buffers."""
        if not self._closed:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._entries.clear()
            self._values.clear()
            self._free_rows = np.empty(0, dtype=np.int64)
            self._free_count = 0
            self.size_bytes = 0
            self._closed = True

    def _segment_bounds(self, key: tuple[int, int]) -> tuple[int, int, int]:
        dataset = self.library.source(self.source)
        length = int(dataset.lengths[dataset.episode_positions(np.array([key[0]]))[0]])
        first = max(0, min(length - 1, key[1] + min(0, self._halo_first)))
        stop = min(length, key[1] + self.segment_frames + max(0, self._halo_last))
        return first, stop, (stop - first) * self._frame_bytes

    def _ensure_segment(self, key: tuple[int, int], active: set[tuple[int, int]]) -> None:
        if key in self._entries:
            return
        first, stop, size = self._segment_bounds(key)
        needed = stop - first
        for candidate in list(self._entries):
            if self._free_count >= needed:
                break
            if candidate not in active:
                future, segment = self._entries.pop(candidate)
                if not future.cancel():
                    future.result()
                count = len(segment.rows)
                self._free_rows[self._free_count : self._free_count + count] = segment.rows
                self._free_count += count
                self.size_bytes -= count * self._frame_bytes
        if self._free_count < needed:
            raise MemoryError("Tracking segment exceeds available resident_bytes")
        rows = self._free_rows[self._free_count - needed : self._free_count].copy()
        rows.sort()
        self._free_count -= needed
        self.size_bytes += size
        self._entries[key] = (self._executor.submit(self._prepare, key[0], first, stop, rows), _Segment(first, rows))

    def _prepare(self, episode: int, first: int, stop: int, rows: np.ndarray) -> None:
        dataset = self.library.source(self.source)
        raw_read = MotionReadCfg(offsets={key: (0.0,) for key in self.read.offsets})
        per_frame = self.library.batch_bytes(self.source, raw_read, 1)
        block_size = self.library.cfg.max_batch_bytes // per_frame
        if block_size < 1:
            raise MemoryError("A tracking frame exceeds max_batch_bytes")
        for start in range(first, stop, block_size):
            end = min(start + block_size, stop)
            batch = self.library.read_windows(
                self.source,
                np.full(end - start, episode, dtype=np.int64),
                np.arange(start, end) / dataset.fps,
                raw_read,
            )
            slots = rows[start - first : end - first]
            boundaries = np.r_[0, np.flatnonzero(np.diff(slots) != 1) + 1, len(slots)]
            for begin, finish in zip(boundaries[:-1], boundaries[1:], strict=True):
                destination = slice(int(slots[begin]), int(slots[finish - 1]) + 1)
                for key, values in self._values.items():
                    values[destination].copy_(batch[key][begin:finish, 0])


def validate_source_schemas(library: MotionLibrary, sources: tuple[str, ...], read: MotionReadCfg) -> None:
    """Require compatible tensor shapes and dtypes for a mixed-source batch."""
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("sources must contain distinct source names")
    first = library.source(sources[0])
    for name in sources:
        library.validate_read(name, read)
        dataset = library.source(name)
        for key in read.offsets:
            a, b = first.features[key], dataset.features[key]
            if any(a.get(field) != b.get(field) for field in ("dtype", "shape")):
                raise ValueError(f"Mixed source schemas disagree for {key!r}")
