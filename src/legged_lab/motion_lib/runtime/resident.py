# Copyright (c) 2022-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Device-resident flat motion table for zero-sync GPU frame and window gathers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .config import MotionReadCfg
from .library import MotionLibrary, frame_window, interpolate


class ResidentMotionTable:
    """Contiguous device-resident numeric motion fields with clip-safe GPU indexing.

    All selected episodes from one ``MotionLibrary`` source are concatenated along
    the time axis into flat tensors ``[total_frames, *feature_shape]``. Frame
    advancement and strided lookahead queries clamp within each episode's bounds
    using pure device operations (compatible with ``torch.compile`` and CUDA graphs).
    """

    def __init__(
        self,
        library: MotionLibrary,
        source: str,
        features: Sequence[str],
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        if not features:
            raise ValueError("ResidentMotionTable requires at least one feature")
        unique_features = tuple(dict.fromkeys(features))
        dataset = library.source(source)
        for key in unique_features:
            if key not in dataset.features:
                raise ValueError(f"Source {source!r} is missing feature {key!r}")
            dtype_name = dataset.features[key]["dtype"]
            if dtype_name in ("video", "string", "image"):
                raise ValueError(f"ResidentMotionTable requires numeric features, got {key!r} ({dtype_name})")

        self.source = source
        self.device = torch.device(device)
        self.fps = float(dataset.fps)
        self.num_frames = int(dataset.num_frames)
        self.num_episodes = int(dataset.num_episodes)
        self.features: dict[str, dict[str, Any]] = {key: dataset.features[key] for key in unique_features}

        lengths_np = np.asarray(dataset.lengths, dtype=np.int64)
        ends_np = np.cumsum(lengths_np, dtype=np.int64)
        starts_np = ends_np - lengths_np

        self._episode_ids_np = np.asarray(dataset.episode_ids, dtype=np.int64).copy()
        self._episode_starts_np = starts_np.copy()
        self._episode_lengths_np = lengths_np.copy()

        self.episode_ids = torch.as_tensor(self._episode_ids_np, dtype=torch.long, device=self.device)
        self.episode_starts = torch.as_tensor(starts_np, dtype=torch.long, device=self.device)
        self.episode_ends = torch.as_tensor(ends_np, dtype=torch.long, device=self.device)
        self.episode_lengths = torch.as_tensor(lengths_np, dtype=torch.long, device=self.device)

        self._tensors: dict[str, torch.Tensor] = {}
        for key in unique_features:
            spec = dataset.features[key]
            torch_dtype = torch.from_numpy(np.empty((), dtype=spec["dtype"])).dtype
            self._tensors[key] = torch.empty((self.num_frames, *spec["shape"]), dtype=torch_dtype, device=self.device)

        per_frame_bytes = sum(
            int(np.prod(dataset.features[key]["shape"])) * np.dtype(dataset.features[key]["dtype"]).itemsize
            for key in unique_features
        )
        chunk_frames = max(1, library.cfg.max_batch_bytes // max(per_frame_bytes, 1))

        write_offset = 0
        for ep_id, ep_len in zip(self._episode_ids_np.tolist(), lengths_np.tolist(), strict=True):
            for local_start in range(0, ep_len, chunk_frames):
                local_end = min(local_start + chunk_frames, ep_len)
                count = local_end - local_start
                ep_vec = np.full(count, ep_id, dtype=np.int64)
                frame_vec = np.arange(local_start, local_end, dtype=np.int64)
                raw = dataset.read_frames(ep_vec, frame_vec, unique_features)
                dst = slice(write_offset, write_offset + count)
                for key in unique_features:
                    self._tensors[key][dst].copy_(torch.from_numpy(raw[key]), non_blocking=False)
                write_offset += count

        if write_offset != self.num_frames:
            raise RuntimeError(f"Expected to load {self.num_frames} frames, loaded {write_offset}")
        self._closed = False

    @property
    def field_names(self) -> tuple[str, ...]:
        """Names of loaded resident fields."""
        return tuple(self._tensors.keys())

    def tensor(self, field: str) -> torch.Tensor:
        """Return the underlying ``[total_frames, ...]`` device tensor for ``field``."""
        self._raise_if_closed()
        return self._tensors[field]

    def _episode_positions_np(self, episodes: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(self._episode_ids_np, episodes)
        if np.any(positions >= len(self._episode_ids_np)) or not np.array_equal(
            self._episode_ids_np[positions], episodes
        ):
            raise ValueError("Episode ID is not present in ResidentMotionTable")
        return positions

    def episode_time_to_global_frame(
        self,
        episode_ids: Sequence[int] | np.ndarray,
        times: Sequence[float] | np.ndarray,
        *,
        mode: str = "nearest",
    ) -> torch.Tensor:
        """Map original episode IDs and episode-relative times [s] to global frame indices."""
        self._raise_if_closed()
        episodes = np.asarray(episode_ids, dtype=np.int64)
        times_arr = np.asarray(times, dtype=np.float64)
        positions = self._episode_positions_np(episodes)
        last = self._episode_lengths_np[positions] - 1
        first, _, _, _, _ = frame_window(times_arr, last, (0.0,), mode, self.fps)
        global_frames = self._episode_starts_np[positions] + first[:, 0]
        return torch.as_tensor(global_frames, dtype=torch.long, device=self.device)

    def read_windows(
        self,
        episodes: Sequence[int] | np.ndarray,
        times: Sequence[float] | np.ndarray,
        read: MotionReadCfg,
    ) -> dict[str, torch.Tensor]:
        """Evaluate ``MotionReadCfg`` windows with exact ``MotionTrajectoryReader`` semantics."""
        self._raise_if_closed()
        episodes_arr = np.asarray(episodes, dtype=np.int64)
        times_arr = np.asarray(times, dtype=np.float64)
        if episodes_arr.ndim != 1 or times_arr.shape != episodes_arr.shape or not len(episodes_arr):
            raise ValueError("Tracking queries require equally sized non-empty vectors")
        if not np.isfinite(times_arr).all():
            raise ValueError("Query times must be finite")

        positions = self._episode_positions_np(episodes_arr)
        starts = self._episode_starts_np[positions]
        last = self._episode_lengths_np[positions] - 1

        groups: dict[tuple[tuple[float, ...], str], list[str]] = {}
        for key, offsets in read.offsets.items():
            method = read.interpolation.get(key, "nearest")
            mode = "interpolate" if method in ("linear", "slerp") else method
            groups.setdefault((tuple(offsets), mode), []).append(key)

        result: dict[str, torch.Tensor] = {
            "episode_index": torch.as_tensor(episodes_arr, dtype=torch.long, device=self.device),
            "timestamp": torch.as_tensor(times_arr, dtype=torch.float64, device=self.device),
        }
        for (offsets, mode), features in groups.items():
            first, second, coordinate, padding, sampled_time = frame_window(times_arr, last, offsets, mode, self.fps)
            if read.boundary == "error" and padding.any():
                raise ValueError(f"Window for {features!r} exceeds episode boundaries")
            discrete = mode in ("nearest", "previous")
            first_idx = torch.as_tensor(starts[:, None] + first, dtype=torch.long, device=self.device)
            second_idx = (
                first_idx
                if discrete
                else torch.as_tensor(starts[:, None] + second, dtype=torch.long, device=self.device)
            )
            fraction = None if discrete else torch.as_tensor(coordinate - first, device=self.device)
            pad_tensor = torch.as_tensor(padding, device=self.device)
            time_tensor = torch.as_tensor(sampled_time, device=self.device)
            for feature in features:
                values = self._tensors[feature]
                sampled = values[first_idx]
                if not discrete:
                    sampled = interpolate(sampled, values[second_idx], fraction, read.interpolation[feature])
                result[feature] = sampled
                result[f"{feature}_is_pad"] = pad_tensor.clone()
                result[f"{feature}_timestamp"] = time_tensor.clone()
        return result

    def clip_bounds(self, global_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(clip_start, clip_last)`` inclusive bounds for each global frame index."""
        clip = torch.searchsorted(self.episode_ends, global_frames, right=True).clamp(max=self.num_episodes - 1)
        return self.episode_starts[clip], self.episode_ends[clip] - 1

    def advance_frames(self, global_frames: torch.Tensor, step: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance global frame indices by non-negative ``step`` frames, clamping within each clip.

        Returns:
            ``(next_frames, at_end)`` where ``at_end`` is True when ``global_frames + step``
            reaches or passes the clip's exclusive end.
        """
        if step < 0:
            raise ValueError(f"advance_frames requires non-negative step, got {step}")
        clip_start, clip_last = self.clip_bounds(global_frames)
        candidate = global_frames + step
        at_end = candidate > clip_last
        next_frames = torch.clamp(candidate, min=clip_start, max=clip_last)
        return next_frames, at_end

    def window_indices(self, global_frames: torch.Tensor, frame_offsets: torch.Tensor) -> torch.Tensor:
        """Build clip-clamped global frame indices of shape ``(*global_frames.shape, len(frame_offsets))``."""
        clip_start, clip_last = self.clip_bounds(global_frames)
        indices = global_frames.unsqueeze(-1) + frame_offsets
        return torch.clamp(indices, min=clip_start.unsqueeze(-1), max=clip_last.unsqueeze(-1))

    def gather(self, field: str, indices: torch.Tensor) -> torch.Tensor:
        """Gather ``field`` at arbitrary-shape ``indices`` with zero host sync."""
        self._raise_if_closed()
        return self._tensors[field][indices]

    def close(self) -> None:
        """Release resident GPU tensors."""
        if not self._closed:
            self._tensors.clear()
            self._closed = True

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise RuntimeError("ResidentMotionTable is closed")
