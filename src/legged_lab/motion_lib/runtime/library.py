# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared, simulator-independent motion and RGB video window queries."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from threading import RLock

import numpy as np
import torch
from lerobot.datasets.video_utils import (
    VideoDecoderCache,
    decode_video_frames,
    decode_video_frames_torchcodec,
)

from .config import LeRobotSourceCfg, MotionLibraryCfg, MotionReadCfg
from .dataset import MotionDataset


class MotionLibrary:
    """Own source catalogs, mapped numeric tables and video decoder lifetime.

    All queries return [batch, time, ...] tensors. Numeric shapes follow the
    LeRobot schema; RGB images use [batch, time, channels, height, width] uint8.
    ``<key>_timestamp`` reports the sampled episode time [s], not codec PTS.
    ``<key>_is_pad`` reports requests outside the episode, before clamping.
    Codec timestamp matching is enforced by the official decoder tolerance.
    """

    def __init__(self, sources: Mapping[str, LeRobotSourceCfg], cfg: MotionLibraryCfg | None = None):
        self.cfg = copy.deepcopy(cfg) if cfg is not None else MotionLibraryCfg()
        if not sources or any(not isinstance(name, str) or not name for name in sources):
            raise ValueError("At least one named motion source is required")
        if self.cfg.max_batch_bytes < 1 or self.cfg.video_decoder_cache_size < 1:
            raise ValueError("Batch and decoder limits must be positive")
        if self.cfg.video_backend not in ("pyav", "torchcodec"):
            raise ValueError("video_backend must be pyav or torchcodec")
        if (
            self.cfg.max_video_frames_per_call < 1
            or not np.isfinite(self.cfg.max_video_span_s)
            or self.cfg.max_video_span_s <= 0
        ):
            raise ValueError("Video decode request limits must be positive and finite")
        self._lock = RLock()
        self._closed = False
        self._decoders = VideoDecoderCache(max_size=self.cfg.video_decoder_cache_size)
        self._sources = {name: MotionDataset(source) for name, source in sources.items()}

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(self._sources)

    def source(self, name: str) -> MotionDataset:
        """Return the shared, read-only source catalog."""
        self._raise_if_closed()
        return self._sources[name]

    def validate_read(self, source: str, read: MotionReadCfg) -> None:
        """Validate a consumer contract without opening frame or video shards."""
        dataset = self.source(source)
        if not read.offsets or set(read.interpolation).difference(read.offsets):
            raise ValueError("Read offsets must be non-empty and include every interpolation key")
        if read.boundary not in ("clamp", "error"):
            raise ValueError("boundary must be clamp or error")
        if not np.isfinite(read.video_tolerance_s) or read.video_tolerance_s <= 0:
            raise ValueError("video_tolerance_s must be positive and finite")
        for key, offsets in read.offsets.items():
            if key not in dataset.features:
                raise ValueError(f"Source {source!r} is missing required feature {key!r}")
            if not offsets or not np.isfinite(offsets).all():
                raise ValueError(f"Feature {key!r} requires finite timestamp offsets")
            feature = dataset.features[key]
            method = read.interpolation.get(key, "nearest")
            if method not in ("nearest", "previous", "linear", "slerp"):
                raise ValueError(f"Unknown interpolation method: {method}")
            if feature["dtype"] == "video":
                if key in dataset.meta.depth_keys or method not in ("nearest", "previous"):
                    raise ValueError("Video views support RGB and nearest/previous frame sampling")
            elif feature["dtype"] in ("string", "image"):
                raise ValueError(f"Motion views require numeric or RGB video features: {key}")
            elif method in ("linear", "slerp") and np.dtype(feature["dtype"]).kind != "f":
                raise ValueError(f"Interpolation requires floating-point features: {key}")
            if method == "slerp" and feature["shape"][-1] != 4:
                raise ValueError(f"SLERP requires XYZW quaternion features: {key}")

    def batch_bytes(self, source: str, read: MotionReadCfg, count: int) -> int:
        """Estimate returned tensor bytes, including masks, times and identity."""
        self.validate_read(source, read)
        features = self.source(source).features
        size = count * 16  # episode_index and anchor timestamp
        for key, offsets in read.offsets.items():
            feature = features[key]
            item_size = 1 if feature["dtype"] == "video" else np.dtype(feature["dtype"]).itemsize
            size += count * len(offsets) * (int(np.prod(feature["shape"])) * item_size + 9)
        return size

    def read_windows(
        self,
        source: str,
        episode_ids: Sequence[int] | np.ndarray,
        times: Sequence[float] | np.ndarray,
        read: MotionReadCfg,
    ) -> dict[str, torch.Tensor]:
        """Query explicit original episode IDs and episode-relative times [s].

        Nearest/previous sampling uses the source frame grid. Linear and spherical
        interpolation query adjacent frames. No query crosses episode bounds.
        Returned CPU tensors own their data and survive library shutdown.
        """
        with self._lock:
            self._raise_if_closed()
            episodes = np.asarray(episode_ids)
            times = np.asarray(times, dtype=np.float64)
            if episodes.ndim != 1 or times.shape != episodes.shape or len(episodes) == 0:
                raise ValueError("episode_ids and times must be non-empty, equally sized vectors")
            if not np.isfinite(times).all():
                raise ValueError("Query times must be finite")
            if self.batch_bytes(source, read, len(episodes)) > self.cfg.max_batch_bytes:
                raise MemoryError("Motion query exceeds max_batch_bytes; reduce batch size or window length")
            dataset = self.source(source)
            positions = dataset.episode_positions(episodes)
            last = dataset.lengths[positions] - 1
            result = {
                "episode_index": torch.from_numpy(episodes.astype(np.int64, copy=True)),
                "timestamp": torch.from_numpy(times.copy()),
            }
            groups: dict[tuple[tuple[float, ...], str], list[str]] = {}
            for key, offsets in read.offsets.items():
                method = read.interpolation.get(key, "nearest")
                mode = "interpolate" if method in ("linear", "slerp") else method
                groups.setdefault((tuple(offsets), mode), []).append(key)
            for (offsets, mode), keys in groups.items():
                lower, upper, coordinate, padding, sampled_time = frame_window(times, last, offsets, mode, dataset.fps)
                if read.boundary == "error" and padding.any():
                    raise ValueError(f"Window for {keys!r} exceeds episode boundaries")
                discrete = mode in ("nearest", "previous")
                numeric = tuple(key for key in keys if dataset.features[key]["dtype"] != "video")
                raw = {}
                if numeric:
                    ep_grid = np.broadcast_to(episodes[:, None], lower.shape).reshape(-1)
                    pairs = (
                        np.stack((ep_grid, lower.ravel()), axis=1)
                        if discrete
                        else np.stack((np.tile(ep_grid, 2), np.concatenate((lower.ravel(), upper.ravel()))), axis=1)
                    )
                    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
                    raw = dataset.read_frames(unique[:, 0], unique[:, 1], numeric)
                for key in keys:
                    if dataset.features[key]["dtype"] == "video":
                        values = self._read_video(dataset, episodes, key, sampled_time, read.video_tolerance_s)
                    else:
                        values = self._numeric_window(
                            dataset, key, raw[key], inverse, lower, coordinate, read.interpolation.get(key, "nearest")
                        )
                    result[key] = values
                    result[f"{key}_is_pad"] = torch.from_numpy(padding.copy())
                    result[f"{key}_timestamp"] = torch.from_numpy(sampled_time.copy())
            return result

    def read_batch(
        self,
        sources: tuple[str, ...],
        source_ids: np.ndarray,
        episodes: np.ndarray,
        times: np.ndarray,
        read: MotionReadCfg,
    ) -> dict[str, torch.Tensor]:
        """Read a mixed-source request, restoring original sample order."""
        source_ids, episodes, times = np.asarray(source_ids), np.asarray(episodes), np.asarray(times)
        if (
            not sources
            or source_ids.ndim != 1
            or not len(source_ids)
            or source_ids.dtype.kind not in "iu"
            or episodes.shape != source_ids.shape
            or times.shape != source_ids.shape
            or np.any((source_ids < 0) | (source_ids >= len(sources)))
        ):
            raise ValueError("Mixed queries require valid source IDs and equally sized non-empty vectors")
        if (
            max(self.batch_bytes(name, read, len(source_ids)) for name in sources) + 8 * len(source_ids)
            > self.cfg.max_batch_bytes
        ):
            raise MemoryError("Mixed motion batch exceeds max_batch_bytes")
        result = {"source_index": torch.from_numpy(source_ids.astype(np.int64, copy=True))}
        unique_sources = np.unique(source_ids)
        if len(unique_sources) == 1:
            # read_windows already returns owned tensors in request order. Avoid
            # allocating and scattering a second batch when no merging is needed.
            result.update(self.read_windows(sources[int(unique_sources[0])], episodes, times, read))
            return result
        for index in unique_sources:
            rows = np.flatnonzero(source_ids == index)
            batch = self.read_windows(sources[int(index)], episodes[rows], times[rows], read)
            for key, value in batch.items():
                if key not in result:
                    result[key] = torch.empty((len(source_ids), *value.shape[1:]), dtype=value.dtype)
                result[key][torch.from_numpy(rows)] = value
        return result

    def close(self) -> None:
        """Release mapped numeric tables and library-owned video decoders."""
        with self._lock:
            if not self._closed:
                self._decoders.clear()
                for source in self._sources.values():
                    source.close()
                self._closed = True

    def _read_video(
        self, dataset: MotionDataset, episodes: np.ndarray, key: str, times: np.ndarray, tolerance: float
    ) -> torch.Tensor:
        # Episodes may share one MP4, with different offsets within that file.
        groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for episode in np.unique(episodes):
            rows = np.flatnonzero(episodes == episode)
            path = dataset.resolve_file(dataset.meta.get_video_file_path(int(episode), key))
            offset = float(dataset.meta.episodes[int(episode)][f"videos/{key}/from_timestamp"])
            groups.setdefault(str(path), []).append((rows, times[rows] + offset))
        result = None
        for path, requests in groups.items():
            rows = np.concatenate([item[0] for item in requests])
            stamps = np.concatenate([item[1] for item in requests]).ravel()
            unique, inverse = np.unique(stamps, return_inverse=True)
            decoded = []
            start = 0
            while start < len(unique):
                stop = min(
                    start + self.cfg.max_video_frames_per_call,
                    int(np.searchsorted(unique, unique[start] + self.cfg.max_video_span_s, side="right")),
                )
                query = unique[start:stop].tolist()
                if self.cfg.video_backend == "torchcodec":
                    frames = decode_video_frames_torchcodec(
                        path, query, tolerance, decoder_cache=self._decoders, return_uint8=True
                    )
                else:
                    frames = decode_video_frames(path, query, tolerance, backend="pyav", return_uint8=True)
                decoded.append(frames)
                start = stop
            frames = torch.cat(decoded)
            values = frames[torch.from_numpy(inverse)].reshape(len(rows), times.shape[1], *frames.shape[1:])
            if result is None:
                result = torch.empty((len(episodes), times.shape[1], *frames.shape[1:]), dtype=torch.uint8)
            result[torch.from_numpy(rows)] = values
        assert result is not None
        return result

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise RuntimeError("Motion library is closed")

    @staticmethod
    def _numeric_window(
        dataset: MotionDataset,
        key: str,
        raw: np.ndarray,
        inverse: np.ndarray,
        lower: np.ndarray,
        coordinate: np.ndarray,
        method: str,
    ) -> torch.Tensor:
        """Restore duplicate queries and interpolate one canonical numeric field."""
        expected = tuple(dataset.features[key]["shape"])
        if raw.shape[1:] != expected:
            # LeRobot scalar columns use shape (1,) but Arrow stores scalars.
            if expected == (1,) and raw.ndim == 1:
                raw = raw[:, None]
            else:
                raise ValueError(f"Stored shape disagrees with schema: {key}")
        shape = (*lower.shape, *expected)
        gathered = torch.from_numpy(raw[inverse])
        if method in ("nearest", "previous"):
            return gathered.reshape(shape)
        first, second = gathered.chunk(2)
        return interpolate(
            first.reshape(shape),
            second.reshape(shape),
            torch.from_numpy(coordinate - lower),
            method,
        )


def frame_window(
    times: np.ndarray, last: np.ndarray, offsets: tuple[float, ...], method: str, fps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve episode-relative windows to bounded frame indices and sampling metadata."""
    requested = (times[:, None] + np.asarray(offsets, dtype=np.float64)) * fps
    # Exact frame boundaries must remain valid despite floating-point roundoff.
    padding = (requested < -1e-7) | (requested > last[:, None] + 1e-7)
    coordinate = np.clip(requested, 0, last[:, None])
    if method == "previous":
        rounded = np.rint(coordinate)
        coordinate = np.where(np.abs(coordinate - rounded) <= 1e-7, rounded, coordinate)
    first = np.rint(coordinate) if method == "nearest" else np.floor(coordinate)
    first = first.astype(np.int64)
    discrete = method in ("nearest", "previous")
    second = first if discrete else np.minimum(first + 1, last[:, None])
    sampled_time = (first if discrete else coordinate) / fps
    return first, second, coordinate, padding, sampled_time


def interpolate(first: torch.Tensor, second: torch.Tensor, fraction: torch.Tensor, method: str) -> torch.Tensor:
    """Interpolate numeric states or unit XYZW quaternions on their device."""
    if method in ("nearest", "previous"):
        return first
    alpha = fraction.to(dtype=first.dtype)
    while alpha.ndim < first.ndim:
        alpha = alpha.unsqueeze(-1)
    if method == "linear":
        return torch.lerp(first, second, alpha)
    if method != "slerp":
        raise ValueError(f"Unknown interpolation method: {method}")
    # Inputs are canonical unit quaternions, established during preprocessing.
    dot = (first * second).sum(dim=-1, keepdim=True)
    second = torch.where(dot < 0, -second, second)
    dot = dot.abs().clamp(max=1)
    angle = torch.acos(dot)
    denominator = torch.sin(angle).clamp_min(1e-7)
    curved = (torch.sin((1 - alpha) * angle) * first + torch.sin(alpha * angle) * second) / denominator
    result = torch.where(dot > 0.9995, torch.lerp(first, second, alpha), curved)
    return torch.nn.functional.normalize(result, dim=-1)
