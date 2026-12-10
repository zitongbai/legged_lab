# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulator-independent configuration for indexed LeRobot v3 reading."""

from dataclasses import dataclass, field
from typing import Literal, get_args

MotionSamplingMode = Literal["uniform_frame", "uniform_episode", "weighted", "shuffle", "sequential", "adaptive"]
SAMPLING_MODES = get_args(MotionSamplingMode)


@dataclass
class LeRobotSourceCfg:
    """One immutable dataset revision. Relative roots use ``DATASETS_DIR``.

    A local root is read without downloading. With ``root=None``, metadata and
    shards are fetched through the official Hugging Face cache. The first numeric
    query prepares memory-mapped Arrow files for the complete source; episode
    selection changes sampling eligibility without renumbering source rows.
    ``episodes`` selects original episode IDs, without a per-frame index map.
    """

    repo_id: str
    root: str | None = None
    revision: str | None = None
    episodes: tuple[int, ...] | None = None


@dataclass
class MotionReadCfg:
    """Feature projection and temporal query contract.

    Offsets are episode-relative seconds [s]. Each result has shape [B, T, ...],
    even for a single timestamp. Interpolation defaults to nearest frame;
    ``previous`` holds the latest frame at or before the requested time.
    ``slerp`` expects normalized XYZW quaternions in the last dimension.
    Boundary clamping always emits a per-feature ``_is_pad`` mask.
    With ``boundary="error"``, samplers restrict anchors to complete windows;
    explicit queries outside episode bounds still raise an error.
    """

    offsets: dict[str, tuple[float, ...]]
    interpolation: dict[str, Literal["nearest", "previous", "linear", "slerp"]] = field(default_factory=dict)
    boundary: Literal["clamp", "error"] = "clamp"
    video_tolerance_s: float = 1.0e-4


@dataclass
class MotionLibraryCfg:
    """Output and video limits; numeric Arrow files are memory mapped on demand."""

    max_batch_bytes: int = 256 * 1024**2
    video_backend: Literal["pyav", "torchcodec"] = "pyav"
    video_decoder_cache_size: int = 8
    max_video_frames_per_call: int = 64
    max_video_span_s: float = 1.0


@dataclass
class MotionSamplingCfg:
    """Sampling policy, separate from storage and loading.

    Random policies sample with replacement. Source
    weights set source probabilities; absent weights use eligible frame counts.
    Episodes and sources without eligible frames have zero sampling probability.
    Sequential and shuffled passes visit every eligible anchor once per epoch.
    Adaptive sampling uses disjoint bins, random starts and external priorities.
    Episode priorities multiply the selected episode base (``length`` or
    ``uniform``); ``episode_uniform_ratio`` mixes that distribution with a
    uniform distribution over episodes that have legal windows. Bin priorities
    mix with a frame-uniform base using ``uniform_ratio``. External episode
    weight arrays follow the sampler's ``sampling_episode_ids`` order.
    In a motion manager, seed=None inherits the resolved environment seed;
    the manager also supplies global rank/world_size and derives consumer seeds.
    Standalone samplers require an explicit non-negative seed and process context.
    """

    mode: MotionSamplingMode = "uniform_frame"
    source_weights: tuple[float, ...] | None = None
    seed: int | None = None
    rank: int = 0
    world_size: int = 1
    bin_duration_s: float = 1.0
    uniform_ratio: float = 0.1
    episode_base: Literal["uniform", "length"] | None = None
    episode_uniform_ratio: float = 0.0
