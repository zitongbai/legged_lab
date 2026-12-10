# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task-level motion consumers over the shared motion library."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from legged_lab.motion_lib.runtime.config import (
    LeRobotSourceCfg,
    MotionLibraryCfg,
    MotionReadCfg,
    MotionSamplingCfg,
)


@configclass
class MotionDataTermCfg:
    """Configure a consumer with independent sampling and batch progress."""

    class_type: str = "legged_lab.managers.motion_data_manager:MotionDataTerm"
    """Implementation resolved when the manager constructs its terms."""

    sources: tuple[str, ...] = MISSING
    """Source names in the manager's library; defines output source_index order."""

    read: MotionReadCfg = MISSING
    """Required fields, per-field offsets [s], interpolation and boundary rules."""

    sampling: MotionSamplingCfg = MotionSamplingCfg()
    """Source/episode/frame policy. None seed inherits env.cfg.seed; an integer overrides it.

    The manager supplies launcher RANK/WORLD_SIZE and derives independent seeds
    from the base seed and term name before any sampling.
    """

    batch_size: int = 256
    """Default number of windows returned by sample()."""

    repeat: bool = True
    """Start another epoch after an exhausted sequential or shuffled pass."""

    drop_last: bool = False
    """Discard an incomplete final batch in sequential or shuffled passes."""

    output_device: str | None = None
    """Default batch destination. None keeps CPU tensors."""


@configclass
class MotionDataManagerCfg:
    """Shared data sources and task consumer terms."""

    sources: dict[str, LeRobotSourceCfg] = MISSING
    library: MotionLibraryCfg = MotionLibraryCfg()
    terms: dict[str, MotionDataTermCfg] = MISSING
