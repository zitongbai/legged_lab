# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Create native motion sources from explicit types and configuration files."""

from pathlib import Path

from .base import MotionSource
from .lafan1 import Lafan1DatasetConfig, Lafan1MotionSource
from .motiondecode import MotionDecodeDatasetConfig, MotionDecodeMotionSource


def load_motion_source(source_type: str, config_path: str | Path) -> MotionSource:
    """Create a source without loading all motion frames into memory.

    Args:
        source_type: Native format (lafan1 or motiondecode).
        config_path: YAML path relative to the repository root or an absolute path.

    Returns:
        A motion source that discovers files now and converts episodes on demand.

    Raises:
        ValueError: The source type is unsupported or its configuration is invalid.
        FileNotFoundError: The configuration or selected source files do not exist.
    """
    match source_type:
        case "motiondecode":
            return MotionDecodeMotionSource(MotionDecodeDatasetConfig.from_yaml(config_path))
        case "lafan1":
            return Lafan1MotionSource(Lafan1DatasetConfig.from_yaml(config_path))
        case _:
            raise ValueError(f"Unsupported configured motion source type: {source_type!r}")
