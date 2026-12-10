# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resample a canonical motion-only LeRobot dataset into a new dataset."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and resample the requested dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Absolute dataset path, or a path relative to legged_lab.paths.DATASETS_DIR.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New absolute dataset path, or a path relative to legged_lab.paths.DATASETS_DIR.",
    )
    parser.add_argument("--target-fps", required=True, type=int, help="Positive integer output FPS.")
    parser.add_argument(
        "--velocity-mode",
        choices=("forward", "central"),
        default="forward",
        help="Use forward differences (default) or central differences on the target time grid.",
    )
    args = parser.parse_args(argv)

    from legged_lab.motion_lib.preprocessing.transforms.resample import resample_dataset

    output = resample_dataset(args.input, args.output, args.target_fps, velocity_mode=args.velocity_mode)
    print(f"Resampled dataset written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
