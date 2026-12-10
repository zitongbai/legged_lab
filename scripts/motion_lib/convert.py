# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert a configured native motion source into a canonical LeRobot dataset."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    """Select a source configuration and export its motion episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        choices=("lafan1", "motiondecode"),
        help="Native dataset format.",
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="YAML path, absolute or relative to scripts/motion_lib/config (for example, lafan1/g1.yaml).",
    )
    parser.add_argument(
        "--output", required=True, help="New LeRobot dataset path, relative to DATASETS_DIR or absolute."
    )
    parser.add_argument(
        "--repo-id", required=True, help="LeRobot dataset identifier, for example legged-lab/lafan1-g1."
    )
    args = parser.parse_args(argv)

    from legged_lab.motion_lib.preprocessing.lerobot import write_lerobot_dataset
    from legged_lab.motion_lib.preprocessing.sources import load_motion_source
    from legged_lab.paths import MOTION_CONFIG_DIR

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config_path = args.config.expanduser()
    if not config_path.is_absolute():
        config_path = MOTION_CONFIG_DIR / config_path
    source = load_motion_source(args.source, config_path.resolve())
    output = write_lerobot_dataset(source, repo_id=args.repo_id, root=args.output)
    print(f"Converted {len(source)} motion episodes to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
