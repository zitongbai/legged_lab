# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compute selected G1 body states with batched Newton FK."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and write an augmented motion dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, help="Input LeRobot dataset path, relative to DATASETS_DIR or absolute."
    )
    parser.add_argument(
        "--output", required=True, help="New LeRobot dataset path, relative to DATASETS_DIR or absolute."
    )
    parser.add_argument(
        "--body",
        action="append",
        required=True,
        help="Exact G1 body/link name to save; repeat this option to set the stored body order.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        choices=("pos", "quat", "vel", "ang_vel"),
        default=["pos", "quat"],
        help=(
            "Outputs (default: pos quat). pos/quat use link frames; vel is link-origin world linear velocity; "
            "ang_vel is world angular velocity."
        ),
    )
    parser.add_argument("--num-envs", type=int, default=1024, help="Number of frames evaluated in parallel.")
    parser.add_argument("--device", default="cuda:0", help="Newton simulation device (default: cuda:0).")
    args = parser.parse_args(argv)

    from legged_lab.motion_lib.preprocessing.transforms.augment_body import augment_body_dataset

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    output = augment_body_dataset(
        args.input,
        args.output,
        body_names=args.body,
        fields=args.fields,
        num_envs=args.num_envs,
        device=args.device,
    )
    print(f"Augmented dataset written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
