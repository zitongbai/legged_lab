"""Command-line entry point for the Viser motion dataset viewer."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> None:
    """Visualize a local LeRobot motion dataset or a configured native motion source."""
    parser = argparse.ArgumentParser(description="Visualize one Legged Lab robot motion dataset in Viser.")
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Local LeRobot v3 dataset directory, relative to DATASETS_DIR or absolute.",
    )
    parser.add_argument(
        "--source",
        choices=("lafan1", "motiondecode"),
        help="Native motion source type (used together with --config).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Native source YAML path, absolute or relative to scripts/motion_lib/config.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Interface on which Viser listens.")
    parser.add_argument("--port", default=8080, type=int, help="TCP port used by the Viser 3D page.")
    parser.add_argument(
        "--page-size",
        default=50,
        type=int,
        help="Maximum number of motion IDs shown on one page.",
    )
    args = parser.parse_args(argv)

    has_dataset = args.dataset is not None
    has_source = args.source is not None or args.config is not None
    if has_dataset == has_source:
        parser.error("Specify either --dataset <lerobot_dir> or both --source and --config.")
    if has_source and (args.source is None or args.config is None):
        parser.error("--source and --config must be specified together.")

    from legged_lab.motion_lib.preprocessing.sources import load_motion_source
    from legged_lab.motion_lib.preprocessing.viewer.app import MotionViewerApp
    from legged_lab.motion_lib.preprocessing.viewer.dataset import LeRobotViewerDataset
    from legged_lab.paths import MOTION_CONFIG_DIR

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if has_dataset:
        dataset = LeRobotViewerDataset(args.dataset)
        name = str(args.dataset)
    else:
        config_path = args.config.expanduser()
        if not config_path.is_absolute():
            config_path = MOTION_CONFIG_DIR / config_path
        dataset = load_motion_source(args.source, config_path)
        name = f"{args.source}:{args.config}"

    app = MotionViewerApp(
        dataset,
        name=name,
        host=args.host,
        port=args.port,
        page_size=args.page_size,
    )
    app.run()


if __name__ == "__main__":
    main()
