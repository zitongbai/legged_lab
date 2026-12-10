# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Filesystem anchors for the Legged Lab repository."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
"""Directory containing the ``legged_lab`` package."""


def _resolve_repo_root() -> Path:
    """Return the repository root, identified by the project manifest and package layout it contains."""
    for candidate in (PACKAGE_DIR, *PACKAGE_DIR.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "legged_lab").is_dir():
            return candidate
    raise RuntimeError(
        f"Could not locate the Legged Lab repository root from {PACKAGE_DIR}. Expected an ancestor directory "
        "containing both 'pyproject.toml' and 'src/legged_lab'."
    )


REPO_ROOT = _resolve_repo_root()
"""Root directory of the Legged Lab repository."""

DATA_DIR = PACKAGE_DIR / "data"
"""Directory containing packaged robot assets."""

ROBOTS_DIR = DATA_DIR / "Robots"
"""Directory holding the robot assets, organized as ``<company>/<robot>``."""

DATASETS_DIR = REPO_ROOT / "datasets"
"""Directory holding the motion and robot datasets."""

MOTION_CONFIG_DIR = REPO_ROOT / "scripts" / "motion_lib" / "config"
"""Directory holding motion preprocessing script presets."""

TEMP_DIR = REPO_ROOT / "temp"
"""Directory for scratch files."""
