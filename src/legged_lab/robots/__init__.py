# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot configurations and actuator models for Legged Lab.

The configurations are vendored from the ``legged_lab`` project (Apache-2.0,
https://github.com/zitongbai/legged_lab). The USD files they reference live under
``legged_lab/data/Robots`` and are resolved through :mod:`legged_lab.paths`.
"""

from isaaclab.utils.module import lazy_export

lazy_export()
