# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generated rough terrain preset for perceptive AMP tasks."""

from isaaclab.terrains import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    MeshPlaneTerrainCfg,
)

from ..amp_terrain_generator import AmpTerrainGeneratorCfg

AMP_ROUGH_TERRAINS_CFG = AmpTerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=40.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.25, convert_to_heightfield=False),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.25,
            noise_range=(0.02, 0.10),
            noise_step=0.02,
            border_width=0.25,
            convert_to_heightfield=False,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.25,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
            convert_to_heightfield=False,
        ),
        "hf_pyramid_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.25,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
            convert_to_heightfield=False,
        ),
    },
)
