"""Generate triangle meshes for the Newton perceptive AMP environment."""

from __future__ import annotations

from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.utils import configclass


class AmpTerrainGenerator(TerrainGenerator):
    def __init__(self, cfg: AmpTerrainGeneratorCfg, device: str = "cpu"):
        for sub_cfg in cfg.sub_terrains.values():
            sub_cfg.convert_to_heightfield = False
        super().__init__(cfg, device)
        # Newton's MuJoCo exporter uses all mesh vertices to detect planar geometry.
        self.terrain_mesh.remove_unreferenced_vertices()


@configclass
class AmpTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type: type = AmpTerrainGenerator
