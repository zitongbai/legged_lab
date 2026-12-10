# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain display geometry with independent face normals."""

import numpy as np
import trimesh
from pxr import UsdGeom

from isaaclab.sim import bind_visual_material, get_current_stage
from isaaclab.terrains import TerrainImporter


class FlatShadedTerrainImporter(TerrainImporter):
    """Render flat terrain faces while preserving collision and ray-casting geometry."""

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        """Split display vertices so tops and walls do not share smoothed normals."""
        super().import_mesh(name, mesh)
        stage = get_current_stage()
        parent = f"{self.cfg.prim_path}/{name}"
        UsdGeom.Imageable(stage.GetPrimAtPath(f"{parent}/mesh")).MakeInvisible()

        visual = UsdGeom.Mesh.Define(stage, f"{parent}/display")
        points = mesh.vertices[mesh.faces].reshape(-1, 3)
        visual.CreatePointsAttr(points)
        visual.CreateFaceVertexIndicesAttr(np.arange(len(points), dtype=np.int32))
        visual.CreateFaceVertexCountsAttr(np.full(len(mesh.faces), 3, dtype=np.int32))
        visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        bind_visual_material(str(visual.GetPath()), f"{parent}/visualMaterial")
