"""Kerb rings sub-terrain for stepping practice (one-shot v2): ``KerbRingsTerrainCfg``.

The v1 policy fell at every 10 cm kerb in MuJoCo: a kerb taller than the 8.6 cm wheel radius cannot
be rolled over, the robot has to lift its front legs, and the random terrain rows it trained on rarely
had a clean kerb. Each tile here is flat with concentric square kerb rings around the spawn point, so
every heading (the reset randomises yaw over +-pi) meets a kerb every ``spacing`` metres. Kerb height
ramps ``min_height -> max_height`` with the curriculum difficulty.

        top view                    side view of one kerb
    +--------------------+
    | +----------------+ |              +----+  z = h
    | | +------------+ | |              |    |
    | | |   spawn    | | |       _______|    |_______  z = 0
    | | +------------+ | |               width
    | +----------------+ |
    +--------------------+
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

_THICK = 1.0


@dataclass(kw_only=True)
class KerbRingsTerrainCfg(SubTerrainCfg):
    min_height: float = 0.07
    """Kerb height at difficulty 0, m."""
    max_height: float = 0.13
    """Kerb height at difficulty 1, m (difficulty 0.5 = 10 cm, the problem statement's obstacle)."""
    width: float = 0.3
    """Kerb width (depth along the travel direction), m."""
    first_radius: float = 1.5
    """Half side of the innermost ring, m (the spawn patch is clear)."""
    spacing: float = 2.5
    """Distance between rings, m."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        h = float(self.min_height) + float(difficulty) * (float(self.max_height) - float(self.min_height))
        cx, cy = sx / 2.0, sy / 2.0
        geoms = []
        ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
                               pos=(cx, cy, -_THICK / 2.0))
        geoms.append(TerrainGeometry(geom=ground, color=(0.50, 0.50, 0.55, 1.0)))
        w = float(self.width)
        r = float(self.first_radius)
        while r + w < min(sx, sy) / 2.0 - 0.5:
            for (px, py, hx, hy) in ((cx + r + w / 2, cy, w / 2, r + w), (cx - r - w / 2, cy, w / 2, r + w),
                                     (cx, cy + r + w / 2, r, w / 2), (cx, cy - r - w / 2, r, w / 2)):
                g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx, hy, (h + _THICK) / 2.0),
                                  pos=(px, py, h - (h + _THICK) / 2.0))
                geoms.append(TerrainGeometry(geom=g, color=(0.62, 0.58, 0.52, 1.0)))
            r += float(self.spacing)
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
