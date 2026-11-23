"""Full-width CURB sub-terrain (CG_V2_PLAN.md, B6): square rings of low bars around the spawn.

The existing ``obstacles`` sub-terrain scatters boxes, so a robot can often roll between them.
The xTerra obstacle test puts a ~10 cm bar ACROSS the whole lane, so the robot has to cross it:
lift the front, carry the trunk over it, and lift the rear. The spawn yaw is random (+-pi), so
bars along one axis would be parallel to the path half the time. Concentric square rings of bars
around the spawn are crossed whatever the heading.

    top view (8 x 8 tile)              side view of one bar
    +-------------------+
    | +---------------+ |                 depth
    | | +-----------+ | |                +-----+  z = h
    | | |   spawn   | | |        ________|     |________  z = 0
    | | +-----------+ | |
    | +---------------+ |
    +-------------------+

``h`` goes from ``height_range[0]`` to ``height_range[1]`` with the curriculum difficulty, with a
+-``height_jitter`` relative change per ring. Ring spacing and bar depth are random per tile. Box
geometry (as ``HfDropTerrainCfg``): exact vertical faces, which a heightfield cannot represent.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

_THICK = 1.0  # floor slab thickness


@dataclass(kw_only=True)
class CurbRingsTerrainCfg(SubTerrainCfg):
    """Concentric square rings of full-width bars (curbs / logs) around a flat spawn square."""

    height_range: tuple[float, float] = (0.04, 0.14)
    """Bar height at difficulty 0 and 1, in metres."""
    height_jitter: float = 0.2
    """Relative per-ring height change, uniform in +-height_jitter."""
    depth_range: tuple[float, float] = (0.10, 0.30)
    """Bar depth (along the direction of travel), in metres."""
    spacing_range: tuple[float, float] = (0.8, 1.6)
    """Distance between consecutive rings, in metres."""
    first_ring: float = 1.0
    """Half-size of the innermost ring (the spawn square inside it stays flat), in metres."""
    edge_margin: float = 0.3
    """No ring closer than this to the tile edge, in metres."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h0 = float(self.height_range[0]) + float(difficulty) * (float(self.height_range[1]) - float(self.height_range[0]))
        geoms = []
        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
            pos=(cx, cy, -_THICK / 2.0),
        )
        geoms.append(TerrainGeometry(geom=floor, color=(0.50, 0.50, 0.55, 1.0)))
        r_max = min(cx, cy) - float(self.edge_margin)
        r = float(self.first_ring)
        while True:
            depth = float(rng.uniform(*self.depth_range))
            if r + depth / 2.0 > r_max:
                break
            h = max(0.01, h0 * (1.0 + float(rng.uniform(-self.height_jitter, self.height_jitter))))
            L = r + depth / 2.0  # half-length so the four bars meet at the corners
            for (px, py, hx, hy) in ((cx, cy + r, L, depth / 2.0), (cx, cy - r, L, depth / 2.0),
                                     (cx + r, cy, depth / 2.0, L), (cx - r, cy, depth / 2.0, L)):
                g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx, hy, h / 2.0), pos=(px, py, h / 2.0))
                geoms.append(TerrainGeometry(geom=g, color=(0.62, 0.45, 0.30, 1.0)))
            r += float(rng.uniform(*self.spacing_range))
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
