"""Sub-terrains of the CP 8.2 grid that mjlab does not ship in the needed form.

* ``RampedRoughTerrainCfg`` -- random rough ground whose bump height ramps with the row
  (CP 8.2: 0.5 cm at row 0 -> 10 cm at row 19). mjlab's ``HfRandomUniformTerrainCfg`` either ignores the
  difficulty (v2 trained on full 10 cm bumps in every row) or ramps from exactly flat.
* ``UpDownPyramidSlopeTerrainCfg`` -- "slopes (up and down pyramids)" in ONE generator entry named
  ``slopes``: even rows are a raised pyramid (spawn on top, drive down), odd rows an inverted one (spawn in
  the pit, drive up), so every difficulty band has both and the tile name equals the ``TERRAIN_SHARES`` key
  (``xt_state.tile_mask(env, ("slopes",))`` works without an alias).
* ``FastObstacleRunsTerrainCfg`` -- the CP 8.2 fast-obstacle runs: a flat 24 m tile with concentric square
  rings of blocks (4 -> 16 cm with the row) every ``spacing`` metres, each straight ring side broken into
  blocks with gaps. A robot driving straight in any direction (reset yaw is random) meets a block row about
  every 2.5 m all the way to the tile edge, and a strike can be one wheel, a pair, or all four (block ends
  and gaps). Box geoms, sharp edges: a heightfield would turn a 16 cm face into a one-cell 0.2 m ramp,
  which the edge-strike detector (normal > 45 deg from vertical) never sees. The block count is kept near
  the kerb tile's (about 50 boxes a tile): every terrain geom adds ~30 broadphase pairs per world.

Geometry choices that are not design numbers (block lengths, gap lengths, bar depth) are named below and
listed as open in the environment report; the heights, spacing and tile size come from curriculum_cfg.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

_THICK = 1.0

# Not in CP/RR (layout only; see module docstring; reported as open). Block depth along travel and the
# clear spawn patch = kerb_terrain's width and first_radius; block and gap lengths chosen so a ring side
# has 1-5 blocks (geom budget) and gaps wider than the 0.4 m wheel track (a robot can pass a gap clean).
FAST_BAR_DEPTH_M = 0.3
FAST_BLOCK_LEN_M = (1.5, 4.0)
FAST_GAP_LEN_M = (0.5, 1.5)
FAST_FIRST_RADIUS_M = 1.5


@dataclass(kw_only=True)
class RampedRoughTerrainCfg(HfRandomUniformTerrainCfg):
    """Random uniform bumps whose top height ramps ``noise_range[0] -> noise_range[1]`` with difficulty
    (heights drawn in [0, h(d)])."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        lo, hi = float(self.noise_range[0]), float(self.noise_range[1])
        h = lo + float(difficulty) * (hi - lo)
        h = max(self.noise_step, round(h / self.noise_step) * self.noise_step)
        inner = HfRandomUniformTerrainCfg(
            proportion=self.proportion, size=self.size, noise_range=(0.0, h), noise_step=self.noise_step,
            downsampled_scale=self.downsampled_scale, horizontal_scale=self.horizontal_scale,
            vertical_scale=self.vertical_scale, base_thickness_ratio=self.base_thickness_ratio,
            border_width=self.border_width, scale_with_difficulty=False,
        )
        return inner.function(1.0, spec, rng)


@dataclass(kw_only=True)
class UpDownPyramidSlopeTerrainCfg(HfPyramidSlopedTerrainCfg):
    """Pyramid slopes, up on even rows and down (inverted) on odd rows. ``num_rows`` must equal the
    generator's, so the row index can be recovered from the difficulty."""

    num_rows: int = 20

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        row = int(round(float(difficulty) * max(self.num_rows - 1, 1)))
        inner = HfPyramidSlopedTerrainCfg(
            proportion=self.proportion, size=self.size, slope_range=self.slope_range,
            platform_width=self.platform_width, inverted=bool(row % 2), border_width=self.border_width,
            horizontal_scale=self.horizontal_scale, vertical_scale=self.vertical_scale,
            base_thickness_ratio=self.base_thickness_ratio,
        )
        return inner.function(difficulty, spec, rng)


@dataclass(kw_only=True)
class FastObstacleRunsTerrainCfg(SubTerrainCfg):
    """Flat tile with dashed square rings of blocks every ``spacing`` m around the spawn."""

    min_height: float = 0.04
    """Block height at difficulty 0, m."""
    max_height: float = 0.16
    """Block height at difficulty 1, m."""
    spacing: float = 2.5
    """Distance between rings, m."""
    first_radius: float = FAST_FIRST_RADIUS_M
    depth: float = FAST_BAR_DEPTH_M
    block_len: tuple[float, float] = FAST_BLOCK_LEN_M
    gap_len: tuple[float, float] = FAST_GAP_LEN_M
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def height(self, difficulty: float) -> float:
        return float(self.min_height) + float(difficulty) * (float(self.max_height) - float(self.min_height))

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h = self.height(difficulty)
        geoms = []
        ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
                               pos=(cx, cy, -_THICK / 2.0))
        geoms.append(TerrainGeometry(geom=ground, color=(0.50, 0.50, 0.55, 1.0)))
        w = float(self.depth)
        hz = (h + _THICK) / 2.0
        zc = h - hz

        def side(x0: float, y0: float, ux: float, uy: float, length: float) -> None:
            """Blocks along a straight side starting at (x0, y0) in direction (ux, uy)."""
            s = float(rng.uniform(0.0, self.gap_len[1]))
            while s < length - 0.2:
                L = min(float(rng.uniform(*self.block_len)), length - s)
                if L > 0.2:
                    m = s + L / 2.0
                    px, py = x0 + ux * m, y0 + uy * m
                    hx, hy = (L / 2.0, w / 2.0) if ux else (w / 2.0, L / 2.0)
                    g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx, hy, hz), pos=(px, py, zc))
                    geoms.append(TerrainGeometry(geom=g, color=(0.62, 0.58, 0.52, 1.0)))
                s += L + float(rng.uniform(*self.gap_len))

        r = float(self.first_radius)
        while r + w < min(sx, sy) / 2.0 - 0.5:
            a = r + w / 2.0            # centre line of the ring side
            n = 2.0 * (r + w)          # side length (outer corners included)
            side(cx - r - w, cy + a, 1.0, 0.0, n)     # +y side, along x
            side(cx - r - w, cy - a, 1.0, 0.0, n)     # -y side
            side(cx + a, cy - r - w, 0.0, 1.0, n)     # +x side, along y
            side(cx - a, cy - r - w, 0.0, 1.0, n)     # -x side
            r += float(self.spacing)
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
