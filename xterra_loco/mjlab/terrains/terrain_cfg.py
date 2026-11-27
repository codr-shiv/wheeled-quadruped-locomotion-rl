"""The CP 8.2 terrain grid: 7 types, 20 rows of 24 m tiles, 150 m border.

Sub-terrain names are exactly the keys of ``curriculum_cfg.TERRAIN_SHARES`` (one column each, curriculum
mode), so ``xt_state.tile_mask`` / ``tile_ids`` and ``grid.current_tile_ids`` index them by name. Every
range comes from curriculum_cfg; rows ramp difficulty 0 -> 1.

| name           | generator                          | row 0 -> row 19                          |
| flat           | BoxFlatTerrainCfg                  | -                                        |
| random_rough   | RampedRoughTerrainCfg              | bumps ROUGH_RANGE (0.5 -> 10 cm)         |
| slopes         | UpDownPyramidSlopeTerrainCfg       | 0 -> SLOPE_DEG; up pyramid even rows, down odd |
| blocks         | HfDiscreteObstaclesTerrainCfg      | BLOCKS_RANGE (4 -> 14 cm)                |
| kerbs          | KerbRingsTerrainCfg                | KERB_RANGE (7 -> 13 cm), every KERB_SPACING |
| step_downs     | HfDropPlatformTerrainCfg           | STEP_DOWN_RANGE (5 -> 10 cm)             |
| fast_obstacles | FastObstacleRunsTerrainCfg         | FAST_OBSTACLE_RANGE (4 -> 16 cm)         |

The starter's 2 m cliff and 25 deg slopes are gone (guide WP3 step 2). Heightfield ``horizontal_scale``
0.2 m and the v2 scattered-block layout (150 blocks of 0.4-1.2 m, 2 m spawn platform) are kept from v2.
"""

from __future__ import annotations

import math

from mjlab.terrains import BoxFlatTerrainCfg, HfDiscreteObstaclesTerrainCfg, TerrainGeneratorCfg

from xterra_loco.mjlab.terrains.drop_terrain import HfDropPlatformTerrainCfg
from xterra_loco.mjlab.terrains.kerb_terrain import KerbRingsTerrainCfg
from xterra_loco.mjlab.terrains.obstacle_terrains import (
    FastObstacleRunsTerrainCfg,
    RampedRoughTerrainCfg,
    UpDownPyramidSlopeTerrainCfg,
)

HF_SCALE = 0.2   # v2: the measured MJ_MAXCONPAIR bound for heightfields


def make_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
    # imported here: importing the dhav1w package registers the task, which builds the env, which imports us
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    rows, border = C.TERRAIN_ROWS, C.TERRAIN_BORDER
    if play:
        rows, border = 5, 10.0
    sh = C.TERRAIN_SHARES
    subs = {
        "flat": BoxFlatTerrainCfg(proportion=sh["flat"]),
        "random_rough": RampedRoughTerrainCfg(
            proportion=sh["random_rough"], noise_range=C.ROUGH_RANGE, noise_step=0.005, downsampled_scale=HF_SCALE,
            horizontal_scale=HF_SCALE),
        "slopes": UpDownPyramidSlopeTerrainCfg(
            proportion=sh["slopes"], slope_range=(0.0, math.tan(math.radians(C.SLOPE_DEG))), platform_width=3.0,
            horizontal_scale=HF_SCALE, num_rows=rows),
        "blocks": HfDiscreteObstaclesTerrainCfg(
            proportion=sh["blocks"], obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=C.BLOCKS_RANGE, num_obstacles=150, platform_width=2.0, horizontal_scale=HF_SCALE),
        "kerbs": KerbRingsTerrainCfg(proportion=sh["kerbs"], min_height=C.KERB_RANGE[0], max_height=C.KERB_RANGE[1],
                                     spacing=C.KERB_SPACING),
        "step_downs": HfDropPlatformTerrainCfg(
            proportion=sh["step_downs"], min_drop=C.STEP_DOWN_RANGE[0], drop_height=C.STEP_DOWN_RANGE[1],
            platform_size=3.0, horizontal_scale=HF_SCALE),
        "fast_obstacles": FastObstacleRunsTerrainCfg(
            proportion=sh["fast_obstacles"], min_height=C.FAST_OBSTACLE_RANGE[0], max_height=C.FAST_OBSTACLE_RANGE[1],
            spacing=C.KERB_SPACING),
    }
    assert tuple(subs) == tuple(C.TERRAIN_SHARES), "sub-terrain names must equal TERRAIN_SHARES keys, same order"
    return TerrainGeneratorCfg(
        seed=42,
        size=(C.TILE_SIZE, C.TILE_SIZE),
        border_width=border,
        num_rows=rows,
        num_cols=len(subs),
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains=subs,
    )
