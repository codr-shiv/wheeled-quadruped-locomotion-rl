"""Where a robot is on the terrain grid (CP 8.1-8.2).

mjlab's ``terrain.terrain_types`` / ``terrain_levels`` are the column and row a robot was SPAWNED on.
A robot at 5 m/s crosses two or three 24 m tiles per episode, so anything that needs the tile under the
robot NOW (obstacle gates, strikes on obstacle tiles, the off-grid time-out) reads it from the position:

* ``grid_bounds(env)`` -> (x_min, x_max, y_min, y_max) of the sub-terrain grid (border excluded);
* ``tile_at(env)`` -> (row, col) long[B] of the tile under the base, -1 on the border;
* ``current_tile_ids(env)`` -> long[B] terrain-type index (TERRAIN_SHARES order) under the base, -1 off-grid;
* ``off_grid(env)`` -> bool[B], the base is on the flat border.

In curriculum mode the generator makes one column per sub-terrain (``len(sub_terrains)`` columns, rows =
difficulty) centred on the world origin; ``TerrainGenerator._get_sub_terrain_position`` is the reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _gen(env):
    t = env.scene.terrain
    if t is None or t.cfg.terrain_type != "generator" or t.cfg.terrain_generator is None:
        return None
    return t.cfg.terrain_generator


def grid_shape(env: "ManagerBasedRlEnv") -> tuple[int, int] | None:
    gen = _gen(env)
    if gen is None:
        return None
    cols = len(gen.sub_terrains) if gen.curriculum else gen.num_cols
    return int(gen.num_rows), int(cols)


def grid_bounds(env: "ManagerBasedRlEnv") -> tuple[float, float, float, float] | None:
    gen = _gen(env)
    if gen is None:
        return None
    rows, cols = grid_shape(env)
    sx, sy = float(gen.size[0]), float(gen.size[1])
    return -0.5 * rows * sx, 0.5 * rows * sx, -0.5 * cols * sy, 0.5 * cols * sy


def tile_at(env: "ManagerBasedRlEnv", xy: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, col) long[B] of the tile under ``xy`` (default: each robot's base); -1 when off the grid."""
    if xy is None:
        xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    gen = _gen(env)
    n = xy.shape[0]
    if gen is None:
        m1 = torch.full((n,), -1, dtype=torch.long, device=xy.device)
        return m1, m1.clone()
    rows, cols = grid_shape(env)
    x0, _, y0, _ = grid_bounds(env)
    r = torch.floor((xy[:, 0] - x0) / float(gen.size[0])).long()
    c = torch.floor((xy[:, 1] - y0) / float(gen.size[1])).long()
    bad = (r < 0) | (r >= rows) | (c < 0) | (c >= cols) | ~torch.isfinite(xy).all(-1)
    return torch.where(bad, -1, r), torch.where(bad, -1, c)


def current_tile_ids(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """long[B]: terrain-type index under the base now (columns follow ``sub_terrains`` order), -1 off-grid."""
    gen = _gen(env)
    _, c = tile_at(env)
    if gen is None or not gen.curriculum:
        return c if gen is None else torch.full_like(c, -1)
    return c


def off_grid(env: "ManagerBasedRlEnv", margin: float = 0.0) -> torch.Tensor:
    """bool[B]: the base has left the sub-terrain grid onto the border (``margin`` m beyond the edge)."""
    b = grid_bounds(env)
    p = env.scene["robot"].data.root_link_pos_w
    if b is None:
        return torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    x0, x1, y0, y1 = b
    out = (p[:, 0] < x0 - margin) | (p[:, 0] > x1 + margin) | (p[:, 1] < y0 - margin) | (p[:, 1] > y1 + margin)
    return out | ~torch.isfinite(p[:, :2]).all(-1)
