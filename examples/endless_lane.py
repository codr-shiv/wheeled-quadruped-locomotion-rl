"""Endless steering lane (4 m wide, every feature <= 10 cm) built from the terrains in this gym-quadruped checkout.

The lane is a chain of 25 m tiles that never ends: when a tile is 8 m behind the robot it jumps to the front
(random order) and gets a NEW random obstacle layout. Each layout is dense and has a guaranteed
robot-wide way through (grid search over the robot's 0.58 m width, re-drawn until one exists):
  corridor  a winding ``gap``-wide corridor (default 1.0 m), obstacles packed everywhere else
  gates     rows across the lane with one ``gap``-wide opening, shifting 0.5-1.2 m every 2.5-3.5 m
Low plates (3-5 cm) may sit on the path (drive over); anything taller stays off it.

Tiles, 25 m each (ground shapes from gym-quadruped scenes, rescaled so obstacles on them stay <= 10 cm;
names and colours say what the ground looks like, the contact physics is unchanged: soil / mud / ice patches
from scene_mj_soft / scene_slippery, the wheel's own friction everywhere else):
  A sand            shape of scene_mjp_rough (<= 4 cm)            corridor  boulders, boxes, plates
  B rough grass     shape of scene_myo_rough (<= 4 cm)            gates     boxes, boulders, logs; plates between
  C uneven grass    gym-quadruped perlin hills (<= 4 cm)          corridor  boxes, boulders, logs, plates (dense)
  D grass           flat                                          gates     boxes, boulders; plate field between
  E road            shape of scene_qrs_rough_surface (<= 4 cm)    corridor  everything, tightest
  F soil 0-6 m, mud 6-12 m                                        corridor  boulders, boxes
    marble (slippery ice, mu 0.03) 12-19 m clear: hold straight; 19-25 m marble left / grass right, one gate
  G concrete ramp   0 -> 10 cm over 3 m, plateau, 10 cm drop at 6 m, then a boulder/plate corridor
The first 12.5 m of a heightfield tile is sampled from its source scene and mirrored for the second half.
draw_labels() puts one sign (SAND, GRASS, ...) beside the lane where each surface starts. Obstacle density =
``density`` (0..1; Terrain.py passes gamma): 0 places no obstacles, 1 all of them; a change re-lays the tiles ahead.
Obstacle shapes / size ranges from scene_myo_obstacles (boxes), scene_myo_boulders (half-buried rocks),
scene_myo_stones (plates), plus logs.

Build (writes gym_quadruped/robot_model/scene_dash_endless.xml + .npz):
    python examples/endless_lane.py [--seed N] [--gap 1.0] [--density 1.0]
Drive (Terrain.py viewer, transmitter or keyboard):
    python3 ~/Desktop/code/xterra/ultimate_test/scripts/teleop_dash.py --rc --model <final.pt>
At runtime ``EndlessLane(model, data).update(viewer)`` is called every policy tick (Terrain.STEP_HOOKS).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

import make_dash_lane as src  # load(), height(), resampling helpers and constants
import ramps  # ramp course 15/20/25 deg up and down (tile 'H ramps')

RM = src.RM
OUT = RM / 'scene_dash_endless.xml'
HW, CAP, BASE_CAP, TALL, DX, TAPER = src.HW, src.CAP, src.BASE_CAP, src.TALL, src.DX, src.TAPER
ROBOT_HALF_W = src.ROBOT_HALF_W
TILE = 25.0
START_END = 6.0          # flat start pad from -8 to 6 m; tiles begin at 6 m
BEHIND = 8.0             # recycle a tile once its end is this far behind the robot
PARK_Z = -5.0
SINK = 0.15              # boxes / plates reach this far below their base so they can sit lower if needed

TILES = {  # name: base, layout spec   (x along the 25 m tile)
    'A sand': dict(base=('hf', 'mjp_rough', -7.0), layout=[('corridor', 0, 25, {'boulder': .6, 'box': .25, 'plate': .15}, 0.9)]),
    'B rough grass': dict(base=('hf', 'myo_rough', 4.5), layout=[('gates', 0, 25, {'box': .5, 'boulder': .3, 'log': .2}, 0.25)]),
    'C uneven grass': dict(base=('hf', 'perlin', 2.0), layout=[('corridor', 0, 25, {'box': .35, 'boulder': .35, 'log': .15, 'plate': .15}, 1.2)]),
    'D grass': dict(base=('flat',), layout=[('gates', 0, 25, {'box': .7, 'boulder': .3}, 0.6)]),
    'E road': dict(base=('hf', 'qrs_rough_surface', 1.5), layout=[('corridor', 0, 25, {'box': .3, 'boulder': .3, 'log': .2, 'plate': .2}, 1.5)]),
    'F soil mud marble': dict(base=('patches',), layout=[('corridor', 0, 12, {'boulder': .6, 'box': .4}, 0.8),
                                                         ('gate1', 19, 25, {'box': 1.0}, 0.0)]),
    'G concrete ramp': dict(base=('ramp',), layout=[('corridor', 6, 25, {'boulder': .6, 'plate': .4}, 0.9)]),
    # ramp course (examples/ramps.py): up 15 / 20 / 25 deg then down 15 / 20 / 25 deg, 4 m flats, no obstacles.
    # Longer than the other tiles (~46.5 m); every tile carries its own length.
    'H ramps': dict(base=('ramps',), layout=[], length=round(ramps.length(), 3)),
}


def tile_len(name):
    return float(TILES[name].get('length', TILE))

KIND_MAT = {'box': 'lane_box', 'boulder': 'lane_rock', 'log': 'lane_log', 'plate': 'lane_stone'}
GROUND_RGBA = {  # heightfield / ramp tiles: muted natural colours (looks only). Terrain.py's lights show colours
    # ~1.5x brighter, so these are darker than the surface's real colour
    'A sand': '0.5 0.44 0.33 1',          # dry sand
    'B rough grass': '0.32 0.31 0.19 1',   # dry, rough grassland
    'C uneven grass': '0.16 0.24 0.11 1',   # meadow grass (darker than the flat grass)
    'E road': '0.13 0.13 0.14 1',          # asphalt
    'G concrete ramp': '0.4 0.4 0.38 1',  # concrete
    'H ramps': '0.42 0.4 0.36 1',          # concrete
}
# Signs beside the lane, one where each surface starts: tile -> (x in tile, side +1 left / -1 right, text).
LABELS = {
    'A sand': [(0, 1, 'SAND')], 'B rough grass': [(0, 1, 'ROUGH GRASS')], 'C uneven grass': [(0, 1, 'UNEVEN GRASS')],
    'D grass': [(0, 1, 'GRASS')], 'E road': [(0, 1, 'ROAD')],
    'F soil mud marble': [(0, 1, 'SOIL'), (6, 1, 'MUD'), (12, 1, 'MARBLE'), (19, -1, 'GRASS')],
    'G concrete ramp': [(0, 1, 'CONCRETE')],
    'H ramps': [(ramps.LEAD, 1, 'RAMPS UP 15/20/25'), (ramps.segments()[7][1], 1, 'RAMPS DOWN 15/20/25')],
}


def f3(v):
    return ' '.join(f'{x:.6g}' for x in v)


def shape(rng, kind):
    u = rng.uniform
    if kind == 'box':
        return dict(kind=kind, sx=u(0.15, 0.45), sy=u(0.15, 0.45), h=u(0.06, 0.10))
    if kind == 'boulder':
        return dict(kind=kind, rx=u(0.04, 0.125), ry=u(0.04, 0.125), h=u(0.05, 0.10))
    if kind == 'log':
        return dict(kind=kind, len=u(0.5, 1.0), h=u(0.08, 0.10))
    return dict(kind='plate', sx=u(0.35, 0.6), sy=u(0.35, 0.6), h=u(0.03, 0.05))


def radius(s):
    if s['kind'] in ('box', 'plate'):
        return 0.5 * math.hypot(s['sx'], s['sy'])
    if s['kind'] == 'boulder':
        return max(s['rx'], s['ry'])
    return 0.5 * s['len'] + s['h'] / 2


# ------------------------------------------------------------------------------------------------------------
# Build: scene XML + sidecar (tile heightmaps, obstacle slots)
# ------------------------------------------------------------------------------------------------------------
def tile_height(base, length=TILE):
    """Height map (rows = y from -HW, cols = x from 0) of a tile's base, local coordinates."""
    xs = np.arange(0.0, length + 1e-9, DX)
    ys = np.arange(-HW, HW + 1e-9, DX)
    kind = base[0]
    if kind == 'hf':
        m, d = src.load(base[1])
        half = xs[xs <= TILE / 2 + 1e-9]  # sample half a tile, mirror it: 25 m without running off the source
        Hh = np.array([[src.height(m, d, base[2] + x, y) for x in half] for y in ys])
        H = np.concatenate([Hh, Hh[:, ::-1][:, len(half) * 2 - len(xs):]], axis=1)
        H = H - H.min()
        if H.max() > BASE_CAP:
            H *= BASE_CAP / H.max()
        wx = np.clip(np.minimum(xs, TILE - xs) / TAPER, 0.0, 1.0)
        wy = np.clip(np.minimum(ys + HW, HW - ys) / TAPER, 0.0, 1.0)
        return np.clip(H * wx[None, :] * wy[:, None], 0.0, None)
    if kind == 'ramps':
        return np.tile(ramps.height(xs), (len(ys), 1)).astype(np.float32)
    if kind == 'ramp':
        prof = np.where(xs < 3.0, CAP * xs / 3.0, np.where(xs < 6.0, CAP, 0.0))
        return np.tile(prof, (len(ys), 1))
    return np.zeros((len(ys), len(xs)))


def build(seed, gap, density):
    rng = np.random.default_rng(seed)
    patch = {}
    for kind, (scene, gname) in src.PATCH_SRC.items():
        m, _ = src.load(scene)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        patch[kind] = (f'friction="{f3(m.geom_friction[g])}" condim="{m.geom_condim[g]}" priority="{m.geom_priority[g]}" '
                       f'solref="{f3(m.geom_solref[g])}" solimp="{f3(m.geom_solimp[g])}"')
    assets, bodies, slots_meta, heights = [], [], [], {}
    vis = 'contype="0" conaffinity="0" group="2"'

    def lbox(x0, x1, y0, y1, top, mat, extra=''):
        return (f'<geom type="box" pos="{f3(((x0 + x1) / 2, (y0 + y1) / 2, top - 0.1))}" '
                f'size="{f3(((x1 - x0) / 2, (y1 - y0) / 2, 0.1))}" material="{mat}" {extra}/>')

    for ti, (tname, spec) in enumerate(TILES.items()):
        L = tile_len(tname)
        H = tile_height(spec['base'], L)
        heights[tname] = H
        g = []
        base = spec['base'][0]
        if base in ('hf', 'ramp'):
            zr = max(float(H.max()), 1e-4)
            hn = f'lane_hf_{ti}'
            assets.append(f'<hfield name="{hn}" nrow="{H.shape[0]}" ncol="{H.shape[1]}" size="{f3((TILE / 2, HW, zr, 0.1))}" '
                          f'elevation="{" ".join(f"{v / zr:.5f}" for v in H[::-1].reshape(-1))}"/>')  # first row = +y
            mat = f'lane_ground_{ti}' if tname in GROUND_RGBA else 'lane_rough'
            g.append(f'<geom type="hfield" hfield="{hn}" pos="{f3((TILE / 2, 0, 0))}" material="{mat}"/>')
        elif base == 'ramps':
            g += ramps.geoms(HW, f'lane_ground_{ti}', f3)
        elif base == 'flat':
            g.append(lbox(0, TILE, -HW, HW, 0.0, 'lane_deck'))
        else:  # patches
            g += [lbox(0, 6, -HW, HW, 0.0, 'lane_soil', patch['soil']), lbox(6, 12, -HW, HW, 0.0, 'lane_mud', patch['mud']),
                  lbox(12, 19, -HW, HW, 0.0, 'lane_ice', patch['ice']), lbox(19, 25, 0.0, HW, 0.0, 'lane_ice', patch['ice']),
                  lbox(19, 25, -HW, 0.0, 0.0, 'lane_deck')]
        for s in (-1, 1):  # ground beside the lane + lane edge lines
            g.append(lbox(0, L, min(s * HW, s * 12), max(s * HW, s * 12), 0.0, 'lane_side'))
            g.append(f'<geom type="box" pos="{f3((L / 2, s * HW, 0.0015))}" size="{f3((L / 2, 0.03, 0.001))}" '
                     f'rgba="1 1 1 1" {vis}/>')
            g.append(f'<geom type="cylinder" pos="{f3((0, s * (HW + 0.4), 0.25))}" size="0.03 0.25" rgba="1 0.85 0.1 1" {vis}/>')
        x_init = START_END + sum(tile_len(n) for n in list(TILES)[:ti])
        bodies.append(f'<body name="lane_tile_{ti}" mocap="true" pos="{f3((x_init, 0, 0))}">\n      '
                      + '\n      '.join(g) + '\n    </body>')
        # obstacle slots for this tile: enough for its densest layout
        for (layout, x0, x1, mix, dens) in spec['layout']:
            area = (x1 - x0) * 2 * HW
            if layout == 'corridor':
                n = int(math.ceil(dens * density * area * 1.1))
                kinds, w = zip(*mix.items())
                pick = rng.choice(kinds, size=n, p=np.array(w) / sum(w))
            else:  # gates rows (+ plate field)
                rows = int(math.ceil((x1 - x0) / 2.5))
                kinds, w = zip(*mix.items())
                pick = list(rng.choice(kinds, size=rows * 14, p=np.array(w) / sum(w)))
                pick += ['plate'] * int(math.ceil(dens * density * area * 1.1))
            for k in pick:
                s = shape(rng, str(k))
                s.update(tile=tname, layout_x0=x0)
                i = len(slots_meta)
                nm = f'lane_o_{s["kind"]}_{i}'
                if s['kind'] in ('box', 'plate'):
                    hz = (s['h'] + SINK) / 2
                    geom = f'<geom name="{nm}" type="box" size="{f3((s["sx"] / 2, s["sy"] / 2, hz))}" material="{KIND_MAT[s["kind"]]}"/>'
                    s['zoff'] = hz
                elif s['kind'] == 'boulder':
                    geom = f'<geom name="{nm}" type="ellipsoid" size="{f3((s["rx"], s["ry"], s["h"]))}" material="lane_rock"/>'
                    s['zoff'] = s['h']
                else:
                    r = s['h'] / 2
                    geom = f'<geom name="{nm}" type="cylinder" size="{f3((r, s["len"] / 2))}" euler="0 1.5707963 0" material="lane_log"/>'
                    s['zoff'] = r
                bodies.append(f'<body name="{nm}_b" mocap="true" pos="0 0 {PARK_Z}">{geom}</body>')
                slots_meta.append(s)

    start = [lbox(-8, START_END, -HW, HW, 0.0, 'lane_deck'), lbox(-30, START_END, HW, 12, 0.0, 'lane_side'),
             lbox(-30, START_END, -12, -HW, 0.0, 'lane_side'), lbox(-30, -8, -HW, HW, 0.0, 'lane_side'),
             f'<geom type="box" pos="0 0 0.0015" size="{f3((0.06, HW, 0.001))}" rgba="0.1 0.9 0.2 1" {vis}/>',
             '<geom name="bedrock" type="plane" size="0 0 0.05" pos="0 0 -0.6" material="lane_side"/>',
             '<light pos="0 0 5.0" dir="0 0 -1" directional="true" castshadow="false"/>']
    for s in (-1, 1):
        start.append(f'<geom type="box" pos="{f3(((-8 + START_END) / 2, s * HW, 0.0015))}" '
                     f'size="{f3(((START_END + 8) / 2, 0.03, 0.001))}" rgba="1 1 1 1" {vis}/>')
    mats = {'lane_deck': '0.2 0.28 0.13 1',   # grass
            'lane_side': '0.18 0.21 0.15 1',   # rough ground outside the lane
            'lane_rough': '0.45 0.4 0.32 1',
            'lane_rock': '0.33 0.33 0.31 1',     # boulders: grey stone
            'lane_box': '0.38 0.22 0.15 1',     # boxes: weathered brick / crate
            'lane_stone': '0.29 0.31 0.33 1',  # plates: slate
            'lane_log': '0.24 0.17 0.1 1',     # logs: bark
            'lane_soil': '0.27 0.19 0.12 1',   # soil
            'lane_mud': '0.17 0.13 0.08 1',      # wet mud
            'lane_ice': '0.6 0.6 0.58 1'}     # polished marble
    mats.update({f'lane_ground_{i}': GROUND_RGBA[t] for i, t in enumerate(TILES) if t in GROUND_RGBA})
    asset = '\n    '.join([f'<material name="{k}" rgba="{v}" specular="0" shininess="0" reflectance="0"/>'  # matte
                              for k, v in mats.items()] + assets)
    OUT.write_text(f'''<mujoco model="dash_endless">
  <!-- generated by examples/endless_lane.py (seed {seed}, gap {gap} m, density x{density}): endless 4 m steering lane,
       every feature <= 10 cm. Tiles and obstacles are mocap bodies moved at runtime by EndlessLane. -->
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.75 0.9" rgb2="0.15 0.2 0.3" width="512" height="3072"/>
    {asset}
  </asset>
  <worldbody>
    {chr(10).join('    ' + x for x in start).strip()}
    {chr(10).join('    ' + b for b in bodies).strip()}
  </worldbody>
</mujoco>
''')
    np.savez_compressed(OUT.with_suffix('.npz'), **{f'H_{i}': heights[t] for i, t in enumerate(TILES)})
    OUT.with_suffix('.json').write_text(json.dumps({'seed': seed, 'gap': gap, 'density': density, 'tiles': list(TILES),
                                                    'lengths': {n: tile_len(n) for n in TILES},
                                                    'slots': slots_meta}, indent=0))
    print(f'wrote {OUT.relative_to(RM.parents[1])} (+ .npz, .json): {len(TILES)} tiles ({", ".join(f"{tile_len(n):g}" for n in TILES)} m), '
          f'{len(slots_meta)} obstacle slots')


# ------------------------------------------------------------------------------------------------------------
# Runtime
# ------------------------------------------------------------------------------------------------------------
class EndlessLane:
    def __init__(self, model, data, seed=None, verbose=True, density=1.0):
        meta = json.loads(OUT.with_suffix('.json').read_text())
        Hs = np.load(OUT.with_suffix('.npz'))
        self.m, self.d, self.verbose = model, data, verbose
        self.gap = float(meta['gap'])
        self.density = float(np.clip(density, 0.0, 1.0))  # share of the obstacles placed (Terrain.py: = gamma)
        self._labels_at = None
        self.rng = np.random.default_rng(seed)
        self.tiles = []
        for i, name in enumerate(meta['tiles']):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'lane_tile_{i}')
            self.tiles.append(dict(name=name, mocap=int(model.body_mocapid[bid]), H=Hs[f'H_{i}'], x0=0.0, path=[],
                                   len=float(meta.get('lengths', {}).get(name, TILE))))
        self.slots = []
        for i, s in enumerate(meta['slots']):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'lane_o_{s["kind"]}_{i}_b')
            s = dict(s, mocap=int(model.body_mocapid[bid]), r=radius(s))
            self.slots.append(s)
        for t in self.tiles:
            t['slots'] = [s for s in self.slots if s['tile'] == t['name']]
        self.tall_geoms = {g for g in range(model.ngeom)
                           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('lane_o_')
                           and not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('lane_o_plate')}
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        # collision culling (cull()): obstacle geoms / bodies and their original collision bits
        self._og = np.array([g for g in range(model.ngeom)
                             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('lane_o_')], int)
        self._ob = model.geom_bodyid[self._og]
        self._om = model.body_mocapid[self._ob]
        self._bits = (model.geom_contype[self._og].copy(), model.geom_conaffinity[self._og].copy(),
                      model.body_contype[self._ob].copy(), model.body_conaffinity[self._ob].copy())
        self._grp = model.geom_group[self._og].copy()
        self.reset()

    # -- layout --------------------------------------------------------------------------------------------
    def _window(self, t, x, y, r):
        H = t['H']
        c0, c1 = int(max(0, (x - t['x0'] - r) / DX)), int(min(H.shape[1] - 1, (x - t['x0'] + r) / DX))
        r0, r1 = int(max(0, (y + HW - r) / DX)), int(min(H.shape[0] - 1, (y + HW + r) / DX))
        w = H[r0:r1 + 1, c0:c1 + 1]
        return (float(w.min()), float(w.max())) if w.size else (0.0, 0.0)

    def _put(self, t, s, x, y, yaw, placed):
        lo, hi = self._window(t, x, y, s['r'])
        top = min(hi + s['h'], CAP)
        if top - hi < 0.025:
            return False
        self.d.mocap_pos[s['mocap']] = [x, y, top - s['zoff']]
        self.d.mocap_quat[s['mocap']] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        placed.append((x, y, s['r'], top - hi))
        return True

    def _fits(self, x, y, r, x0, x1, placed):
        if abs(y) + r > HW - 0.05 or x - r < x0 + 0.3 or x + r > x1 - 0.3:
            return False
        return all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + 0.04) ** 2 for px, py, pr, _ in placed)

    def _layout(self, t):
        rng, gap = self.rng, self.gap
        X = t['x0']
        for s in t['slots']:
            self.d.mocap_pos[s['mocap']] = [X + 6.0, 0.0, PARK_Z]
        placed, path = [], [[X, 0.0]]
        free = list(t['slots'])
        rng.shuffle(free)
        free = free[:int(round(self.density * len(free)))]  # gamma 0: no obstacles, gamma 1: all of them
        for (layout, lx0, lx1, mix, dens) in TILES[t['name']]['layout']:
            x0, x1 = X + lx0, X + lx1
            if layout == 'corridor':
                amp = HW - gap / 2 - 0.15
                p = [(rng.uniform(0.4, 0.7) * amp, rng.uniform(5.0, 9.0), rng.uniform(0, 2 * np.pi)),
                     (rng.uniform(0.2, 0.3) * amp, rng.uniform(2.5, 4.0), rng.uniform(0, 2 * np.pi))]

                def yc(x, x0=x0, x1=x1, p=p, amp=amp):
                    v = sum(a * math.sin(2 * math.pi * (x - x0) / lam + ph) for a, lam, ph in p)
                    return float(np.clip(v * np.clip(min(x - x0, x1 - x) / 1.5, 0.0, 1.0), -amp, amp))

                for s in [s for s in free if s['layout_x0'] == lx0]:
                    for _ in range(40):
                        x, y = rng.uniform(x0, x1), rng.uniform(-HW, HW)
                        on_path_ok = s['kind'] == 'plate' and rng.random() < 0.15
                        clear = on_path_ok or all(abs(y - yc(xx)) > gap / 2 + s['r']
                                                  for xx in np.linspace(x - s['r'] - 0.4, x + s['r'] + 0.4, 11))
                        if clear and self._fits(x, y, s['r'], x0, x1, placed):
                            yaw = rng.uniform(0, np.pi)
                            if self._put(t, s, x, y, yaw, placed):
                                free.remove(s)
                                break
                path += [[float(x), yc(x)] for x in np.arange(x0, x1 + 1e-9, 0.5)]
            else:  # gates / gate1
                pool = [s for s in free if s['layout_x0'] == lx0 and s['kind'] != 'plate']
                single = layout == 'gate1'
                lim = 0.3 if single else HW - gap / 2 - 0.15
                xg, gc = x0 + (1.5 if single else 2.0), 0.0
                rows = []
                while xg < x1 - 0.8:
                    gc = float(np.clip(gc + rng.choice([-1, 1]) * rng.uniform(*((0.1, 0.3) if single else (0.5, 1.2))), -lim, lim))
                    rows.append(xg)
                    path.append([float(xg), gc])
                    for y0, y1 in ((-HW, gc - gap / 2), (gc + gap / 2, HW)):
                        y = y0 + 0.05
                        while y < y1 - 0.12 and pool:
                            s = pool[0]
                            yy = y + s['r']
                            if yy + s['r'] > y1:
                                break
                            pool.pop(0)
                            yaw = math.pi / 2 if s['kind'] == 'log' else rng.uniform(0, np.pi)
                            xx = xg + rng.uniform(-0.15, 0.15)
                            if self._fits(xx, yy, s['r'], x0, x1, placed) and self._put(t, s, xx, yy, yaw, placed):
                                free.remove(s)
                            y = yy + s['r'] + rng.uniform(0.02, 0.1)
                    if single:
                        break
                    xg += rng.uniform(2.5, 3.5)
                for s in [s for s in free if s['layout_x0'] == lx0 and s['kind'] == 'plate']:
                    for _ in range(30):
                        x, y = rng.uniform(x0, x1), rng.uniform(-HW, HW)
                        if all(abs(rx - x) > s['r'] + 0.6 for rx in rows) and self._fits(x, y, s['r'], x0, x1, placed):
                            if self._put(t, s, x, y, rng.uniform(0, np.pi / 2), placed):
                                free.remove(s)
                                break
        path.append([X + t['len'], 0.0])
        t['path'], t['obstacles'] = sorted(path), placed
        return placed

    def _place_tile(self, t, x0):
        t['x0'] = x0
        self.d.mocap_pos[t['mocap']] = [x0, 0.0, 0.0]
        for _ in range(8):
            placed = self._layout(t)
            if src.path_exists(placed, x0, x0 + t['len'], ROBOT_HALF_W):
                return
        for s in t['slots']:  # no luck: leave this tile clear rather than blocked
            self.d.mocap_pos[s['mocap']] = [x0 + 6.0, 0.0, PARK_Z]
        t['obstacles'] = []

    def reset(self):
        order = list(self.tiles)
        self.rng.shuffle(order)
        x0 = START_END
        for t in order:
            self._place_tile(t, x0)
            x0 += t['len']
        self.last_x, self.t0, self.touch = 0.0, float(self.d.time), set()
        self.next_mark = 100.0
        self.current = None
        mujoco.mj_forward(self.m, self.d)

    # -- per policy tick ------------------------------------------------------------------------------------
    def update(self, lock=None, density=None):
        x = float(self.d.xpos[self.base][0])
        if density is not None and abs(float(np.clip(density, 0, 1)) - self.density) > 1e-6:
            # gamma changed (G key): new density, re-lay every tile that is still ahead of the robot
            self.density = float(np.clip(density, 0, 1))
            ahead = [t for t in self.tiles if t['x0'] > x + 1.0]
            self._with(lock, lambda: [self._place_tile(t, t['x0']) for t in ahead])
            if self.verbose:
                print(f'[LANE] obstacle density {self.density:.0%} (from gamma), re-laid {len(ahead)} tiles ahead')
        if x < self.last_x - 10.0:  # robot reset (R): rebuild the lane in front of it
            self._with(lock, self.reset)
            x = float(self.d.xpos[self.base][0])
        self.last_x = x
        front = max(t['x0'] + t['len'] for t in self.tiles)
        behind = [t for t in self.tiles if t['x0'] + t['len'] < x - BEHIND]
        if behind:
            t = behind[int(self.rng.integers(len(behind)))]
            self._with(lock, lambda: self._place_tile(t, front))
        for c in self.d.contact[:self.d.ncon]:  # count obstacles touched (feedback for practice)
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.tall_geoms and self.m.geom_bodyid[b] != 0 and int(self.m.body_mocapid[self.m.geom_bodyid[b]]) < 0:
                    self.touch.add((a, round(float(self.d.mocap_pos[self.m.body_mocapid[self.m.geom_bodyid[a]]][0]), 1)))
        cur = next((t['name'] for t in self.tiles if t['x0'] <= x < t['x0'] + t['len']), 'start / flat')
        if self.verbose and cur != self.current:
            self.current = cur
            print(f'[LANE] x={x:6.1f} m  entering: {cur}')
        if x >= self.next_mark:
            el = float(self.d.time) - self.t0
            if self.verbose:
                print(f'[LANE] {self.next_mark:.0f} m in {el:.1f} s ({self.next_mark / max(el, 1e-6):.2f} m/s), '
                      f'obstacles touched so far: {len(self.touch)}')
            self.next_mark += 100.0

    def cull(self, radius=8.0):
        """Collide only with obstacles within ``radius`` m (along x) of the robot. ~1100 obstacle slots exist (most
        parked under the ground); colliding against all of them every physics step costs more than the robot itself.
        Obstacles farther than a few metres cannot be touched within one policy tick, so results are unchanged."""
        x = float(self.d.xpos[self.base][0])
        pos = self.d.mocap_pos[self._om]
        near = (np.abs(pos[:, 0] - x) < radius) & (pos[:, 2] > PARK_Z + 1.0)
        gc, ga, bc, ba = self._bits
        self.m.geom_contype[self._og] = np.where(near, gc, 0)
        self.m.geom_conaffinity[self._og] = np.where(near, ga, 0)
        self.m.body_contype[self._ob] = np.where(near, bc, 0)
        self.m.body_conaffinity[self._ob] = np.where(near, ba, 0)
        # draw only what is in view: parked / far obstacles go to geom group 5 (hidden in the viewer by default)
        vis = (np.abs(pos[:, 0] - x) < max(radius, 40.0)) & (pos[:, 2] > PARK_Z + 1.0)
        self.m.geom_group[self._og] = np.where(vis, self._grp, 5)

    def labels(self):
        """(x, y, text): one sign beside the lane where each surface starts."""
        out = [(-4.0, HW + 0.6, 'GRASS')]
        for t in self.tiles:
            out += [(t['x0'] + x + 0.3, side * (HW + 0.6), text) for x, side, text in LABELS[t['name']]]
        return out

    def draw_labels(self, viewer):
        """Draw the signs into viewer.user_scn (call under viewer.lock, after anything that resets ngeom)."""
        scn = getattr(viewer, 'user_scn', None)
        if scn is None:
            return
        if self._labels_at is not None and scn.ngeom == self._labels_at[1]:
            scn.ngeom = self._labels_at[0]  # our signs from last tick are still there: redraw, don't pile up
        n0 = scn.ngeom
        for x, y, text in self.labels():
            if scn.ngeom + 2 > scn.maxgeom:
                break
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.02, 0.2, 0.0]),
                                np.array([x, y, 0.2]), np.eye(3).flatten(), np.array([0.95, 0.95, 0.95, 1], np.float32))
            sign = scn.geoms[scn.ngeom + 1]
            mujoco.mjv_initGeom(sign, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), np.array([x, y, 0.45]),
                                np.eye(3).flatten(), np.array([1, 1, 1, 1], np.float32))
            sign.label = text
            scn.ngeom += 2
        self._labels_at = (n0, scn.ngeom)

    @staticmethod
    def _with(lock, fn):
        if lock is None:
            fn()
        else:
            with lock():
                fn()

    def path_y(self, x):
        pts = sorted([p for t in self.tiles for p in t['path']] + [[-8.0, 0.0], [START_END, 0.0]])
        a = np.array(pts)
        return float(np.interp(x, a[:, 0], a[:, 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0, help='seed for the obstacle shapes')
    ap.add_argument('--gap', type=float, default=1.0, help='corridor / gate opening width (m); robot ~0.58 m')
    ap.add_argument('--density', type=float, default=1.0, help='obstacle density multiplier')
    args = ap.parse_args()
    build(args.seed, args.gap, args.density)


if __name__ == '__main__':
    main()
