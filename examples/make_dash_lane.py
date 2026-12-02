"""Build ``dash100``: a fixed 100 m x 4 m steering-practice dash lane from the terrains in this gym-quadruped checkout.

Every feature is <= 10 cm above z = 0 (bumps, obstacles, the drop). The terrain is fixed for a given
``--seed``; difficulty of the ROBOT comes from the ``gamma`` of the tool that drives it (Terrain.py via
ultimate_test/scripts/teleop_dash.py, or examples/dhav1w_policy.py --gamma).

Each block mixes a base surface with several obstacle types and is dense enough that driving straight
hits things. Two layouts force steering:
  corridor  a winding drivable corridor (``--gap`` wide, default 1.0 m; the robot is ~0.58 m wide) with
            obstacles packed everywhere else;
  gates     rows of obstacles across the lane, each with one ``--gap`` wide opening, the openings
            shifting 0.5-1.2 m side to side every 2.5-3.5 m (first gate >= 2 m into the block).
Low "drive-over" plates (3-5 cm) may sit inside the corridor / between gates; everything taller than 5 cm
stays out of the drivable path. A grid search checks that a robot-wide path exists through every block.

Obstacle types (shapes and size ranges from the gym-quadruped scenes): box (myo_obstacles; footprint
0.15-0.45 m, 6-10 cm), boulder (myo_boulders; half-buried ellipsoid, 0.08-0.25 m wide, 5-10 cm), log
(cylinder lying on its side, 0.5-1.0 m long, 8-10 cm), plate (myo_stones; 0.35-0.6 m, 3-5 cm, drive-over).
Base surfaces: heightfields resampled from scene_mjp_rough / scene_myo_rough / perlin / scene_qrs_rough_surface
(rescaled to <= 4 cm so obstacles on them stay <= 10 cm), soil and mud from scene_mj_soft, ice from slippery.

  x (m)      block                                            layout     obstacles
   0 .. 6    flat start                                       -          -
   6 .. 20   fine rough base (Playground)                     corridor   boulders, boxes, plates
  22 .. 36   natural rough base (myoassist)                   gates      boxes, boulders, logs; plates between
  38 .. 52   rolling base (perlin)                            corridor   boxes, boulders, logs, plates (dense)
  54 .. 66   flat base                                        gates      boxes, boulders; plate field between
  68 .. 80   rough patch base (quadruped-robotics-stack)      corridor   everything, tightest
  82 .. 88   soil 82-85, mud 85-88                            corridor   boulders, boxes (turning on low grip)
  88 .. 91   ice, mu 0.03                                     clear      none: you cannot steer on ice, hold straight
  91 .. 95   split ice (left half)                            gates      one box gate near the middle
  96         10 cm drop;  100 finish line;  flat run-out to 130

    python examples/make_dash_lane.py                    # writes gym_quadruped/robot_model/scene_dash100.xml (+ .json)
    python examples/make_dash_lane.py --seed 3           # a different layout
    python examples/make_dash_lane.py --gap 1.3 --density 0.7   # easier
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

RM = Path(__file__).resolve().parents[1] / 'gym_quadruped' / 'robot_model'
OUT = RM / 'scene_dash100.xml'
HW = 2.0            # lane half-width
CAP = 0.10          # nothing above 10 cm
BASE_CAP = 0.04     # heightfield bases are rescaled to <= 4 cm
TALL = 0.05         # obstacles taller than this (above their local ground) are "avoid", kept off the path
DX = 0.02           # heightfield resampling grid
TAPER = 0.4         # heightfield edge taper
ROBOT_HALF_W = 0.29 # collision half-width of DHAV (measured), used by the path check
DROP_X, DROP = 96.0, 0.10
FINISH, RUNOUT = 100.0, 130.0
GROUPS = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)

PATCH_SRC = {'soil': ('mj_soft', 'p1_soil'), 'mud': ('mj_soft', 'p2_mud'), 'ice': ('slippery', 'slippery_surface_1')}


def f3(v):
    return ' '.join(f'{x:.6g}' for x in v)


def load(scene):
    if scene == 'perlin':
        from gym_quadruped.quadruped_env import QuadrupedEnv
        m = QuadrupedEnv(robot='dhav1w', scene='perlin', sim_dt=0.0005).mjModel
    else:
        m = mujoco.MjModel.from_xml_path(str(RM / f'scene_{scene}.xml'))
    d = mujoco.MjData(m)
    if m.nq >= 3:
        d.qpos[2] = 50.0
    mujoco.mj_forward(m, d)
    return m, d


def height(m, d, x, y):
    gid = np.array([-1], np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 10.0]), np.array([0.0, 0.0, -1.0]), GROUPS, 1, -1, gid)
    return 10.0 - dist if dist >= 0 else 0.0


class Base:
    """Ground of one block: heightfield samples (or flat) with a height lookup in lane coordinates."""

    def __init__(self, x0, x1, H=None):
        self.x0, self.x1, self.H = x0, x1, H
        if H is not None:
            self.xs = x0 + np.arange(H.shape[1]) * DX
            self.ys = -HW + np.arange(H.shape[0]) * DX

    def window(self, x, y, r):
        """(min, max) ground height within radius r of (x, y)."""
        if self.H is None:
            return 0.0, 0.0
        ix = (self.xs >= x - r) & (self.xs <= x + r)
        iy = (self.ys >= y - r) & (self.ys <= y + r)
        w = self.H[np.ix_(iy, ix)]
        return (float(w.min()), float(w.max())) if w.size else (0.0, 0.0)


class Lane:
    MAT = {'box': 'lane_box', 'boulder': 'lane_rock', 'log': 'lane_log', 'plate': 'lane_stone'}

    def __init__(self, rng, gap, density):
        self.rng, self.gap, self.density = rng, gap, density
        self.assets, self.geoms, self.blocks = [], [], []
        self.obstacles = []   # (x, y, radius, height_above_ground)
        self.n = 0
        self.patch_cache = {}

    def name(self, base):
        self.n += 1
        return f'lane_{base}_{self.n}'

    def box(self, base, x0, x1, y0, y1, top, mat, extra=''):
        self.geoms.append(f'<geom name="{self.name(base)}" type="box" pos="{f3(((x0 + x1) / 2, (y0 + y1) / 2, top - 0.1))}" '
                          f'size="{f3(((x1 - x0) / 2, (y1 - y0) / 2, 0.1))}" material="{mat}" {extra}/>')

    # ---- bases ---------------------------------------------------------------------------------------
    def hfield_base(self, scene, sx0, x0, x1):
        m, d = load(scene)
        L = x1 - x0
        xs = np.arange(0.0, L + 1e-9, DX)
        ys = np.arange(-HW, HW + 1e-9, DX)
        H = np.array([[height(m, d, sx0 + x, y) for x in xs] for y in ys])
        H = H - H.min()
        if H.max() > BASE_CAP:
            H *= BASE_CAP / H.max()
        wx = np.clip(np.minimum(xs, L - xs) / TAPER, 0.0, 1.0)
        wy = np.clip(np.minimum(ys + HW, HW - ys) / TAPER, 0.0, 1.0)
        H = np.clip(H * wx[None, :] * wy[:, None], 0.0, None)
        zr = max(float(H.max()), 1e-4)
        nm = self.name('hf')
        self.assets.append(f'<hfield name="{nm}" nrow="{len(ys)}" ncol="{len(xs)}" size="{f3((L / 2, HW, zr, 0.1))}" '
                           f'elevation="{" ".join(f"{v / zr:.5f}" for v in H[::-1].reshape(-1))}"/>')  # first row = +y
        self.geoms.append(f'<geom name="{nm}_geom" type="hfield" hfield="{nm}" pos="{f3((x0 + L / 2, 0, 0))}" '
                          f'material="lane_rough"/>')
        return Base(x0, x1, H)

    def patch_base(self, kind, x0, x1, y0=-HW, y1=HW):
        scene, src = PATCH_SRC[kind]
        if kind not in self.patch_cache:
            m, _ = load(scene)
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, src)
            self.patch_cache[kind] = (f'friction="{f3(m.geom_friction[g])}" condim="{m.geom_condim[g]}" '
                                      f'priority="{m.geom_priority[g]}" solref="{f3(m.geom_solref[g])}" '
                                      f'solimp="{f3(m.geom_solimp[g])}"')
        self.box(kind, x0, x1, y0, y1, 0.0, f'lane_{kind}', self.patch_cache[kind])

    # ---- obstacles ------------------------------------------------------------------------------------
    def sample(self, kind):
        u = self.rng.uniform
        if kind == 'box':
            return {'kind': kind, 'sx': u(0.15, 0.45), 'sy': u(0.15, 0.45), 'h': u(0.06, 0.10), 'yaw': u(0, np.pi)}
        if kind == 'boulder':
            return {'kind': kind, 'rx': u(0.04, 0.125), 'ry': u(0.04, 0.125), 'h': u(0.05, 0.10), 'yaw': u(0, np.pi)}
        if kind == 'log':
            return {'kind': kind, 'len': u(0.5, 1.0), 'h': u(0.08, 0.10), 'yaw': u(0, np.pi)}
        return {'kind': 'plate', 'sx': u(0.35, 0.6), 'sy': u(0.35, 0.6), 'h': u(0.03, 0.05), 'yaw': u(0, np.pi / 2)}

    @staticmethod
    def radius(o):
        if o['kind'] in ('box', 'plate'):
            return 0.5 * float(np.hypot(o['sx'], o['sy']))
        if o['kind'] == 'boulder':
            return max(o['rx'], o['ry'])
        return 0.5 * o['len'] + o['h'] / 2

    def fits(self, x, y, r, base, free_of):
        if abs(y) + r > HW - 0.05 or x - r < base.x0 + 0.3 or x + r > base.x1 - 0.3:
            return False
        for (ox, oy, orad, _) in self.obstacles:
            if (x - ox) ** 2 + (y - oy) ** 2 < (r + orad + 0.04) ** 2:
                return False
        return free_of(x, y, r)

    def place(self, o, x, y, base, mat):
        r = self.radius(o)
        lo, hi = base.window(x, y, r)
        top = min(hi + o['h'], CAP)
        if top - hi < 0.025:
            return False
        q = f3((np.cos(o['yaw'] / 2), 0, 0, np.sin(o['yaw'] / 2)))
        nm = self.name(o['kind'])
        if o['kind'] in ('box', 'plate'):
            bot = lo - 0.02
            self.geoms.append(f'<geom name="{nm}" type="box" pos="{f3((x, y, (top + bot) / 2))}" '
                              f'size="{f3((o["sx"] / 2, o["sy"] / 2, (top - bot) / 2))}" quat="{q}" material="{mat}"/>')
        elif o['kind'] == 'boulder':
            zc = (lo + hi) / 2
            self.geoms.append(f'<geom name="{nm}" type="ellipsoid" pos="{f3((x, y, zc))}" '
                              f'size="{f3((o["rx"], o["ry"], top - zc))}" quat="{q}" material="{mat}"/>')
        else:  # log: cylinder lying along its yaw direction
            rad = (top - lo) / 2
            ax = np.array([np.cos(o['yaw']), np.sin(o['yaw']), 0.0])
            c = np.array([x, y, lo + rad])
            a, b = c - ax * o['len'] / 2, c + ax * o['len'] / 2
            self.geoms.append(f'<geom name="{nm}" type="cylinder" fromto="{f3(np.r_[a, b])}" size="{rad:.4f}" '
                              f'material="{mat}"/>')
        self.obstacles.append((x, y, r, top - hi))
        return True

    def fill(self, base, mix, per_m2, free_of, plates_on_path=0.0):
        """Dart-throw obstacles of the ``mix`` types (weights) at ``per_m2`` density outside the path; a plate
        may also land on the path with probability ``plates_on_path``."""
        kinds, w = zip(*mix.items())
        w = np.array(w) / np.sum(w)
        target = int(per_m2 * self.density * (base.x1 - base.x0) * 2 * HW)
        placed, tries = 0, 0
        while placed < target and tries < target * 60:
            tries += 1
            o = self.sample(self.rng.choice(kinds, p=w))
            x, y = self.rng.uniform(base.x0, base.x1), self.rng.uniform(-HW, HW)
            ok = free_of
            if o['kind'] == 'plate' and self.rng.random() < plates_on_path:
                ok = lambda *_: True  # noqa: E731  a drive-over plate may sit on the path
            if self.fits(x, y, self.radius(o), base, ok) and self.place(o, x, y, base, self.MAT[o['kind']]):
                placed += 1
        return placed

    # ---- layouts -----------------------------------------------------------------------------------------
    def corridor(self, base, mix, per_m2, plates_on_path=0.15):
        rng = self.rng
        amp_max = HW - self.gap / 2 - 0.15
        p = [(rng.uniform(0.4, 0.7) * amp_max, rng.uniform(5.0, 9.0), rng.uniform(0, 2 * np.pi)),
             (rng.uniform(0.2, 0.3) * amp_max, rng.uniform(2.5, 4.0), rng.uniform(0, 2 * np.pi))]

        def yc(x):
            v = sum(a * np.sin(2 * np.pi * (x - base.x0) / lam + ph) for a, lam, ph in p)
            ramp = np.clip(min(x - base.x0, base.x1 - x) / 1.5, 0.0, 1.0)  # enter and leave near the middle
            return float(np.clip(v * ramp, -amp_max, amp_max))

        def free_of(x, y, r):
            # check a stretch wider than the obstacle so the gap also holds across bends (perpendicular width)
            return all(abs(y - yc(xx)) > self.gap / 2 + r for xx in np.linspace(x - r - 0.4, x + r + 0.4, 11))

        n = self.fill(base, mix, per_m2, free_of, plates_on_path)
        return n, [[round(float(x), 2), round(yc(x), 3)] for x in np.arange(base.x0, base.x1 + 1e-9, 0.5)]

    def gates(self, base, mix, plate_m2=0.0, spacing=(2.5, 3.5), first=2.0, shift=(0.5, 1.2), lim=None):
        rng = self.rng
        xg, gc, line, n = base.x0 + first, 0.0, [[base.x0, 0.0]], 0
        lim = HW - self.gap / 2 - 0.15 if lim is None else lim
        kinds = list(mix)
        w = np.array(list(mix.values())) / sum(mix.values())
        while xg < base.x1 - 0.8:
            gc = float(np.clip(gc + rng.choice([-1, 1]) * rng.uniform(*shift), -lim, lim))
            line.append([round(float(xg), 2), round(gc, 3)])
            for y0, y1 in ((-HW, gc - self.gap / 2), (gc + self.gap / 2, HW)):  # fill each side of the opening
                y = y0 + 0.05
                while y < y1 - 0.12:
                    o = self.sample(rng.choice(kinds, p=w))
                    if o['kind'] == 'log':
                        o['yaw'] = np.pi / 2  # logs in a gate row lie across the lane
                    r = self.radius(o)
                    yy = y + r
                    if yy + r > y1:
                        break
                    xx = xg + rng.uniform(-0.15, 0.15)
                    if self.fits(xx, yy, r, base, lambda *_: True) and self.place(o, xx, yy, base, self.MAT[o['kind']]):
                        n += 1
                    y = yy + r + rng.uniform(0.02, 0.1)
            xg += rng.uniform(*spacing)
        line.append([base.x1, 0.0])
        rows = np.array([g[0] for g in line[1:-1]])

        def free_of(x, y, r):  # keep scattered plates off the gate rows themselves
            return rows.size == 0 or float(np.min(np.abs(rows - x))) > r + 0.6

        if plate_m2 > 0:
            n += self.fill(base, {'plate': 1.0}, plate_m2, free_of)
        return n, line


def path_exists(obstacles, x0, x1, half_w):
    """Grid search: can a robot of half-width ``half_w`` get from x0 to x1 without touching any obstacle
    taller than TALL?"""
    res = 0.05
    xs = np.arange(x0, x1 + 1e-9, res)
    ys = np.arange(-HW + half_w, HW - half_w + 1e-9, res)
    occ = np.zeros((len(xs), len(ys)), bool)
    for (ox, oy, r, h) in obstacles:
        if h <= TALL or ox < x0 - 2 or ox > x1 + 2:
            continue
        rr = r + half_w
        for i in np.nonzero((xs > ox - rr) & (xs < ox + rr))[0]:
            occ[i] |= (xs[i] - ox) ** 2 + (ys - oy) ** 2 < rr ** 2
    seen = np.zeros_like(occ)
    q = deque()
    for j in range(len(ys)):
        if not occ[0, j]:
            seen[0, j] = True
            q.append((0, j))
    while q:
        i, j = q.popleft()
        if i == len(xs) - 1:
            return True
        for di, dj in ((1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 0)):
            a, b = i + di, j + dj
            if 0 <= a < len(xs) and 0 <= b < len(ys) and not occ[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0, help='layout seed')
    ap.add_argument('--gap', type=float, default=1.0, help='width of corridors / gate openings (m); robot ~0.58 m')
    ap.add_argument('--density', type=float, default=1.0, help='obstacle density multiplier')
    args = ap.parse_args()
    L = Lane(np.random.default_rng(args.seed), args.gap, args.density)

    # ---- ground ---------------------------------------------------------------------------------------
    for x0, x1 in ((-8, 6), (20, 22), (36, 38), (52, 54), (54, 66), (66, 68), (80, 82), (95, DROP_X)):
        L.box('deck', x0, x1, -HW, HW, 0.0, 'lane_deck')
    L.box('deck', DROP_X, RUNOUT, -HW, HW, -DROP, 'lane_deck')
    for s in (-1, 1):
        L.box('side', -30, DROP_X, min(s * HW, s * 12), max(s * HW, s * 12), 0.0, 'lane_side')
        L.box('side', DROP_X, RUNOUT, min(s * HW, s * 12), max(s * HW, s * 12), -DROP, 'lane_side')
    L.box('side', -30, -8, -HW, HW, 0.0, 'lane_side')

    def record(name, x0, x1, base, layout, n, line):
        L.blocks.append({'name': name, 'x0': x0, 'x1': x1, 'base': base, 'layout': layout, 'obstacles': n,
                         'path': line})

    # ---- blocks ---------------------------------------------------------------------------------------
    b = L.hfield_base('mjp_rough', -7.0, 6.0, 20.0)
    record('fine rough + boulders', 6, 20, 'mjp_rough <= 4 cm', 'corridor',
           *L.corridor(b, {'boulder': 0.6, 'box': 0.25, 'plate': 0.15}, 0.9))
    b = L.hfield_base('myo_rough', 4.5, 22.0, 36.0)
    record('natural rough + gates', 22, 36, 'myo_rough <= 4 cm', 'gates',
           *L.gates(b, {'box': 0.5, 'boulder': 0.3, 'log': 0.2}, plate_m2=0.25))
    b = L.hfield_base('perlin', 2.0, 38.0, 52.0)
    record('rolling + mixed dense', 38, 52, 'perlin <= 4 cm', 'corridor',
           *L.corridor(b, {'box': 0.35, 'boulder': 0.35, 'log': 0.15, 'plate': 0.15}, 1.2))
    record('plates + box gates', 54, 66, 'flat', 'gates',
           *L.gates(Base(54.0, 66.0), {'box': 0.7, 'boulder': 0.3}, plate_m2=0.6))
    b = L.hfield_base('qrs_rough_surface', 1.5, 68.0, 80.0)
    record('rough patch + everything (tight)', 68, 80, 'qrs_rough_surface <= 4 cm', 'corridor',
           *L.corridor(b, {'box': 0.3, 'boulder': 0.3, 'log': 0.2, 'plate': 0.2}, 1.5))
    for kind, x0, x1 in (('soil', 82, 85), ('mud', 85, 88), ('ice', 88, 91)):
        L.patch_base(kind, x0, x1)
    record('soil / mud + boulders', 82, 88, 'soil, mud', 'corridor',
           *L.corridor(Base(82.0, 88.0), {'boulder': 0.6, 'box': 0.4}, 0.8, plates_on_path=0.0))
    record('ice (clear: hold straight)', 88, 91, 'ice mu 0.03', 'clear', 0, [[88.0, 0.0], [91.0, 0.0]])
    L.patch_base('ice', 91, 95, 0.0, HW)
    L.box('deck', 91, 95, -HW, 0.0, 0.0, 'lane_deck')
    record('split ice + gate', 91, 95, 'left half ice', 'gates',
           *L.gates(Base(91.0, 95.0), {'box': 1.0}, spacing=(9, 9), first=2.2, shift=(0.2, 0.4), lim=0.4))

    # ---- path check -------------------------------------------------------------------------------------
    for blk in L.blocks:
        blk['robot_path_ok'] = path_exists(L.obstacles, blk['x0'], blk['x1'], ROBOT_HALF_W)
    bad = [blk['name'] for blk in L.blocks if not blk['robot_path_ok']]
    if bad:
        raise SystemExit(f'no robot-wide path through: {bad}; try another --seed, a larger --gap or lower --density')

    # ---- catch-all and markings (visual only) --------------------------------------------------------------
    L.geoms.append('<geom name="bedrock" type="plane" size="0 0 0.05" pos="0 0 -0.6" material="lane_side"/>')
    vis = 'contype="0" conaffinity="0" group="2"'
    for x0, x1, z in ((-8, DROP_X, 0.0015), (DROP_X, RUNOUT, -DROP + 0.0015)):
        for y in (-HW, HW):
            L.geoms.append(f'<geom type="box" pos="{f3(((x0 + x1) / 2, y, z))}" size="{f3(((x1 - x0) / 2, 0.03, 0.001))}" '
                           f'rgba="1 1 1 1" {vis}/>')
    for x, rgba, z in ((0.0, '0.1 0.9 0.2 1', 0.0015), (FINISH, '0.95 0.1 0.1 1', -DROP + 0.0015)):
        L.geoms.append(f'<geom type="box" pos="{f3((x, 0, z))}" size="{f3((0.06, HW, 0.001))}" rgba="{rgba}" {vis}/>')
    for x in range(10, int(FINISH) + 1, 10):
        z0 = -DROP if x >= DROP_X else 0.0
        for y in (-HW - 0.4, HW + 0.4):
            L.geoms.append(f'<geom type="cylinder" pos="{f3((x, y, z0 + 0.25))}" size="0.03 0.25" '
                           f'rgba="{"0.95 0.1 0.1 1" if x == FINISH else "1 0.85 0.1 1"}" {vis}/>')

    mats = {'lane_deck': '0.42 0.55 0.38 1', 'lane_side': '0.3 0.36 0.3 1', 'lane_rough': '0.55 0.5 0.4 1',
            'lane_rock': '0.5 0.5 0.52 1', 'lane_box': '0.8 0.33 0.25 1', 'lane_stone': '0.45 0.55 0.75 1',
            'lane_log': '0.45 0.3 0.16 1', 'lane_soil': '0.55 0.42 0.3 1', 'lane_mud': '0.36 0.27 0.18 1',
            'lane_ice': '0.75 0.9 1 1'}
    asset = '\n    '.join([f'<material name="{k}" rgba="{v}"/>' for k, v in mats.items()] + L.assets)
    world = '\n    '.join(['<light pos="0 0 5.0" dir="0 0 -1" directional="true" castshadow="false"/>'] + L.geoms)
    OUT.write_text(f'''<mujoco model="dash100">
  <!-- generated by examples/make_dash_lane.py (seed {args.seed}, gap {args.gap} m, density x{args.density}):
       100 m x 4 m steering lane, every feature <= 10 cm; see its docstring -->
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.75 0.9" rgb2="0.15 0.2 0.3" width="512" height="3072"/>
    {asset}
  </asset>
  <worldbody>
    {world}
  </worldbody>
</mujoco>
''')
    OUT.with_suffix('.json').write_text(json.dumps({
        'seed': args.seed, 'gap': args.gap, 'density': args.density, 'lane_half_width': HW, 'start_x': 0.0,
        'finish_x': FINISH, 'drop_x': DROP_X, 'blocks': L.blocks}, indent=1))
    print(f'wrote {OUT.relative_to(RM.parents[1])} (+ .json)  seed {args.seed}, gap {args.gap} m, density x{args.density}')
    for blk in L.blocks:
        print(f'  x {blk["x0"]:>3}-{blk["x1"]:<3} {blk["name"]:<34} {blk["layout"]:<9} {blk["obstacles"]:>3} obstacles'
              f'  robot path: {"yes" if blk["robot_path_ok"] else "NO"}')


if __name__ == '__main__':
    main()
