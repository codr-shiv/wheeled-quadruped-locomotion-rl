"""Live centre-of-gravity overlay for the MuJoCo passive viewer, with the one-shot v2 CG zones.

Gravity is uniform in MuJoCo, so the centre of gravity is exactly the centre
of mass of the whole robot, payload included: data.subtree_com of `base`.

CG zones (docs/ONE_SHOT_V2_PLAN.md 2.4, rewards.cg_circle_distance / cg_zone_penalty):
d = horizontal distance from the CG's ground projection to the trunk centre's (the trunk
collision box is centred at the base origin; the default stance has d = 3.1 cm).
  zone 1  d <= 5 cm                          (cg_zone_reward +1)
  zone 2  5-8 cm                             (penalty ramps 0 -> 1)
  zone 3  beyond 8 cm, inside the wheel quad (1 + ((d - 8 cm) / 2 cm)^2)
  zone 4  CG outside the wheel quadrilateral (+ 10 (1 + (e / 2 cm)^2))

Drawn into viewer.user_scn (call draw() after anything that resets ngeom):
  * red sphere      - the CoG
  * red line        - vertical drop from the CoG to the terrain directly below
  * white dot       - trunk centre's ground projection
  * green circle    - 5 cm around it (zone 1 edge);  orange circle - 8 cm (zone 2 edge)
  * ground disc     - the CoG's projection, coloured by zone: 1 green, 2 yellow, 3 orange, 4 red
  * yellow lines    - support quadrilateral through the 4 wheel ground points
Two graphs in the viewer's bottom-left corner (last 10 s): CoG height above ground, and d with
the 5 cm / 8 cm limits. A one-line readout prints about once per second, with the share of time
spent in each zone so far.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import mujoco
import numpy as np

WHEELS = ("FL_wheel", "FR_wheel", "RR_wheel", "RL_wheel")  # polygon order
WHEEL_R = 0.086
NOMINAL_H = 0.44049
GRAPH_S = 10.0
ZONE_IN, ZONE_OUT = 0.05, 0.08          # cg_zone inner_m, radius_m
ZONE_RGBA = {1: [0.1, 0.9, 0.2, 0.95], 2: [1.0, 0.9, 0.1, 0.95], 3: [1.0, 0.5, 0.0, 0.95], 4: [1.0, 0.1, 0.1, 0.95]}
CIRCLE_SEGS = 40


def _add(scn, gtype, size, pos, mat, rgba):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                        np.asarray(mat, np.float64).reshape(9), np.asarray(rgba, np.float32))
    scn.ngeom += 1
    return g


def _line(scn, a, b, width, rgba):
    g = _add(scn, mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], np.eye(3), rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width,
                             np.asarray(a, np.float64), np.asarray(b, np.float64))


def _circle(scn, centre, r, width, rgba):
    ang = np.linspace(0.0, 2.0 * np.pi, CIRCLE_SEGS + 1)
    pts = np.stack([centre[0] + r * np.cos(ang), centre[1] + r * np.sin(ang), np.full_like(ang, centre[2])], 1)
    for a, b in zip(pts[:-1], pts[1:]):
        _line(scn, a, b, width, rgba)


def _poly_margin(p, poly):
    """Signed distance from p to the convex polygon edge (+ inside, - outside)."""
    c = poly.mean(0)
    best = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-9)
        if np.dot(c - a, n) < 0:
            n = -n
        best = min(best, float(np.dot(p - a, n)))
    return best


def cg_zone(d: float, margin: float) -> int:
    if margin < 0.0:
        return 4
    return 1 if d <= ZONE_IN else (2 if d <= ZONE_OUT else 3)


class CogOverlay:
    def __init__(self, print_every: int = 50, follow_trunk: bool = True):
        self.print_every = print_every
        # MuJoCo's TRACKING camera centres on the tracked body's SUBTREE centre of mass, i.e. the
        # whole robot's CoG, so the trunk (and the circles around it) appear to swing around the
        # CoG. follow_trunk switches to a free camera whose look-at point is the trunk centre.
        self.follow_trunk = follow_trunk
        self._model = None
        self._hist = deque(maxlen=int(GRAPH_S * 50) + 1)      # (t, height, d)
        self._lock = threading.Lock()
        self._viewer = None
        self._thread = None
        self._n = 0
        self._zone_count = {1: 0, 2: 0, 3: 0, 4: 0}
        self._geomid = np.zeros(1, np.int32)
        self._down = np.array([0.0, 0.0, -1.0])

    def _bind(self, model):
        self._model = model
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.wheels = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, w) for w in WHEELS]
        self.robot_root = int(model.body_rootid[self.base])

    def _ground_below(self, model, data, p):
        """z of the first non-robot surface straight below p (falls back to 0)."""
        start = np.array(p, np.float64)
        for _ in range(8):
            dist = mujoco.mj_ray(model, data, start, self._down, None, 1, -1, self._geomid)
            if dist < 0:
                return 0.0
            hit = start + self._down * dist
            gid = int(self._geomid[0])
            if int(model.body_rootid[model.geom_bodyid[gid]]) != self.robot_root:
                return float(hit[2])
            start = hit + self._down * 1e-4          # hit a leg/wheel: keep going down
        return 0.0

    def draw(self, viewer, model, data):
        scn = getattr(viewer, "user_scn", None)
        if scn is None:
            return
        if model is not self._model:
            self._bind(model)
        cog = data.subtree_com[self.base].copy()
        gz = self._ground_below(model, data, cog)
        h = float(cog[2] - gz)
        trunk = data.xpos[self.base].copy()                       # trunk box centre = base origin
        cam = getattr(viewer, "cam", None)
        if self.follow_trunk and cam is not None:
            if cam.type != mujoco.mjtCamera.mjCAMERA_FREE:
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE        # keeps distance/azimuth/elevation
            cam.lookat[:] = trunk
        d = float(np.linalg.norm(cog[:2] - trunk[:2]))           # horizontal CG - trunk-centre distance
        ground = np.array([data.xpos[i] for i in self.wheels])
        ground[:, 2] -= WHEEL_R
        poly = ground[:, :2]
        margin = _poly_margin(cog[:2], poly)
        zone = cg_zone(d, margin)
        self._zone_count[zone] += 1
        # Each mark sits on the ground directly below its OWN point: the circles and the trunk-centre
        # dot use the ground under the trunk centre, the CoG disc the ground under the CoG. (Sharing
        # the CoG's ground height made the circles hop with the CoG over bumps.)
        gz_trunk = self._ground_below(model, data, trunk)
        proj = np.array([cog[0], cog[1], gz + 0.004])
        tc = np.array([trunk[0], trunk[1], gz_trunk + 0.004])

        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], cog, np.eye(3), [1, 0.1, 0.1, 0.9])
        _line(scn, cog, proj, 3, [1, 0.2, 0.2, 0.9])
        _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.012, 0.002, 0], tc, np.eye(3), [1, 1, 1, 0.95])
        _circle(scn, tc, ZONE_IN, 2, [0.1, 0.9, 0.2, 0.9])
        _circle(scn, tc, ZONE_OUT, 3, [1.0, 0.5, 0.0, 0.95])
        _line(scn, tc, proj, 2, ZONE_RGBA[zone])
        _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, 0.003, 0], proj, np.eye(3), ZONE_RGBA[zone])
        for i in range(4):
            a, b = ground[i].copy(), ground[(i + 1) % 4].copy()
            _line(scn, a, b, 2, [1, 0.85, 0.1, 0.9])

        with self._lock:
            self._hist.append((float(data.time), h, d * 100.0))
        if self._viewer is not viewer:
            self._viewer = viewer
            with self._lock:
                self._hist.clear()
            if self._thread is None:
                self._thread = threading.Thread(target=self._graph_loop, daemon=True)
                self._thread.start()

        self._n += 1
        if self.print_every and self._n % self.print_every == 0:
            R = data.xmat[self.base].reshape(3, 3)
            off = R.T @ np.append(cog[:2] - trunk[:2], 0.0)
            tot = max(1, sum(self._zone_count.values()))
            share = " ".join(f"z{k} {100.0 * v / tot:4.1f}%" for k, v in self._zone_count.items())
            print(f"[CoG] d {d*100:4.1f} cm ZONE {zone} (fwd {off[0]*100:+.1f}, left {off[1]*100:+.1f} cm) | "
                  f"height {h:.3f} m | quad margin {margin*100:+.1f} cm | time in zones: {share}")

    def _graph_loop(self):
        """Push the graphs ~15 Hz from their own thread, never inside viewer.lock()."""
        fh = mujoco.MjvFigure()
        fh.title = "CoG height above ground [m]"
        fh.xlabel = "time [s]"
        fh.flg_extend = 0
        fh.gridsize = [5, 5]
        fh.linename[0] = "CoG z"
        fh.linename[1] = "nominal"
        fh.linergb[0] = [1.0, 0.25, 0.25]
        fh.linergb[1] = [0.6, 0.6, 0.6]
        fh.figurergba = [0.08, 0.08, 0.08, 0.6]
        fd = mujoco.MjvFigure()
        fd.title = "CG distance from trunk centre d [cm]"
        fd.xlabel = "time [s]"
        fd.flg_extend = 0
        fd.gridsize = [5, 5]
        fd.linename[0] = "d"
        fd.linename[1] = "5 cm"
        fd.linename[2] = "8 cm"
        fd.linergb[0] = [0.3, 0.7, 1.0]
        fd.linergb[1] = [0.1, 0.9, 0.2]
        fd.linergb[2] = [1.0, 0.5, 0.0]
        fd.figurergba = [0.08, 0.08, 0.08, 0.6]
        rect_h = mujoco.MjrRect(0, 0, 520, 280)
        rect_d = mujoco.MjrRect(0, 290, 520, 280)
        while True:
            v = self._viewer
            try:
                running = v is not None and v.is_running()
            except Exception:
                running = False
            if not running:
                time.sleep(0.2)
                continue
            with self._lock:
                pts = np.array(self._hist, dtype=np.float64)
            if len(pts) > 1:
                t1 = pts[-1, 0]
                t0 = t1 - GRAPH_S
                n = len(pts)
                fh.linepnt[0] = n
                fh.linedata[0][: 2 * n] = pts[:, :2].reshape(-1)
                fh.linepnt[1] = 2
                fh.linedata[1][:4] = [t0, NOMINAL_H, t1, NOMINAL_H]
                fh.range[0] = [t0, t1]
                fh.range[1] = [min(pts[:, 1].min(), NOMINAL_H) - 0.02, max(pts[:, 1].max(), NOMINAL_H) + 0.02]
                fd.linepnt[0] = n
                fd.linedata[0][: 2 * n] = pts[:, [0, 2]].reshape(-1)
                for k, y in ((1, ZONE_IN * 100), (2, ZONE_OUT * 100)):
                    fd.linepnt[k] = 2
                    fd.linedata[k][:4] = [t0, y, t1, y]
                fd.range[0] = [t0, t1]
                fd.range[1] = [0.0, max(10.0, float(pts[:, 2].max()) + 1.0)]
                try:
                    v.set_figures([(rect_h, fh), (rect_d, fd)])
                except Exception:
                    pass
            time.sleep(1.0 / 15.0)
