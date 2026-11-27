"""Live centre-of-gravity overlay for the MuJoCo passive viewer.

Gravity is uniform in MuJoCo, so the centre of gravity is exactly the centre
of mass of the whole robot, payload included: data.subtree_com of `base`.

Drawn into viewer.user_scn (call draw() after anything that resets ngeom):
  * red sphere   - the CoG
  * red line     - vertical drop from the CoG to the terrain directly below
  * ground disc  - that point: green inside the wheel support polygon, red outside
  * yellow lines - support polygon through the 4 wheel ground points
Plus a graph in the viewer's bottom-left corner: CoG height above the terrain
directly below it vs time (last 10 s); the grey line is the STANCE CG HEIGHT h0
(0.354 m unloaded, CURRICULUM_PLAN 9.1), labelled in the legend. The ported
version drew the 0.44 m BASE height there, which is not a CG height: an upright
robot's CG sits about 9 cm below its base origin, so the red curve always read
"too low". Pass ``nominal_h`` (e.g. the h0 computed with the payload) to override.
A one-line readout prints about once per second.

Ported from origin/ultimate_test:scripts/_cog_overlay.py (WP10).
"""
from __future__ import annotations

import threading
import time
from collections import deque

import mujoco
import numpy as np

WHEELS = ("FL_wheel", "FR_wheel", "RR_wheel", "RL_wheel")  # polygon order
WHEEL_R = 0.086
NOMINAL_H = 0.354        # stance CG height h0 of the unloaded robot (CP 9.1), NOT the 0.44049 m base height
GRAPH_S = 10.0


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


class CogOverlay:
    def __init__(self, print_every: int = 50, nominal_h: float = NOMINAL_H):
        self.print_every = print_every
        self.nominal_h = float(nominal_h)
        self._model = None
        self._hist = deque(maxlen=int(GRAPH_S * 50) + 1)
        self._lock = threading.Lock()
        self._viewer = None
        self._thread = None
        self._n = 0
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
        ground = np.array([data.xpos[i] for i in self.wheels])
        ground[:, 2] -= WHEEL_R
        poly = ground[:, :2]
        margin = _poly_margin(cog[:2], poly)
        proj = np.array([cog[0], cog[1], gz + 0.003])

        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], cog, np.eye(3), [1, 0.1, 0.1, 0.9])
        _line(scn, cog, proj, 3, [1, 0.2, 0.2, 0.9])
        _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.04, 0.002, 0], proj, np.eye(3),
             [0.1, 0.9, 0.2, 0.9] if margin > 0 else [1, 0.1, 0.1, 0.9])
        for i in range(4):
            a, b = ground[i].copy(), ground[(i + 1) % 4].copy()
            _line(scn, a, b, 2, [1, 0.85, 0.1, 0.9])

        with self._lock:
            self._hist.append((float(data.time), h))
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
            off = R.T @ np.append(cog[:2] - poly.mean(0), 0.0)
            print(f"[CoG] height {h:.3f} m | offset from wheel-centre x {off[0]*100:+.1f} "
                  f"y {off[1]*100:+.1f} cm (body frame) | margin to edge {margin*100:+.1f} cm"
                  f" | total mass {float(model.body_subtreemass[self.base]):.2f} kg")

    def _graph_loop(self):
        """Push the graph ~15 Hz from its own thread, never inside viewer.lock()."""
        fig = mujoco.MjvFigure()
        fig.title = "CoG height above ground [m]"
        fig.xlabel = "time [s]"
        fig.flg_extend = 0
        fig.gridsize = [5, 5]
        fig.linename[0] = "CoG z"
        fig.linename[1] = f"stance CG {self.nominal_h:.3f} m"
        fig.linergb[0] = [1.0, 0.25, 0.25]
        fig.linergb[1] = [0.6, 0.6, 0.6]
        fig.figurergba = [0.08, 0.08, 0.08, 0.6]
        rect = mujoco.MjrRect(0, 0, 520, 300)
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
                fig.linepnt[0] = n
                fig.linedata[0][: 2 * n] = pts.reshape(-1)
                fig.linepnt[1] = 2
                fig.linedata[1][:4] = [t0, self.nominal_h, t1, self.nominal_h]
                fig.range[0] = [t0, t1]
                fig.range[1] = [min(pts[:, 1].min(), self.nominal_h) - 0.02,
                                max(pts[:, 1].max(), self.nominal_h) + 0.02]
                try:
                    v.set_figures((rect, fig))
                except Exception:
                    pass
            time.sleep(1.0 / 15.0)
