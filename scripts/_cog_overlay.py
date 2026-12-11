"""Live centre-of-gravity overlay for the MuJoCo passive viewer, with the one-shot v2 CG zones.

Gravity is uniform in MuJoCo, so the centre of gravity is exactly the centre
of mass of the whole robot, payload included: data.subtree_com of `base`.

CG zones (docs/ONE_SHOT_V2_PLAN.md 2.4, rewards.cg_circle_distance / cg_zone_penalty):
d = horizontal distance from the CG's ground projection to the trunk centre's (the trunk
collision box is centred at the base origin; the default stance has d = 3.1 cm).
  zone 1  d <= 7 cm                          (Free: no penalty)
  zone 2  beyond 7 cm, inside the wheel quad (Quadratic penalty)
  zone 3  CG outside the wheel quadrilateral (Linear penalty)

Drawn into viewer.user_scn (call draw() after anything that resets ngeom):
  * red sphere      - the CoG
  * blue line       - gravity direction (vertical drop from CoG to ground)
  * red disc        - the CoG's ground projection
  * white dot       - trunk centre's ground projection
  * orange circle   - 7 cm free zone around the trunk centre
  * green lines     - wheel support rectangle through the 4 wheel ground points
Two graphs in the viewer's bottom-left corner (last 10 s), styled after the obstacle-course
reference plots: CG height [cm] vs time on obstacles (data line + "Normal height"), and CG
distance to the nearest wheel-support-polygon edge [cm] vs time (signed: + inside, - outside;
zero line = "Wheel edge", hatched band below it = "Outside support polygon"). MuJoCo figures
have no shaded-span primitive, so the outside band is a hatched polyline; wheel-on-obstacle
spans are left for the caller to add. A one-line readout prints about once per second, with the
share of time spent in each zone so far.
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
NOMINAL_H_CM = NOMINAL_H * 100.0
GRAPH_S = 10.0
ZONE_FREE = 0.07                        # 7 cm free zone radius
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
        return 3
    return 1 if d <= ZONE_FREE else 2


class CogOverlay:
    def __init__(self, print_every: int = 50, follow_trunk: bool = True,
                 series_label: str = "10 kg at a corner"):
        self.print_every = print_every
        self.series_label = series_label  # legend entry for the data line in both graphs
        # MuJoCo's TRACKING camera centres on the tracked body's SUBTREE centre of mass, i.e. the
        # whole robot's CoG, so the trunk (and the circles around it) appear to swing around the
        # CoG. follow_trunk switches to a free camera whose look-at point is the trunk centre.
        self.follow_trunk = follow_trunk
        self._model = None
        self._hist = deque(maxlen=int(GRAPH_S * 50) + 1)      # (t, height_cm, margin_cm) at ~50 Hz
        self._last_hist_t = -1.0
        self._lock = threading.Lock()
        self._viewer = None
        self._thread = None
        self._n = 0
        self._zone_count = {1: 0, 2: 0, 3: 0}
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

        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], cog, np.eye(3), [1, 0.1, 0.1, 0.95])
        _line(scn, cog, proj, 3, [0.15, 0.35, 1.0, 0.95])
        _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.012, 0.002, 0], tc, np.eye(3), [1, 1, 1, 0.95])
        _circle(scn, tc, ZONE_FREE, 3, [1.0, 0.55, 0.0, 0.95])
        _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, 0.003, 0], proj, np.eye(3), [1.0, 0.12, 0.12, 0.95])
        for i in range(4):
            a, b = ground[i].copy(), ground[(i + 1) % 4].copy()
            _line(scn, a, b, 4, [0.05, 0.8, 0.45, 0.95])

        t_now = float(data.time)
        if t_now < self._last_hist_t:
            with self._lock:
                self._hist.clear()
            self._last_hist_t = -1.0
        if self._last_hist_t < 0.0 or (t_now - self._last_hist_t) >= 0.0199:
            self._last_hist_t = t_now
            with self._lock:
                self._hist.append((t_now, h * 100.0, margin * 100.0))
        if not getattr(viewer, "_headless", False) and self._viewer is not viewer:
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

    def _make_figures(self):
        fh = mujoco.MjvFigure()
        fh.title = "CG height vs time on obstacles [cm]"
        fh.xlabel = "Time on the obstacle course [s]"
        fh.flg_extend = 0
        fh.gridsize = [5, 7]  # MuJoCo snaps [25, 45] -> [20, 50]; 7 gridlines => step 5 (20,25,30,35,40,45,50)
        fh.linergb[0] = [0.75, 0.6, 1.0]
        fh.linergb[1] = [0.6, 0.6, 0.6]
        fh.figurergba = [0.08, 0.08, 0.08, 0.6]
        fd = mujoco.MjvFigure()
        fd.title = "CG distance to wheel edge vs time on obstacles [cm]"
        fd.xlabel = "Time on the obstacle course [s]"
        fd.flg_extend = 0
        fd.gridsize = [5, 7]  # MuJoCo snaps [5, 25] -> [0, 30]; 7 gridlines => step 5 (0,5,10,15,20,25,30)
        fd.linergb[0] = [0.75, 0.6, 1.0]
        fd.linergb[1] = [0.6, 0.6, 0.6]
        fd.linergb[2] = [0.45, 0.45, 0.55]
        fd.figurergba = [0.08, 0.08, 0.08, 0.6]
        rect_h = mujoco.MjrRect(0, 0, 520, 280)
        rect_d = mujoco.MjrRect(0, 290, 520, 280)
        return fh, fd, rect_h, rect_d

    def _update_figures(self, fh, fd) -> bool:
        with self._lock:
            pts = np.array(self._hist, dtype=np.float64)
        if len(pts) <= 1:
            return False
        t1 = pts[-1, 0]
        t0 = pts[0, 0] if (t1 - pts[0, 0]) < GRAPH_S else (t1 - GRAPH_S)
        if t1 <= t0:
            t1 = t0 + 0.1
        n = len(pts)
        fh.linepnt[0] = n
        fh.linedata[0][: 2 * n] = pts[:, :2].reshape(-1)
        fh.linepnt[1] = 2
        fh.linedata[1][:4] = [t0, NOMINAL_H_CM, t1, NOMINAL_H_CM]
        fh.range[0] = [t0, t1]
        fh.range[1] = [25.0, 45.0]
        fd.linepnt[0] = n
        fd.linedata[0][: 2 * n] = pts[:, [0, 2]].reshape(-1)
        fd.linepnt[1] = 0
        ymin, ymax = 5.0, 25.0
        fd.linepnt[2] = 0
        fd.range[0] = [t0, t1]
        fd.range[1] = [ymin, ymax]
        return True

    def overlay_graphs_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """Composite matplotlib graphs with exact [25,45] and [5,25] Y-axes onto the bottom-left of frame."""
        with self._lock:
            pts = np.array(self._hist, dtype=np.float64)
        if len(pts) <= 1:
            return frame

        if not hasattr(self, "_mpl_ctx"):
            import matplotlib  # noqa: PLC0415
            matplotlib.use("Agg")
            from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415
            from matplotlib.figure import Figure  # noqa: PLC0415

            fig = Figure(figsize=(5.0, 7.0), dpi=100, facecolor=(0.06, 0.06, 0.08, 0.78))
            canvas = FigureCanvasAgg(fig)
            ax_d = fig.add_axes([0.14, 0.56, 0.82, 0.38], facecolor=(0.04, 0.04, 0.06, 0.85))
            ax_h = fig.add_axes([0.14, 0.08, 0.82, 0.38], facecolor=(0.04, 0.04, 0.06, 0.85))
            for ax in (ax_d, ax_h):
                ax.tick_params(colors="white", labelsize=8.5)
                for sp in ax.spines.values():
                    sp.set_color((0.65, 0.65, 0.7))
                ax.grid(True, color=(0.35, 0.35, 0.4), linewidth=0.6)
            ax_d.set_title("CG distance to wheel edge vs time on obstacles [cm]", color="white", fontsize=9.2, pad=4)
            ax_d.set_xlabel("Time on the obstacle course [s]", color="white", fontsize=8.5, labelpad=2)
            ax_d.set_ylim(5.0, 25.0)
            ax_d.set_yticks([5, 10, 15, 20, 25])
            ax_h.set_title("CG height vs time on obstacles [cm]", color="white", fontsize=9.2, pad=4)
            ax_h.set_xlabel("Time on the obstacle course [s]", color="white", fontsize=8.5, labelpad=2)
            ax_h.set_ylim(25.0, 45.0)
            ax_h.set_yticks([25, 30, 35, 40, 45])
            line_d, = ax_d.plot([], [], color=(0.75, 0.6, 1.0), linewidth=1.8)
            line_h, = ax_h.plot([], [], color=(0.75, 0.6, 1.0), linewidth=1.8)
            line_nom = ax_h.axhline(NOMINAL_H_CM, color=(0.6, 0.6, 0.6), linestyle="--", linewidth=1.0)
            self._mpl_ctx = (fig, canvas, ax_d, ax_h, line_d, line_h, line_nom)

        fig, canvas, ax_d, ax_h, line_d, line_h, _ = self._mpl_ctx
        t1 = pts[-1, 0]
        t0 = pts[0, 0] if (t1 - pts[0, 0]) < GRAPH_S else (t1 - GRAPH_S)
        if t1 <= t0:
            t1 = t0 + 0.1
        line_d.set_data(pts[:, 0], pts[:, 2])
        ax_d.set_xlim(t0, t1)
        line_h.set_data(pts[:, 0], pts[:, 1])
        ax_h.set_xlim(t0, t1)
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        gh, gw = rgba.shape[:2]
        fh, fw = frame.shape[:2]
        gh = min(gh, fh)
        gw = min(gw, fw)
        alpha = rgba[:gh, :gw, 3:4].astype(np.float32) / 255.0
        roi = frame[fh - gh:fh, 0:gw].astype(np.float32)
        blended = alpha * rgba[:gh, :gw, :3].astype(np.float32) + (1.0 - alpha) * roi
        out = frame.copy()
        out[fh - gh:fh, 0:gw] = np.clip(blended, 0, 255).astype(np.uint8)
        return out

    def render_figures(self, mjr_context) -> None:
        """Draw the two figures directly onto an offscreen MjrContext."""
        if not hasattr(self, "_offscreen_figs"):
            self._offscreen_figs = self._make_figures()
        fh, fd, rect_h, rect_d = self._offscreen_figs
        if self._update_figures(fh, fd):
            mujoco.mjr_figure(rect_h, fh, mjr_context)
            mujoco.mjr_figure(rect_d, fd, mjr_context)

    def _graph_loop(self):
        """Push the graphs ~15 Hz from their own thread, never inside viewer.lock()."""
        fh, fd, rect_h, rect_d = self._make_figures()
        while True:
            v = self._viewer
            try:
                running = v is not None and v.is_running()
            except Exception:
                running = False
            if not running:
                time.sleep(0.2)
                continue
            if self._update_figures(fh, fd):
                try:
                    v.set_figures([(rect_h, fh), (rect_d, fd)])
                except Exception:
                    pass
            time.sleep(1.0 / 15.0)
