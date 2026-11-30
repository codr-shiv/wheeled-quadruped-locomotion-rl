"""Record a self-collision in the REAL Terrain.py (official curve, gamma 1, its payload / shoves / obstacles):
runs Terrain.py headless (terrain_headless_cam's fake viewer) and, every physics step, checks MuJoCo contacts for a
pair of ROBOT geoms on non-adjacent bodies (a self-collision; Terrain.py itself does not detect these). Keeps a
rolling 3 s buffer of rendered frames (front and side tracking cameras) and, at the first self-contact, records
1.5 s more and writes a real-time and a 4x slow-motion mp4, plus a text log of the contact (which geoms, time, speed).
usage: MUJOCO_GL=egl terrain_selfcol_video.py MODEL.pt OUTDIR [--seeds 200 201 ...] [--scen cruise55]"""
import argparse, collections, json, math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_headless_cam as TH

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(200, 212))); ap.add_argument("--scen", default="cruise55")
ap.add_argument("--T", type=float, default=60.0)
ap.add_argument("--norender", action="store_true", help="count / locate only, no frames")
ap.add_argument("--require", default="", help="only trigger when BOTH contact geom names contain this text (e.g. wheel)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
FPS = 30

class RecViewer(TH.FakeViewer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        import mujoco
        m = self.m
        self.mj = mujoco
        root = int(m.body_rootid[self.bid])
        self.rbody = {b for b in range(m.nbody) if int(m.body_rootid[b]) == root}
        self.par = {b: int(m.body_parentid[b]) for b in range(m.nbody)}
        self.r = None if a.norender else mujoco.Renderer(m, 360, 480)
        self.cams = []
        for az, el, dist in ((180.0, -12.0, 1.6), (90.0, -10.0, 2.0)):   # front (looking back at the front legs), side
            c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_TRACKING; c.trackbodyid = self.bid
            c.azimuth, c.elevation, c.distance = az, el, dist; self.cams.append(c)
        self.buf = collections.deque(maxlen=int(3.0 * FPS)); self.next_frame = 0.0
        self.hit = None; self.stop_at = None; self.info = None
        RecViewer._last = self

    def _selfcontact(self):
        m, d = self.m, self.d
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 in self.rbody and b2 in self.rbody and b1 != b2 and self.par[b1] != b2 and self.par[b2] != b1:
                n1 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, c.geom1) or f"g{c.geom1}"
                n2 = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, c.geom2) or f"g{c.geom2}"
                if "payload" in n1 or "payload" in n2:
                    continue
                if a.require and not (a.require in n1 and a.require in n2):
                    continue
                return n1, n2, float(c.dist)
        return None

    def _frame(self):
        import numpy as np
        imgs = []
        for c in self.cams:
            self.r.update_scene(self.d, camera=c); imgs.append(self.r.render().copy())
        f = np.concatenate(imgs, axis=1)
        if self.hit is not None:                      # red border after the contact
            f[:6] = (255, 0, 0); f[-6:] = (255, 0, 0)
        self.buf.append((float(self.d.time), f))

    def is_running(self):
        ok = super().is_running()
        t = float(self.d.time)
        if not a.norender and t >= self.next_frame:
            self.next_frame = t + 1.0 / FPS; self._frame()
        if self.hit is None and t > 2.0:
            sc = self._selfcontact()
            if sc:
                self.hit = t; self.stop_at = t + 1.5
                L = self.log[-1] if self.log else None
                self.info = {"t": round(t, 3), "geoms": sc[:2], "dist": sc[2], "vx": L[4] if L else None,
                             "roll": L[6] if L else None, "pitch": L[7] if L else None}
        if self.stop_at is not None and t >= self.stop_at:
            return False
        return ok

def write(frames, path, fps):
    import imageio.v2 as iio
    w = iio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    for _, f in frames: w.append_data(f)
    w.close()

TH.FakeViewer = RecViewer
summary = []
for seed in a.seeds:
    r = TH.run_one((a.model, a.scen, seed, 1.0, a.T))
    v = RecViewer._last
    rec = {"seed": seed, "fell": r["fell"], "selfcontact": v.info}
    summary.append(rec); print(json.dumps(rec), flush=True)
    if v.hit is not None and not a.norender:
        frames = list(v.buf)
        base = os.path.join(a.out, f"selfcol_seed{seed}_t{v.hit:.1f}")
        write(frames, base + "_realtime.mp4", FPS)
        write(frames, base + "_slow4x.mp4", FPS // 4 if FPS >= 8 else 2)
        json.dump(rec, open(base + ".json", "w"), indent=1)
        print("WROTE", base, flush=True)
        break
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
