"""Which wheel contact precedes a fall? (2026-12-06, ROBUST_NO_SPEED_LOSS_PLAN.md section 4.)

The broad Terrain.py screen (terrain_broad.run_one: same scene, DR, seeds as the battery) with a 50 Hz contact logger
in the headless viewer: each wheel contact (>= 20 N logged, >= 50 N counted) with an obstacle (tr_obs_*) or the floor
is classified by its normal vs the wheel axle: side face (|n.axle| > 0.7), tread (< 0.3), rim (between). Per class:
contact onsets (>= 0.3 s apart per wheel) and the share followed by a fall within 2 s; per fall: the last obstacle
contact class in the 2 s before it. Reproduces the battery's screen run by run (checked 96/96 on C75A).

usage: wheel_contact_probe.py POLICY.pt (deploy.yaml beside it) --out contact.json [--seeds 32] [--workers 12]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "eval"))
WHEELS = ("FL", "FR", "RL", "RR")


def _patch():
    import mujoco
    import terrain_headless as TH
    if getattr(TH.FakeViewer, "_cp", False):
        return
    orig = TH.FakeViewer.is_running

    def is_running(self):
        if not hasattr(self, "_cw"):
            TH._last_viewer = self
            m = self.m
            self._cw = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{w}_wheel_collision"): i
                        for i, w in enumerate(WHEELS)}
            self._obs = np.array([(m.geom(i).name or "").startswith("tr_obs") for i in range(m.ngeom)])
            self._f6 = np.zeros(6)
            self.holder["contacts"] = []
            self._next_c = 0.0
        d = self.d
        t = float(d.time)
        if t >= self._next_c:
            self._next_c = t + 0.02
            best = {}
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in self._cw:
                    wg, og = g1, g2
                elif g2 in self._cw:
                    wg, og = g2, g1
                else:
                    continue
                if self.m.body_rootid[self.m.geom_bodyid[og]] == self.m.body_rootid[self.m.geom_bodyid[wg]]:
                    continue
                cs = abs(float(np.asarray(c.frame[:3]) @ d.geom_xmat[wg].reshape(3, 3)[:, 2]))
                cls = "side" if cs > 0.7 else ("tread" if cs < 0.3 else "rim")
                mujoco.mj_contactForce(self.m, d, i, self._f6)
                k = (self._cw[wg], cls, "obs" if self._obs[og] else "floor")
                best[k] = max(best.get(k, 0.0), abs(float(self._f6[0])))
            for (w, cls, tgt), f in best.items():
                if f >= 20.0 and not (tgt == "floor" and cls == "tread"):
                    self.holder["contacts"].append((round(t, 3), w, cls, tgt, round(f, 1)))
        return orig(self)

    TH.FakeViewer.is_running = is_running
    TH.FakeViewer._cp = True


def job(j):
    _patch()
    import terrain_headless as TH
    import terrain_broad as TB
    TH._last_viewer = None
    r = TB.run_one(j)
    v = TH._last_viewer
    return {"scen": r["scen"], "seed": r["seed"], "fell": r["fell"],
            "contacts": list(v.holder.get("contacts", [])) if v is not None else []}


def summarise(rows: list[dict]) -> dict:
    ep, epf = collections.Counter(), collections.Counter()
    for r in rows:
        last = {}
        for (t, w, cls, tgt, f) in r["contacts"]:
            if f < 50:
                continue
            k = f"{cls}_{tgt}"
            if t - last.get((k, w), -9) > 0.3:
                ep[k] += 1
                if r["fell"] and 0 <= r["fell"] - t <= 2.0:
                    epf[k] += 1
            last[(k, w)] = t
    pre = collections.Counter()
    for r in rows:
        if not r["fell"]:
            continue
        cs = {(c[2], c[3]) for c in r["contacts"] if r["fell"] - 2.0 <= c[0] <= r["fell"] and c[4] >= 50}
        pre[next((f"{a}_obs" for a in ("side", "rim", "tread") if (a, "obs") in cs), "none")] += 1
    return {"falls": sum(1 for r in rows if r["fell"]), "runs": len(rows),
            "onsets": dict(ep), "fall_within_2s": dict(epf),
            "rate": {k: epf[k] / ep[k] for k in ep}, "falls_by_last_contact": dict(pre)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    import terrain_broad as TB
    spec = dict(TB.DEFAULT_SPEC)
    pol = str(Path(a.policy).resolve())
    jobs = [(pol, s, 200 + k, 1.0, 60.0, spec, "headless") for s in ("cruise55", "stopgo", "steer4")
            for k in range(a.seeds)]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        rows = list(pool.imap_unordered(job, jobs))
    s = summarise(rows)
    json.dump({"summary": s, "rows": rows}, open(a.out, "w"))
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
