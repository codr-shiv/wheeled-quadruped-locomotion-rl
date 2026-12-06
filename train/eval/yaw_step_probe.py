"""Yaw-step response of an exported policy (2026-12-06, ROBUST_NO_SPEED_LOSS_PLAN.md section 3).

deploy_audit's simulator, flat ground: rest until 1 s, vx ramp to V over 1 s, straight 2-4 s, wz = s * 1.0 rad/s 4-7 s,
wz = 0 7-10 s; V in 0 / 2 / 4 / 5.5 m/s, s = +-1, payload none or 10 kg at each +-7 / +-7 / +14 cm corner (40 runs).
Per run: steady yaw rate 5-7 s, heading overrun 7-10 s, fall. Summary: mean steady yaw rate per speed (ratio to the
ordered 1.0 rad/s) and the falls.

usage: yaw_step_probe.py EXPORT_DIR (final.pt + deploy.yaml) --out yaw.json [--workers 8]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
PAYLOADS = {"none": (0.0, 0.0, 0.0, 0.0), "FL": (10.0, 0.07, 0.07, 0.14), "FR": (10.0, 0.07, -0.07, 0.14),
            "RL": (10.0, -0.07, 0.07, 0.14), "RR": (10.0, -0.07, -0.07, 0.14)}
SPEEDS = (0.0, 2.0, 4.0, 5.5)
W = 1.0


def cmd_fn(V, s):
    def f(t):
        vx = 0.0 if t < 1.0 else V * min((t - 1.0) / 1.0, 1.0)
        return (vx, 0.0, s * W if 4.0 <= t < 7.0 else 0.0)
    return f


def job(args):
    pdir, pl, V, s, act_model = args
    import mujoco
    import deploy_audit as da
    import eval_policy_dhav1w as ev
    ns = argparse.Namespace(actuator_model=act_model, actuator_report=False)
    rt = ev.build_runtime("yaw", str(Path(pdir) / "final.pt"), str(Path(pdir) / "deploy.yaml"), False, None,
                          actuator_args=ns)
    rt.spawn_yaw = 0.0
    model = da.load_scene("flat", PAYLOADS[pl])
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    T = {"t": [], "yaw": []}
    st = {"fell": False}

    def tick(d, info):
        R = d.xmat[idx.base_id].reshape(3, 3)
        T["t"].append(float(d.time)); T["yaw"].append(math.atan2(R[1, 0], R[0, 0]))
        g = info["proj_grav"]
        if math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2]))))) > 60:
            st["fell"] = True
            return True
        return False

    ev.rollout(model, data, rt, idx, (0.0, 0.0, 0.0), 10.0, probe=None, spawn_dz=0.0, cmd_fn=cmd_fn(V, s),
               tick_hook=tick, step_hook=None)
    t = np.array(T["t"])
    if st["fell"] or len(t) < 400:
        return {"pl": pl, "V": V, "s": s, "fell": True}
    yaw = np.unwrap(np.array(T["yaw"])) * s
    yr = np.gradient(yaw, t)
    y = lambda tt: float(np.interp(tt, t, yaw))   # noqa: E731
    return {"pl": pl, "V": V, "s": s, "fell": False, "wz_ss": float(yr[(t >= 5.0) & (t < 7.0)].mean()),
            "overrun": y(10.0) - y(7.0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from _actuator import add_actuator_args
    p = argparse.ArgumentParser(); add_actuator_args(p); act = p.parse_args([]).actuator_model
    jobs = [(str(Path(a.export_dir).resolve()), pl, V, s, act) for pl in PAYLOADS for V in SPEEDS for s in (1, -1)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(job, jobs)
    summ = {"falls": sum(r["fell"] for r in rows), "runs": len(rows)}
    for V in SPEEDS:
        ok = [r for r in rows if r["V"] == V and not r["fell"]]
        summ[f"wz_ratio@{V:g}"] = sum(r["wz_ss"] for r in ok) / len(ok) / W if ok else None
        summ[f"overrun_max@{V:g}"] = max((abs(r["overrun"]) for r in ok), default=None)
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
