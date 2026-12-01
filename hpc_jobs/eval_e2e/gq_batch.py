#!/usr/bin/env python3
"""Held-out terrain gate: gym-quadruped scenes x seeds for one exported policy, in parallel, one JSON out.

Wraps gym-quadruped's ``examples/dhav1w_policy.py`` (``run_episode``) unchanged. Scenes come from published sources
(MuJoCo Playground rough terrain, myoassist boulders / stones / rough ground, gym-quadruped slippery strip, MuJoCo
soft-contact patches); none of them is in the training terrain generator. ``--gamma 1`` = 10 kg payload at the
(+7, +7, +14) cm corner, per-wheel friction changes, motor / mass / damping scaling, delay, sensor noise and 250 N
lateral pushes every 6 s; ``--seed`` draws the random parts, so every policy meets the same robots.

    python scripts/rs/gq_batch.py --policy D/export/final.pt --seeds 6 --seed0 200 --workers 6 --out D/gq.json

Needs GQ_ROOT (the gym-quadruped checkout) importable: PYTHONPATH must contain GQ_ROOT.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# scene -> (forward command m/s, stop-x m or None, seconds). Lengths from TERRAIN_SHORTLIST.md (end of each course).
SCENES = {
    "mjp_rough": (5.5, None, 12.0),      # 20 x 20 m, 0-5 cm bumps every 7.8 cm (MuJoCo Playground)
    "myo_boulders": (5.5, 38.0, 25.0),   # half-buried rocks up to 9 cm (myoassist)
    "myo_stones": (5.5, 38.0, 25.0),     # raised plates 5-10 cm (myoassist)
    "myo_rough": (5.5, 38.0, 25.0),      # hills, pits, terraces up to 5 cm (myoassist)
    "mj_soft": (5.5, 40.0, 25.0),        # hard / turf / soil / mud / rubber patches (MuJoCo contact params)
    "slippery": (2.0, 31.0, 20.0),       # mu 0.8 then 0.03 strip (gym-quadruped); low-speed by design
}


def _run(job):
    scene, seed, policy, gamma, actuator = job
    gq = Path(os.environ["GQ_ROOT"])
    sys.path.insert(0, str(gq / "examples"))
    import dhav1w_policy as dp  # noqa: PLC0415

    vx, stop_x, dur = SCENES[scene]
    args = SimpleNamespace(vx=vx, vy=0.0, wz=0.0, duration=dur, friction=0.8, stop_x=stop_x, gamma=gamma,
                           no_heading_hold=False, seed=seed, actuator=actuator, render=False, realtime=False)
    pol = Path(policy)
    t0 = time.time()
    try:
        r = dp.run_episode(scene, args, pol, pol.with_name("deploy.yaml"))
        r = {k: (float(v) if hasattr(v, "__float__") and not isinstance(v, bool) else v) for k, v in r.items()}
        r.update(scen=scene, seed=seed, error=None)
    except Exception as e:  # noqa: BLE001  a crash is recorded, not hidden
        r = {"scen": scene, "seed": seed, "fell": None, "error": f"{type(e).__name__}: {e}"}
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--actuator", default="measured", choices=("measured", "trained"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "GQ_ROOT" not in os.environ:
        raise SystemExit("set GQ_ROOT to the gym-quadruped checkout")
    jobs = [(s, a.seed0 + k, a.policy, a.gamma, a.actuator) for s in a.scenes for k in range(a.seeds)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    errs = [r for r in res if r.get("error")]
    print(f"== gym-quadruped gate: {len(res)} runs, falls {sum(bool(r.get('fell')) for r in res)}, errors {len(errs)}")
    for s in a.scenes:
        rs = [r for r in res if r["scen"] == s and not r.get("error")]
        if rs:
            v = [r["vx_after_2s"] for r in rs if r.get("vx_after_2s") == r.get("vx_after_2s")]
            print(f"   {s:<14} falls {sum(bool(r['fell']) for r in rs)}/{len(rs)}  mean vx {sum(v) / max(len(v), 1):.2f}")
    for r in errs[:3]:
        print("   ERROR", r["scen"], r["seed"], r["error"])
    if errs:
        sys.exit(1)


if __name__ == "__main__":
    main()
