#!/usr/bin/env python3
"""Ramp with a run-up, headless (CURRICULUM_V2_PLAN.md section 8; the gate twin of train/eval/slope_view.py).

The slope battery (deploy_audit --slopes) starts the robot from rest on a tilted-gravity incline; S4 stalled there at
25 deg / 2 m/s yet climbed a real 25 deg ramp with a run-up (plan section 1). This probe drives the exported policy
over the real geometry: flat start, a straight ramp of --angles deg starting --ramp-start m ahead, a plateau on top,
forward command held at each of --cmds m/s ("cap" = the trained forward cap) for --payloads kg. Same runtime as the
audit (scripts/eval_policy_dhav1w: obs from deploy.yaml, official leg curve with flipped braking).

Per run: fell (tilt > 70 deg), reached the plateau, climbed fraction of the ramp length, mean speed on the ramp.

    python train/eval/ramp_runup_probe.py <final.pt> --angles 15 25 30 --cmds 2 4 7 --payloads 0 10 --out runup.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "train" / "eval"))
sys.path.insert(0, str(REPO))

FALL_TILT = math.radians(70.0)


def run_one(job: dict) -> dict:
    import mujoco
    import numpy as np

    import _scene_builder as scenebuild
    import eval_policy_dhav1w as ev
    from slope_view import build_ramp_model

    # the flat scene is written ONCE by the parent: write_scene rewrites the file on every call, and parallel workers
    # rewriting it raced into "ParseXML: empty file" (gate S0/1500, 2026-12-01)
    scenebuild.resolve_scene = lambda token, robot="dhav1w": Path(job["scene"])

    class _A:   # actuator args as the audit passes them
        actuator_model = job["law"]
        actuator_report = False

    deg, cmd, kg = job["deg"], job["cmd"], job["kg"]
    start, length = job["ramp_start"], job["ramp_len"]
    model = build_ramp_model(deg, start, length, 6.0, 6.0, kg, None)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    try:
        rt = ev.build_runtime(Path(job["policy"]).stem, job["policy"], None, False, None, actuator_args=_A())
    except TypeError:
        rt = ev.build_runtime(Path(job["policy"]).stem, job["policy"], None, False, None)
    rt.spawn_yaw = 0.0
    x_end = start + length * math.cos(math.radians(deg))
    dur = min(job["max_s"], 2.0 + (x_end + 2.0) / max(cmd, 0.5) * 2.0)
    log = ev.rollout(model, data, rt, idx, (cmd, 0.0, 0.0), dur)
    t, px, gz = (np.asarray(log[k], dtype=float) for k in ("t", "px", "gz"))
    tilt = np.arccos(np.clip(-gz, -1.0, 1.0))
    fell = bool((tilt > FALL_TILT).any())
    on = (px >= start) & (px <= x_end)
    v_ramp = float(np.asarray(log["vx"], dtype=float)[on].mean()) if on.any() else float("nan")
    frac = float(np.clip((px.max() - start) / max(x_end - start, 1e-6), 0.0, 1.0))
    return {"deg": deg, "cmd": cmd, "kg": kg, "fell": fell, "reached_top": bool(px.max() >= x_end and not fell),
            "climbed_frac": round(frac, 3), "v_ramp": round(v_ramp, 3), "t_end": float(t[-1]) if len(t) else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--angles", type=float, nargs="+", default=[15.0, 25.0, 30.0])
    ap.add_argument("--cmds", nargs="+", default=["2", "4", "cap"])
    ap.add_argument("--cap", type=float, default=None, help="value of 'cap' (default: configs command.speed_cap)")
    ap.add_argument("--payloads", type=float, nargs="+", default=[0.0])
    ap.add_argument("--ramp-start", type=float, default=4.0)
    ap.add_argument("--ramp-len", type=float, default=15.0)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--actuator-model", default="xterra2026")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cap = a.cap
    if cap is None:
        import yaml
        cap = float(yaml.safe_load(open(os.environ.get("XT_E2E_CONFIG", REPO / "configs" / "pipeline.yaml")))
                    ["command"]["speed_cap"])
    cmds = [cap if c == "cap" else float(c) for c in a.cmds]
    jobs = [{"policy": str(Path(a.policy).resolve()), "deg": d, "cmd": c, "kg": k, "law": a.actuator_model,
             "ramp_start": a.ramp_start, "ramp_len": a.ramp_len, "max_s": a.max_s}
            for d in a.angles for c in cmds for k in a.payloads]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import _scene_builder as scenebuild
    src = scenebuild.resolve_scene("flat")   # written once here; workers only read it
    for j in jobs:
        j["scene"] = str(src)
    with mp.get_context("spawn").Pool(max(1, min(a.workers, len(jobs)))) as pool:
        rows = pool.map(run_one, jobs)
    out = {"rows": rows, "runs": len(rows), "falls": sum(r["fell"] for r in rows),
           "reached": sum(r["reached_top"] for r in rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[runup] {out['runs']} runs: {out['falls']} falls, {out['reached']} reached the top -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
