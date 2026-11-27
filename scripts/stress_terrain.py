"""Stress test: headless port of Terrain.py with the robot's physics randomisation switched OFF.

CURRICULUM_PLAN 12.1 "Stress test" (S4 and S5; 4 seeds per check, 36 or more for the final run-off:
12 seeds could not separate checkpoints with fall rates near 10 %, constrained_test p = 0.71).
Source: ``origin/ultimate_test:scripts/Terrain.py`` (interactive tele-op with the ``--model`` fix
d78d522 and raw-unit noise ccda4c6) and its headless replica ``terrain_stress.py`` described in
constrained_test's DEPLOYABILITY_RESEARCH.md section 9 (schedules in_range / in_fast / in_fast_long /
in_fast_yaw / in_random, fall = 70 deg tilt or trunk contact).

Kept from Terrain.py (environment): the gamma course (plateaus, speed bumps, mounds, stones, rocks,
logs, slabs up to 10 cm at gamma 1, 1.8 cm rough heightfield; ``_scene_builder.build_stress_scene``),
the 10 kg corner payload (+7, +7, +14 cm at gamma 1), per-wheel ground friction (FL 0.35, FR 0.95,
RL 0.60, RR 0.25 at gamma 1, re-drawn every 2.5-4 s with +-0.25 gamma jitter, clipped 0.15-1.25),
250 N x 0.1 s lateral shoves every 6 s from 5 s, a 2-substep actuator delay at gamma 1, sensor noise.

Switched OFF (CP 12.1 "No physics-changing evaluators"; rule 11): kp / kd / effort scaling, link-mass
and joint-damping jitter, the wheel torsional / rolling friction scaling, the stiffer wheel solref /
solimp and the Euler integrator override. The robot is the evaluator MJCF, unchanged.

Changed: obstacles are laid out once along the whole run (no mocap streaming); the heading hold is the
one inside ``final.pt`` (Terrain.py added its own); sensor noise is the CP 6.1 training noise x gamma
in raw units (Terrain.py: deploy.yaml defaults x 0.5 gamma); the encoder bias is CP 6.1's +-0.015 rad
x gamma (Terrain.py: 0.025 gamma); a fall is the shared evaluator definition (70 deg, or any non-wheel
contact with the ground, which includes Terrain.py's trunk contact).

    python scripts/stress_terrain.py <final.pt> [--seeds 4|36] [--schedules in_fast,in_random] [--out DIR]

stress.json::

    {"schema": "stress/v1", "policy", "gamma", "seeds", "cap_x", "schedules": [...],
     "runs": int, "falls": int, "fall_rate": float, "self_contact_runs": int (runs without a fall that
     touched themselves), "per_schedule": {name: {"runs", "falls", "self_contact_runs", "mean_speed",
     "stall_s"}}, "detail": {"<schedule>_s<seed>": {...}}}
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _check_sim as cs  # noqa: E402

CFG = cs.CFG
SEEDS_CHECK = 4          # CP 12.1
SEEDS_FINAL = 36         # CP 12.1: 36 or more for the final run-off
GAMMA = 1.0
DURATION = {"in_range": 60.0, "in_fast": 40.0, "in_fast_long": 75.0, "in_fast_yaw": 40.0, "in_random": 60.0}
SCHEDULES = tuple(DURATION)
SHOVE_FIRST_S, SHOVE_EVERY_S = 5.0, 6.0          # Terrain.py
FRICTION_REDRAW_S = (2.5, 4.0)                   # Terrain.py (= CP 6.2)
WHEEL_MU_G1 = ((0.80, -0.55), (0.80, 0.15), (0.80, -0.20), (0.80, -0.50))   # Terrain.py live re-draw centres
WHEEL_MU_START = ((0.80, -0.45), (0.80, 0.15), (0.80, -0.20), (0.80, -0.55))  # Terrain.py get_gamma_dr_params
MU_JITTER, MU_CLIP = 0.25, (0.15, 1.25)


def schedule(name: str, seed: int, cap_x: float) -> dict:
    """Scripted commands (``steps`` spec). All inside the trained range: |vx| <= c_x, |vy| <= 0.6,
    |wz| within the turn limit (the wrapper inside final.pt enforces the same)."""
    rng = np.random.default_rng(1000 + seed)
    dur = DURATION[name]
    segs, t = [], 0.0
    v_roll = min(CFG.V_ROLL, cap_x)
    while t < dur:
        if name == "in_range":
            c = [float(rng.uniform(1.0, max(1.0, v_roll))), 0.0, float(rng.uniform(-0.3, 0.3))]
            d = float(rng.uniform(4.0, 8.0))
        elif name in ("in_fast", "in_fast_long"):
            c = [float(rng.uniform(0.8, 1.0)) * cap_x, 0.0, 0.0]
            d = float(rng.uniform(5.0, 10.0)) if name == "in_fast" else dur
        elif name == "in_fast_yaw":
            vx = float(rng.uniform(0.8, 1.0)) * cap_x
            c = [vx, 0.0, float(rng.choice([-1.0, 1.0])) * CFG.turn_limit(vx) * float(rng.uniform(0.5, 1.0))]
            d = float(rng.uniform(3.0, 6.0))
        else:  # in_random: every 1.5-5 s a joystick-like command (DEPLOYABILITY_RESEARCH 11.9)
            k = rng.choice(["fwd", "fwd_yaw", "lat", "spot", "stop", "mixed"])
            vx = float(rng.uniform(0.5, cap_x))
            c = {"fwd": [vx, 0.0, 0.0],
                 "fwd_yaw": [vx, 0.0, float(rng.uniform(-1, 1)) * CFG.turn_limit(vx)],
                 "lat": [0.0, float(rng.uniform(-1, 1)) * CFG.DEPLOY_VY_MAX, 0.0],
                 "spot": [0.0, 0.0, float(rng.uniform(-1, 1)) * CFG.DEPLOY_WZ_MAX],
                 "stop": [0.0, 0.0, 0.0],
                 "mixed": [float(rng.uniform(0.3, 1.5)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.5, 0.5))]}[k]
            d = float(rng.uniform(1.5, 5.0))
        segs.append([round(t, 3), [round(x, 4) for x in c]])
        t += d
    return {"kind": "steps", "segs": segs}


def _job(args):
    name, seed, policy, cap_x, gamma, trace_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return f"{name}_s{seed}", run_one(name, seed, policy, cap_x, gamma, trace_dir), None
    except Exception:  # noqa: BLE001
        import traceback

        return f"{name}_s{seed}", None, traceback.format_exc()


def run_one(name: str, seed: int, policy: str, cap_x: float, gamma: float = GAMMA, trace_dir=None) -> dict:
    import mujoco

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    dur = DURATION[name]
    length = max(120.0, cap_x * dur * 1.05 + 20.0)
    scene = f"stress:{gamma:g}:{101 + seed}:{length:.0f}"
    mus = [float(np.clip(a + b * gamma, *MU_CLIP)) for a, b in WHEEL_MU_START]
    sc = cs.Scenario(f"{name}_s{seed}", dur, schedule(name, seed, cap_x), scene=scene,
                     payload=(10.0 * gamma, 0.07 * gamma, 0.07 * gamma, 0.10 + 0.04 * gamma), wheel_mu=tuple(mus))
    rt = cs.load_runtime(policy)
    model = cs.build_model(sc)
    data = mujoco.MjData(model)
    shoves, t = [], SHOVE_FIRST_S
    while gamma > 0.05 and t < dur:
        shoves.append((t, 250.0 * gamma, [0.0, float(rng.choice([-1.0, 1.0])), 0.0], 0.10))
        t += SHOVE_EVERY_S
    state = {"next": float(rng.uniform(*FRICTION_REDRAW_S))}

    def step_hook(d):
        if gamma > 0.02 and d.time >= state["next"]:
            state["next"] = d.time + float(rng.uniform(*FRICTION_REDRAW_S))
            cs.set_wheel_friction(model, [float(np.clip(a + b * gamma + rng.uniform(-MU_JITTER, MU_JITTER) * gamma, *MU_CLIP))
                                          for a, b in WHEEL_MU_G1])

    tr = cs.rollout(model, data, rt, dur, lambda tt: cs.cmd_at(sc.cmd, tt), noise=gamma, gyro_bias=gamma,
                    encoder_bias=gamma, seed=seed, delay_steps=int(round(2.0 * gamma)), pushes=tuple(shoves),
                    step_hook=step_hook)
    res = cs.summarize(tr, sc)
    res.update(wall_s=round(time.perf_counter() - t0, 1), scene=scene)
    if trace_dir:
        cs.write_trace_csv(Path(trace_dir) / f"{sc.name}.csv.gz", tr)
    return res


def run(policy: str, out: Path, seeds: int = SEEDS_CHECK, cap_x: float | None = None, schedules=SCHEDULES,
        gamma: float = GAMMA, workers: int = 12, log=print, summary_only: bool = False) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    if cap_x is None:
        cap_x = cs.export_vx_clamp(policy) or CFG.V_ROLL
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import _scene_builder as sb

    for s in range(seeds):     # build the scenes once before the workers race
        for n in schedules:
            sb.resolve_check_scene(f"stress:{gamma:g}:{101 + s}:{max(120.0, cap_x * DURATION[n] * 1.05 + 20.0):.0f}")
    jobs = [(n, s, str(policy), float(cap_x), gamma, str(out)) for n in schedules for s in range(seeds)]
    detail, errors = {}, {}
    nw = max(1, min(workers, cs.MAX_WORKERS, len(jobs)))
    with cf.ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn")) as ex:
        for key, r, err in ex.map(_job, jobs):
            (errors if err else detail)[key] = err[-1500:] if err else r
    per = {}
    for n in schedules:
        rows = [detail[k] for k in detail if k.rsplit("_s", 1)[0] == n]
        per[n] = {"runs": len(rows), "falls": sum(bool(r["fell"]) for r in rows),
                  "self_contact_runs": sum(bool(r.get("self_contact")) and not r["fell"] for r in rows),
                  "mean_speed": round(float(np.mean([r["mean_speed"] for r in rows])), 3) if rows else None,
                  "stall_s": round(float(np.mean([r["stall_s"] for r in rows])), 2) if rows else None}
    runs = sum(p["runs"] for p in per.values())
    falls = sum(p["falls"] for p in per.values()) + len(errors)
    res = {"schema": "stress/v1", "policy": str(policy), "gamma": gamma, "seeds": seeds, "cap_x": cap_x,
           "schedules": list(schedules), "runs": runs + len(errors), "falls": falls,
           "fall_rate": round(falls / max(runs + len(errors), 1), 4),
           "self_contact_runs": sum(p["self_contact_runs"] for p in per.values()),
           "per_schedule": per, "errors": errors, "detail": detail}
    cs.dump_json(out / "stress.json", res)
    log(f"[stress] {falls}/{runs + len(errors)} falls, {res['self_contact_runs']} self-contact runs -> {out}/stress.json")
    return {k: v for k, v in res.items() if k != "detail"} if summary_only else res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="exported final.pt")
    ap.add_argument("--seeds", type=int, default=SEEDS_CHECK, help=f"{SEEDS_CHECK} per check, {SEEDS_FINAL} for the final pick")
    ap.add_argument("--schedules", default=",".join(SCHEDULES))
    ap.add_argument("--cap-x", type=float, default=None, help="default: the export's forward clamp")
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = run(a.policy, a.out or a.policy.parent / "_stress", a.seeds, a.cap_x,
            tuple(s for s in a.schedules.split(",") if s), a.gamma, a.workers, summary_only=True)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
