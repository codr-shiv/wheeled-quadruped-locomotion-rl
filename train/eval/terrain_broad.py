"""Broad-DR Terrain.py screen for checkpoint selection (drafted 2026-11-29 23:40, user request).

Why: Terrain.py (third_party/xterra_ultimate_test, written by this team, not by the organisers) puts the 10 kg payload
at ONE corner (+7, +7, +14 cm) in every gamma-1 run and draws wheel friction around one fixed pattern (FL and RR
slippery, FR grippy). The problem statement asks for >= 10 kg with the COM shifted by +-7 cm in x AND y and +14 cm in
z, on unknown friction. Selecting on the pinned screen alone can favour a policy tuned to that one corner / pattern.

What this changes, per run, on top of the unmodified Terrain.py (same scene, obstacles, motor / sensor DR, shoves,
heading hold, actuator law, fall rule; nothing in third_party/ is edited, the patch lives in the worker process):
  1. payload corner = CORNERS[seed % 4]: (+x,+y), (+x,-y), (-x,+y), (-x,-y) at +-corner_xy, +payload_dz, payload_kg;
     consecutive seeds cycle through all four corners, so 96 seeds give 24 runs per corner;
  2. initial per-wheel friction ~ U(mu_lo, mu_hi) independently per wheel;
  3. every periodic friction shift of Terrain.py (every 2.5-4 s) re-draws each wheel ~ U(mu_lo, mu_hi) independently
     instead of around the fixed pattern.

Reproducibility: every random number added here comes from numpy.random.default_rng([seed, SALT]), a stream separate
from Terrain.py's own rng, which is consumed exactly as in the pinned screen (same obstacle layout, motor DR, shove
times and directions for the same seed). Same seed + same policy -> same run. Every output row records the spec and
the draws ("dr" key). Parameters come from the command line, which run_pipeline fills from configs/pipeline.yaml
(gates.selection_eval).

usage: terrain_broad.py --models A.pt [B.pt ...] --seeds 96 --seed0 200 --workers 2 --out res.json
                        [--scen cruise55 stopgo steer4] [--payload-kg 10] [--corner-xy 0.07] [--payload-dz 0.14]
                        [--mu-lo 0.25] [--mu-hi 1.25]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import sys
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib  # noqa: E402
import terrain_headless as TH  # noqa: E402  (default base; --base sweep swaps in terrain_headless_sweep)

BASES = {"headless": "terrain_headless", "sweep": "terrain_headless_sweep"}   # sweep = + XT_ACT_DELAY_MS / XT_OBS_DELAY_TICKS latency

SALT = 8914
CORNERS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
WHEELS = ("FL", "FR", "RL", "RR")
MAX_TASKS = 4          # recycle a pool worker after this many Terrain.py runs (memory, see main)
DEFAULT_SPEC = {"payload_kg": 10.0, "corner_xy": 0.07, "payload_dz": 0.14, "mu_lo": 0.25, "mu_hi": 1.25}


def draws(seed: int, spec: dict) -> tuple[dict, "object"]:
    """Deterministic per-seed draws: payload corner and initial wheel friction. Returns (record, rng); the rng then
    feeds the periodic friction shifts of the run."""
    import numpy as np
    rng = np.random.default_rng([int(seed), SALT])
    sx, sy = CORNERS[int(seed) % 4]
    mu0 = {w: float(rng.uniform(spec["mu_lo"], spec["mu_hi"])) for w in WHEELS}
    rec = {"spec": dict(spec), "salt": SALT, "corner": [sx, sy],
           "payload": [float(spec["payload_kg"]), sx * float(spec["corner_xy"]), sy * float(spec["corner_xy"]),
                       float(spec["payload_dz"])],
           "mu0": mu0}
    return rec, rng


def install(TR, seed: int, spec: dict) -> dict:
    """Patch the imported Terrain module for one run (re-installed per job; pool workers run many jobs)."""
    import dataclasses as dc
    import numpy as np
    from wheel_eval_hook import install_from_env as _install_wheel_eval
    _install_wheel_eval()
    rec, rng = draws(seed, spec)
    kg, dx, dy, dz = rec["payload"]
    if not hasattr(TR, "_xt_orig_dr"):
        TR._xt_orig_dr = TR.get_gamma_dr_params
        TR._xt_orig_np = TR.np
    orig_dr, real_np = TR._xt_orig_dr, TR._xt_orig_np

    def dr_params(gamma, trng):
        p = orig_dr(gamma, trng)             # consumes Terrain's rng exactly as the pinned screen does
        return dc.replace(p, payload_kg=kg, payload_dx=dx, payload_dy=dy, payload_dz=dz,
                          wheel_mu_per_leg=dict(rec["mu0"]))
    TR.get_gamma_dr_params = dr_params
    # terrain_headless_sweep._install_sweep_patches (run after this, inside its run_one) resets get_gamma_dr_params to
    # TR._xt_orig_get_gamma_dr_params, saved on its FIRST job; point it at this job's function so a pool worker never
    # carries an earlier seed's corner / friction into a later job.
    TR._xt_orig_get_gamma_dr_params = dr_params

    shifts = rec.setdefault("shifts", 0)
    lo, hi = float(spec["mu_lo"]), float(spec["mu_hi"])

    def clip(a, a_min, a_max, *aa, **kk):
        # Terrain.py's periodic per-wheel friction shift is the only scalar np.clip(..., 0.15, 1.25) (4 per shift);
        # its argument was already computed from Terrain's rng, so that stream is unchanged.
        if np.isscalar(a) and a_min == 0.15 and a_max == 1.25:
            rec["shifts"] += 1
            return float(rng.uniform(lo, hi))
        return real_np.clip(a, a_min, a_max, *aa, **kk)
    proxy = type(sys)("np_broad")
    proxy.__dict__.update(real_np.__dict__)
    proxy.clip = clip
    TR.np = proxy
    del shifts
    return rec


def run_one(job):
    """job = (model, scen, seed, gamma, T, spec[, base])."""
    model_path, scen, seed, gamma, T, spec = job[:6]
    TH = importlib.import_module(BASES[job[6] if len(job) > 6 else "headless"])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(TH.UT / "scripts"))
    cwd = os.getcwd()
    os.chdir(TH.UT)                          # Terrain's own imports resolve from its scripts dir, as in run_one
    try:
        import Terrain as TR
    finally:
        os.chdir(cwd)
    rec = install(TR, seed, spec)
    r = TH.run_one((model_path, scen, seed, gamma, T))
    r["dr"] = {**rec, "mu_shift_draws": rec["shifts"]}
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--scen", nargs="*", default=["cruise55", "stopgo", "steer4"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", choices=sorted(BASES), default="headless")
    for k, v in DEFAULT_SPEC.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = ap.parse_args(argv)
    spec = {k: float(getattr(a, k)) for k in DEFAULT_SPEC}
    models = [str(Path(m).resolve()) for m in a.models]
    jobs = [(m, s, a.seed0 + k, a.gamma, a.T, spec, a.base) for m in models for s in a.scen for k in range(a.seeds)]
    # Long runs (hundreds of jobs per worker) ran out of memory on 2026-11-30 00:19 (8 GB cap): every Terrain.py run
    # leaves memory behind in a pool worker, and the parent held every full 50 Hz log. Now: workers are recycled every
    # MAX_TASKS jobs, each result is reduced to its metrics on arrival, and appended to <out>.partial.jsonl so a killed
    # or restarted run resumes where it stopped (rows are keyed by model, scenario, seed; the spec must match).
    part = Path(a.out + ".partial.jsonl")
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue                       # a line cut by a kill
            if row["dr"]["spec"] == spec:
                done[(row["model"], row["scen"], row["seed"])] = row
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"{len(done)} runs resumed from {part.name}, {len(todo)} to run", flush=True)
    with open(part, "a") as fp, mp.get_context("spawn").Pool(a.workers, maxtasksperchild=MAX_TASKS) as pool:
        for r in pool.imap_unordered(run_one, todo, chunksize=1):
            if Path(r["loaded"]).resolve() != Path(r["model"]).resolve():
                raise SystemExit(f"Terrain.py loaded {r['loaded']} instead of {r['model']}")
            m = TH.metrics(r, a.T)
            row = {k: r[k] for k in ("model", "scen", "seed")} | m | {"dr": r["dr"]} \
                | {"tail": r["log"][-100:] if r["fell"] else []}
            done[(row["model"], row["scen"], row["seed"])] = row
            fp.write(json.dumps(row) + "\n")
            fp.flush()
    out = [done[(j[0], j[1], j[2])] for j in jobs]          # job order, independent of completion order
    Path(a.out).write_text(json.dumps(out, indent=1))
    part.unlink()
    print(f"broad DR spec {spec}, base {a.base}, seeds {a.seed0}..{a.seed0 + a.seeds - 1}, salt {SALT}")
    for mdl in models:
        R = [o for o in out if o["model"] == mdl]
        fl = sum(1 for o in R if o["fell"])
        per_c = {}
        for o in R:
            c = tuple(o["dr"]["corner"])
            n, f = per_c.get(c, (0, 0))
            per_c[c] = (n + 1, f + (1 if o["fell"] else 0))
        cs = "  ".join(f"{'+' if c[0] > 0 else '-'}x{'+' if c[1] > 0 else '-'}y {f}/{n}" for c, (n, f) in sorted(per_c.items()))
        vm = [o["v_mean"] for o in R if o["scen"] == "cruise55"]
        print(f"{mdl[-70:]:70s} falls {fl}/{len(R)}  cruise {sum(vm) / max(1, len(vm)):.2f}  by corner: {cs}")


if __name__ == "__main__":
    main()
