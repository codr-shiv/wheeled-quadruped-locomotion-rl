"""Command-STEP probe in Terrain.py (2026-12-03: wheel34 m500/m600 passed the deploy audit and the flat speed probes,
which ramp every command over 1 s, but stalled at ~0 m/s in Terrain.py, whose keyboard sets the command instantly).

Each scenario starts at rest; the forward command is set by Terrain.py keys exactly as a driver would (instant steps):
  step3 / step4 / step55 / step7: 0 -> 3 / 4 / 5.5 / 7 m/s at t = 1 s;  up2to4: 2 m/s at 1 s, 4 m/s at 4 s;
  ramp55: +0.5 m/s every 0.2 s from 1 s to 5.5 m/s (2.5 m/s^2, the smooth reference).
Reported: mean forward speed over t = 8..12 s (the policy's export, its own clamp), per gamma (0 = flat, 1 = rough) and
seed. A stall is v < 0.5 m/s with a command >= 3 m/s. Wheels: XT_WHEEL_W as every other tool (scripts/_wheel_limit.py).
usage: step_probe.py <final.pt> --out <json> [--gammas 0 1] [--seeds 3] [--seed0 200] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_headless as H  # noqa: E402

SC = {
    "step3": [(1.0, "3")],
    "step4": [(1.0, "4")],
    "step55": [(1.0, "5"), (1.0, "UP")],
    "step7": [(1.0, "7")],
    "up2to4": [(1.0, "2"), (4.0, "4")],
    "ramp55": [(1.0 + 0.2 * i, "UP") for i in range(11)],
}
CMD = {"step3": 3.0, "step4": 4.0, "step55": 5.5, "step7": 7.0, "up2to4": 4.0, "ramp55": 5.5}
T_END, T_FROM = 12.0, 8.0


def job(a):
    model, name, seed, gamma = a
    H.schedule = lambda n, T: SC[n]
    r = H.run_one((model, name, int(seed), float(gamma), T_END))
    v = [x[4] for x in r["log"] if x[0] >= T_FROM]
    vm = sum(v) / max(1, len(v))
    return {"scen": name, "cmd": CMD[name], "seed": int(seed), "gamma": float(gamma), "v": vm, "fell": r["fell"],
            "stall": bool(r["fell"] is None and CMD[name] >= 3.0 and vm < 0.5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gammas", nargs="*", type=float, default=[0.0, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.environ.setdefault("XT_ACT_LAW", "xterra2026")
    model = str(Path(a.model).resolve())
    jobs = [(model, n, a.seed0 + s, g) for g in a.gammas for n in SC for s in range(a.seeds)]
    with Pool(a.workers) as p:
        rows = p.map(job, jobs)
    stalls = sum(r["stall"] for r in rows)
    falls = sum(r["fell"] is not None for r in rows)
    by = {}
    for r in rows:
        by.setdefault(f"{r['scen']}@g{r['gamma']:g}", []).append(r["v"])
    table = {k: round(sum(v) / len(v), 2) for k, v in by.items()}
    out = {"model": model, "wheel_w": os.environ.get("XT_WHEEL_W", ""), "stalls": stalls, "falls": falls,
           "runs": len(rows), "mean_v": table, "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"step probe {model[-60:]}: stalls {stalls}/{len(rows)}, falls {falls}")
    for k, v in table.items():
        print(f"  {k:16s} {v:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
