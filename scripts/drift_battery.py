"""Drift battery (CURRICULUM_PLAN 12.1): straight runs, heading from the quaternion.

Straight runs at 2, 4 and 7 m/s, each with 0 kg, 10 kg centred, 12 kg with its CG +14 cm, and 10 kg
offset 7 cm to each side (both signs), through the exported ``final.pt`` (its wrapper clamps 7 m/s to
the run's cap). Heading comes from the orientation quaternion, never the integrated gyro (that once read
-15 deg for a true -3.4 deg). **Pass:** at most 5 deg of heading change and at most 5 m sideways when
the robot has gone 100 m along its starting heading, in every case; a run that falls or never reaches
100 m fails.

    python scripts/drift_battery.py <final.pt> [--out DIR] [--workers 12] [--noise 0]

Writes ``drift.json`` (schema below) and one ``<case>.csv.gz`` trace per run into ``--out``.

drift.json::

    {"schema": "drift_battery/v1", "policy": str, "pass": bool,
     "criteria": {"distance_m": 100, "max_heading_deg": 5, "max_lateral_m": 5},
     "cases": {"<speed>ms_<payload>": {"pass": bool, "fell": bool, "drift_reached": bool,
               "drift_heading_deg": float, "drift_lateral_m": float, "speed_last3": float, ...}},
     "worst_heading_deg": float, "worst_lateral_m": float}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _check_sim as cs  # noqa: E402

CFG = cs.CFG
SPEEDS = (2.0, 4.0, 7.0)                       # CP 12.1
DIST_M = 100.0                                 # CP 12.1: judged at 100 m
MAX_HEADING_DEG = 5.0                          # CP 12.1
MAX_LATERAL_M = 5.0                            # CP 12.1
SLACK = 0.7                                    # run length: 100 m at 70 % of the commanded speed
PAYLOADS = {                                   # (kg, x, y, z) base frame; CP 12.1 list, PS heights
    "0kg": (0.0, 0.0, 0.0, 0.10),
    "10kg_centre": (10.0, 0.0, 0.0, 0.14),
    "12kg_cg14": (12.0, 0.0, 0.0, 0.14),
    "10kg_left7": (10.0, 0.0, 0.07, 0.14),
    "10kg_right7": (10.0, 0.0, -0.07, 0.14),
}


def scenarios(noise: float = 0.0, gyro_bias: float = 0.0, policy: str = "main", timestep=None,
              cap: float | None = None) -> list:
    """``cap``: the export's forward clamp; a 7 m/s command runs at the cap, so the run is long enough to
    cover 100 m at the cap. A robot slower than its command is judged on how far it got (fail)."""
    out = []
    for v in SPEEDS:
        ve = min(v, cap) if cap else v
        # 3 m/s^2 launch + 100 m at 70 % of the command + margin: a robot a little slower than its command
        # is still judged at 100 m; one that crawls is judged on how far it got (fail)
        dur = ve / CFG.DEPLOY_ACC + DIST_M / (SLACK * max(ve, 0.5)) + 4.0
        for name, pl in PAYLOADS.items():
            out.append(cs.Scenario(f"drift_{v:g}ms_{name}", dur, {"kind": "const", "v": [v, 0.0, 0.0]},
                                   payload=pl, noise=noise, gyro_bias=gyro_bias, policy=policy,
                                   timestep=timestep, extra={"drift_m": DIST_M}, tags=("drift",)))
    return out


def evaluate(results: dict) -> dict:
    cases, ok_all, wh, wl = {}, True, 0.0, 0.0
    for name, r in results.items():
        if "error" in r:
            cases[name] = {"pass": False, "error": r["error"][-300:]}
            ok_all = False
            continue
        ok = (not r["fell"] and r.get("drift_reached", False)
              and abs(r.get("drift_heading_deg", 1e9)) <= MAX_HEADING_DEG
              and abs(r.get("drift_lateral_m", 1e9)) <= MAX_LATERAL_M)
        keep = ("fell", "fell_at", "drift_reached", "drift_along_m", "drift_heading_deg", "drift_lateral_m",
                "drift_time_s", "speed_last3", "self_contact", "min_self_clearance_m")
        cases[name.removeprefix("drift_")] = {"pass": bool(ok), **{k: r.get(k) for k in keep}}
        ok_all &= bool(ok)
        wh = max(wh, abs(r.get("drift_heading_deg") or 0.0))
        wl = max(wl, abs(r.get("drift_lateral_m") or 0.0))
    return {"schema": "drift_battery/v1", "pass": bool(ok_all and cases),
            "criteria": {"distance_m": DIST_M, "max_heading_deg": MAX_HEADING_DEG, "max_lateral_m": MAX_LATERAL_M},
            "cases": cases, "worst_heading_deg": round(wh, 3), "worst_lateral_m": round(wl, 3)}


def run(policy: str, out: Path, workers: int = 12, noise: float = 0.0, gyro_bias: float = 0.0,
        deploy_cfg: str | None = None, cap: float | None = None, log=print) -> dict:
    if cap is None:
        cap = cs.export_vx_clamp(policy, deploy_cfg)
    res = cs.run_many(scenarios(noise, gyro_bias, cap=cap), {"main": str(policy)}, workers, trace_dir=out,
                      deploy_cfgs={"main": deploy_cfg} if deploy_cfg else None, log=log)
    ev = evaluate(res)
    ev["policy"] = str(policy)
    ev["cap"] = cap
    cs.dump_json(out / "drift.json", ev)
    return ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="exported final.pt (deploy.yaml next to it)")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--noise", type=float, default=0.0, help="multiple of the CP 6.1 sensor noise")
    ap.add_argument("--gyro-bias", type=float, default=0.0, help="multiple of the CP 6.1 gyro bias")
    a = ap.parse_args()
    out = a.out or a.policy.parent / "_drift"
    ev = run(a.policy, out, a.workers, a.noise, a.gyro_bias, a.deploy_cfg)
    print(json.dumps({k: v for k, v in ev.items() if k != "cases"}))
    for k, c in ev["cases"].items():
        print(f"  {k:22s} {'PASS' if c['pass'] else 'FAIL'}  heading {c.get('drift_heading_deg')} deg  "
              f"lateral {c.get('drift_lateral_m')} m  speed {c.get('speed_last3')}")
    return 0 if ev["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
