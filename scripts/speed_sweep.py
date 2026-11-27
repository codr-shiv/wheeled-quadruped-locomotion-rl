"""Speed sweep (CURRICULUM_PLAN 12.1, 10): commands from 3 m/s to the cap in 0.5 m/s steps.

Each command is held from rest through the exported ``final.pt`` (its 3 m/s^2 shaper, its clamp at the
cap) on flat ground. The achieved speed is the mean over the last 3 s after the CP 4.1 settle time.

* **Gives up** (the S4 exit fails on it): a higher command gives a lower speed, by more than the 0.05 m/s
  CP 12.3 calls noise. A robot that has learned to give up at its cap slows down when asked for more.
* **Confirmed cap** (the S4 freeze and the deploy command limit, CP 10 / 12.4): the highest command
  reached with no fall, no give-up at or below it, and an error within the forward promote bar
  max(0.14 v, 0.15) (CP 4.2).

    python scripts/speed_sweep.py <final.pt> [--cap 5.2] [--out DIR] [--workers 12]

sweep.json::

    {"schema": "speed_sweep/v1", "policy": str, "cap": float, "commands": [float],
     "achieved": [float], "fell": [bool], "gives_up": bool, "gives_up_at": float|null,
     "confirmed_cap": float|null, "rows": {"<v>": {...summary...}}}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _check_sim as cs  # noqa: E402

CFG = cs.CFG
START = 3.0             # CP 12.1
STEP = 0.5              # CP 12.1
NOISE_TOL = 0.05        # CP 12.3: differences under about 0.05 m/s are noise
MEASURE_S = 3.5         # held after the settle time; summarize() reads the last 3 s


def commands(cap: float) -> list[float]:
    vs = [float(v) for v in np.arange(START, cap + 1e-6, STEP)]
    if not vs or abs(vs[-1] - cap) > 1e-6:
        vs.append(round(float(cap), 3))
    return vs


def scenarios(cap: float, policy: str = "main", noise: float = 0.0) -> list:
    out = []
    for v in commands(cap):
        dur = v / CFG.SETTLE_ACC + CFG.SETTLE_EXTRA_S + MEASURE_S
        out.append(cs.Scenario(f"sweep_{v:.2f}", dur, {"kind": "const", "v": [v, 0.0, 0.0]},
                               policy=policy, noise=noise, tags=("sweep",)))
    return out


def evaluate(results: dict, cap: float) -> dict:
    cmds = commands(cap)
    ach, fell, rows = [], [], {}
    for v in cmds:
        r = results.get(f"sweep_{v:.2f}", {"error": "missing"})
        rows[f"{v:.2f}"] = r
        bad = "error" in r
        fell.append(bool(bad or r.get("fell")))
        ach.append(float("nan") if bad else float(r.get("speed_last3", 0.0)))
    gives_up_at, confirmed = None, None
    for i, v in enumerate(cmds):
        if i and np.isfinite(ach[i]) and np.isfinite(ach[i - 1]) and ach[i] < ach[i - 1] - NOISE_TOL:
            gives_up_at = v
            break
    for i, v in enumerate(cmds):
        if gives_up_at is not None and v >= gives_up_at:
            break
        if fell[i]:
            break
        if abs(v - ach[i]) <= max(CFG.CAP_X_PROMOTE_REL * v, CFG.CAP_X_PROMOTE_ABS):
            confirmed = v
    return {"schema": "speed_sweep/v1", "cap": cap, "commands": cmds,
            "achieved": [None if not np.isfinite(a) else round(a, 3) for a in ach], "fell": fell,
            "gives_up": gives_up_at is not None, "gives_up_at": gives_up_at, "any_fall": any(fell),
            "confirmed_cap": confirmed, "rows": rows}


def run(policy: str, out: Path, cap: float | None = None, workers: int = 12, deploy_cfg: str | None = None,
        log=print) -> dict:
    if cap is None:
        cap = cs.export_vx_clamp(policy, deploy_cfg)
    if cap is None:
        raise SystemExit("speed_sweep: no --cap and no stateful_wrapper.vx_clip in deploy.yaml")
    res = cs.run_many(scenarios(cap), {"main": str(policy)}, workers, trace_dir=out,
                      deploy_cfgs={"main": deploy_cfg} if deploy_cfg else None, log=log)
    ev = evaluate(res, cap)
    ev["policy"] = str(policy)
    cs.dump_json(out / "sweep.json", ev)
    return ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--cap", type=float, default=None, help="default: the export's forward clamp")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    ev = run(a.policy, a.out or a.policy.parent / "_sweep", a.cap, a.workers, a.deploy_cfg)
    print(json.dumps({k: v for k, v in ev.items() if k != "rows"}))
    return 1 if ev["gives_up"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
