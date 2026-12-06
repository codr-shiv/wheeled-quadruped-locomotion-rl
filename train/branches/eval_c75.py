"""Evaluation battery of C75 (method A convergence of E75_399; not on the current path, docs/convergence/
ACTION_STD_CONVERGENCE.md) and of its start E75_399, same seeds.

train/branches/eval_actionreduction.py's battery (export with the submission's flags; Terrain.py broad screen 288 runs
from seed 200 + 288 fresh runs from seed 300, 10 kg at a corner, random per-wheel friction; flat speed probe 5.5-7.5
m/s at 0 / 10 kg; deploy audit with CoT and pushes; slopes 15-25 deg; 24 s torque RMS; organiser starter evaluator
step commands 3-7.5 m/s at 0 / 10 kg) plus the Terrain.py broad screen with every sensor reading one control tick
(+20 ms) late (XT_OBS_DELAY_TICKS=1, 288 runs from seed 200). Steps whose output exists are skipped.

usage: eval_c75.py <tag> <ckpt.pt> [--workers 12]   -> logs/speed6/19_C75/eval/<tag>/metrics.json
    eval_c75.py C75_m1000 logs/speed6/19_C75/selected/model_1000.pt
    eval_c75.py E75_399 logs/speed6/18_E75/selected/model_399.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))   # this repo's code first, never the env's editable xterra_loco install
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_actionreduction as AR  # noqa: E402

LAT_SEED0 = 200


def lat20(tag: str, W: int) -> dict:
    """Terrain.py broad screen with the sensor side one 20 ms tick late (the latency variant of the screen)."""
    O = AR.EVAL_DIR / tag
    out = O / "lat20_screen288.json"
    if not out.exists():
        os.environ.setdefault("XT_PIPE_DIR", str(O))
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = rp.load_cfg()
        P["gates"]["workers"] = W
        rp.terrain([O / "export" / "final.pt"], out, 96, LAT_SEED0, P, extra_env={"XT_OBS_DELAY_TICKS": "1"},
                   sweep=True, stage="final")
    rows = json.load(open(out)) if out.exists() else []
    if not rows:
        raise SystemExit(f"{out}: no runs (invalid +20 ms screen)")
    v = {}
    for sc in sorted({r["scen"] for r in rows}):
        s = [float(r["v_mean"]) for r in rows if r["scen"] == sc and not r["fell"]]
        v[sc] = sum(s) / len(s) if s else None
    return {"falls_lat20": sum(1 for r in rows if r["fell"]), "runs_lat20": len(rows), "obstacle_lat20": v}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.workers > 12:
        raise SystemExit("compute cap: <= 12 CPU sim workers")
    O = AR.EVAL_DIR / a.tag
    m = json.load(open(O / "metrics.json")) if (O / "metrics.json").exists() else AR.evaluate(a.tag, a.ckpt.resolve(), a.workers)
    if "falls_lat20" not in m:
        m.update(lat20(a.tag, a.workers))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    print(AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
