"""Evaluation battery of a fine-tune stage (FT<n>) or the convergence stage (C75) checkpoint and, optionally, of its
start checkpoint, same seeds and same export flags (the stage's trained cap as the vx clamp).

Battery = train/branches/eval_actionreduction.py's (export; Terrain.py broad screen 288 runs from seed 200 + 288 fresh
runs from seed 300, 10 kg at a corner, random per-wheel friction; flat speed probe 5.5-7.5 m/s at 0 / 10 kg; deploy
audit with CoT and pushes; slopes 15-25 deg; 24 s torque RMS; organiser starter evaluator) + the Terrain.py screen with
every sensor reading one control tick (+20 ms) late (eval_c75.lat20). Steps whose output exists are skipped.

usage: eval_ft.py <stage> <tag> <ckpt.pt> [--cap 7.0] [--workers 12]   -> <stage folder>/eval/<tag>/metrics.json
    stage folder: FT<n> -> logs/finetune/FT<n>, C75 -> logs/convergence/C75 (stage_root)
    eval_ft.py FT1 FT1_m300 logs/finetune/FT1/selected/model_300.pt
    eval_ft.py FT1 S75_300 logs/speed6/17_S75/selected/model_300.pt        (the start, same flags)
    eval_ft.py C75 C75_m1199 logs/him_rsl_rl/mjlab/e2e/dhav1w/<ts>_C75/model_1199.pt   (a C75 candidate)
    eval_ft.py C75 FT1_300 logs/finetune/FT1/selected/model_300.pt         (C75's start)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_actionreduction as AR  # noqa: E402
import eval_c75 as E  # noqa: E402


def stage_root(stage: str) -> Path:
    """FT<n> -> logs/finetune/FT<n>; C<nn> (action-std convergence, docs/convergence/ACTION_STD_CONVERGENCE.md) ->
    logs/convergence/C<nn>."""
    return REPO / "logs" / ("convergence" if stage.startswith("C") else "finetune") / stage


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ft")
    ap.add_argument("tag")
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--cap", type=float, default=7.0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.workers > 12:
        raise SystemExit("compute cap: <= 12 CPU sim workers")
    AR.EVAL_DIR = stage_root(a.ft) / "eval"
    AR.EXPORT[AR.EXPORT.index("--vx-max") + 1] = f"{a.cap:g}"
    O = AR.EVAL_DIR / a.tag
    m = json.load(open(O / "metrics.json")) if (O / "metrics.json").exists() else AR.evaluate(a.tag, a.ckpt.resolve(), a.workers)
    if "falls_lat20" not in m:
        m.update(E.lat20(a.tag, a.workers))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    print(AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
