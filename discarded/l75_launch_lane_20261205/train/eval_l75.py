"""L75 checkpoint evaluation and selection (step 19, launch lane; user 2026-12-05: fix the 10 kg step-command creep,
"all robustness and speed and stability must either be the same or improve").

Battery = train/branches/eval_e75.py (eval_actionreduction battery: Terrain.py 288 screen + 288 fresh + 288 at +20 ms
sensor delay, flat speed probe 5.5-7.5 m/s at 0 / 10 kg, deploy audit, slopes 15-25 deg, 24 s torque RMS, organiser
starter evaluator step commands 3-7.5 m/s at 0 / 10 kg). Reference = E75_399 (the checkpoint L75 started from), same
battery and seeds (copied from logs/speed6/18_E75/eval/E75_399).

usage:
  eval_l75.py eval <tag> <ckpt.pt> [--workers 12]      -> logs/speed6/19_L75/eval/<tag>/metrics.json
  eval_l75.py select --start E75_399 --cands L75_100 L75_200 L75_300 L75_399
      vetoes vs E75_399 = eval_e75.vetoes (every eval_actionreduction limit except std: falls 0 ms <= +2, every speed
      cell >= -0.10 and mean >= -0.05, obstacle speed >= -0.15, audit >= -3 with no new audit fall / self-contact
      scenario, slope falls <= start, thigh RMS <= +0.5 N.m, every organiser cell >= -0.15 and no 10 kg cell < 0.8 x
      start; +20 ms falls <= +2). Among the passers: the largest mean gain on the organiser 10 kg cells at 4-7.5 m/s
      (the fix's target), then fewest falls (0 + 20 ms), then the earlier checkpoint. Writes logs/speed6/19_L75/eval/
      selection.json and, when one passes, logs/speed6/19_L75/selection.json {"selected": N} (read by run_all.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train" / "branches"))
import eval_e75 as E5  # noqa: E402

STAGE = REPO / "logs" / "speed6" / "19_L75"
E5.AR.EVAL_DIR = STAGE / "eval"
TARGET = ("10kg@4.0", "10kg@5.0", "10kg@5.5", "10kg@6.0", "10kg@6.5", "10kg@7.0", "10kg@7.5")


def target_gain(c: dict, s: dict) -> float:
    """Mean organiser 10 kg speed change over the step-command cells 4-7.5 m/s (a fall counts as 0 m/s)."""
    d = [float(c["org"].get(k) or 0.0) - float(s["org"].get(k) or 0.0) for k in TARGET if k in s["org"]]
    return sum(d) / len(d) if d else 0.0


def choose(cands: dict[str, dict], s: dict) -> tuple[str | None, dict]:
    rows = {t: {"vetoes": E5.vetoes(m, s), "target_gain_10kg": target_gain(m, s), "falls_0ms_20ms": E5.falls_all(m),
                "speed_gain": E5.speed_gain(m, s)} for t, m in cands.items()}
    ok = [t for t, r in rows.items() if not r["vetoes"]]
    best = min(ok, key=lambda t: (-rows[t]["target_gain_10kg"], rows[t]["falls_0ms_20ms"], int(t.split("_")[-1]))) if ok else None
    return best, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("tag")
    e.add_argument("ckpt", type=Path)
    e.add_argument("--workers", type=int, default=12)
    s = sub.add_parser("select")
    s.add_argument("--start", default="E75_399")
    s.add_argument("--cands", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "eval":
        if a.workers > 12:
            raise SystemExit("compute cap: <= 12 CPU sim workers (team PC: <= ~14 sim workers in total)")
        m = E5.evaluate(a.tag, a.ckpt.resolve(), a.workers)
        print(E5.AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
        return 0
    S = json.load(open(E5.AR.EVAL_DIR / a.start / "metrics.json"))
    C = {t: json.load(open(E5.AR.EVAL_DIR / t / "metrics.json")) for t in a.cands}
    best, rows = choose(C, S)
    print(E5.AR.fmt(S) + f" | +20 ms falls {S['falls_lat20']}/{S['runs_lat20']}")
    for t, m in C.items():
        r = rows[t]
        print(E5.AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
        print(f"   10 kg step gain {r['target_gain_10kg']:+.2f} m/s, falls 0+20 ms {r['falls_0ms_20ms']} "
              f"(start {E5.falls_all(S)}), speed gain {r['speed_gain']:+.3f}, vetoes: {r['vetoes'] or 'none'}")
    json.dump({"start": a.start, "limits": E5.LIMITS, "target_cells": TARGET, "chosen": best, "rows": rows},
              open(E5.AR.EVAL_DIR / "selection.json", "w"), indent=1)
    if best is not None:
        json.dump({"selected": int(best.split("_")[-1]), "tag": best, "rule": "eval_l75.py select"},
                  open(STAGE / "selection.json", "w"), indent=1)
    print(f"CHOSEN {best or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
