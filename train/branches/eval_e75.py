"""E75 checkpoint evaluation and selection (step 18; user 2026-12-05: "continue working on v2 after the 400 itr").

The battery of train/branches/eval_actionreduction.py (same export flags, same seeds: Terrain.py broad screen 288 runs
from seed 200 + 288 fresh runs from seed 300, flat speed probe 5.5-7.5 m/s at 0 / 10 kg, deploy audit, slope battery
15-25 deg, 24 s torque RMS, organiser starter evaluator step commands) plus the stage's own target: the Terrain.py broad
screen with every sensor reading one control tick (+20 ms) late (XT_OBS_DELAY_TICKS=1, 288 runs from seed 200).
Reference = S75_300 (the checkpoint E75 started from), evaluated by the same battery.

usage:
  eval_e75.py eval <tag> <ckpt.pt> [--workers 12]     -> logs/speed6/18_E75/eval/<tag>/metrics.json
  eval_e75.py select --start S75_300 --cands E75_100 E75_200 E75_300 E75_399
      vetoes vs S75_300 = eval_actionreduction.vetoes without the std limit (E75 still trains with the full action std;
      C75 brings it below 0.3), plus: +20 ms screen falls <= S75's + 2. Among the passers: fewest falls at 0 ms + 20 ms
      (screen + fresh + delayed screen), then the highest mean speed change (probe + organiser sweep), then the earlier
      checkpoint. Writes logs/speed6/18_E75/eval/selection.json and, when a checkpoint is chosen,
      logs/speed6/18_E75/selection.json {"selected": N} (read by train/run_all.py). None passes -> CHOSEN none, nothing
      selected (user's call).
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

STAGE = REPO / "logs" / "speed6" / "18_E75"
AR.EVAL_DIR = STAGE / "eval"
LAT_SEED0 = 200
LIMITS = {k: v for k, v in AR.LIMITS.items() if k != "std_max"}
LIMITS["lat20_extra_falls_max"] = 2


def lat20(tag: str, W: int) -> dict:
    """Terrain.py broad screen with the sensor side one 20 ms tick late (the sweep variant of the screen)."""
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


def evaluate(tag: str, ck: Path, W: int) -> dict:
    O = AR.EVAL_DIR / tag
    m = json.load(open(O / "metrics.json")) if (O / "metrics.json").exists() else AR.evaluate(tag, ck, W)
    if "falls_lat20" not in m:
        m.update(lat20(tag, W))
        json.dump(m, open(O / "metrics.json", "w"), indent=1)
    return m


def falls_all(m: dict) -> int:
    return AR.falls_total(m) + int(m["falls_lat20"])


def vetoes(c: dict, s: dict) -> list[str]:
    v = AR.vetoes(c, s, {**LIMITS, "std_max": float("inf")})
    if int(c["falls_lat20"]) > int(s["falls_lat20"]) + LIMITS["lat20_extra_falls_max"]:
        v.append(f"+20 ms falls {c['falls_lat20']} > start {s['falls_lat20']} + {LIMITS['lat20_extra_falls_max']}")
    return v


def speed_gain(c: dict, s: dict) -> float:
    return AR._mean_delta(c["speed"], s["speed"]) + AR._mean_delta(c.get("org") or {}, s.get("org") or {})


def choose(cands: dict[str, dict], s: dict) -> tuple[str | None, dict]:
    rows = {t: {"vetoes": vetoes(m, s), "falls_0ms_20ms": falls_all(m), "speed_gain": speed_gain(m, s)}
            for t, m in cands.items()}
    ok = [t for t, r in rows.items() if not r["vetoes"]]
    best = min(ok, key=lambda t: (rows[t]["falls_0ms_20ms"], -rows[t]["speed_gain"], int(t.split("_")[-1]))) if ok else None
    return best, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("tag")
    e.add_argument("ckpt", type=Path)
    e.add_argument("--workers", type=int, default=12)
    s = sub.add_parser("select")
    s.add_argument("--start", default="S75_300")
    s.add_argument("--cands", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "eval":
        if a.workers > 12:
            raise SystemExit("compute cap: <= 12 CPU sim workers (team PC: <= ~14 sim workers in total)")
        m = evaluate(a.tag, a.ckpt.resolve(), a.workers)
        print(AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
        return 0
    S = json.load(open(AR.EVAL_DIR / a.start / "metrics.json"))
    C = {t: json.load(open(AR.EVAL_DIR / t / "metrics.json")) for t in a.cands}
    best, rows = choose(C, S)
    print(AR.fmt(S) + f" | +20 ms falls {S['falls_lat20']}/{S['runs_lat20']}")
    for t, m in C.items():
        print(AR.fmt(m) + f" | +20 ms falls {m['falls_lat20']}/{m['runs_lat20']}")
        r = rows[t]
        print(f"   falls 0+20 ms {r['falls_0ms_20ms']} (start {falls_all(S)}), speed gain {r['speed_gain']:+.3f}, "
              f"vetoes: {r['vetoes'] or 'none'}")
    json.dump({"start": a.start, "limits": LIMITS, "chosen": best, "rows": rows},
              open(AR.EVAL_DIR / "selection.json", "w"), indent=1)
    if best is not None:
        json.dump({"selected": int(best.split("_")[-1]), "tag": best, "rule": "eval_e75.py select"},
                  open(STAGE / "selection.json", "w"), indent=1)
    print(f"CHOSEN {best or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
