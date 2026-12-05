"""Plan B verdict table (SPEED_PUSH_PLAN.md). usage: summarize_planB.py [tag ...]"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "train"))
import run_pipeline as rp  # noqa: E402
print(f"{'policy':24s} {'falls/288':>10s} {'95% CI':>12s} {'cruise':>7s} {'ww contacts':>11s} {'top 0/10 kg':>12s} {'rear knee p95':>13s}")
print(f"{'S5 winner (ref, 4.19)':24s} {'9/288':>10s} {'1.7-5.8%':>12s} {'3.93':>7s} {'17':>11s} {'4.24/4.31':>12s} {'-':>13s}")
print(f"{'S6_4.44 (500 it, ref)':24s} {'42/288':>10s} {'11-19%':>12s} {'4.18':>7s} {'26':>11s} {'4.57/4.54':>12s} {'1.00':>13s}")
for tag in sys.argv[1:]:
    E = R / "logs/branches/eval" / tag
    rows = json.load(open(E / "terrain288.json"))
    s = rp.summarize_terrain(rows)
    ww = len(json.load(open(E / "ww_probe.json"))["events"])
    sp = json.load(open(E / "speedprobe.json"))
    top = {int(r["kg"]): max(x["vx_mean"] for x in sp if x["kg"] == r["kg"] and "vx_mean" in x) for r in sp}
    knee = max(max(r["calf"]["per_leg_speed_p95"][2:]) for r in sp if "calf" in r and r["kg"] == 0)
    lo, hi = s["falls_ci"]
    print(f"{tag:24s} {s['falls']:>4d}/{s['runs']:<5d} {lo:>5.1%}-{hi:<5.1%} {s['cruise_v']:>7.2f} {ww:>11d} "
          f"{top.get(0, 0):>5.2f}/{top.get(10, 0):<5.2f} {knee:>13.2f}")
