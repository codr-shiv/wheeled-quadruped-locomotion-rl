#!/usr/bin/env python3
"""dev: summarise scripts/dev/dr_eval.py results (jsonl) into markdown tables."""
import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
err = [r for r in rows if r.get("err")]
by = defaultdict(list)
for r in rows:
    by[r["group"]].append(r)


def f(x, n=2):
    return "—" if x is None else f"{x:.{n}f}"


def stalled(r):
    return (not r.get("fell")) and r.get("vx", 0) >= 3 and (r.get("v_ss") or 0) < 0.5 * r["vx"]


print(f"# DR sweep: {len(rows)} runs, {sum(r.get('fell', False) for r in rows)} falls, "
      f"{sum(stalled(r) for r in rows)} stalled (<50% of a >=3 m/s command), {len(err)} errors\n")
print("| group | runs | falls | stalled | v_ss min | v_ss max | at 7 m/s cmd: min / median / max | max tilt |")
print("|---|---|---|---|---|---|---|---|")
for g, rs in by.items():
    vs = [r["v_ss"] for r in rs if r.get("v_ss") is not None and not r.get("fell")]
    v7 = sorted(r["v_ss"] for r in rs if r.get("vx") == 7 and r.get("v_ss") is not None and not r.get("fell"))
    med = v7[len(v7) // 2] if v7 else None
    print(f"| {g} | {len(rs)} | {sum(r.get('fell', False) for r in rs)} | {sum(stalled(r) for r in rs)} | "
          f"{f(min(vs) if vs else None)} | {f(max(vs) if vs else None)} | "
          f"{f(v7[0] if v7 else None)} / {f(med)} / {f(v7[-1] if v7 else None)} | "
          f"{max(r.get('max_tilt', 0) for r in rs):.0f}° |")

for g, rs in by.items():
    print(f"\n## {g}\n")
    print("| scenario | cmd | payload | COM shift (cm) | μ | v_ss | peak 2 s | 100 m (s) | drift m/10 m | max tilt | fell |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rs, key=lambda r: r["name"]):
        c = r.get("com_shift_meas")
        cs = "—" if not c else ", ".join(f"{100*v:+.0f}" for v in c)
        fell = f"**FELL @ {r['fell_t']:.1f}s**" if r.get("fell") else ("stalled" if stalled(r) else "no")
        print(f"| {r['name']} | {r.get('vx')} | {r.get('payload_kg', 0)} | {cs} | {r.get('friction', 0.8)} | "
              f"{f(r.get('v_ss'))} | {f(r.get('v_peak2s'))} | {f(r.get('t100'), 1)} | {f(r.get('drift_per10m'))} | "
              f"{r.get('max_tilt')}° | {fell} |")
if err:
    print("\n## errors\n")
    for r in err:
        print(f"- {r['name']}: {r['err'][-300:]}")
