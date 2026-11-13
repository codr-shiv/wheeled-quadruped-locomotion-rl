"""Per-stage summary of a dev-driver log run with --cmd-stages.
usage: python scripts/dev/stage_summary.py <log> <vx:sec> [<vx:sec> ...]"""
import math, re, sys
rows = []
for l in open(sys.argv[1], errors="ignore"):
    m = re.search(r"t=([\d.]+) h=(-?[\d.]+) vel=\[(-?[\d.]+),(-?[\d.]+)\] yaw_rate=(-?[\d.]+).*pos=\[(-?[\d.]+),(-?[\d.]+)\] hdg=(-?[\d.]+)", l)
    if m: rows.append([float(x) for x in m.groups()])
t0 = 0.0
print("cmd | time s | vx mean (min-max) | |vy| | |yaw rate| mean/max | heading at end deg | moved fwd / side m | min height | fell")
fallen = False
for tok in sys.argv[2:]:
    v, d = (float(x) for x in tok.split(":"))
    seg = [r for r in rows if t0 <= r[0] < t0 + d]
    stead = [r for r in seg if r[0] >= t0 + min(1.5, d / 2)] or seg  # skip the ramp
    if seg:
        fallen = fallen or min(r[1] for r in seg) < 0.15
        vx = [r[2] for r in stead]
        print(f"{v:.1f} | {t0:.0f}-{t0 + d:.0f} | {sum(vx)/len(vx):.2f} ({min(vx):.2f}-{max(vx):.2f}) | "
              f"{sum(abs(r[3]) for r in stead)/len(stead):.2f} | {sum(abs(r[4]) for r in stead)/len(stead):.2f}/{max(abs(r[4]) for r in stead):.2f} | "
              f"{seg[-1][7]:+.0f} | {seg[-1][5] - seg[0][5]:+.1f} / {seg[-1][6] - seg[0][6]:+.1f} | {min(r[1] for r in seg):.2f} | {'YES' if fallen else 'no'}")
    t0 += d
if rows: print(f"end: t={rows[-1][0]:.1f}s pos=({rows[-1][5]:.1f}, {rows[-1][6]:.1f}) heading {rows[-1][7]:+.0f} deg")
