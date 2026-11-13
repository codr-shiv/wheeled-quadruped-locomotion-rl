"""Summarise scripts/dev/imu_hh_matrix.sh logs -> markdown table.

usage: python scripts/dev/imu_hh_summary.py <out_dir>   (writes <out_dir>/summary.md)
Lateral = final world-y displacement (spawn heading = +x, nobody steering);
fell = final base height < 0.25 m.
"""
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
pat = re.compile(r"base_height=(-?[\d.]+)m, displacement=\((-?[\d.]+), (-?[\d.]+)\)m, mean v=\((-?[\d.]+), (-?[\d.]+)\)")
rows = {}
for f in sorted((out / "logs").glob("*.log")):
    if f.name.startswith("check_"):
        continue
    pol, v, place, imu = re.match(r"(hh|plain)_v(\d+)_(\w+?)_(clean|n02\w*)\.log", f.name).groups()
    m = pat.search(f.read_text())
    rows[(int(v), place, imu, pol)] = m.groups() if m else None

IMUS = ["clean", "n02", "n02_bp005", "n02_bm005", "n02_bp01", "n02_bm01"]
LBL = {"clean": "no noise", "n02": "noise ±0.2", "n02_bp005": "±0.2 + bias +0.005",
       "n02_bm005": "±0.2 + bias −0.005", "n02_bp01": "±0.2 + bias +0.01", "n02_bm01": "±0.2 + bias −0.01"}
lines = ["# Heading-hold wrapper under gyro noise / bias (MuJoCo, 10 kg, 20 s, nobody steering)", "",
         "Gyro noise uniform ±0.2 rad/s per policy step (training level); bias on yaw rate (rad/s).",
         "Cells: lateral drift m at the end (m per 10 m travelled) · forward m · FELL if base < 0.25 m.", ""]

def cell(r):
    if r is None:
        return "—"
    h, x, y, vx, vy = map(float, r)
    if h < 0.25:
        return f"**FELL** ({x:.0f} m fwd)"
    return f"{y:+.2f} m ({abs(y) / max(abs(x), 1e-6) * 10:.2f}/10 m) · {x:.0f} m"

for v in (3, 7):
    for place in ("centre", "left7", "right7", "push250"):
        lines += [f"## {v} m/s cmd — {place}", "", "| IMU | wrapper (hh) | plain |", "|---|---|---|"]
        for imu in IMUS:
            lines.append(f"| {LBL[imu]} | {cell(rows.get((v, place, imu, 'hh')))} | {cell(rows.get((v, place, imu, 'plain')))} |")
        lines.append("")
(out / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
