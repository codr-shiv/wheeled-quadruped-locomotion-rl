"""Table of the vertical-CG weight screen (stage S4Z, 2026-11-30): per candidate the COM-height probe (fraction outside
25-48 cm, min / p0.1 height, mean |dh/dt|, tracking error, falls/1000), the broad screen (falls, Wilson CI, cruise) and
the flat speed probe. usage: summarize_cgz.py [tags...]  (default: S4 baseline + CTRL A B C)"""
import json
import math
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
E = R / "logs/branches/cgz/eval"


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def terrain(d):
    for f in sorted(d.glob("terrain*.json")):
        rows = json.load(open(f))
        rows = rows if isinstance(rows, list) else rows.get("rows", rows.get("results", []))
        falls = sum(1 for r in rows if r.get("fell") is not None and r.get("fell") is not False)
        cr = [r["v_mean"] for r in rows if r.get("scen") == "cruise55"]
        return falls, len(rows), (sum(cr) / len(cr) if cr else float("nan"))
    return None


def speed(d):
    f = d / "speedprobe.json"
    if not f.exists():
        return ""
    s = json.load(open(f))
    rows = s if isinstance(s, list) else s.get("results", s.get("rows", []))
    out = []
    for r in rows:
        if isinstance(r, dict) and "cmd" in r and "payload" in r:
            out.append(f"{r['cmd']:.2f}/{r['payload']:.0f}kg {r.get('v_mean', r.get('vx', float('nan'))):.2f}")
    return "; ".join(out)


tags = sys.argv[1:] or ["S4_base", "cgz_CTRL", "cgz_A", "cgz_B", "cgz_C"]
print(f"{'tag':10s} {'out25-48%':>9s} {'min_h':>6s} {'p0.1':>6s} {'|dh/dt|':>7s} {'err_xy':>6s} {'f/1000':>6s} "
      f"{'falls':>7s} {'95% CI':>12s} {'cruise':>6s}  speed (cmd/payload v)")
for t in tags:
    d = E / t
    p = json.load(open(d / "com_probe.json")) if (d / "com_probe.json").exists() else None
    c = p["com"] if p else {}
    tr = terrain(d)
    ci = wilson(tr[0], tr[1]) if tr else None
    print(f"{t:10s} {100 * (c.get('frac_below_lo', 0) + c.get('frac_above_hi', 0)) if p else float('nan'):9.4f} "
          f"{c.get('h_min', float('nan')):6.3f} {c.get('h_p001', float('nan')):6.3f} {c.get('rate_mean', float('nan')):7.3f} "
          f"{p['err_xy_all'] if p else float('nan'):6.3f} {p['falls_per_1000'] if p else float('nan'):6.2f} "
          + (f"{tr[0]:3d}/{tr[1]:3d} {100 * ci[0]:5.1f}-{100 * ci[1]:4.1f}% {tr[2]:6.2f}" if tr else f"{'-':>7s} {'-':>12s} {'-':>6s}")
          + f"  {speed(d)}")
