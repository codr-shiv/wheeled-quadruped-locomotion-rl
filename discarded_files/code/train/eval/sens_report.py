"""Sensitivity-sweep report: per condition, falls with a Wilson 95 % interval, mean speeds, trips/min, and a
SENSITIVE flag when the condition's fall-rate interval lies entirely above the baseline's (or vice versa).
usage: sens_report.py DIR   (DIR = train/eval/exp/sens/<name>, one JSON per condition from sens_batch.sh)"""
import glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from gate_report import terrain_stats  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


D = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    R = json.load(open(f))
    t = terrain_stats(R)
    n = sum(v["n"] for v in t.values()); k = sum(v["falls"] for v in t.values())
    rows[os.path.basename(f)[:-5]] = (k, n, t)
base = rows.get("base")
blo, bhi = wilson(base[0], base[1]) if base else (float("nan"), float("nan"))
order = ["base", "delay20", "delay40", "delay60", "imu20", "imu50", "imu100", "enc030", "enc050", "noise10", "noise15",
         "noise25", "eff085", "eff070", "gains075", "gains125", "solref005", "solref020", "solimpsoft", "raw_nogov"]
print(f"{'condition':12s} {'falls':>7s} {'rate':>6s} {'95% CI':>15s}  cruise  steer  stopgo  trips/min(cruise)  verdict")
for name in [o for o in order if o in rows] + [r for r in rows if r not in order]:
    k, n, t = rows[name]
    lo, hi = wilson(k, n)
    verdict = ""
    if name != "base" and base:
        if lo > bhi:
            verdict = "SENSITIVE (worse)"
        elif hi < blo:
            verdict = "better"
        else:
            verdict = "no significant change"
    print(f"{name:12s} {k:3d}/{n:<3d} {k / n:6.1%} [{lo:5.1%},{hi:5.1%}]  {t['cruise55']['v_mean']:5.2f}  {t['steer4']['v_mean']:5.2f}  "
          f"{t['stopgo']['v_mean']:5.2f}   {t['cruise55']['trips_per_min']:5.1f}   {verdict}")
