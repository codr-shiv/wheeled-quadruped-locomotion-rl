"""Compare audit.json files: per-scenario target-rate / joint-acc violations, leg power, falls, checks passed.
usage: compare_audit.py BASE.json NEW.json [NEW2.json ...]"""
import json, sys
fs = sys.argv[1:]
A = [json.load(open(f)) for f in fs]
def npass(a): return sum(1 for c in a["checks"] if c.get("ok", c.get("pass", c.get("passed"))))
print("checks passed:", "  ".join(f"{npass(a)}/{len(a['checks'])}" for a in A))
print("falls:", "  ".join(str(sum(bool(r.get("fell")) for r in a["results"].values())) for a in A))
keys = ("target_rate_viol", "joint_acc_viol", "leg_power_w")
print(f"{'scenario':34s} " + " | ".join(f"{k:>16s}" for k in keys))
for s in A[0]["results"]:
    row = []
    for k in keys:
        vals = [a["results"].get(s, {}).get(k) for a in A]
        row.append("/".join("-" if v is None else (f"{v:.2f}" if k != "leg_power_w" else f"{v:.0f}") for v in vals))
    if any(r.replace("-", "").replace("/", "") for r in row):
        print(f"{s:34s} " + " | ".join(f"{r:>16s}" for r in row))
