"""Summary of the slope battery (scripts/deploy_audit.py --slopes; SLOPE_PLAN.md 7.1) for one or more audit.json files:
per angle and payload: falls, self-contact scenarios, min self-clearance, hold roll-back (m/s), up / down body speed
per command, traverse / lateral; and the 7.1 slope targets (30 deg 0 kg and 25 deg 10 kg: 0 falls, 0 self-contacts;
hold roll-back < 0.05 m/s at 25 / 30 deg). usage: slope_summary.py NAME=path/audit.json [...] [--json out.json]"""
import json
import sys
from collections import defaultdict


def summarize(path):
    d = json.load(open(path))
    R = d["results"]
    rows = defaultdict(lambda: {"n": 0, "falls": 0, "selfc": 0, "min_clear": 1.0, "hold": None, "up": {}, "down": {},
                                "traverse": None, "lat_up": None, "lat_down": None})
    for name, m in R.items():
        deg = m.get("slope_deg")
        tag = name.rsplit("_", 1)[-1]
        r = rows[(deg, tag)]
        r["n"] += 1
        r["falls"] += bool(m.get("fell"))
        r["selfc"] += bool(m.get("self_contact_ticks"))
        r["min_clear"] = min(r["min_clear"], m.get("min_self_clear_m", 1.0))
        w = m.get("slope_what")
        sp = m.get("vx_body_mean")
        if w == "hold":
            r["hold"] = m.get("rollback_mps")
        elif w in ("up", "down"):
            v = float(name.split("_")[2])
            r[w][v] = None if m.get("fell") else round(sp, 2) if sp is not None else None
        elif w == "traverse":
            r["traverse"] = None if m.get("fell") else round(m.get("uphill_speed_mps", float("nan")), 2)
        elif w in ("lat_up", "lat_down"):
            r[w] = None if m.get("fell") else round(m.get("uphill_speed_mps", float("nan")), 2)
    rows = dict(sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])))
    tgt = []
    for (deg, tag), r in rows.items():
        if (tag == "0kg" and deg <= 30) or (tag == "10kg" and deg <= 25):
            tgt.append(r["falls"] == 0 and r["selfc"] == 0)
        if deg in (25.0, 30.0) and tag == "0kg":
            tgt.append(r["hold"] is not None and r["hold"] < 0.05)
    total = {"falls": sum(r["falls"] for r in rows.values()), "selfc": sum(r["selfc"] for r in rows.values()),
             "scenarios": sum(r["n"] for r in rows.values()), "targets_met": sum(tgt), "targets": len(tgt)}
    return rows, total


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--json")]
    out = {}
    for a in args:
        name, path = a.split("=", 1)
        rows, total = summarize(path)
        out[name] = {"total": total, "rows": {f"{k[0]:g}_{k[1]}": v for k, v in rows.items()}}
        print(f"=== {name}: falls {total['falls']}/{total['scenarios']}, self-contact scenarios {total['selfc']}, "
              f"7.1 slope targets met {total['targets_met']}/{total['targets']}")
        print(f"  {'slope':>9s} {'falls':>5s} {'selfc':>5s} {'clear':>6s} {'hold rb':>7s}  up vx (cmd 1/2/3/4.19)      down vx (1/2/3/4.19)      trav  latup latdn")
        for (deg, tag), r in rows.items():
            f = lambda d: "/".join("F" if d.get(v) is None and v in d else (f"{d[v]:.2f}" if v in d else "-") for v in sorted(d))
            print(f"  {deg:4g} {tag:>4s} {r['falls']:5d} {r['selfc']:5d} {r['min_clear']:6.3f} "
                  f"{(f'{r[chr(104)+chr(111)+chr(108)+chr(100)]:.2f}' if r['hold'] is not None else '-'):>7s}  {f(r['up']):27s} {f(r['down']):25s} "
                  f"{str(r['traverse']):>5s} {str(r['lat_up']):>5s} {str(r['lat_down']):>5s}")
    for a in sys.argv[1:]:
        if a.startswith("--json="):
            json.dump(out, open(a.split("=", 1)[1], "w"), indent=1)


if __name__ == "__main__":
    main()
