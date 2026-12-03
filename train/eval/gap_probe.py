"""Gap probe (wheel34 plan A metric): how much of its best flat speed a policy keeps when the command is far above
what it can reach. speed_probe.py at cmd 5.0 / 5.5 / 6.0 / 6.5 / 7.0, 0 and 10 kg, with the usual 2 s ramp and with an
instant step (--t-ramp 0); retained = vx / (best vx over the ramped commands, per payload). 1.0 = no collapse.
Honour XT_WHEEL_W / XT_WHEEL_MODE (scripts/_wheel_limit.py) like every probe.
usage: gap_probe.py POLICY.pt --out gap.json [--workers 4]
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CMDS = ("5.0", "5.5", "6.0", "6.5", "7.0", "7.5")


def summarize(ramp: list, step: list) -> dict:
    best = {}
    for r in ramp:
        if "vx_mean" in r:
            best[r["kg"]] = max(best.get(r["kg"], 0.0), r["vx_mean"])
    rows = []
    for kind, rs in (("ramp", ramp), ("step", step)):
        for r in rs:
            if "vx_mean" not in r:
                rows.append({"kind": kind, "cmd": r["v_cmd"], "kg": r["kg"], "fell": True})
                continue
            b = best[r["kg"]]
            rows.append({"kind": kind, "cmd": r["v_cmd"], "kg": r["kg"], "vx": r["vx_mean"], "best": b,
                         "gap": r["v_cmd"] - b, "retained": r["vx_mean"] / b})
    ok = [x for x in rows if "retained" in x]
    return {"best": best, "rows": rows,
            "min_retained": min((x["retained"] for x in ok), default=0.0),
            "mean_retained_gap_ge_1": (sum(x["retained"] for x in ok if x["gap"] >= 1.0) /
                                       max(1, sum(1 for x in ok if x["gap"] >= 1.0))),
            "falls": sum(1 for x in rows if x.get("fell"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    res = {}
    for kind, tr in (("ramp", "2.0"), ("step", "0")):
        f = out.with_name(out.stem + f"_{kind}.json")
        if not f.exists():
            subprocess.run([sys.executable, str(REPO / "train/eval/speed_probe.py"), a.policy, "--cmds", *CMDS,
                            "--payloads", "0", "10", "--workers", str(a.workers), "--t-ramp", tr, "--out", str(f)],
                           cwd=REPO, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        res[kind] = json.load(open(f))
    s = summarize(res["ramp"], res["step"])
    json.dump(s, open(out, "w"), indent=1)
    for x in s["rows"]:
        print(x)
    print(f"min retained {s['min_retained']:.2f}, mean retained at gap >= 1 m/s {s['mean_retained_gap_ge_1']:.2f}, "
          f"falls {s['falls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
