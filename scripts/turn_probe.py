"""Turning, yaw tracking, sideways and self-collision grid for a deployed policy (MuJoCo, CPU).

    python scripts/turn_probe.py --policy <hh/final.pt> --deploy-cfg <hh/deploy.yaml> [--out turn.csv]

Runs forward speed x yaw rate (both directions), plus pure sideways commands, at 0 kg, 10 kg
and 10 kg with the load 7 cm to one side, at the official physics step (0.0005 s, RK4) unless
``--dt`` is given. Per run: the yaw rate and speeds reached after ``--settle`` s (yaw from the
base quaternion), a fall flag, the number of physics steps with self-contact and with a
non-wheel part on the ground. Prints one TURN line with the totals for the check report.
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift_check as dc  # noqa: E402

CASES = {"0kg": (0.0, (0.0, 0.0, 0.10)), "10kg": (10.0, (0.0, 0.0, 0.10)), "10kg_yL7": (10.0, (0.0, 0.07, 0.10))}


def _one(job: tuple) -> dict:
    import mujoco
    import eval_battery as eb

    case, vx, vy, wz, dt, duration, settle = job
    try:
        dc._RT.policy.reset()
    except Exception:
        pass
    kg, com = CASES[case]
    model = eb.load_scene("flat", kg, com, dt=dt) if kg else eb.load_scene("flat", dt=dt)
    log, data, idx, fell, self_hits = eb.run(dc._RT, model, (vx, vy, wz), duration)
    t = np.asarray(log["t"])
    sel = t > settle
    yaw_rate = float(np.asarray(log["yaw"])[sel].mean()) if sel.any() else float("nan")
    return dict(case=case, vx=vx, vy=vy, wz=wz, dt=dt,
                wz_got=round(yaw_rate, 3), vx_got=round(float(np.asarray(log["vx"])[sel].mean()), 3) if sel.any() else float("nan"),
                vy_got=round(float(np.asarray(log["vy"])[sel].mean()), 3) if sel.any() else float("nan"),
                fell=fell, self_steps=int(self_hits), leg_ground_steps=int(log["leg_ground"]),
                max_tilt_deg=round(float(np.degrees(np.arccos(np.clip(-np.asarray(log["gz"]), -1, 1))).max()), 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", required=True)
    ap.add_argument("--vx", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0])
    ap.add_argument("--wz", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--vy", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--time", type=float, default=8.0)
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    jobs = [(c, vx, 0.0, s * wz, a.dt, a.time, a.settle) for c in a.cases for vx in a.vx for wz in a.wz for s in (1, -1)]
    jobs += [(c, 0.0, s * vy, 0.0, a.dt, a.time, a.settle) for c in a.cases for vy in a.vy for s in (1, -1)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.jobs, initializer=dc._init, initargs=(a.policy, a.deploy_cfg)) as pool:
        rows = pool.map(_one, jobs)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    turn = [r for r in rows if r["wz"] != 0.0]
    side = [r for r in rows if r["vy"] != 0.0]

    def ratio(rs, key, got):
        v = [r[got] / r[key] for r in rs if not r["fell"] and r[got] == r[got]]
        return sum(v) / len(v) if v else float("nan")

    print("case      vx   vy    wz   | wz_got vx_got vy_got  fell self leg-ground tilt")
    for r in rows:
        print(f"{r['case']:9s} {r['vx']:3.0f} {r['vy']:+4.1f} {r['wz']:+5.1f} | {r['wz_got']:+6.2f} {r['vx_got']:+6.2f} {r['vy_got']:+6.2f}  "
              f"{'FELL' if r['fell'] else '    '} {r['self_steps']:5d} {r['leg_ground_steps']:6d} {r['max_tilt_deg']:5.1f}")
    parts = [f"|wz| {w:g}: {ratio([r for r in turn if abs(r['wz']) == w], 'wz', 'wz_got'):.2f}" for w in a.wz]
    print(f"TURN runs {len(rows)} falls {sum(r['fell'] for r in rows)} self-collision runs {sum(r['self_steps'] > 0 for r in rows)} "
          f"leg-on-ground runs {sum(r['leg_ground_steps'] > 0 for r in rows)} | yaw reached / commanded " + ", ".join(parts)
          + f" | sideways reached / commanded {ratio(side, 'vy', 'vy_got'):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
