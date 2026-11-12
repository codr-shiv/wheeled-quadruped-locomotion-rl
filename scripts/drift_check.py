"""Drift check for a deployed policy (TorchScript ``final.pt``), heading hold included.

Straight-line runs with no turn commanded, in the official evaluator's
simulation. Heading comes from the base quaternion, never from integrating the
gyro (playbook section 3.2).

Grid (default): commands 2, 4 and 7 m/s, each at
  0 kg | 10 kg centred | 12 kg with COM +14 cm up | 10 kg COM 7 cm left | 10 kg COM 7 cm right
and physics time steps 0.0005 and 0.01 s, for 30 runs in all.

Each run lasts until 100 m forward or ``--max-time`` s. It reports:
  heading  final heading change [deg]
  side     sideways distance [m], scaled to 100 m travelled when the run stops short
  t100     time to 100 m [s] (nan if not reached)
  vx       mean body forward speed after 4 s [m/s]
  fell     tilt above 64 deg or base below 0.15 m

PASS needs |heading| <= 5 deg, |side| <= 5 m, no fall, and a mean speed of at least 30 % of the
command (a robot that stands still does not pass), in every run.

  python scripts/drift_check.py                                 # submission/final.pt (heading hold on)
  python scripts/drift_check.py --policy /path/main_final.pt    # the network alone, for comparison
  python scripts/drift_check.py --quick                         # 7 m/s, dt 0.0005 only (5 runs)
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

HEADING_MAX_DEG = 5.0
SIDE_MAX_M = 5.0
TILT_FALL_DEG = 64.0
MIN_SPEED_FRAC = 0.3  # of the command, mean body speed after 4 s

CASES = [  # (label, payload kg, COM offset on the base)
    ("0kg", 0.0, (0.0, 0.0, 0.10)),
    ("10kg", 10.0, (0.0, 0.0, 0.10)),
    ("12kg_z14", 12.0, (0.0, 0.0, 0.14)),
    ("10kg_yL7", 10.0, (0.0, 0.07, 0.10)),
    ("10kg_yR7", 10.0, (0.0, -0.07, 0.10)),
]

_RT = None  # one policy runtime per worker process


def _init(policy: str, deploy: str) -> None:
    global _RT
    import eval_policy_dhav1w as ev
    from _actuator import add_actuator_args

    ap = argparse.ArgumentParser()
    add_actuator_args(ap)
    _RT = ev.build_runtime(Path(policy).stem, policy, deploy, False, None, actuator_args=ap.parse_args([]))
    _RT.spawn_yaw = 0.0


def _one(job: tuple) -> dict:
    import mujoco
    import eval_battery as eb
    import eval_policy_dhav1w as ev
    from _contacts import ContactProbe

    label, kg, com, vx, dt, max_time = job
    # Heading hold resets itself on the back-filled first frame of every rollout;
    # call its reset too when the TorchScript module exports one.
    try:
        _RT.policy.reset()
    except Exception:
        pass
    model = eb.load_scene("flat", kg, com, dt=dt) if kg else eb.load_scene("flat", dt=dt)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    rec = []

    def cb(m, d):
        w, x, y, z = d.qpos[3:7]
        rec.append((d.time, d.qpos[0], d.qpos[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), d.qpos[2]))

    # Loaded runs cruise well below the command (5.2 m/s at 7 with 10 kg), so allow for 70 % of it.
    duration = min(max_time, 100.0 / max(0.7 * vx, 0.1) + 4.0)
    mujoco.set_mjcb_control(cb)
    try:
        log = ev.rollout(model, data, _RT, idx, (vx, 0.0, 0.0), duration,
                         probe=ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None))
    finally:
        mujoco.set_mjcb_control(None)

    r = np.asarray(rec)
    t, X, Y, yaw, Z = r.T
    yaw = np.degrees(np.unwrap(yaw))
    head0 = yaw[0]
    # Along-track and sideways in the START heading's frame.
    c, s = math.cos(math.radians(head0)), math.sin(math.radians(head0))
    dx, dy = X - X[0], Y - Y[0]
    along, side = c * dx + s * dy, -s * dx + c * dy
    hit = np.nonzero(along >= 100.0)[0]
    i = int(hit[0]) if hit.size else len(t) - 1
    side100 = float(side[i]) if hit.size else float(side[i] / max(along[i], 1.0) * 100.0)
    tilt = np.degrees(np.arccos(np.clip(-np.asarray(log["gz"]), -1.0, 1.0)))
    tb, vb = np.asarray(log["t"]), np.asarray(log["vx"])
    fell = bool(tilt.max() > TILT_FALL_DEG or Z.min() < 0.15)
    head = float(yaw[i] - head0)
    vx_mean = float(vb[tb > 4.0].mean()) if (tb > 4.0).any() else float("nan")
    # Speed ALONG the line the robot should run on (the start heading), after the 4 s launch:
    # distance gained along that line / time. A robot that drifts off covers less of it.
    j = int(np.searchsorted(t, 4.0))
    v_along = float((along[i] - along[j]) / (t[i] - t[j])) if i > j else float("nan")
    moved = vx_mean >= MIN_SPEED_FRAC * vx  # a robot that stands still cannot drift; it does not pass
    ok = (not fell) and moved and abs(head) <= HEADING_MAX_DEG and abs(side100) <= SIDE_MAX_M
    return dict(case=label, cmd=vx, dt=dt, heading_deg=round(head, 2), max_heading_deg=round(float(np.abs(yaw - head0).max()), 2),
                side_m=round(side100, 2), t100=round(float(t[i]), 2) if hit.size else float("nan"),
                along_m=round(float(along[i]), 1), vx=round(vx_mean, 3), v_along=round(v_along, 3),
                fell=fell, moved=moved, max_tilt_deg=round(float(tilt.max()), 1), pass_=ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = _SCRIPT_DIR.parent
    ap.add_argument("--policy", default=str(root / "submission" / "final.pt"))
    ap.add_argument("--deploy-cfg", default=str(root / "submission" / "deploy.yaml"))
    ap.add_argument("--speeds", type=float, nargs="+", default=[2.0, 4.0, 7.0])
    ap.add_argument("--dts", type=float, nargs="+", default=[0.0005, 0.01])
    ap.add_argument("--max-time", type=float, default=40.0, help="cap per run [s]; 2 m/s runs end near 80 m and are scaled to 100 m")
    ap.add_argument("--jobs", type=int, default=6, help="parallel CPU processes")
    ap.add_argument("--quick", action="store_true", help="7 m/s and dt 0.0005 only")
    ap.add_argument("--out", default=None, help="CSV path (default analysis/drift/<policy folder>_<stem>.csv)")
    a = ap.parse_args()

    speeds, dts = ([7.0], [0.0005]) if a.quick else (a.speeds, a.dts)
    jobs = [(lbl, kg, com, v, dt, a.max_time) for dt in dts for v in speeds for lbl, kg, com in CASES]
    out = Path(a.out) if a.out else root / "analysis" / "drift" / f"{Path(a.policy).resolve().parent.name}_{Path(a.policy).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[drift] {a.policy}  {len(jobs)} runs on {a.jobs} processes -> {out}", flush=True)

    ctx = mp.get_context("spawn")
    rows = []
    with ctx.Pool(a.jobs, initializer=_init, initargs=(a.policy, a.deploy_cfg)) as pool:
        for row in pool.imap(_one, jobs):
            rows.append(row)
            print(f"  {'PASS' if row['pass_'] else 'FAIL'}  {row['case']:9s} cmd {row['cmd']:.0f} dt {row['dt']:<7g} "
                  f"heading {row['heading_deg']:+6.1f} deg (max {row['max_heading_deg']:5.1f})  "
                  f"sideways {row['side_m']:+6.2f} m/100 m  t100 {row['t100']:6.2f} s  vx {row['vx']:.2f}  "
                  f"fell {row['fell']}", flush=True)

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["pass_"]]
    worst = max(rows, key=lambda r: abs(r["heading_deg"]))
    print(f"[drift] {len(rows) - len(bad)}/{len(rows)} pass (<= {HEADING_MAX_DEG} deg, <= {SIDE_MAX_M} m, no fall, moving). "
          f"Worst heading {worst['heading_deg']:+.1f} deg ({worst['case']}, {worst['cmd']:.0f} m/s, dt {worst['dt']}).")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
