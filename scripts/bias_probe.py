"""Gyro-offset test for a deployed policy: stand, then run straight, with a fake yaw-gyro offset.

    python scripts/bias_probe.py --policy <final.pt> --deploy-cfg <deploy.yaml> [--bias-deg 0.5] [--stand 3]

A real gyro reports a small rate when nothing turns (the zero-rate offset); the simulator's gyro is
exact. This adds ``--bias-deg`` deg/s to every gyro frame the policy sees (``GyroBias`` in
``rl/heading_hold.py``), commands zero for ``--stand`` s (the dash starts from standing, which
is when ``DriftHold`` learns the offset), then the speed. Heading and sideways offset at 100 m
come from the base quaternion and position, as in ``drift_check.py``. Official step 0.0005 s.
One BIAS line per policy. CPU only.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import drift_check as dc  # noqa: E402


def _one(job: tuple) -> dict:
    import mujoco
    import eval_battery as eb
    import eval_policy_dhav1w as ev
    from _contacts import ContactProbe
    from xterra_loco.mjlab.rl.heading_hold import GyroBias

    label, kg, com, vx, bias, stand, dt = job
    rt = dc._RT
    base = getattr(rt, "_base_policy", rt.policy)
    rt._base_policy = base
    rt.policy = GyroBias(base, bias, frames=rt.num_obs_history // rt.num_one_step_obs)
    try:
        rt.policy.reset()
    except Exception:
        pass
    model = eb.load_scene("flat", kg, com, dt=dt) if kg else eb.load_scene("flat", dt=dt)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    cmd = np.zeros(3, dtype=np.float32)  # mutated in place: the rollout reads it every step
    rec = []

    def cb(m, d):
        if d.time >= stand:
            cmd[0] = vx
        w, x, y, z = d.qpos[3:7]
        rec.append((d.time, d.qpos[0], d.qpos[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))

    duration = stand + min(40.0, 100.0 / max(0.7 * vx, 0.1) + 4.0)
    mujoco.set_mjcb_control(cb)
    try:
        log = ev.rollout(model, data, rt, idx, cmd, duration, probe=ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None))
    finally:
        mujoco.set_mjcb_control(None)
    t, X, Y, yaw = np.asarray(rec).T
    k0 = int(np.searchsorted(t, stand))
    yaw = np.degrees(np.unwrap(yaw))
    c, s = math.cos(math.radians(yaw[k0])), math.sin(math.radians(yaw[k0]))
    dx, dy = X - X[k0], Y - Y[k0]
    along, side = c * dx + s * dy, -s * dx + c * dy
    hit = np.nonzero((along >= 100.0) & (t >= stand))[0]
    i = int(hit[0]) if hit.size else len(t) - 1
    side100 = float(side[i]) if hit.size else float(side[i] / max(along[i], 1.0) * 100.0)
    tilt = np.degrees(np.arccos(np.clip(-np.asarray(log["gz"]), -1.0, 1.0)))
    head = float(yaw[i] - yaw[k0])
    ok = tilt.max() <= dc.TILT_FALL_DEG and abs(head) <= dc.HEADING_MAX_DEG and abs(side100) <= dc.SIDE_MAX_M
    return dict(case=label, cmd=vx, bias_deg=round(math.degrees(bias), 3), heading_deg=round(head, 2),
                side_m=round(side100, 2), stand_turn_deg=round(float(yaw[k0] - yaw[0]), 2), ok=bool(ok))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", required=True)
    ap.add_argument("--bias-deg", type=float, nargs="+", default=[0.5, -0.5])
    ap.add_argument("--speeds", type=float, nargs="+", default=[2.0, 7.0])
    ap.add_argument("--cases", nargs="+", default=["0kg", "10kg_yL7"])
    ap.add_argument("--stand", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    cases = {c[0]: c for c in dc.CASES}
    jobs = [(c, cases[c][1], cases[c][2], v, math.radians(b), a.stand, a.dt)
            for b in a.bias_deg for c in a.cases for v in a.speeds]
    with mp.get_context("spawn").Pool(a.jobs, initializer=dc._init, initargs=(a.policy, a.deploy_cfg)) as pool:
        rows = pool.map(_one, jobs)
    for r in rows:
        print(f"{r['case']:9s} {r['cmd']:3.0f} m/s bias {r['bias_deg']:+.2f} deg/s | heading {r['heading_deg']:+7.2f} deg "
              f"side {r['side_m']:+7.2f} m | turned {r['stand_turn_deg']:+.2f} deg standing | {'pass' if r['ok'] else 'FAIL'}")
    worst = max(rows, key=lambda r: abs(r["heading_deg"]))
    print(f"BIAS {sum(r['ok'] for r in rows)}/{len(rows)} pass | worst heading {worst['heading_deg']:+.2f} deg "
          f"({worst['case']} {worst['cmd']:g} m/s, bias {worst['bias_deg']:+.2f} deg/s) | worst side "
          f"{max(abs(r['side_m']) for r in rows):.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
