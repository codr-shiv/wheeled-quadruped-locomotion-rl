"""One straight MuJoCo run with the deployed policy: true heading against the policy's own estimate.

    python scripts/heading_probe.py --policy <hh/final.pt> --deploy-cfg <hh/deploy.yaml> --speed 2 --case 10kg_yL7

Prints, every ``--every`` seconds: the true heading change (from the base quaternion), the heading
error the exported policy holds (``psi`` of ``HeadingObs`` / ``HeadingHold``), metres off the
start line, forward speed, and the left-minus-right wheel speed. It answers one question when a
drift check fails: is the estimate wrong, or does the network not act on a correct estimate?
CPU only; cases as in ``drift_check.py``. ``--cmd-wz`` adds a yaw command (turn tests).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift_check as dc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", required=True)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--cmd-wz", type=float, default=0.0)
    ap.add_argument("--cmd-vy", type=float, default=0.0)
    ap.add_argument("--case", default="10kg_yL7", choices=[c[0] for c in dc.CASES])
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--time", type=float, default=40.0)
    ap.add_argument("--every", type=float, default=4.0)
    a = ap.parse_args()

    import mujoco
    import eval_battery as eb
    import eval_policy_dhav1w as ev
    from _contacts import ContactProbe

    dc._init(a.policy, a.deploy_cfg)
    rt = dc._RT
    _, kg, com = next(c for c in dc.CASES if c[0] == a.case)
    model = eb.load_scene("flat", kg, com, dt=a.dt) if kg else eb.load_scene("flat", dt=a.dt)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    wheel_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_wheel_joint")]
                 for leg in ("FL", "FR", "RL", "RR")]
    try:
        rt.policy.reset()
    except Exception:
        pass
    rec = []

    def cb(m, d):
        w, x, y, z = d.qpos[3:7]
        psi = float("nan")
        try:
            p = rt.policy.psi
            psi = float(p[0]) if p.numel() else 0.0
        except Exception:
            pass
        wv = d.qvel[wheel_dof]
        rec.append((d.time, d.qpos[0], d.qpos[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), psi,
                    0.5 * (wv[0] + wv[2]) - 0.5 * (wv[1] + wv[3])))

    mujoco.set_mjcb_control(cb)
    try:
        log = ev.rollout(model, data, rt, idx, (a.speed, a.cmd_vy, a.cmd_wz), a.time,
                         probe=ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None))
    finally:
        mujoco.set_mjcb_control(None)
    t, X, Y, yaw, psi, dw = np.asarray(rec).T
    yaw = np.unwrap(yaw)
    c, s = math.cos(yaw[0]), math.sin(yaw[0])
    along, side = c * (X - X[0]) + s * (Y - Y[0]), -s * (X - X[0]) + c * (Y - Y[0])
    tb, vb = np.asarray(log["t"]), np.asarray(log["vx"])
    print(f"{a.case} cmd ({a.speed:g}, {a.cmd_vy:g}, {a.cmd_wz:g}) dt {a.dt}")
    print("   t   true_deg  est_deg  side_m  along_m  vx   yaw_rate  wheelL-R")
    marks = np.arange(a.every, t[-1] + 1e-9, a.every)
    j = 0
    for tm in marks:
        i = min(int(np.searchsorted(t, tm)), len(t) - 1)
        sel = (tb > t[j]) & (tb <= t[i])
        vx = float(vb[sel].mean()) if sel.any() else float("nan")
        print(f"{t[i]:5.1f}  {math.degrees(yaw[i] - yaw[0]):+8.2f} {math.degrees(psi[i]):+8.2f} {side[i]:+7.2f} {along[i]:8.1f} "
              f"{vx:5.2f} {(yaw[i] - yaw[j]) / max(t[i] - t[j], 1e-9):+8.3f} {dw[j:i + 1].mean():+8.2f}")
        j = i
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
