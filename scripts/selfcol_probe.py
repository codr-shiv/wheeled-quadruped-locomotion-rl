"""Name the body pairs behind self-collision in the battery's payload runs.

    python scripts/selfcol_probe.py --policy <final.pt> --deploy-cfg <deploy.yaml> \
        [--cmds 5 6 7] [--coms +0.07,-0.07,+0.14 ...] [--dts 0.0005 0.01] [--kg 10]

For every (dt, payload position, forward command) it runs 10 s on flat ground like
``eval_battery.py`` and prints the forward speed, the number of penetrating robot-robot
contacts and the geom pairs involved, with the deepest penetration of each pair.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402

import eval_battery as eb  # noqa: E402
import eval_policy_dhav1w as ev  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402


def one(rt, model, cmd, duration=10.0):
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    root = eb._robot_root(model)
    rootid = model.body_rootid
    name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"  # noqa: E731
    pairs: dict[str, list[float]] = {}
    calf = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_calf_joint")] for leg in ("FL", "FR", "RL", "RR")]
    fold = {"min": [9.0] * 4, "t": [0.0] * 4}

    def _cb(m, d):
        for i, a in enumerate(calf):
            if d.qpos[a] < fold["min"][i]:
                fold["min"][i], fold["t"][i] = float(d.qpos[a]), float(d.time)
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 and b2 and rootid[b1] == root and rootid[b2] == root and c.dist < 0:
                key = " | ".join(sorted((name(c.geom1), name(c.geom2))))
                p = pairs.setdefault(key, [0, 0.0, d.time, ""])
                p[0] += 1
                if float(c.dist) < p[1]:
                    p[1] = float(c.dist)
                    leg = key.split("_")[0]
                    p[3] = " ".join(f"{s}={d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{leg}_{s}_joint')]]:+.2f}"
                                    for s in ("hip", "thigh", "calf"))

    mujoco.set_mjcb_control(_cb)
    try:
        log = ev.rollout(model, data, rt, idx, cmd, duration)
    finally:
        mujoco.set_mjcb_control(None)
    return float(np.mean(log["vx"][-150:])), pairs, fold


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--cmds", type=float, nargs="+", default=[5.0, 6.0, 7.0])
    ap.add_argument("--coms", nargs="+", default=["+0.07,-0.07,+0.14", "+0.07,+0.07,+0.14"])
    ap.add_argument("--dts", type=float, nargs="+", default=[0.0005])
    ap.add_argument("--kg", type=float, default=10.0)
    add_actuator_args(ap)
    a = ap.parse_args()
    rt = ev.build_runtime(Path(a.policy).stem, a.policy, a.deploy_cfg, False, None, actuator_args=a)
    rt.spawn_yaw = 0.0
    for dt in a.dts:
        for com in a.coms:
            c = tuple(float(x) for x in com.split(","))
            for v in a.cmds:
                m = eb.load_scene("flat", a.kg, c, dt=dt)
                vx, pairs, fold = one(rt, m, (v, 0.0, 0.0))
                n = sum(p[0] for p in pairs.values())
                desc = "; ".join(f"{k}: {p[0]} steps, depth {-p[1] * 1000:.1f} mm, first {p[2]:.1f} s, deepest at {p[3]}"
                                 for k, p in sorted(pairs.items(), key=lambda kv: -kv[1][0]))
                print(f"SELF dt={dt:g} com={com} cmd={v:g} vx={vx:.2f} contacts={n} calf_min FL/FR/RL/RR " + "/".join(f"{q:+.2f}@{s:.1f}s" for q, s in zip(fold["min"], fold["t"])) + f" {desc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
