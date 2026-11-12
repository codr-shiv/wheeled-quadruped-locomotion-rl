"""Where the speed above rolling comes from: thigh, knee and wheel share of the stance stroke.

    python scripts/stroke_probe.py --policy <final.pt> --deploy-cfg <deploy.yaml> [--speed 7] [--kg 10]

Above the rolling ceiling (40 rad/s x 0.086 m = 3.44 m/s) the body is faster than the wheel can
roll, so in stance the wheel hub has to move rearward relative to the trunk at ``v - 3.44``. This
probe runs one straight MuJoCo rollout at the official step and, for the samples with the wheel on
the ground, splits that rearward hub speed into the part made by each leg joint (Jacobian column
times joint speed, in the trunk frame). It also reports the thigh and knee speed in stance against
their no-load speeds, the thigh sweep per stance, and the stance time. One STROKE line per run.
CPU only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift_check as dc  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
THIGH_NO_LOAD, KNEE_NO_LOAD, WHEEL_R, ROLL_MAX = 19.03, 9.52, 0.086, 3.44
LAST: dict = {}  # fall flag and self-contact count of the last probe() call


def _close(on: np.ndarray, n: int = 6) -> np.ndarray:
    """Fill contact drop-outs shorter than ``n`` samples (12 ms): a rolling wheel flickers."""
    k = np.ones(2 * n + 1)
    wide = np.convolve(on.astype(float), k, mode="same") > 0
    return np.convolve((~wide).astype(float), k, mode="same") == 0


def probe(policy: str, deploy_cfg: str, speed: float, kg: float, duration: float, settle: float) -> dict:
    import mujoco
    import eval_battery as eb
    import eval_policy_dhav1w as ev
    from _contacts import ContactProbe

    dc._init(policy, deploy_cfg)
    rt = dc._RT
    model = eb.load_scene("flat", kg, (0.0, 0.0, 0.10), dt=0.0005) if kg else eb.load_scene("flat", dt=0.0005)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    try:
        rt.policy.reset()
    except Exception:
        pass
    name2id = lambda t, n: mujoco.mj_name2id(model, t, n)  # noqa: E731
    dof = {(leg, j): model.jnt_dofadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{j}_joint")]
           for leg in LEGS for j in ("hip", "thigh", "calf", "wheel")}
    qadr = {leg: model.jnt_qposadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_thigh_joint")] for leg in LEGS}
    wheel_geom = [name2id(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ev.drv.FOOT_GEOM_NAMES]
    wheel_body = [model.geom_bodyid[g] for g in wheel_geom]
    jacp = np.zeros((3, model.nv))
    rows, last_t, n = [], [-1.0], [0]
    state = {"self": 0, "tilt": 0.0, "low": False}

    def cb(m, d):
        if d.time == last_t[0] or d.time < settle:
            return
        last_t[0] = d.time
        n[0] += 1
        if n[0] % 4:  # 500 Hz is enough for a 70-110 ms stance
            return
        rot = d.xmat[idx.base_id].reshape(3, 3)
        state["tilt"] = max(state["tilt"], float(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
        state["low"] |= bool(d.qpos[2] < 0.15)
        touching = set()
        for k in range(d.ncon):
            c = d.contact[k]
            if m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2] and c.dist < 0:
                state["self"] += 1
            for g in (c.geom1, c.geom2):
                if g in wheel_geom and c.dist < 0:
                    touching.add(wheel_geom.index(g))
        vx_body = float((rot.T @ d.qvel[:3])[0])
        for i, leg in enumerate(LEGS):
            mujoco.mj_jacBody(m, d, jacp, None, wheel_body[i])
            part = [-float((rot.T @ (jacp[:, dof[leg, j]] * d.qvel[dof[leg, j]]))[0]) for j in ("hip", "thigh", "calf")]
            rows.append((d.time, i, i in touching, vx_body, *part, d.qvel[dof[leg, "thigh"]], d.qvel[dof[leg, "calf"]],
                         d.qvel[dof[leg, "wheel"]] * WHEEL_R, d.qpos[qadr[leg]]))

    mujoco.set_mjcb_control(cb)
    try:
        ev.rollout(model, data, rt, idx, (speed, 0.0, 0.0), duration, probe=ContactProbe(model, ev.drv.FOOT_GEOM_NAMES, None))
    finally:
        mujoco.set_mjcb_control(None)
    LAST.update(fell=state["tilt"] >= np.radians(70.0) or state["low"], self=state["self"])
    a = np.asarray(rows, dtype=float)
    for i in range(4):
        m_ = a[:, 1] == i
        a[m_, 2] = _close(a[m_, 2] > 0)
    out = {"speed": float(a[:, 3].mean())}
    for tag, legs in (("front", (0, 1)), ("rear", (2, 3))):
        sel = np.isin(a[:, 1], legs)
        st = sel & (a[:, 2] > 0)
        sweeps, times = [], []
        for leg in legs:  # thigh sweep and duration of each stance
            b = a[a[:, 1] == leg]
            on = b[:, 2] > 0
            edges = np.flatnonzero(np.diff(on.astype(int)))
            for s, e in zip(edges[:-1], edges[1:]):
                if on[s + 1]:
                    sweeps.append(abs(b[e, 10] - b[s + 1, 10]))
                    times.append(b[e, 0] - b[s + 1, 0])
        out[tag] = dict(
            stance_share=float(st.sum() / max(sel.sum(), 1)),
            hub=float(a[st, 4:7].sum(1).mean()), hip=float(a[st, 4].mean()), thigh=float(a[st, 5].mean()),
            knee=float(a[st, 6].mean()), thigh_w=float(np.abs(a[st, 7]).mean()), knee_w=float(np.abs(a[st, 8]).mean()),
            roll=float(a[st, 9].mean()), sweep=float(np.median(sweeps)) if sweeps else float("nan"),
            stance_ms=1000 * float(np.median(times)) if times else float("nan"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", required=True)
    ap.add_argument("--speed", type=float, default=7.0)
    ap.add_argument("--kg", type=float, default=0.0)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--settle", type=float, default=5.0)
    a = ap.parse_args()
    r = probe(a.policy, a.deploy_cfg, a.speed, a.kg, a.time, a.settle)
    print(f"body speed {r['speed']:.2f} m/s at a {a.speed:g} m/s command, {a.kg:g} kg (needs {max(r['speed'] - ROLL_MAX, 0):.2f} m/s of hub stroke)")
    print("legs   stance  hub rearward m/s = thigh + knee + hip | wheel roll | thigh rad/s (of no-load) knee rad/s (of no-load) | thigh sweep  stance")
    for tag in ("front", "rear"):
        g = r[tag]
        print(f"{tag:5s}  {100 * g['stance_share']:4.0f}%   {g['hub']:+.2f} = {g['thigh']:+.2f} {g['knee']:+.2f} {g['hip']:+.2f} | {g['roll']:.2f} | "
              f"{g['thigh_w']:.1f} ({100 * g['thigh_w'] / THIGH_NO_LOAD:.0f}%)  {g['knee_w']:.1f} ({100 * g['knee_w'] / KNEE_NO_LOAD:.0f}%) | "
              f"{g['sweep']:.2f} rad  {g['stance_ms']:.0f} ms")
    f, b = r["front"], r["rear"]
    print(f"STROKE v {r['speed']:.2f} | hub rearward front {f['hub']:.2f} (thigh {f['thigh']:+.2f} knee {f['knee']:+.2f}) rear {b['hub']:.2f} "
          f"(thigh {b['thigh']:+.2f} knee {b['knee']:+.2f}) | thigh in stance {100 * 0.5 * (f['thigh_w'] + b['thigh_w']) / THIGH_NO_LOAD:.0f}% "
          f"knee {100 * 0.5 * (f['knee_w'] + b['knee_w']) / KNEE_NO_LOAD:.0f}% of no-load")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
