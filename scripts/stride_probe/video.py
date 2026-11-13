#!/usr/bin/env python3
"""Phase 0 video: render the hand-coded stride-roll (StrideCPG) on flat ground.

    python scripts/stride_probe/video.py --contract <model_N.pt or final.pt> \
        [--deploy deploy.yaml] [--dt 0.0005] [--out DIR] [--params '{"freq": 3.5, ...}']

Default parameters are Phase 0's best no-fall setting (3.03 m/s). Writes three
files to ``--out``:

* ``stride_realtime.mp4``: the whole 16 s rollout at real speed. It rolls up for
  6 s with the legs still, fades the stride in over 1 s, then strides for 9 s.
* ``stride_slowmo.mp4``: 4x slow motion of 2 s of striding, so a 3.5 Hz stride is visible.
* ``rolling_realtime.mp4``: the same controller with amplitude 0 (pure rolling),
  for comparison.

Side-view chase camera. It records states during the rollout and renders them
afterwards, so the physics is the same as in the sweep.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

BEST = {"freq": 3.5, "amp": 0.7, "omega_stance": 45.0, "duty": 0.5, "knee_lift": 0.6}
from sweep import DURATION, T_ROLL   # same timing as the sweep (6 s roll-up)


def _rollout(ev, rt, load_scene, params, dt, rec_hz):
    import mujoco
    from stride_cpg_policy import StrideCPG
    cpg = StrideCPG(rt.default_joint_pos.tolist(), [float(s) for s in rt.per_joint_scale],
                    **{"t_roll": T_ROLL, **params})
    cpg.reset()
    rt.policy, rt.kind = cpg, "jit"
    model = load_scene("flat", dt=dt)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    states, nxt = [], [0.0]

    def cb(m, d):
        if d.time + 1e-9 >= nxt[0]:
            states.append((d.time, d.qpos.copy(), d.qvel.copy()))
            nxt[0] += 1.0 / rec_hz

    mujoco.set_mjcb_control(cb)
    try:
        log = ev.rollout(model, data, rt, idx, (params.get("v_roll", 3.0), 0.0, 0.0), DURATION)
    finally:
        mujoco.set_mjcb_control(None)
    return model, idx, states, log


def _render(model, idx, states, path, fps, t0=0.0, t1=DURATION, w=960, h=540):
    import imageio
    import mujoco
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, h)
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, width=w, height=h)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 2.2, 90.0, -12.0   # side view (+x runs left to right)
    frames = []
    for t, q, qd in states:
        if not (t0 <= t <= t1):
            continue
        data.qpos[:], data.qvel[:] = q, qd
        mujoco.mj_forward(model, data)
        cam.lookat[:] = data.xpos[idx.base_id]
        cam.lookat[2] = 0.3
        r.update_scene(data, camera=cam)
        frames.append(r.render().copy())
    r.close()
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=8)
    print(f"[video] {path}  ({len(frames)} frames, {len(frames) / fps:.1f} s)")


def _speed(log, t_from=T_ROLL + 1.0):
    t, vx = np.asarray(log["t"]), np.asarray(log["vx"])
    seg = vx[t >= t_from]
    return float(seg.mean()) if seg.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--deploy", default=None)
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--params", default=None, help="JSON dict overriding the best setting")
    ap.add_argument("--best-json", default=None, help="take the parameters from a sweep's best.json")
    ap.add_argument("--out", default="analysis/stride_probe/video")
    a = ap.parse_args()

    import eval_policy_dhav1w as ev
    from _actuator import add_actuator_args
    from eval_battery import load_scene
    p = argparse.ArgumentParser()
    add_actuator_args(p)
    rt = ev.build_runtime("stride_video", a.contract, a.deploy, False, None, actuator_args=p.parse_args([]))
    rt.spawn_yaw = 0.0
    base = BEST
    if a.best_json:
        b = json.load(open(a.best_json))
        if not b.get("best"):
            print("[video] best.json has no valid setting; rendering the old best instead")
        else:
            base = b["best"][0]["params"]
    params = {**base, **(json.loads(a.params) if a.params else {})}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, idx, states, log = _rollout(ev, rt, load_scene, params, a.dt, rec_hz=100.0)
    print(f"[video] stride {params}: mean vx after the fade-in {_speed(log):.2f} m/s")
    _render(model, idx, states[::4], out / "stride_realtime.mp4", fps=25)
    _render(model, idx, states, out / "stride_slowmo.mp4", fps=25, t0=T_ROLL + 3.0, t1=T_ROLL + 5.0)

    model, idx, states, log = _rollout(ev, rt, load_scene, {**params, "amp": 0.0, "knee_lift": 0.0}, a.dt, rec_hz=25.0)
    print(f"[video] rolling control (amp 0, omega {params['omega_stance']:g}): mean vx after the fade-in {_speed(log):.2f} m/s")
    _render(model, idx, states, out / "rolling_realtime.mp4", fps=25)
    return 0


if __name__ == "__main__":
    sys.exit(main())
