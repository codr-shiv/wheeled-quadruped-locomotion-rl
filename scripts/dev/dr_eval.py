#!/usr/bin/env python3
"""dev: problem-statement domain-randomisation sweep for a submission final.pt.

Runs xTerra's MuJoCo driver (scripts/dev/sim2sim_mujoco_dhav1w.py, same physics,
actuator model and observation pipeline as the official evaluator) once per
scenario, adding what the driver lacks:

  * fall check: |pitch| or |roll| >= 70 deg ends the run (the PS hardware rule)
  * ground friction override (all geoms; the wheels carry priority=1, so their
    sliding friction is the contact friction)
  * payload placed so the WHOLE-ROBOT COM moves by an exact (dx, dy, dz) from
    the unloaded robot's COM (PS: +-7 cm x/y, +14 cm z)
  * PD gain scaling (mechanical spread between robots)

  python scripts/dev/dr_eval.py --policy submission/final.pt --plan plan.json \
      --out results.jsonl --workers 16

plan.json: list of {"name", "group", "vx", "duration", optional "scene",
"payload_kg", "com_shift" [dx,dy,dz], "friction", "push" {"force","dir","t"},
"gyro_noise", "gyro_bias", "kp_scale", "wz", "vy", "cmd_accel", "seed"}.
Each line of the output is one scenario with speed, 100 m time, fall, tilt.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLAT = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
FALL_DEG = 70.0


class Fell(Exception):
    pass


def run_one(sc: dict, policy: str) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "scripts/dev"))
    import mujoco
    import numpy as np
    import sim2sim_mujoco_dhav1w as s2s

    scene = sc.get("scene") or str(FLAT)
    vx, vy, wz = float(sc.get("vx", 0.0)), float(sc.get("vy", 0.0)), float(sc.get("wz", 0.0))
    dur = float(sc.get("duration", 20.0))
    argv = ["-m", scene, "-p", policy, "--cmd-vel", str(vx), str(vy), str(wz),
            "--duration", str(dur)]
    if sc.get("cmd_accel"):
        argv += ["--cmd-accel", str(sc["cmd_accel"])]
    pk = float(sc.get("payload_kg", 0.0))
    shift = sc.get("com_shift") if pk > 0 else None
    if pk > 0:
        # evaluator default placement (10 cm above the base origin); moved below
        # when a whole-robot COM shift is requested
        argv += ["--payload-kg", str(pk), "--payload-com-z", "0.10"]
    push = sc.get("push")
    if push:
        argv += ["--push-force-n", str(push["force"]), "--push-dir", *map(str, push["dir"]),
                 "--push-start-s", str(push["t"]), "--push-dur-s", str(push.get("dur", 0.1))]
    if sc.get("gyro_noise"):
        argv += ["--gyro-noise", str(sc["gyro_noise"]), "--noise-seed", str(sc.get("seed", 0))]
    if sc.get("gyro_bias"):
        argv += ["--gyro-bias", *map(str, sc["gyro_bias"])]
    if sc.get("heading_hold"):
        argv += ["--heading-hold", str(sc["heading_hold"])]
    if sc.get("spawn_z") is not None:
        argv += ["--spawn-z", str(sc["spawn_z"])]

    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        args = s2s._build_parser().parse_args(argv)
        ctx = s2s.build_context(args)
    model, data, base_id = ctx.model, ctx.data, ctx.base_id

    if sc.get("friction") is not None:
        model.geom_friction[:, 0] = float(sc["friction"])
    if sc.get("kp_scale"):
        ctx.kp_arr[:] = ctx.kp_arr * float(sc["kp_scale"])
        ctx.kd_arr[:] = ctx.kd_arr * float(sc["kp_scale"])

    # Whole-robot COM vs the unloaded robot, at the spawn pose. With a shift
    # requested, move the payload body so the loaded COM sits exactly at
    # (unloaded COM + shift).
    com_meas = None
    if pk > 0:
        pb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")

        def _coms():
            mujoco.mj_forward(model, data)
            R = data.xmat[base_id].reshape(3, 3)
            M = float(model.body_subtreemass[base_id])
            c_l = R.T @ (data.subtree_com[base_id] - data.xpos[base_id])
            p = R.T @ (data.xipos[pb] - data.xpos[base_id])
            c_r = (M * c_l - pk * p) / (M - pk)
            return M, c_l, c_r, p
        M, c_l, c_r, p = _coms()
        if shift is not None:
            p_new = c_r + np.asarray(shift, float) * M / pk
            model.body_pos[pb] += p_new - p
            M, c_l, c_r, p = _coms()
        com_meas = (c_l - c_r).tolist()
        payload_pos = p.tolist()
    sim_dt = model.opt.timestep
    rec = {"t": [], "x": [], "y": [], "z": [], "vfwd": []}
    st = {"max_tilt": 0.0, "fell_t": None, "t100": None, "min_z": 9.0}
    orig_step = mujoco.mj_step
    n = [0]

    def step(m, d):
        orig_step(m, d)
        n[0] += 1
        R = d.xmat[base_id].reshape(3, 3)
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        tilt = max(abs(roll), abs(pitch))
        st["max_tilt"] = max(st["max_tilt"], tilt)
        p = d.xpos[base_id]
        st["min_z"] = min(st["min_z"], float(p[2])) if d.time > 1.0 else st["min_z"]
        if st["t100"] is None and p[0] >= 100.0:
            st["t100"] = float(d.time)
        if n[0] % 10 == 0:  # 20 Hz log
            rec["t"].append(float(d.time)); rec["x"].append(float(p[0]))
            rec["y"].append(float(p[1])); rec["z"].append(float(p[2]))
        if tilt >= FALL_DEG:
            st["fell_t"] = float(d.time)
            raise Fell()

    s2s.mujoco.mj_step = step
    t0 = time.time()
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            s2s._rollout(**vars(ctx))
    except Fell:
        pass
    except Exception:
        err = traceback.format_exc()[-1500:]
    finally:
        s2s.mujoco.mj_step = orig_step

    t = np.asarray(rec["t"]); x = np.asarray(rec["x"]); y = np.asarray(rec["y"])
    out = dict(sc)
    out.update(fell=st["fell_t"] is not None, fell_t=st["fell_t"], max_tilt=round(st["max_tilt"], 1),
               t100=st["t100"], min_z=round(st["min_z"], 3), wall=round(time.time() - t0, 1),
               com_shift_meas=[round(v, 4) for v in com_meas] if com_meas else None,
               payload_pos=[round(v, 4) for v in payload_pos] if pk > 0 else None, err=err)
    if len(t) > 5:
        t_end = t[-1]
        ss0 = float(sc.get("ss_from", max(2.5, t_end - 6.0)))
        msk = t >= ss0
        if msk.sum() > 5:
            tt, xx, yy = t[msk], x[msk], y[msk]
            out["v_ss"] = round(float((xx[-1] - xx[0]) / (tt[-1] - tt[0])), 3)
            # lateral drift per 10 m of forward travel over the steady window
            seg = np.hypot(np.diff(xx), np.diff(yy))
            out["v_ground"] = round(float(seg.sum() / (tt[-1] - tt[0])), 3)
            out["drift_per10m"] = round(float(abs(yy[-1] - yy[0]) / max(abs(xx[-1] - xx[0]), 1e-6) * 10), 3)
            # best 2 s window speed
            w = int(2.0 / 0.05)
            if len(xx) > w:
                out["v_peak2s"] = round(float(np.max((xx[w:] - xx[:-w]) / (tt[w:] - tt[:-w]))), 3)
        out["dist"] = round(float(x[-1]), 2)
        out["t_end"] = round(float(t_end), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    done = set()
    outp = Path(a.out)
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                done.add(json.loads(line)["name"])
            except Exception:
                pass
    todo = [s for s in plan if s["name"] not in done]
    print(f"[dr] {len(todo)} scenarios ({len(done)} already done)", flush=True)
    policy = str(Path(a.policy).resolve())
    with cf.ProcessPoolExecutor(a.workers) as ex, open(outp, "a") as f:
        futs = {ex.submit(run_one, s, policy): s for s in todo}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            s = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = dict(s, err=repr(e))
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"[dr] {i}/{len(todo)} {r['name']}: v_ss={r.get('v_ss')} fell={r.get('fell')} "
                  f"tilt={r.get('max_tilt')} err={'Y' if r.get('err') else ''}", flush=True)


if __name__ == "__main__":
    main()
