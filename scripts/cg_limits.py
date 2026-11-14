#!/usr/bin/env python
"""Centre-of-gravity stability limits for DHAV-Hy, measured in MuJoCo (CPU only).

Two experiments, both reading the whole-system CG (trunk + legs + payload) from
MuJoCo's ``subtree_com`` of the base body:

  Part A  "tilt table" (no policy): the legs are held in a fixed pose by the deploy
          PD gains, the wheels are held at zero speed, and an extra horizontal
          acceleration is added to gravity in the robot's frame and ramped up until
          the robot tips. Sideways = the centrifugal load of a steady turn
          (a = v * yaw_rate); forward/backward = braking / accelerating head-on.
          The leg pose (crouch .. tall) and the payload (mass, height, sideways
          offset) set the CG; the run records the acceleration at which the
          unloaded wheels lift and at which the tilt reaches 60 / 70 deg.
  Part B  the best policy (models/final.pt weights, exported WITHOUT the speed /
          turn clamps): straight run up to the commanded speed, then a constant
          turn command; plus head-on runs (instant full-speed start, hard stop,
          10 cm bar at speed). Each run records the CG height and sideways offset
          the policy settles at, the achieved speed / yaw rate / centripetal
          acceleration, max roll / pitch, and fell / slid / survived.

    python scripts/cg_limits.py run  [--part A|B|all] [--workers 14] [--out analysis/cg_limits]
    python scripts/cg_limits.py smoke                       # 4 quick runs, prints rows
    python scripts/cg_limits.py plot analysis/cg_limits/<stamp>

The robot model files are not touched: the payload and the obstacle bar are
added to a compiled copy in memory, as scripts/_scene_load.py already does.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WT = Path("/home/robotics/xterra_wt_skate10_probe")  # stable sim2sim copy (eval isolation rule)
G = 9.81
STEER = 60.0  # safety tilt (deg); 70 deg is the problem statement's fall
FALL = 70.0

# Part A pose family: thigh += d, calf -= 2 d (d > 0 crouches, keeps the wheel near under the hip)
POSE_D = tuple(round(-0.25 + 0.075 * i, 3) for i in range(13))  # -0.25 .. 0.65
# payload configurations: (kg, com_z above base origin, sideways shift of the payload body)
PAYLOADS_A = [(0.0, 0.10, 0.0)] + [(10.0, z, y) for z in (0.10, 0.17, 0.24, 0.32, 0.40, 0.50, 0.60)
                                   for y in (-0.23, -0.115, 0.0, 0.115, 0.23)]
PAYLOADS_B = ([(0.0, 0.10, 0.0)] + [(10.0, z, 0.0) for z in (0.10, 0.24, 0.40, 0.60)]
              + [(10.0, z, y) for z in (0.10, 0.24) for y in (-0.23, 0.23)])
VX_B = tuple(0.5 * i for i in range(13))  # 0 .. 6 m/s
WZ_B = tuple(s * 0.25 * i for i in range(1, 13) for s in (1.0, -1.0))  # +-0.25 .. +-3 rad/s


# ----------------------------------------------------------------------------- export
def export_unclamped(out_dir: Path, ax_up: float = 3.0) -> Path:
    """final.pt from models/final_weights.pt with the speed and turn clamps opened (test only)."""
    import torch
    import yaml

    spec = importlib.util.spec_from_file_location("exp_p", REPO / "scripts/export_predictor.py")
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO))
    spec.loader.exec_module(m)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import FINETUNE10 as ft

    dep = REPO / "models/deploy.yaml"
    frames = int(yaml.safe_load(dep.read_text())["history_size"])
    ckpt = torch.load(REPO / "models/final_weights.pt", map_location="cpu", weights_only=False)
    actor = m.build_actor(ckpt["actor_state_dict"], frames)
    w = m.DeployWrapper(actor, frames, vx_max=10.0, ax_up=ax_up, k_slot=ft.k_slot, e_max=ft.heading_e_max,
                        wz_cap=10.0, wz_lat_accel=1e4, wz_floor=10.0).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "final.pt"
    torch.jit.script(w).save(str(p))
    shutil.copy(dep, out_dir / "deploy.yaml")
    return p


# ----------------------------------------------------------------------------- one run
def _rpy(R):
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def run_case(case: dict) -> dict:
    """One MuJoCo run (worker process). ``case['kind']`` is 'tilt' or 'policy'."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, f"{WT}/scripts")
    os.chdir(WT)
    import mujoco
    import numpy as np
    import torch

    torch.set_num_threads(1)
    import sim2sim_mujoco_dhav1w as s2s
    from _scene_load import PAYLOAD_BODY, PAYLOAD_HALF_SIZE

    kg, cz, cy = case["payload"]
    obstacle_x = case.get("obstacle_x")

    def load(path, payload_kg=0.0, payload_com_z=0.10):
        spec = mujoco.MjSpec.from_file(path)
        if kg > 0:
            b = spec.body("base").add_body(name=PAYLOAD_BODY, pos=[0.0, float(cy), float(cz)])
            g = b.add_geom(name=f"{PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=list(PAYLOAD_HALF_SIZE), contype=0, conaffinity=0)
            g.mass = float(kg)
        if obstacle_x is not None:  # 10 cm tall bar across the path
            spec.worldbody.add_geom(name="cg_bar", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[0.05, 4.0, 0.05], pos=[float(obstacle_x), 0.0, 0.05])
        return spec.compile()

    s2s.load_model = load
    dur = float(case["dur"])
    argv = ["-m", f"{WT}/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml", "-p", case["policy"],
            "--cmd-vel", "0", "0", "0", "--duration", str(dur)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        args = s2s._build_parser().parse_args(argv)
        ctx = s2s.build_context(args)
    m, d, base = ctx.model, ctx.data, ctx.base_id
    cmd = ctx.cmd_vel  # mutated in place by the schedule below

    if case["kind"] == "tilt":  # fixed pose, wheels braked: replace the policy
        dlt, bank = float(case["pose_d"]), float(case.get("bank", 0.0))
        hold_idx, hold_q, hold_scale, hold_def = [], [], [], []
        for leg in range(4):
            dl = dlt + (bank if leg in (0, 2) else -bank)  # bank: crouch the left (inner) legs
            for k, delta in ((0, 0.0), (1, dl), (2, -2.0 * dl)):
                idx = leg * 4 + k
                j = int(ctx.action_to_joint[idx])
                hold_idx.append(idx)
                hold_q.append(int(ctx.qpos_idx[j]))
                hold_scale.append(float(ctx.per_joint_scale[j]))
                hold_def.append(float(ctx.default_joint_pos[j]))
                hold_def[-1] += delta  # desired joint angle
        hold_idx, hold_q = np.array(hold_idx), np.array(hold_q)
        hold_scale, hold_des = np.array(hold_scale), np.array(hold_def)
        base_def = np.array([float(ctx.default_joint_pos[int(ctx.action_to_joint[i])]) for i in hold_idx])
        a_goal = np.zeros(16, dtype=np.float32)
        a_goal[hold_idx] = (hold_des - base_def) / hold_scale
        fixed = torch.zeros(1, 16)

        class Hold:
            def __call__(self, obs):
                return fixed

        ctx.torch_policy, ctx.torch_policy_kind = Hold(), "jit"

    name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""  # noqa: E731
    wheels = {leg: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel") for leg in ("FL", "FR", "RL", "RR")}
    wheel_of = {b: leg for leg, b in wheels.items()}
    knees = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in ("FL", "FR", "RL", "RR")]
    robot = set()
    for b in range(m.nbody):
        r = b
        while r not in (0, base):
            r = m.body_parentid[r]
        if r == base:
            robot.add(b)
    calf_dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_calf_joint")]
                for leg in ("FL", "FR", "RL", "RR")]
    g0 = m.opt.gravity.copy()
    dec = int(ctx.decimation)  # physics steps per 50 Hz policy step
    rows = []
    st = {"n": 0, "tilt": 0.0, "fell": None, "t60": None, "knee_hit": 0}

    class Stop(Exception):
        pass

    orig = mujoco.mj_step

    def step(mm, dd):
        t = float(dd.time)
        R = dd.xmat[base].reshape(3, 3)
        roll, pitch, yaw = _rpy(R)
        # --- schedule
        acc = 0.0
        if case["kind"] == "tilt":
            acc = max(0.0, (t - 2.0) * case["rate"])
            cyw, syw = math.cos(yaw), math.sin(yaw)
            ex, ey = case["dir"]  # pseudo-acceleration direction in the robot's heading frame
            mm.opt.gravity[:] = g0 + acc * np.array([cyw * ex - syw * ey, syw * ex + cyw * ey, 0.0])
        else:
            sch = case["sched"]
            vx = sch["vx"] if t >= 0.5 else 0.0
            if sch.get("t_stop") is not None and t >= sch["t_stop"]:
                vx = 0.0
            wz = sch["wz"] if (sch.get("t_turn") is not None and t >= sch["t_turn"]) else 0.0
            cmd[0], cmd[1], cmd[2] = vx, 0.0, wz
        orig(mm, dd)
        st["n"] += 1
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        st["tilt"] = max(st["tilt"], tilt)
        if tilt >= STEER and st["t60"] is None:
            st["t60"] = t
        if st["n"] % dec == 0:  # 50 Hz log (one policy step)
            if case["kind"] == "tilt":  # blend from the default stance into the test pose over the first second
                fixed[0] = torch.from_numpy(a_goal * min(1.0, t / 1.0))
            cg = dd.subtree_com[base].copy()
            cgb = R.T @ (cg - dd.xpos[base])
            v = dd.qvel[0:3].copy()
            w = R @ dd.qvel[3:6]
            vb = R.T @ v
            on = {leg: 0 for leg in wheels}
            for c in dd.contact[: dd.ncon]:
                b1, b2 = mm.geom_bodyid[c.geom1], mm.geom_bodyid[c.geom2]
                if (b1 in robot) != (b2 in robot):
                    rb = b1 if b1 in robot else b2
                    if rb in wheel_of:
                        on[wheel_of[rb]] = 1
                    elif rb not in wheel_of:
                        st["knee_hit"] += 1
            kz = min(float(dd.xpos[k][2]) for k in knees)
            # support margins in the heading frame: CG to the wheel line in +x, -x, +y, -y
            cyw, syw = math.cos(yaw), math.sin(yaw)
            Rh = np.array([[cyw, syw], [-syw, cyw]])
            cgh = Rh @ cg[:2]
            wh = np.array([Rh @ dd.xpos[b][:2] for b in wheels.values()])
            marg = [wh[:, 0].max() - cgh[0], cgh[0] - wh[:, 0].min(), wh[:, 1].max() - cgh[1], cgh[1] - wh[:, 1].min()]
            tau = max(abs(float(dd.qfrc_actuator[i])) for i in calf_dof)
            rows.append([t, acc, float(cg[2]), float(cgb[0]), float(cgb[1]), float(np.hypot(v[0], v[1])),
                         float(vb[0]), float(vb[1]), float(w[2]), math.degrees(roll), math.degrees(pitch),
                         on["FL"], on["FR"], on["RL"], on["RR"], kz, tau, float(dd.xpos[base][2]),
                         float(dd.xpos[base][0]), float(dd.xpos[base][1])] + [float(x) for x in marg])
        if tilt >= FALL:
            st["fell"] = t
            raise Stop()

    s2s.mujoco.mj_step = step
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            s2s._rollout(**vars(ctx))
    except Stop:
        pass
    finally:
        s2s.mujoco.mj_step = orig
    L = np.asarray(rows)
    out = {k: v for k, v in case.items() if k not in ("policy", "sched")}
    out.update({f"cmd_{k}": v for k, v in case.get("sched", {}).items()})
    out["payload_kg"], out["payload_z"], out["payload_y"] = kg, cz, cy
    out.pop("payload", None)
    out["fell_t"] = st["fell"]
    out["t60"] = st["t60"]
    out["tilt_max"] = round(st["tilt"], 1)
    out["wall_s"] = round(time.time() - t0, 1)
    if len(L) < 10:
        return out
    T, A, H, CX, CY, V, VBX, VBY, WZ, RO, PI = (L[:, i] for i in range(11))
    ON = L[:, 11:15]
    out["knee_min"] = round(float(L[L[:, 0] > 0.5, 15].min()), 3)
    out["ground_hits"] = st["knee_hit"]
    if case["kind"] == "tilt":
        settle = (T > 1.5) & (T < 2.0)
        out["h_cg0"] = round(float(H[settle].mean()), 4)
        out["x_cg0"] = round(float(CX[settle].mean()), 4)
        out["y_cg0"] = round(float(CY[settle].mean()), 4)
        out["base_z0"] = round(float(L[settle, 17].mean()), 4)
        out["knee_z0"] = round(float(L[settle, 15].mean()), 4)
        out["calf_tau0"] = round(float(L[settle, 16].mean()), 2)
        out["roll0"] = round(float(RO[settle].mean()), 2)
        out["pitch0"] = round(float(PI[settle].mean()), 2)
        ex0, ey0 = case["dir"]
        mcol = 23 if ey0 < 0 else 22 if ey0 > 0 else 20 if ex0 > 0 else 21
        out["d0"] = round(float(L[settle, mcol].mean()), 4)  # CG to the tipping edge, standing
        out["a_geom"] = round(G * out["d0"] / out["h_cg0"], 3)  # rigid-body limit from the standing geometry
        # unloaded wheels: the side the pseudo-force points away from
        ex, ey = case["dir"]
        side = [11, 13] if ey < 0 else [12, 14] if ey > 0 else [11, 12] if ex < 0 else [13, 14]
        off = (ON[:, [i - 11 for i in side]].sum(1) == 0) & (T > 2.0)
        # first time both stay off for 0.1 s (5 samples)
        lift = None
        for i in range(len(off) - 5):
            if off[i:i + 5].all():
                lift = i
                break
        if lift is not None:
            pre = (T > T[lift] - 0.5) & (T <= T[lift])
            out["a_lift"] = round(float(A[lift]), 3)
            out["h_lift"] = round(float(H[pre].mean()), 4)
            out["y_lift"] = round(float(CY[pre].mean()), 4)
            out["x_lift"] = round(float(CX[pre].mean()), 4)
            out["d_lift"] = round(float(L[pre, mcol].mean()), 4)
            out["roll_lift"] = round(float(RO[pre].mean()), 2)
        if st["t60"] is not None:
            out["a_60"] = round(float(A[np.searchsorted(T, st["t60"]) - 1]), 3)
        upto = lift if lift is not None else len(T)
        out["slid"] = int(bool(np.abs(L[:upto, 18:20] - L[0, 18:20]).max() > 0.15))
        k = (T > 2.0)
        sub = np.c_[T, A, H, L[:, mcol], RO, PI][k][::5]  # 10 Hz: t, accel, CG h, margin, roll, pitch
        out["series"] = np.round(sub, 4).tolist()
        return out
    # policy run: steady window = the turn phase (or the run's last 3 s), until 0.3 s before a fall
    sch = case["sched"]
    t_end = (st["fell"] - 0.3) if st["fell"] else T[-1]
    t_beg = sch["t_turn"] + 1.0 if sch.get("t_turn") is not None else max(T[-1] - 3.0, 0.5)
    if sch.get("t_stop") is not None:
        t_beg = sch["t_stop"] - 1.5
    wdw = (T >= min(t_beg, t_end - 0.5)) & (T <= t_end)
    if wdw.sum() < 5:
        wdw = T <= t_end
    a_c = V * WZ
    out["h_cg"] = round(float(H[wdw].mean()), 4)
    out["h_cg_min"] = round(float(H[wdw].min()), 4)
    out["x_cg"] = round(float(CX[wdw].mean()), 4)
    out["y_cg"] = round(float(CY[wdw].mean()), 4)
    out["v"] = round(float(V[wdw].mean()), 3)
    out["wz"] = round(float(WZ[wdw].mean()), 3)
    out["a_c"] = round(float(a_c[wdw].mean()), 3)
    out["a_c_max"] = round(float(np.abs(a_c[wdw]).max()), 3)
    out["roll_max"] = round(float(np.abs(RO).max()), 1)
    out["pitch_max"] = round(float(np.abs(PI).max()), 1)
    out["roll_mean"] = round(float(RO[wdw].mean()), 2)
    beta = np.degrees(np.arctan2(np.abs(VBY), np.maximum(np.abs(VBX), 1e-3)))
    fast = V > 0.7
    out["sideslip_max"] = round(float(beta[fast].max()), 1) if fast.any() else 0.0
    # stability ratio: centripetal moment over restoring moment about the outer wheel line (>1 tips)
    mo = np.where(WZ > 0, L[:, 23], L[:, 22])
    sr = np.abs(a_c) * H / (G * np.maximum(mo, 1e-3))
    out["d_out"] = round(float(mo[wdw].mean()), 4)
    out["sr_mean"] = round(float(sr[wdw].mean()), 3)
    out["sr_max"] = round(float(np.convolve(sr, np.ones(10) / 10, "same")[wdw].max()), 3)
    out["lift_frac"] = round(float(((ON[:, 0] + ON[:, 2] == 0) | (ON[:, 1] + ON[:, 3] == 0))[wdw].mean()), 3)
    # longitudinal deceleration peak (hard stop / bar)
    if len(T) > 3:
        ax = np.gradient(VBX, T)
        out["ax_min"] = round(float(np.convolve(ax, np.ones(5) / 5, "same").min()), 2)
    out["outcome"] = ("fell" if st["fell"] else "tilt60" if st["t60"] else
                      "slid" if out["sideslip_max"] > 35.0 else "ok")
    # 10 Hz: t, speed, yaw rate, centripetal accel, CG h, outer margin, stability ratio, roll, pitch, CG y (body)
    sub = np.c_[T, V, WZ, a_c, H, mo, sr, RO, PI, CY][::5]
    out["series"] = np.round(sub, 4).tolist()
    return out


# ----------------------------------------------------------------------------- grids
def cases_a(policy: str) -> list[dict]:
    """Legs held by the deploy PD gains (the policy's own stiffness), wheels braked."""
    base = {"part": "A", "kind": "tilt", "rate": 0.25, "dur": 2.0 + 14.0 / 0.25, "policy": policy}
    out = []
    for d in POSE_D:
        for p in PAYLOADS_A:
            out.append({**base, "test": "lateral", "pose_d": d, "payload": p, "dir": (0.0, -1.0)})
            if p[2] == 0.0:
                for test, dr in (("brake", (1.0, 0.0)), ("accel", (-1.0, 0.0))):
                    out.append({**base, "test": test, "pose_d": d, "payload": p, "dir": dr})
    for d in (0.0, 0.15, 0.30, 0.45):
        for p in ((0.0, 0.10, 0.0), (10.0, 0.24, 0.0), (10.0, 0.40, 0.0)):
            for bank in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14):
                out.append({**base, "test": "lateral_bank", "pose_d": d, "bank": bank, "payload": p,
                            "dir": (0.0, -1.0)})
    return out




def cases_b(policy: str, dash_policy: str) -> list[dict]:
    out = []
    for p in PAYLOADS_B:
        for vx in VX_B:
            t_turn = 0.5 + vx / 3.0 + 2.0
            for wz in (0.0,) + WZ_B:
                if vx == 0.0 and wz == 0.0:
                    continue
                out.append({"part": "B", "kind": "policy", "test": "turn", "payload": p, "policy": policy,
                            "dur": t_turn + 6.0, "sched": {"vx": vx, "wz": wz, "t_turn": t_turn}})
        for vx in VX_B[2:]:
            t_run = 0.5 + vx / 3.0 + 2.5
            out.append({"part": "B", "kind": "policy", "test": "brake", "payload": p, "policy": policy,
                        "dur": t_run + 4.0, "sched": {"vx": vx, "wz": 0.0, "t_stop": t_run}})
            out.append({"part": "B", "kind": "policy", "test": "bar", "payload": p, "policy": policy,
                        "obstacle_x": vx * vx / 6.0 + 1.5 * vx + 1.0,
                        "dur": 0.5 + vx / 3.0 + 6.0, "sched": {"vx": vx, "wz": 0.0}})
        out.append({"part": "B", "kind": "policy", "test": "dash", "payload": p, "policy": dash_policy,
                    "dur": 8.0, "sched": {"vx": 10.0, "wz": 0.0}})
    return out


def _safe(case):
    try:
        return run_case(case)
    except Exception as e:  # noqa: BLE001  one bad run must not kill the sweep
        return {"part": case["part"], "test": case["test"], "error": repr(e)[:300],
                **{k: v for k, v in case.items() if k in ("pose_d", "payload", "sched")}}


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in r.items()})


def _plotter():
    spec = importlib.util.spec_from_file_location("cgp", REPO / "scripts/cg_limits_plot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sweep(cases: list[dict], workers: int, path: Path, writer=None, live_every: int = 80) -> list[dict]:
    """Run the cases; CSV + 10 Hz series as they arrive; live TensorBoard scalars and figures."""
    rows, t0 = [], time.time()
    part = path.stem[-1]
    ser = (path.parent / f"series_{part}.jsonl").open("a")
    plot = _plotter() if writer is not None else None
    fails = 0
    with Pool(workers, maxtasksperchild=8) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, cases), 1):
            series = r.pop("series", None)
            rows.append(r)
            if series is not None:
                ser.write(json.dumps({**r, "series": series}) + "\n")
            fails += int(r.get("outcome") in ("fell", "tilt60") or (r.get("kind") == "tilt" and r.get("a_lift") is None))
            if writer is not None:
                writer.add_scalar(f"progress/{part}_runs_done", i, i)
                if r.get("test") == "lateral" and r.get("a_lift") is not None and r.get("h_lift"):
                    # live curve: tipping accel vs CG height (x axis = CG height in mm)
                    writer.add_scalar(f"A_tip_accel_vs_cg_height_mm/payload_y_{r['payload_y']:+.3f}",
                                      r["a_lift"], int(round(r["h_lift"] * 1000)))
                if r.get("test") == "lateral_bank" and r.get("a_lift") is not None and r.get("roll0") is not None:
                    writer.add_scalar(f"A_tip_accel_vs_bank_cdeg/{r['payload_kg']:.0f}kg_z{r['payload_z']:.2f}_pose{r['pose_d']:+.2f}",
                                      r["a_lift"], int(round(-r["roll0"] * 10)))
                if r.get("test") == "turn" and r.get("outcome") in ("fell", "tilt60") and r.get("a_c") is not None:
                    writer.add_scalar(f"B_tip_cg_height_mm_vs_accel_cmps2/{r['payload_kg']:.0f}kg_z{r['payload_z']:.2f}_y{r['payload_y']:+.2f}",
                                      r["h_cg"] * 1000, int(round(abs(r["a_c"]) * 100)))
            if i % 10 == 0 or i == len(cases):
                ser.flush()
                write_csv(path, rows)
                print(f"[cg] {path.name}: {i}/{len(cases)}  {time.time() - t0:.0f}s", flush=True)
            if writer is not None and (i % live_every == 0 or i == len(cases)):
                writer.add_scalar(f"progress/{part}_failures", fails, i)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        plot.main(path.parent, writer=writer, step=i if part == "A" else 100000 + i)
                except Exception as e:  # noqa: BLE001  live plots must never stop the sweep
                    print(f"[cg] live plot failed: {e!r}", flush=True)
                writer.flush()
    ser.close()
    return rows


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "smoke", "plot"))
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--part", default="all", choices=("A", "B", "all"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, default=REPO / "analysis/cg_limits")
    ap.add_argument("--no-tb", action="store_true", help="no live TensorBoard output")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    if a.mode == "plot":
        spec = importlib.util.spec_from_file_location("cgp", REPO / "scripts/cg_limits_plot.py")
        return _plotter().main(a.path)
    out = a.out / time.strftime("%Y-%m-%d_%H-%M-%S") if a.mode == "run" else a.out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    pol = str(export_unclamped(out / "policy"))
    dash = str(export_unclamped(out / "policy_dash", ax_up=1000.0))
    if a.mode == "smoke":
        cs = [c for c in cases_a(pol) if c["pose_d"] == 0.0 and c["payload"] == (10.0, 0.24, 0.0)
              and c["test"] in ("lateral", "brake")]
        cs += [c for c in cases_a(pol) if c["test"] == "lateral_bank" and c["pose_d"] == 0.0
               and c["payload"] == (10.0, 0.24, 0.0) and c["bank"] == 0.2]
        cb = cases_b(pol, dash)
        cs += [c for c in cb if c["payload"] == (10.0, 0.10, 0.0) and c["test"] == "turn"
               and c["sched"]["vx"] == 4.0 and c["sched"]["wz"] in (1.0, 3.0)]
        cs += [c for c in cb if c["payload"] == (10.0, 0.10, 0.0) and c["test"] == "bar" and c["sched"]["vx"] == 4.0]
        rows = sweep(cs, min(a.workers, len(cs)), out / "smokeS.csv")
        for r in rows:
            print(json.dumps(r))
        return 0
    writer = None
    if not a.no_tb:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tb"))
    if a.part in ("A", "all"):
        sweep(cases_a(pol), a.workers, out / "partA.csv", writer)
    if a.part in ("B", "all"):
        sweep(cases_b(pol, dash), a.workers, out / "partB.csv", writer)
    if writer is not None:
        writer.close()
    print(f"[cg] done: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
