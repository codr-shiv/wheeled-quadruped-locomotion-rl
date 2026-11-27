#!/usr/bin/env python
"""Rolling limit and rolling-drag calibration (IMPLEMENTATION_GUIDE WP2; CURRICULUM_PLAN 6.4, 16; RR 0.3).

Two physics, same robot, same control law, legs held at the default stance by the PD law (measured leg
curve) and, by default (``--legs locked``), pinned there by joint limits of +-1 mrad: the robot's own PD gains
let the body squat ~17 cm and pitch ~20 deg under the wheel-torque reaction, and in the training physics that
oscillates and falls, which measures leg dynamics, not rolling. Wheels are commanded at their limit (velocity
target = the wheel no-load speed, linear DC motor law), ramped from rest at the deploy wrapper's DEPLOY_ACC
(an instant full-torque start flips the locked robot onto its nose):

* **reference** -- the evaluator's physics: ``dhav1w.xml`` exactly as shipped (wheel condim 6, friction
  0.8 / 0.02 / 0.01, i.e. rolling friction 0.01 m; RK4, 0.5 ms, impratio 100) on a flat plane;
* **training** -- the training model as mjlab compiles it (``env_cfg.make_robot_cfg``: condim 3, friction
  0.6, evaluator conaffinity and wheel solimp; dt 5 ms, decimation 4, the env's solver options) plus the
  rolling drag ``c * F_n`` of ``mdp/domain_randomization.rolling_drag_force`` (the function the training
  event calls), updated once per control step as in training.

Both run in MuJoCo C on the CPU (mujoco_warp implements the same model; ``--warp-check`` is left to the
training PC's smoke run). For each payload (0 kg and ``--payload-kg``, carried on the trunk's top surface,
``--payload-com-z`` above it) it records the sustained top speed (mean forward speed over the last
``--avg-s`` seconds of the drive) and the coast-down curve (wheel torque 0 from top speed). It then searches
``c`` (bisection on the mean top-speed error, starting bracket around 0.116) until the training top speeds
match the reference within ``--tol`` m/s at both payloads, and reports the coast-down RMSE (and, for
information, ``c_coast_only``: the c that would match the coast-down alone; ``within_tolerance`` is False
when one c cannot do both). Finally a kerb
A/B: both physics drive at 2 m/s into a 10 cm kerb (legs locked) -- pass, fall or stall, and the peak pitch
rate. The kerb result is reported, never tuned on.

Writes ``calibration/rolling.json``::

    {c, v_roll_0kg, v_roll_10kg, v_roll, coast_down_rmse, kerb_reference, kerb_training, date, git_commit,
     ...details}

``v_roll_*`` are the REFERENCE (evaluator) top speeds: the rolling limit is a property of the evaluator.
``curriculum_cfg.py`` reads ``v_roll`` and ``c`` from this file (never retyped).

Usage::

    OMP_NUM_THREADS=1 python scripts/calibrate_rolling.py                 # full search -> calibration/rolling.json
    OMP_NUM_THREADS=1 python scripts/calibrate_rolling.py --quick --out /tmp/rolling_quick.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_PKG = "xterra_loco.mjlab.tasks.velocity.config.dhav1w"


def _bare_dhav1w() -> None:
    """Import the dhav1w config modules without running the package ``__init__`` (which registers the task and
    builds the full training env, rewards included): this script needs only the robot and the drag law."""
    if _PKG not in sys.modules:
        mod = types.ModuleType(_PKG)
        mod.__path__ = [str(REPO / "xterra_loco/mjlab/tasks/velocity/config/dhav1w")]
        mod.__package__ = _PKG
        sys.modules[_PKG] = mod


_bare_dhav1w()

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.measured_actuator import measured_torque_limit_np  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
DHAV1W_XML = Path(dc.__file__).resolve().parent / "xmls" / "dhav1w.xml"
KERB_HEIGHT = 0.10          # CP 6.4 / guide WP2: "a 10 cm kerb"
KERB_SPEED = 2.0            # "at 2 m/s"
KERB_DEPTH = 0.3            # kerb width along travel (= kerb_terrain.KerbRingsTerrainCfg.width)
KERB_X = 3.0                # m ahead of the start: room to reach 2 m/s
PAYLOAD_KG = 10.0           # CP 6.4: "at 0 kg and 10 kg"
SPEED_HOLD_GAIN = 2.0       # harness only: the wheel PD alone settles ~15 % under its target speed


# =========================================================================== control law (both physics)
@dataclass
class Joints:
    names: list[str]
    qadr: np.ndarray
    dadr: np.ndarray
    act: list[int]            # actuator id driving each joint (-1 none)
    gear: np.ndarray
    is_wheel: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    sat: np.ndarray
    v_nl: np.ndarray
    effort: np.ndarray
    q0: np.ndarray
    extra_act: list[int] = field(default_factory=list)


def resolve_joints(m: mujoco.MjModel) -> Joints:
    """The 16 actuated joints (any name prefix, e.g. mjlab's ``robot/``), their actuator and the training gains
    and limits from ``dhav1w_constants`` (one law for both physics)."""
    names, qadr, dadr, act, gear, wheel = [], [], [], [], [], []
    kp, kd, sat, vnl, eff, q0 = [], [], [], [], [], []
    init = dc.INIT_STATE.joint_pos
    used = set()
    for leg in LEGS:
        for part in ("hip", "thigh", "calf", "wheel"):
            jn = f"{leg}_{part}_joint"
            jid = next(j for j in range(m.njnt) if m.joint(j).name.split("/")[-1] == jn)
            names.append(jn)
            qadr.append(m.jnt_qposadr[jid])
            dadr.append(m.jnt_dofadr[jid])
            a = [i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                 and m.actuator_trnid[i, 0] == jid]
            act.append(a[0] if a else -1)
            used.update(a[1:])
            gear.append(m.actuator_gear[a[0], 0] if a else 1.0)
            w = part == "wheel"
            wheel.append(w)
            if w:
                kp.append(0.0), kd.append(dc.WHEEL_DAMPING), sat.append(dc.WHEEL_SATURATION_EFFORT)
                vnl.append(dc.WHEEL_NO_LOAD_SPEED), eff.append(dc.EFFORT_WHEEL), q0.append(0.0)
            elif part == "calf":
                kp.append(dc.STIFFNESS_KNEE), kd.append(dc.DAMPING_KNEE), sat.append(dc.EFFORT_KNEE)
                vnl.append(dc.KNEE_NO_LOAD_SPEED), eff.append(dc.EFFORT_KNEE), q0.append(init[jn])
            else:
                kp.append(dc.STIFFNESS_HIP), kd.append(dc.DAMPING_HIP), sat.append(dc.EFFORT_HIP)
                vnl.append(dc.HIP_NO_LOAD_SPEED), eff.append(dc.EFFORT_HIP), q0.append(init[jn])
    f = lambda x: np.asarray(x, dtype=float)  # noqa: E731
    return Joints(names, np.asarray(qadr), np.asarray(dadr), act, f(gear), np.asarray(wheel), f(kp), f(kd), f(sat),
                  f(vnl), f(eff), f(q0), extra_act=sorted(used))


def dc_clip(tau, sat, v_nl, effort, vel):
    """mjlab ``dc_motor_clip`` (linear DC law), numpy."""
    v_corner = v_nl * (1.0 + effort / sat)
    vc = np.clip(vel, -v_corner, v_corner)
    hi = np.minimum(sat * (1.0 - vc / v_nl), effort)
    lo = np.maximum(sat * (-1.0 - vc / v_nl), -effort)
    return np.clip(tau, lo, hi)


def control(m, d, J: Joints, wheel_target: float | None) -> None:
    """Legs: PD to the stance under the measured curve; wheels: velocity PD to ``wheel_target`` under the DC law,
    or zero torque (``None``, coast)."""
    q = d.qpos[J.qadr]
    dq = d.qvel[J.dadr]
    tau = J.kp * (J.q0 - q) - J.kd * dq
    if wheel_target is not None:
        tau = np.where(J.is_wheel, J.kd * (wheel_target - dq), tau)
    legs = ~J.is_wheel
    lim = measured_torque_limit_np(np.abs(dq[legs]), J.sat[legs], J.v_nl[legs])
    tau[legs] = np.clip(tau[legs], -lim, lim)
    tau[J.is_wheel] = dc_clip(tau[J.is_wheel], J.sat[J.is_wheel], J.v_nl[J.is_wheel], J.effort[J.is_wheel],
                              dq[J.is_wheel])
    if wheel_target is None:
        tau[J.is_wheel] = 0.0
    for i, a in enumerate(J.act):
        if a >= 0:
            d.ctrl[a] = tau[i] / J.gear[i]
    for a in J.extra_act:
        d.ctrl[a] = 0.0


# =========================================================================== models
def _add_floor_and_kerb(body, kerb: bool) -> None:
    if kerb:
        h = KERB_HEIGHT
        body.add_geom(name="kerb", type=mujoco.mjtGeom.mjGEOM_BOX, size=[KERB_DEPTH / 2.0, 3.0, (h + 1.0) / 2.0],
                      pos=[KERB_X + KERB_DEPTH / 2.0, 0.0, h - (h + 1.0) / 2.0], contype=1, conaffinity=1)


def set_payload(m: mujoco.MjModel, kg: float, com_z: float) -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import PAYLOAD_BODY

    pid = next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == PAYLOAD_BODY)
    hx, hy, hz = C.PAYLOAD_BOX_HALF
    m.body_mass[pid] = kg
    m.body_ipos[pid] = [0.0, 0.0, com_z]
    m.body_inertia[pid] = [kg / 3.0 * (hy * hy + hz * hz), kg / 3.0 * (hx * hx + hz * hz), kg / 3.0 * (hx * hx + hy * hy)]


def reference_model(kg: float, com_z: float, kerb: bool = False) -> mujoco.MjModel:
    """The evaluator's physics: dhav1w.xml untouched (its option block too), a plane, the payload body."""
    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import add_payload_body

    spec = mujoco.MjSpec.from_file(str(DHAV1W_XML))
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1,
                            conaffinity=1)
    _add_floor_and_kerb(spec.worldbody, kerb)
    add_payload_body(spec)
    m = spec.compile()
    set_payload(m, kg, com_z)
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    return m


def training_model(kg: float, com_z: float, kerb: bool = False) -> mujoco.MjModel:
    """The training model as mjlab compiles it (robot entity + plane terrain + the env's solver options)."""
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainEntityCfg

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import dhav1w_env_cfg, make_robot_cfg

    env_cfg = dhav1w_env_cfg(play=True, env_only=True)
    scfg = SceneCfg(num_envs=1, terrain=TerrainEntityCfg(terrain_type="plane"),
                    entities={"robot": make_robot_cfg(play=True)})
    scene = Scene(scfg, device="cpu")
    _add_floor_and_kerb(scene.spec.body("terrain"), kerb)
    m = scene.compile()
    env_cfg.sim.mujoco.apply(m)
    set_payload(m, kg, com_z)
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    return m


# =========================================================================== drag (training only)
class Drag:
    """``c F_n`` against each grounded wheel's rolling direction, from MuJoCo C contacts, through the training
    event's own ``rolling_drag_force``."""

    def __init__(self, m: mujoco.MjModel):
        import torch

        from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import rolling_drag_force

        self.torch, self.f = torch, rolling_drag_force
        self.wb = [next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == f"{leg}_wheel") for leg in LEGS]
        self.wg = [next(g for g in range(m.ngeom) if m.geom(g).name.split("/")[-1] == f"{leg}_wheel_collision")
                   for leg in LEGS]
        self.robot_bodies = {b for b in range(m.nbody) if b != 0 and m.body_rootid[b] == m.body_rootid[self.wb[0]]}

    def compute(self, m, d, c: float) -> np.ndarray:
        fn = np.zeros(4)
        nup = np.zeros((4, 3))
        best = np.zeros(4)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            for w, g in enumerate(self.wg):
                if con.geom1 == g or con.geom2 == g:
                    other = con.geom2 if con.geom1 == g else con.geom1
                    if m.geom_bodyid[other] in self.robot_bodies:
                        continue
                    mujoco.mj_contactForce(m, d, i, f6)
                    n = np.array(con.frame[:3])          # from geom1 to geom2
                    n = -n if con.geom1 == g else n      # away from the ground, toward the wheel
                    fn[w] += abs(f6[0])
                    if abs(f6[0]) > best[w]:
                        best[w], nup[w] = abs(f6[0]), n
        axle = np.stack([d.xmat[b].reshape(3, 3)[:, 1] for b in self.wb])
        v6 = np.zeros(6)
        omega = np.zeros(4)
        for k, b in enumerate(self.wb):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            omega[k] = float(np.dot(v6[:3], axle[k]))
        T = self.torch.as_tensor
        F = self.f(T(fn), T(nup), T(axle), T(omega), float(c), C.WHEEL_RADIUS).numpy()
        F[fn <= 0.0] = 0.0
        return F

    def apply(self, d, F) -> None:
        for k, b in enumerate(self.wb):
            d.xfrc_applied[b, :3] = F[k]


# =========================================================================== runs
def _init(m, d, J: Joints) -> int:
    base = next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == "base")
    jnt = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    a = m.jnt_qposadr[jnt]
    mujoco.mj_resetData(m, d)
    d.qpos[a:a + 3] = [0.0, 0.0, C.STANCE_BASE_HEIGHT + 0.005]
    d.qpos[a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[J.qadr] = J.q0
    mujoco.mj_forward(m, d)
    return base


def _tilt(d, base) -> float:
    R = d.xmat[base].reshape(3, 3)
    return float(math.acos(max(-1.0, min(1.0, R[2, 2]))))


def lock_legs(m: mujoco.MjModel, J: "Joints", half_width: float = 1e-3) -> None:
    """Pin the 12 leg joints at the stance with +-``half_width`` rad joint limits (the PD law still runs)."""
    for i, n in enumerate(J.names):
        if J.is_wheel[i]:
            continue
        jid = next(j for j in range(m.njnt) if m.joint(j).name.split("/")[-1] == n)
        m.jnt_limited[jid] = 1
        m.jnt_range[jid] = [J.q0[i] - half_width, J.q0[i] + half_width]


def simulate(m: mujoco.MjModel, plan, drag_c: float | None, record_dt: float = 0.02, locked: bool = True) -> dict:
    """Run ``plan`` = [(seconds, wheel_target or None, ramp rad/s^2 or None), ...]; returns time, forward speed,
    x, tilt, pitch rate. Training physics (``drag_c`` not None) recomputes the drag once per control step."""
    d = mujoco.MjData(m)
    J = resolve_joints(m)
    if locked:
        lock_legs(m, J)
    base = _init(m, d, J)
    drag = Drag(m) if drag_c is not None else None
    dt = float(m.opt.timestep)
    sub = max(1, int(round(C.STEP_DT / dt))) if drag is not None else 1
    rec_every = max(1, int(round(record_dt / dt)))
    out = {"t": [], "v": [], "x": [], "tilt": [], "wy": [], "phase": []}
    fv = int(m.jnt_dofadr[next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)])
    k = 0
    for phase, (secs, target, ramp) in enumerate(plan):
        for j in range(int(round(secs / dt))):
            if drag is not None and k % sub == 0:
                drag.apply(d, drag.compute(m, d, drag_c))
            if isinstance(target, tuple):        # ("speed", v): hold a forward speed (harness P loop on the wheels)
                v_star = min(target[1], (ramp or float("inf")) * C.WHEEL_RADIUS * j * dt)
                tgt = (v_star + SPEED_HOLD_GAIN * (v_star - float(d.qvel[fv]))) / C.WHEEL_RADIUS
                tgt = float(np.clip(tgt, 0.0, dc.WHEEL_NO_LOAD_SPEED))
            elif target is None or ramp is None:
                tgt = target
            else:
                tgt = math.copysign(min(abs(target), ramp * j * dt), target)
            control(m, d, J, tgt)
            mujoco.mj_step(m, d)
            k += 1
            if k % rec_every == 0:
                out["t"].append(k * dt)
                out["v"].append(float(d.qvel[fv]))          # free joint: world linear velocity, x = forward
                out["x"].append(float(d.xpos[base][0]))
                out["tilt"].append(_tilt(d, base))
                out["wy"].append(float(d.qvel[fv + 4]))      # free joint: body-frame angular velocity, y = pitch
                out["phase"].append(phase)
            if not np.isfinite(d.qpos).all():
                out["blew_up"] = True
                return {kk: np.asarray(vv) if isinstance(vv, list) else vv for kk, vv in out.items()}
    return {kk: np.asarray(vv) if isinstance(vv, list) else vv for kk, vv in out.items()}


@dataclass
class Timing:
    settle: float = 1.0
    drive: float = 12.0
    avg: float = 3.0
    coast: float = 4.0


RAMP = C.DEPLOY_ACC / C.WHEEL_RADIUS     # rad/s^2: the deploy wrapper's 3 m/s^2 at the tyre


def top_and_coast(m, drag_c, tm: Timing, locked: bool = True) -> dict:
    r = simulate(m, [(tm.settle, 0.0, None), (tm.drive, dc.WHEEL_NO_LOAD_SPEED, RAMP), (tm.coast, None, None)],
                 drag_c, locked=locked)
    if r.get("blew_up"):
        return {"top": float("nan"), "coast": np.array([]), "blew_up": True}
    drive = r["phase"] == 1
    t_end = r["t"][drive][-1]
    last = drive & (r["t"] > t_end - tm.avg)
    coast = r["v"][r["phase"] == 2]
    return {"top": float(np.mean(r["v"][last])), "top_std": float(np.std(r["v"][last])), "coast": coast,
            "max_tilt": float(r["tilt"].max())}


def kerb_run(m, drag_c, secs: float = 6.0, locked: bool = True) -> dict:
    r = simulate(m, [(1.0, 0.0, None), (secs, ("speed", KERB_SPEED), RAMP)], drag_c, locked=locked)
    if r.get("blew_up"):
        return {"outcome": "blew_up"}
    fell = bool((r["tilt"] > C.TILT_TERMINATE_RAD).any())
    passed = bool((r["x"] > KERB_X + KERB_DEPTH + 1.0).any()) and not fell
    near = r["x"] > KERB_X - 0.5
    return {"outcome": "fall" if fell else ("pass" if passed else "stall"),
            "peak_pitch_rate": float(np.abs(r["wy"][near]).max()) if near.any() else 0.0,
            "max_tilt_deg": float(np.degrees(r["tilt"].max())), "x_end": float(r["x"][-1]),
            "speed_before_kerb": float(r["v"][np.argmax(r["x"] > KERB_X - 0.6)]) if (r["x"] > KERB_X - 0.6).any()
            else float("nan")}


def _git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet"]).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2))) if n else float("nan")


def coast_only_c(ref, tmodels, payloads, tm, locked, args):
    """Bisection on the mean coast-down speed difference (training - reference); None if not bracketed."""
    def gap(c):
        g = []
        for kg in payloads:
            tr = top_and_coast(tmodels[kg], c, tm, locked)["coast"]
            n = min(len(tr), len(ref[kg]["coast"]))
            g.append(float(np.mean(tr[:n] - ref[kg]["coast"][:n])) if n else 0.0)
        return float(np.mean(g))

    lo, hi = args.c_lo, args.c_hi
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        return None
    for _ in range(args.iters):
        c = 0.5 * (lo + hi)
        if gap(c) > 0:
            lo = c
        else:
            hi = c
    c = 0.5 * (lo + hi)
    print(f"[coast] c matching the coast-down alone: {c:.4f}", flush=True)
    return c


def calibrate(args) -> dict:
    tm = Timing(settle=args.settle_s, drive=args.drive_s, avg=args.avg_s, coast=args.coast_s)
    locked = args.legs == "locked"
    payloads = (0.0, float(args.payload_kg))
    ref = {}
    for kg in payloads:
        ref[kg] = top_and_coast(reference_model(kg, args.payload_com_z), None, tm, locked)
        print(f"[ref] {kg:4.1f} kg: top {ref[kg]['top']:.3f} m/s (std {ref[kg].get('top_std', 0):.3f})", flush=True)
    tmodels = {kg: training_model(kg, args.payload_com_z) for kg in payloads}

    def train_at(c):
        res = {kg: top_and_coast(tmodels[kg], c, tm, locked) for kg in payloads}
        err = {kg: res[kg]["top"] - ref[kg]["top"] for kg in payloads}
        print(f"[train] c={c:.4f}: " + ", ".join(f"{kg:.0f} kg top {res[kg]['top']:.3f} (err {err[kg]:+.3f})"
                                                 for kg in payloads), flush=True)
        return res, err

    lo, hi = args.c_lo, args.c_hi
    res_lo, err_lo = train_at(lo)
    res_hi, err_hi = train_at(hi)
    mean = lambda e: float(np.mean(list(e.values())))  # noqa: E731
    best = (lo, res_lo, err_lo) if abs(mean(err_lo)) < abs(mean(err_hi)) else (hi, res_hi, err_hi)
    if mean(err_lo) * mean(err_hi) > 0:
        print("[warn] the bracket does not contain the match; widen --c-lo/--c-hi", flush=True)
    else:
        for _ in range(args.iters):
            c = 0.5 * (lo + hi)
            res, err = train_at(c)
            if abs(mean(err)) < abs(mean(best[2])):
                best = (c, res, err)
            if max(abs(e) for e in err.values()) < args.tol / 4:
                break
            if mean(err) > 0:      # training too fast: more drag
                lo = c
            else:
                hi = c
    c, res, err = best
    coast = {kg: rmse(res[kg]["coast"], ref[kg]["coast"]) for kg in payloads}
    # for information: the c that matches the coast-down alone (mean coast speed), same bracket
    c_coast = coast_only_c(ref, tmodels, payloads, tm, locked, args)
    print(f"[best] c={c:.4f} top err " + ", ".join(f"{kg:.0f} kg {err[kg]:+.3f}" for kg in payloads)
          + " | coast-down RMSE " + ", ".join(f"{kg:.0f} kg {coast[kg]:.3f}" for kg in payloads), flush=True)
    kerb_ref = kerb_run(reference_model(0.0, args.payload_com_z, kerb=True), None, locked=locked)
    kerb_tr = kerb_run(training_model(0.0, args.payload_com_z, kerb=True), c, locked=locked)
    print(f"[kerb] reference {kerb_ref} | training {kerb_tr}", flush=True)
    within = all(abs(e) <= args.tol for e in err.values()) and all(v <= args.tol for v in coast.values())
    v0, v10 = ref[payloads[0]]["top"], ref[payloads[1]]["top"]
    return {
        "c": round(float(c), 5),
        "v_roll_0kg": round(v0, 4),
        "v_roll_10kg": round(v10, 4),
        "v_roll": round(min(v0, v10), 4),
        "coast_down_rmse": round(max(coast.values()), 4),
        "kerb_reference": kerb_ref,
        "kerb_training": kerb_tr,
        "kerb_match": kerb_ref.get("outcome") == kerb_tr.get("outcome"),
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "within_tolerance": bool(within),
        "tolerance_mps": args.tol,
        "training_top": {f"{kg:g}kg": round(res[kg]["top"], 4) for kg in payloads},
        "top_error": {f"{kg:g}kg": round(err[kg], 4) for kg in payloads},
        "coast_down_rmse_per_payload": {f"{kg:g}kg": round(coast[kg], 4) for kg in payloads},
        "c_coast_only": None if c_coast is None else round(float(c_coast), 5),
        "settings": {"payload_kg": payloads, "payload_com_z_above_trunk_top": args.payload_com_z,
                     "drive_s": tm.drive, "avg_s": tm.avg, "coast_s": tm.coast, "settle_s": tm.settle, "legs": args.legs,
                     "wheel_ramp_rad_s2": RAMP,
                     "wheel_target_rad_s": dc.WHEEL_NO_LOAD_SPEED, "kerb": {"height": KERB_HEIGHT, "speed": KERB_SPEED,
                     "depth": KERB_DEPTH}, "quick": bool(args.quick)},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(REPO / "calibration" / "rolling.json"))
    p.add_argument("--payload-kg", type=float, default=PAYLOAD_KG)
    p.add_argument("--payload-com-z", type=float, default=0.0, help="payload COM height above the trunk top (m)")
    p.add_argument("--tol", type=float, default=0.05, help="match tolerance, m/s (CP 6.4)")
    p.add_argument("--c-lo", type=float, default=0.0)
    p.add_argument("--c-hi", type=float, default=0.3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--settle-s", type=float, default=1.0)
    p.add_argument("--drive-s", type=float, default=12.0)
    p.add_argument("--avg-s", type=float, default=3.0)
    p.add_argument("--coast-s", type=float, default=4.0)
    p.add_argument("--legs", choices=("locked", "pd"), default="locked",
                   help="locked: PD plus +-1 mrad joint limits at the stance (default); pd: the PD law alone")
    p.add_argument("--quick", action="store_true", help="short runs, 4 bisection steps (a sanity check)")
    args = p.parse_args(argv)
    if args.quick:
        args.drive_s, args.avg_s, args.coast_s, args.iters = min(args.drive_s, 6.0), min(args.avg_s, 1.5), \
            min(args.coast_s, 2.0), min(args.iters, 4)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    result = calibrate(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(f"wrote {out}: c={result['c']} v_roll={result['v_roll']} within_tolerance={result['within_tolerance']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
