"""Deployability audit: score one policy against the organisers' review rules.

Stage 0 of DEPLOYABILITY_RESEARCH.md. Every rule in the organisers' review PDF
("XTerra Robotics Review Meet") and the problem statement becomes a measured
MuJoCo quantity with a pass threshold. Each threshold in ``THRESH`` carries its
source: a paper (arXiv id), an open-source repo, the problem statement (PS), the
README, or an explicit derivation marked "derived".

Uses the organisers' sim2sim contract (``eval_policy_dhav1w.rollout``, the
policy's own ``deploy.yaml``, the DC-motor torque-speed law, the evaluation
MJCF), with time-varying commands, pushes, payload COM offsets and wheel
friction added through the rollout hooks.

    python scripts/deploy_audit.py --policy submission/final.pt
    python scripts/deploy_audit.py --policy <run>/model_N.pt --workers 6 --out analysis/audit/<name>

Writes ``audit.json`` (every metric, every check) and ``audit.md`` (the gate
table) to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
import _wheel_limit  # noqa: E402  (XT_WHEEL_W: wheel top-speed hardware change)
from _actuator import add_actuator_args  # noqa: E402
from _contacts import ContactProbe  # noqa: E402

G = 9.81
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C  # noqa: E402  (single source of truth)

NOMINAL_H = _C.STANCE_HEIGHT  # base height at the calibrated stance
HIP, THIGH, CALF, WHEEL = [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
LEGS = sorted(HIP + THIGH + CALF)
LEG_NAMES = ("FL", "FR", "RL", "RR")
# No-load speed per leg joint (dhav1w_constants: the posted curve's zero-torque speeds, hip/thigh 24.3, calf 12.15 rad/s).
V_NL_LEG = np.array([_C.HIP_NO_LOAD_SPEED, _C.HIP_NO_LOAD_SPEED, _C.KNEE_NO_LOAD_SPEED] * 4)
WHEEL_ROLL_LIMIT = _C.WHEEL_ROLL_LIMIT  # WHEEL_MAX_SPEED x DHAV1W_WHEEL_RADIUS

# --------------------------------------------------------------------------- #
# Thresholds, each with its source.
# --------------------------------------------------------------------------- #
THRESH = {
    "fall_tilt_rad": (math.radians(70.0), "PS: 70 deg pitch or roll triggers the hardware safety (fall)"),
    "self_contact_ticks": (0, "PS: no self collisions; PDF: self-collision counts on actual touch"),
    "self_clear_m": (0.02, "PDF: 'a distance margin may be added, leave a safe gap' (no number given). "
                           "2-3 cm is the capsule-distance margin suggested in the research review; we take the lower end. derived"),
    "ground_touch_ticks": (0, "PDF: knees/base must not touch the ground; PS: fall"),
    "height_dev_m": (0.05, "Lee et al. 2405.01792: base-height deadband 0.05 m around nominal; README: stance 0.44049 m"),
    "height_std_m": (0.018, "derived from Lee's 0.05 m deadband: a sinusoid with std s has peak-to-peak 2*sqrt(2)*s <= 0.05 m"),
    "orth_vel": (0.35, "Kim et al. 2308.12517: orthogonal velocity |(v_z, w_x, w_y)|_1 / 3 <= 0.35 (average constraint)"),
    "tilt_rad": (0.10, "CaT 2403.18765: base orientation |(roll, pitch)| <= 0.1 rad"),
    "hip_rad": (0.20, "CaT 2403.18765: hip angle <= 0.2 rad; PDF: keep the hip-side joint at 0"),
    "viol_frac": (0.025, "Kim et al. 2308.12517: probabilistic constraint limit 0.025 (fraction of steps violating)"),
    "joint_speed_frac": (0.75, "P3O 2309.15430: joint-speed constraint at ~75% of the physical limit (6 of ~8 rad/s)"),
    "torque_frac": (0.75, "P3O 2309.15430: torque constraint 75 of ~100 Nm; PDF: motors are derated, do not rely on peak torque"),
    "target_rate_frac": (0.5, "P3O 2309.15430: command smoothness, target rate <= half the joint speed limit"),
    "joint_acc_frac": (0.5, "P3O 2309.15430: q_dd* = q_d*/dt with q_d* = half the joint speed limit, dt = policy step"),
    "wheel_force_x_weight": (1.0, "CaT 2403.18765 (50 N, 2.5 kg Solo-12) and legged_gym (100 N, ~12 kg Go1) both cap the foot force "
                                  "at ~3.4-4x the static per-foot load; 4 x (m g / 4) = m g per wheel. derived"),
    "track_rel": (0.20, "Lee et al. 2405.01792: success = tracking error below 20% of the command"),
    "idle_axis": (0.05, "Lee et al. 2405.01792: |v_des| < 0.05 is the zero-command case; applied to uncommanded axes (m/s, rad/s)"),
    "stance_joint_rad": (0.10, "README: zero-command posture must match default_joint_pos. 0.1 rad moves the wheel ~3.5 cm "
                               "on a 0.35 m leg, inside Lee's 0.05 m deadband. derived"),
    "front_wheel_ahead_m": (0.0, "PDF: front wheels at or below the COM are not accepted; keep wheels under the front of the body"),
    "wheel_behind_m": (0.05, "PDF: wheels must not sit behind the hips / tuck in; tolerance = Lee's 0.05 m deadband. derived"),
    "push_settle_s": (2.0, "PDF/PS: push recovery required (250 N x 0.1 s); no published settle time. derived"),
    "top_speed_mps": (5.0, "team floor (2026-11-24): top speed must stay >= 5 m/s"),
}


def thr(key):
    return THRESH[key][0]


# --------------------------------------------------------------------------- #
# Scenarios.
# --------------------------------------------------------------------------- #
P10_CENTER = (10.0, 0.0, 0.0, 0.14)   # PS: >= 10 kg payload on top, COM +14 cm z
P10_CORNER = (10.0, 0.07, 0.07, 0.14)  # PS: COM shifts +-7 cm x/y, +14 cm z
PUSH_N, PUSH_S = 250.0, 0.10           # PS: lateral push 250 N for 0.1 s


def ramp(v_target, t0=1.0, t_ramp=1.0, vy=0.0, wz=0.0):
    """Command ramped linearly from 0 at t0 to target over t_ramp seconds
    (Hound 2312.17507 ramps the command over the first 1 s from a stop)."""
    def f(t):
        a = min(max((t - t0) / t_ramp, 0.0), 1.0)
        return (v_target * a, vy * a, wz * a)
    return f


def steps(*segs):
    """Piecewise-constant command: segs = (t_start, (vx, vy, wz)), ... (unramped joystick steps)."""
    def f(t):
        c = (0.0, 0.0, 0.0)
        for ts, cmd in segs:
            if t >= ts:
                c = cmd
        return c
    return f


@dataclass
class Scenario:
    name: str
    duration: float
    cmd: object
    window: tuple                 # steady-state window [t0, t1] for the gate metrics
    payload: tuple = P10_CENTER   # (kg, x, y, z) in the base frame
    terrain: str = "flat"
    mu: float | None = None       # wheel friction override (None = MJCF 0.8)
    pushes: tuple = ()            # ((t, +1/-1 lateral sign), ...)
    kind: str = "move"            # stand | onset | move | top | push | rough
    cmd_ref: tuple = (0.0, 0.0, 0.0)
    extra: dict = field(default_factory=dict)
    # General external forces (section 12 stage 3, test-only, --forces): ((t, dur, body, (fx, fy, fz) in the base
    # frame, (px, py, pz) application point in the base frame or None for the body CoM), ...)
    forces: tuple = ()
    # Slope (SLOPE_PLAN.md, stage S4S, 2026-11-30): (angle_deg, uphill_dir_deg) in the world frame, made by tilting
    # gravity on the flat scene (rigid-body rotation: physically identical to an infinite incline; the IMU sees the
    # true tilt). The robot spawns facing +x (yaw 0): uphill_dir 0 = facing uphill, 180 = downhill, 90 = slope rising
    # to its left (sideways / traverse).
    slope: tuple | None = None


SLOPE_ANGLES = (15.0, 20.0, 25.0, 30.0, 33.0)
SLOPE_SPEEDS = (1.0, 2.0, 3.0, 4.19)
P0 = (0.0, 0.0, 0.0, 0.0)


def slope_battery(angles=SLOPE_ANGLES, speeds=SLOPE_SPEEDS):
    """Slope probe (SLOPE_PLAN.md 7.1): per angle and payload (0 kg; 10 kg corner):
    hold (zero command 10 s), up / down at each speed, forward traverse across the slope at 2 m/s, sideways
    up / down at vy 1. Wheel friction 0.8 (MJCF default, >= tan 33 deg = 0.65)."""
    S = []
    for deg in angles:
        for tag, pl in (("0kg", P0), ("10kg", P10_CORNER)):
            n = f"slope{deg:g}"
            S.append(Scenario(f"{n}_hold_{tag}", 10.0, steps(), (2.0, 10.0), payload=pl, kind="slope",
                              slope=(deg, 0.0), extra={"what": "hold"}))
            for v in speeds:
                S.append(Scenario(f"{n}_up_{v:g}_{tag}", 9.0, ramp(v), (4.0, 9.0), payload=pl, kind="slope",
                                  slope=(deg, 0.0), cmd_ref=(v, 0.0, 0.0), extra={"what": "up"}))
                S.append(Scenario(f"{n}_down_{v:g}_{tag}", 9.0, ramp(v), (4.0, 9.0), payload=pl, kind="slope",
                                  slope=(deg, 180.0), cmd_ref=(v, 0.0, 0.0), extra={"what": "down"}))
            S.append(Scenario(f"{n}_traverse_2_{tag}", 9.0, ramp(2.0), (4.0, 9.0), payload=pl, kind="slope",
                              slope=(deg, 90.0), cmd_ref=(2.0, 0.0, 0.0), extra={"what": "traverse"}))
            S.append(Scenario(f"{n}_latup_1_{tag}", 8.0, ramp(0.0, vy=1.0), (3.0, 8.0), payload=pl, kind="slope",
                              slope=(deg, 90.0), cmd_ref=(0.0, 1.0, 0.0), extra={"what": "lat_up"}))
            S.append(Scenario(f"{n}_latdown_1_{tag}", 8.0, ramp(0.0, vy=-1.0), (3.0, 8.0), payload=pl, kind="slope",
                              slope=(deg, 90.0), cmd_ref=(0.0, -1.0, 0.0), extra={"what": "lat_down"}))
    return S


def slope_yaw_battery(angles=(0.0, 15.0, 20.0, 25.0)):
    """Yaw tracking and zero-command hold on slopes (user 2026-12-01: "yaw tracking is very bad" on slopes; the robot
    drives uphill at zero command). Per angle (0 = flat reference) and payload: spin in place at wz +-1 and +-0.5
    (the robot sweeps through every heading on the incline), a 3 m/s turn at wz 0.8 starting uphill / across, and a
    zero-command hold facing uphill / downhill / across. Not part of the gates' slope battery."""
    S = []
    for deg in angles:
        for tag, pl in (("0kg", P0), ("10kg", P10_CORNER)):
            n = f"syaw{deg:g}"
            for wz in (1.0, -1.0, 0.5, -0.5):
                S.append(Scenario(f"{n}_spin_{wz:+g}_{tag}", 9.0, ramp(0.0, wz=wz), (3.0, 9.0), payload=pl, kind="slope",
                                  slope=(deg, 0.0), cmd_ref=(0.0, 0.0, wz), extra={"what": "spin"}))
            for d, dn in ((0.0, "up"), (90.0, "across")):
                S.append(Scenario(f"{n}_turn3_{dn}_{tag}", 9.0, ramp(3.0, wz=0.8), (4.0, 9.0), payload=pl, kind="slope",
                                  slope=(deg, d), cmd_ref=(3.0, 0.0, 0.8), extra={"what": "turn"}))
            for d, dn in ((0.0, "up"), (180.0, "down"), (90.0, "across")):
                S.append(Scenario(f"{n}_hold_{dn}_{tag}", 10.0, steps(), (2.0, 10.0), payload=pl, kind="slope",
                                  slope=(deg, d), extra={"what": "hold"}))
    return S


def battery():
    S = []
    S.append(Scenario("stand_10kg", 8.0, steps(), (3.0, 8.0), kind="stand"))
    S.append(Scenario("stand_push_corner10kg", 9.0, steps(), (1.0, 9.0), payload=P10_CORNER,
                      pushes=((3.0, +1), (6.0, -1)), kind="push"))
    S.append(Scenario("onset_step_2mps", 9.0, steps((2.0, (2.0, 0.0, 0.0)), (6.0, (0.0, 0.0, 0.0))),
                      (4.0, 6.0), kind="onset", cmd_ref=(2.0, 0.0, 0.0),
                      extra={"accel": (2.0, 3.5), "brake": (6.0, 7.5)}))
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        S.append(Scenario(f"fwd_{v:g}mps", 8.0, ramp(v), (4.0, 8.0), cmd_ref=(v, 0.0, 0.0)))
    for kg, pl in (("0kg", (0.0, 0.0, 0.0, 0.0)), ("10kg", P10_CENTER)):
        S.append(Scenario(f"top_speed_{kg}", 12.0, ramp(8.0, t_ramp=2.0), (4.0, 12.0), payload=pl,
                          kind="top", cmd_ref=(8.0, 0.0, 0.0)))
    for vy in (0.5, -0.5, 1.0):
        S.append(Scenario(f"lat_{vy:+g}mps", 7.0, ramp(0.0, vy=vy), (3.0, 7.0), cmd_ref=(0.0, vy, 0.0)))
    for mu, wz in ((0.4, 1.0), (1.0, 1.0), (1.6, 1.0), (1.6, -1.0)):
        S.append(Scenario(f"yaw_{wz:+g}_mu{mu:g}", 7.0, ramp(0.0, wz=wz), (3.0, 7.0), mu=mu,
                          cmd_ref=(0.0, 0.0, wz)))
    S.append(Scenario("turn_3mps_0.8", 8.0, ramp(3.0, wz=0.8), (4.0, 8.0), mu=1.0, cmd_ref=(3.0, 0.0, 0.8)))
    for v in (1.0, 3.0, 5.0):
        S.append(Scenario(f"push_moving_{v:g}mps", 10.0, ramp(v), (2.5, 10.0), payload=P10_CORNER,
                          pushes=((4.0, +1), (7.0, -1)), kind="push", cmd_ref=(v, 0.0, 0.0)))
    S.append(Scenario("rough10cm_2mps", 10.0, ramp(2.0), (3.0, 10.0), payload=P10_CORNER,
                      terrain="uneven:0.1", kind="rough", cmd_ref=(2.0, 0.0, 0.0)))
    return S


def _ramp_then_step(v_hi, v_lo, t_up=1.0, t_ramp=2.0, t_step=7.0):
    def f(t):
        if t < t_up:
            return (0.0, 0.0, 0.0)
        if t < t_step:
            return (min(v_hi, v_hi * (t - t_up) / t_ramp), 0.0, 0.0)
        return (v_lo, 0.0, 0.0)
    return f


def brake_battery():
    """Hard command drops at speed (--brake): 5.5 -> 3.0 (what the IMU governor does after a trip), -> 1.5
    (Terrain.py stopgo), -> 0. 'onset' metrics: peak nose-down / tilt and wheel lift in the brake window."""
    S = []
    for lo in (3.0, 1.5, 0.0):
        S.append(Scenario(f"brake_5.5to{lo:g}_10kg", 10.0, _ramp_then_step(5.5, lo), (4.0, 7.0), kind="onset",
                          cmd_ref=(5.5, 0.0, 0.0), extra={"accel": (1.0, 3.5), "brake": (7.0, 9.0)}))
    return S


def force_battery():
    """Section 12 stage 3 (forces anywhere): pushes with sign 0 only mark the times for the push-recovery metric.
    XT_FORCE_SCALE (env) multiplies every force, for the survivable-magnitude sweep (outputs/runc/force_sweep.sh)."""
    import os as _os

    k = float(_os.environ.get("XT_FORCE_SCALE", "1.0"))
    S = []
    for v in (3.0, 5.0):
        S.append(Scenario(f"kick_wheel_{v:g}mps", 10.0, ramp(v), (2.5, 10.0), payload=P10_CORNER,
                          pushes=((4.0, 0), (7.0, 0)), kind="push", cmd_ref=(v, 0.0, 0.0),
                          forces=((4.0, 0.15, "FL_wheel", (0.0, 100.0 * k, 0.0), None),
                                  (7.0, 0.15, "RR_wheel", (0.0, -100.0 * k, 0.0), None))))
    S.append(Scenario("push_corner_down_10kg", 9.0, steps(), (1.0, 9.0), payload=P10_CORNER,
                      pushes=((3.0, 0), (6.0, 0)), kind="push",
                      forces=((3.0, 0.10, "base", (0.0, 75.0 * k, -238.0 * k), (0.17, 0.09, 0.05)),
                              (6.0, 0.10, "base", (0.0, -75.0 * k, -238.0 * k), (-0.17, -0.09, 0.05)))))
    S.append(Scenario("push_yaw_3mps", 10.0, ramp(3.0), (2.5, 10.0), payload=P10_CORNER,
                      pushes=((4.0, 0), (7.0, 0)), kind="push", cmd_ref=(3.0, 0.0, 0.0),
                      forces=((4.0, 0.10, "base", (0.0, 250.0 * k, 0.0), (0.17, 0.0, 0.0)),
                              (7.0, 0.10, "base", (0.0, 250.0 * k, 0.0), (-0.17, 0.0, 0.0)))))
    S.append(Scenario("kick_leg_stand_10kg", 9.0, steps(), (1.0, 9.0), payload=P10_CORNER,
                      pushes=((3.0, 0), (6.0, 0)), kind="push",
                      forces=((3.0, 0.15, "FR_calf_link", (100.0 * k, 0.0, 0.0), None),
                              (6.0, 0.15, "RL_thigh_link", (0.0, -100.0 * k, 0.0), None))))
    return S


# --------------------------------------------------------------------------- #
# Model loading: payload at (x, y, z) in the base frame, wheel friction.
# --------------------------------------------------------------------------- #
def load_scene(terrain: str, payload):
    m = _load_scene(terrain, payload)
    _wheel_limit.apply(m, seed=0)   # XT_WHEEL_W: wheel top-speed hardware change (no-op when unset)
    return m


def _load_scene(terrain: str, payload):
    path = scenebuild.resolve_scene(terrain)
    kg, px, py, pz = payload
    if not kg:
        return mujoco.MjModel.from_xml_path(str(path))
    spec = mujoco.MjSpec.from_file(str(path))
    body = spec.body("base").add_body(name="audit_payload", pos=[px, py, pz])
    g = body.add_geom(name="audit_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[0.1, 0.08, 0.04], contype=0, conaffinity=0)
    g.mass = float(kg)
    return spec.compile()


def collision_pairs(model):
    """Robot collision-geom pairs that MuJoCo can bring into contact (excludes
    same-body and parent-child pairs, which MuJoCo's default exclusion skips)."""
    gids = [g for g in range(model.ngeom)
            if model.geom_bodyid[g] > 0 and (model.geom_contype[g] or model.geom_conaffinity[g])]
    pairs = []
    for i, a in enumerate(gids):
        for b in gids[i + 1:]:
            ba, bb = model.geom_bodyid[a], model.geom_bodyid[b]
            if ba == bb or model.body_parentid[ba] == bb or model.body_parentid[bb] == ba:
                continue
            pairs.append((a, b))
    return np.array(pairs, dtype=int)


_RNG = np.random.default_rng(0)


def _small_rot(eps):
    w = _RNG.normal(size=3)
    w = w / np.linalg.norm(w) * eps
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + K + K @ K / 2


def pair_distance(model, data, scratch, a, b, distmax, fromto):
    """Signed distance between geoms a and b (capped at distmax).

    mj_geomDistance (MuJoCo 3.10) returns exactly 0.0 for some non-touching
    box-box poses (trunk box vs thigh boxes when faces are near-parallel; 38 of
    38 such zeros in a 200-pose sweep were box-box and 4-5 cm apart). A true
    touch is measure-zero and penetration is negative, so an exact 0.0 is
    re-evaluated with geom a rotated by 1e-4 rad (< 0.05 mm surface motion)
    and the largest of three such values is kept."""
    r = mujoco.mj_geomDistance(model, data, a, b, distmax, fromto)
    if r > 0.0:
        return r
    # Also seen in rollouts: a spurious negative equal to minus the true gap
    # (box-box, with no MuJoCo contact for the pair). A real penetration stays
    # negative under every perturbation, so the max is kept.
    best = max(r, mujoco.mj_geomDistance(model, data, b, a, distmax, fromto))  # argument order matters too
    for k in range(6):
        if best > 0.0:
            break
        g = (a, b)[k % 2]
        scratch.geom_xpos[:] = data.geom_xpos
        scratch.geom_xmat[:] = data.geom_xmat
        scratch.geom_xmat[g] = (_small_rot(1e-4) @ data.geom_xmat[g].reshape(3, 3)).ravel()
        best = max(best, mujoco.mj_geomDistance(model, scratch, a, b, distmax, fromto))
    return best


# --------------------------------------------------------------------------- #
# One scenario.
# --------------------------------------------------------------------------- #
def run_scenario(sc: Scenario, policy: str, deploy_cfg, actuator_args) -> dict:
    rt = ev.build_runtime(Path(policy).stem, policy, deploy_cfg, False, None,
                          actuator_args=actuator_args)
    rt.spawn_yaw = 0.0
    model = load_scene(sc.terrain, sc.payload)
    wheel_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    if sc.mu is not None:
        # Wheel geoms carry priority=1 in the MJCF, so their friction is the one MuJoCo uses.
        for g in wheel_gids:
            model.geom_friction[g, 0] = sc.mu
    if sc.slope is not None:   # incline by tilted gravity (see Scenario.slope)
        th, ph = math.radians(sc.slope[0]), math.radians(sc.slope[1])
        g0 = float(np.linalg.norm(model.opt.gravity))
        model.opt.gravity[:] = (-g0 * math.sin(th) * math.cos(ph), -g0 * math.sin(th) * math.sin(ph), -g0 * math.cos(th))
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    base = idx.base_id
    mass = float(mujoco.mj_getTotalmass(model))
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    pairs = collision_pairs(model)
    rbound = model.geom_rbound[pairs]
    wheel_set = set(wheel_gids)
    thigh_bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{L}_thigh_link") for L in LEG_NAMES]
    force_bodies = {b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in {f[2] for f in sc.forces}}
    assert all(v >= 0 for v in force_bodies.values()), f"unknown force body in {sc.name}: {force_bodies}"
    fromto = np.zeros(6)
    scratch = mujoco.MjData(model)

    ghat = np.asarray(model.opt.gravity, dtype=float) / max(float(np.linalg.norm(model.opt.gravity)), 1e-9)
    e1 = np.array([1.0, 0.0, 0.0]) - ghat[0] * ghat
    e1 /= max(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(-ghat, e1)
    wheel_r = np.array([float(model.geom_size[g][0]) for g in wheel_gids])
    T = {k: [] for k in ("t", "cmd", "v", "w", "g", "pz", "pxy", "yaw", "q", "dq", "tgt", "tau",
                         "tau_hi", "tau_lo", "act", "wheel_rel", "thigh_rel", "com_rel",
                         "fz_max", "lift", "selfc", "ground", "clear", "pair", "cg_off", "cg_margin", "clear_ss")}
    _leg = lambda g: (model.geom(int(g)).name or "").split("_", 1)[0]  # noqa: E731
    ss_pair = np.array([{_leg(a), _leg(b)} in ({"FL", "RL"}, {"FR", "RR"}) for a, b in pairs], dtype=bool)
    acc = {"fz": np.zeros(4), "selfc": 0, "ground": 0}

    def step_hook(d):
        # Contacts of the state produced by the previous mj_step.
        normal, _, _ = probe.read(model, d)
        acc["fz"] = np.maximum(acc["fz"], normal)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if b1 > 0 and b2 > 0:
                acc["selfc"] += 1
            elif (b1 == 0) != (b2 == 0):
                g = c.geom2 if b1 == 0 else c.geom1
                if g not in wheel_set:
                    acc["ground"] += 1
        # Pushes: lateral in the body frame, PUSH_N for PUSH_S.
        d.xfrc_applied[base, :] = 0.0
        for tp, sgn in sc.pushes:
            if tp <= d.time < tp + PUSH_S:
                R = d.xmat[base].reshape(3, 3)
                d.xfrc_applied[base, :3] = R @ np.array([0.0, sgn * PUSH_N, 0.0])
        for (tf, dur, bname, fb, pb) in sc.forces:
            bid = force_bodies[bname]
            if bid != base:
                d.xfrc_applied[bid, :] = 0.0
            if tf <= d.time < tf + dur:
                R = d.xmat[base].reshape(3, 3)
                F = R @ np.asarray(fb, dtype=float)
                d.xfrc_applied[bid, :3] += F
                if pb is not None:   # off-CoM point on the trunk -> torque r x F about the body CoM
                    r = R @ np.asarray(pb, dtype=float) + d.xpos[bid] - d.xipos[bid]
                    d.xfrc_applied[bid, 3:] += np.cross(r, F)

    state = {"fell": False, "t_fall": None}

    def tick_hook(d, info):
        R = d.xmat[base].reshape(3, 3)
        bp = d.xpos[base]
        tau_lo, tau_hi = rt.actuator.limits(info["jvel"])
        # Minimum self-clearance over candidate pairs (bounding-sphere prefilter).
        cen = d.geom_xpos
        dc = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1) - rbound.sum(axis=1)
        cand = np.nonzero(dc < 0.05)[0]
        best, best_pair, best_ss = 0.05, -1, 0.05
        for k in cand:
            dist = pair_distance(model, d, scratch, int(pairs[k, 0]), int(pairs[k, 1]), 0.05, fromto)
            if dist < best:
                best, best_pair = dist, int(k)
            if ss_pair[k] and dist < best_ss:
                best_ss = dist
        yaw = math.atan2(R[1, 0], R[0, 0])
        T["t"].append(d.time); T["cmd"].append(info["cmd"]); T["v"].append(info["lin_vel"])
        T["w"].append(info["ang_vel"]); T["g"].append(info["proj_grav"]); T["pz"].append(bp[2])
        T["pxy"].append(bp[:2].copy()); T["yaw"].append(yaw)
        T["q"].append(info["jpos"]); T["dq"].append(info["jvel"]); T["tgt"].append(info["targets"])
        T["tau"].append(info["tau"]); T["tau_hi"].append(tau_hi); T["tau_lo"].append(tau_lo)
        T["act"].append(info["actions"])
        T["wheel_rel"].append(np.stack([R.T @ (d.geom_xpos[g] - bp) for g in wheel_gids]))
        T["thigh_rel"].append(np.stack([R.T @ (d.xpos[b] - bp) for b in thigh_bodies]))
        T["com_rel"].append(R.T @ (d.subtree_com[base] - bp))
        T["fz_max"].append(acc["fz"].copy()); T["lift"].append(acc["fz"] < 1.0)
        T["selfc"].append(acc["selfc"]); T["ground"].append(acc["ground"])
        T["clear"].append(best); T["pair"].append(best_pair); T["clear_ss"].append(best_ss)
        # COM ground projection vs the 4-wheel rectangle (professor's CG idea, info only):
        # offset from the rectangle's centroid and signed distance to its edges (>0 inside).
        # Wheel ground contacts (centre - r along the ground normal = world z: the scene's ground is the world plane,
        # slopes tilt gravity) and the COM, projected along gravity onto the gravity-normal plane (same geometry as
        # the reward's cg_guard(contact=True)); with vertical gravity this is the old world-xy check, minus nothing.
        cp = np.stack([d.geom_xpos[g] - np.array([0.0, 0.0, r]) for g, r in zip(wheel_gids, wheel_r)])[[0, 1, 3, 2]]
        wxy = np.stack([cp @ e1, cp @ e2], axis=-1)   # FL, FR, RR, RL (cycle)
        c3 = d.subtree_com[base]
        cxy = np.array([c3 @ e1, c3 @ e2])
        T["cg_off"].append(float(np.linalg.norm(cxy - wxy.mean(axis=0))))
        T["cg_margin"].append(polygon_margin(wxy, cxy))
        acc["fz"] = np.zeros(4); acc["selfc"] = 0; acc["ground"] = 0
        g = info["proj_grav"]
        tilt = math.acos(max(-1.0, min(1.0, -float(g[2]))))
        if tilt >= thr("fall_tilt_rad"):
            state["fell"], state["t_fall"] = True, float(d.time)
            return True
        return False

    t0 = time.perf_counter()
    spawn_dz = 0.0
    ev.rollout(model, data, rt, idx, (0.0, 0.0, 0.0), sc.duration, probe=None,
               spawn_dz=spawn_dz, cmd_fn=sc.cmd, tick_hook=tick_hook, step_hook=step_hook)
    A = {k: np.asarray(v) for k, v in T.items()}
    names = [f"{model.geom(int(a)).name}~{model.geom(int(b)).name}" for a, b in pairs]
    out = metrics(sc, A, mass, rt.policy_dt, rt.default_joint_pos, state, names)
    if sc.slope is not None:
        out.update(slope_metrics(sc, A))
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    out["mass_kg"] = round(mass, 2)
    return out


def slope_metrics(sc: Scenario, A: dict) -> dict:
    """Uphill displacement and speed of the base in the window (uphill direction of the tilted gravity), the
    roll-back speed for hold, and the robot's actual speed along its command for the moving cases."""
    t = A["t"]
    if len(t) < 3:
        return {"slope_deg": sc.slope[0]}
    ph = math.radians(sc.slope[1])
    u = np.array([math.cos(ph), math.sin(ph)])
    W = (t >= sc.window[0]) & (t <= sc.window[1])
    m = {"slope_deg": sc.slope[0], "slope_what": sc.extra.get("what")}
    if W.sum() >= 2:
        tw, pw = t[W], A["pxy"][W] @ u
        dur = float(tw[-1] - tw[0])
        m["uphill_disp_m"] = float(pw[-1] - pw[0])
        m["uphill_speed_mps"] = m["uphill_disp_m"] / max(dur, 1e-6)
        m["rollback_mps"] = max(0.0, -m["uphill_speed_mps"]) if sc.extra.get("what") == "hold" else None
        m["hold_speed_mps"] = None   # any movement at zero command (the roll-back alone missed uphill creep)
        m["horiz_speed_mps"] = float(np.linalg.norm(A["pxy"][W][-1] - A["pxy"][W][0]) / max(dur, 1e-6))
        m["vx_body_mean"] = float(A["v"][W, 0].mean())
        m["vy_body_mean"] = float(A["v"][W, 1].mean())
        if sc.extra.get("what") == "hold":
            m["hold_speed_mps"] = m["horiz_speed_mps"]
        if sc.extra.get("what") in ("spin", "turn"):   # yaw tracking by step: mean |error|, spread, slip while turning
            wz = np.asarray(A["w"])[W, 2]
            ref = float(sc.cmd_ref[2])
            m["wz_abs_err_mean"] = float(np.abs(wz - ref).mean())
            m["wz_ratio"] = float(wz.mean() / ref) if abs(ref) > 1e-6 else None
            m["wz_p05"], m["wz_p95"] = float(np.percentile(wz, 5)), float(np.percentile(wz, 95))
            m["downhill_slip_mps"] = max(0.0, -m["uphill_speed_mps"])
    return m


def polygon_margin(poly: np.ndarray, p: np.ndarray) -> float:
    """Signed distance from point p to the edges of convex polygon ``poly`` (vertices in
    cyclic order, either orientation): > 0 inside, < 0 outside."""
    area2 = sum(poly[i, 0] * poly[(i + 1) % len(poly), 1] - poly[(i + 1) % len(poly), 0] * poly[i, 1]
                for i in range(len(poly)))
    sgn = 1.0 if area2 > 0 else -1.0
    best = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        cross = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        best = min(best, sgn * cross / (np.linalg.norm(e) + 1e-12))
    return float(best)


# --------------------------------------------------------------------------- #
# Metrics (pure numpy; unit-tested in tests/test_deploy_audit.py).
# --------------------------------------------------------------------------- #
def frac(mask) -> float:
    mask = np.asarray(mask)
    return float(mask.mean()) if mask.size else float("nan")


def settle_time(t, tilt, t_event, limit, hold=0.5):
    """Seconds after ``t_event`` until ``tilt`` stays below ``limit`` for ``hold`` s (inf if never)."""
    t = np.asarray(t, dtype=float); tilt = np.asarray(tilt, dtype=float)
    for i in np.nonzero(t >= t_event)[0]:
        seg = (t >= t[i]) & (t <= t[i] + hold + 1e-9)
        if t[seg][-1] - t[i] < hold - 1e-9:
            break  # not enough samples left to confirm the hold
        if (tilt[seg] < limit).all():
            return float(t[i] - t_event)
    return float("inf")


def metrics(sc: Scenario, A: dict, mass: float, dt: float, q0: np.ndarray, state: dict, pair_names) -> dict:
    t = A["t"]
    if len(t) < 3:
        return {"fell": True, "t_fall": state["t_fall"], "n": int(len(t))}
    w0, w1 = sc.window
    W = (t >= w0) & (t <= w1)
    g = A["g"]
    roll = np.arcsin(np.clip(-g[:, 1], -1, 1))
    nose_down = np.arcsin(np.clip(g[:, 0], -1, 1))
    tilt = np.arccos(np.clip(-g[:, 2], -1, 1))
    v, w = A["v"], A["w"]
    cmd = A["cmd"]
    q, dq, tgt, tau = A["q"], A["dq"], A["tgt"], A["tau"]
    hi, lo = A["tau_hi"], A["tau_lo"]
    leg = LEGS
    dqd = np.vstack([np.zeros((1, 16)), np.diff(dq, axis=0) / dt])
    dtgt = np.vstack([np.zeros((1, 16)), np.diff(tgt, axis=0) / dt])
    avail = np.where(tau >= 0, np.abs(hi), np.abs(lo))
    with np.errstate(divide="ignore", invalid="ignore"):
        tau_ratio = np.where(avail > 1e-6, np.abs(tau) / avail, 0.0)
    m = {"fell": state["fell"], "t_fall": state["t_fall"], "n": int(len(t))}

    def win(x):
        return x[W] if W.any() else x[:0]

    m["self_contact_ticks"] = int((A["selfc"] > 0).sum())
    m["ground_touch_ticks"] = int((A["ground"] > 0).sum())
    k = int(np.argmin(A["clear"]))
    m["min_self_clear_m"] = float(A["clear"][k])
    m["min_clear_pair"] = pair_names[int(A["pair"][k])] if A["pair"][k] >= 0 else None
    m["min_same_side_clear_m"] = float(A["clear_ss"].min()) if len(A["clear_ss"]) else None   # capped at 0.05
    m["max_tilt_rad"] = float(tilt.max())
    cg = A["cg_off"]; mg = A["cg_margin"]
    m["cg_off_p95_m"] = float(np.percentile(cg, 95)); m["cg_off_max_m"] = float(cg.max())
    m["cg_margin_min_m"] = float(mg.min())
    m["cg_rate_p95_mps"] = float(np.percentile(np.abs(np.diff(cg)) / dt, 95)) if len(cg) > 1 else 0.0
    m["max_nose_down_rad"] = float(nose_down.max())

    pz = win(A["pz"])
    m["height_mean_dev_m"] = float(abs(pz.mean() - NOMINAL_H)) if pz.size else float("nan")
    m["height_std_m"] = float(pz.std()) if pz.size else float("nan")
    orth = (np.abs(v[:, 2]) + np.abs(w[:, 0]) + np.abs(w[:, 1])) / 3.0
    m["orth_vel_mean"] = float(win(orth).mean()) if W.any() else float("nan")
    m["tilt_rms_rad"] = float(np.sqrt(np.mean(win(tilt) ** 2))) if W.any() else float("nan")
    m["roll_p95_rad"] = float(np.percentile(np.abs(win(roll)), 95)) if W.any() else float("nan")
    m["hip_p95_rad"] = float(np.percentile(np.abs(win(q[:, HIP])), 95)) if W.any() else float("nan")
    dev = q[:, leg] - q0[leg]
    m["leg_dev_rms_rad"] = float(np.sqrt(np.mean(win(dev) ** 2))) if W.any() else float("nan")
    m["leg_dev_max_rad"] = float(np.abs(win(dev)).max()) if W.any() else float("nan")

    vnl = V_NL_LEG
    m["joint_speed_viol"] = frac((np.abs(win(dq[:, leg])) > thr("joint_speed_frac") * vnl).any(axis=1))
    m["torque_viol"] = frac((win(tau_ratio[:, leg]) > thr("torque_frac")).any(axis=1))
    m["target_rate_viol"] = frac((np.abs(win(dtgt[:, leg])) > thr("target_rate_frac") * vnl).any(axis=1))
    m["joint_acc_viol"] = frac((np.abs(win(dqd[:, leg])) > thr("joint_acc_frac") * vnl / dt).any(axis=1))
    m["wheel_force_viol"] = frac((win(A["fz_max"]) > thr("wheel_force_x_weight") * mass * G).any(axis=1))
    m["wheel_lift_frac"] = frac(win(A["lift"]).any(axis=1))
    m["wheel_force_p99_x_weight"] = float(np.percentile(win(A["fz_max"]).max(axis=1), 99) / (mass * G)) if W.any() else float("nan")

    # Wheel placement (base frame): front wheels ahead of the COM, no wheel behind its hip.
    wr, th, com = win(A["wheel_rel"]), win(A["thigh_rel"]), win(A["com_rel"])
    if W.any():
        m["front_wheel_ahead_of_com_min_m"] = float((wr[:, :2, 0] - com[:, None, 0]).min())
        m["front_wheel_behind_hip_max_m"] = float((th[:, :2, 0] - wr[:, :2, 0]).max())
    # Tracking and idle axes.
    vw = win(v); ww = win(w); cw = win(cmd)
    if W.any():
        m["vx_mean"], m["vy_mean"], m["wz_mean"] = float(vw[:, 0].mean()), float(vw[:, 1].mean()), float(ww[:, 2].mean())
        ref = np.array(sc.cmd_ref)
        got = np.array([m["vx_mean"], m["vy_mean"], m["wz_mean"]])
        m["track_err_rel"] = {ax: float(abs(got[i] - ref[i]) / abs(ref[i]))
                              for i, ax in enumerate(("vx", "vy", "wz")) if abs(ref[i]) > 1e-6}
        m["idle_axis_abs"] = {ax: float(abs(got[i])) for i, ax in enumerate(("vx", "vy", "wz")) if abs(ref[i]) <= 1e-6}
        P = np.sum(np.maximum(win(tau) * win(dq), 0.0), axis=1)  # positive mechanical power, all joints
        m["power_w"] = float(P.mean())
        m["leg_power_w"] = float(np.sum(np.maximum(win(tau[:, leg]) * win(dq[:, leg]), 0.0), axis=1).mean())
        speed = float(np.linalg.norm(vw[:, :2], axis=1).mean())
        m["cot_mech"] = float(P.mean() / (mass * G * speed)) if speed > 0.2 else None
        m["cmd_window"] = [float(x) for x in cw.mean(axis=0)]
    if sc.kind == "stand" and W.any():
        pxy, yaw = win(A["pxy"]), win(A["yaw"])
        m["drift_speed_mps"] = float(np.linalg.norm(pxy[-1] - pxy[0]) / max(t[W][-1] - t[W][0], 1e-6))
        m["yaw_drift_rps"] = float(abs(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0]) / max(t[W][-1] - t[W][0], 1e-6))
    if sc.kind == "onset":
        for key, (a, b) in sc.extra.items():
            M = (t >= a) & (t <= b)
            if M.any():
                m[f"{key}_max_nose_down_rad"] = float(np.abs(nose_down[M]).max())
                m[f"{key}_max_tilt_rad"] = float(tilt[M].max())
                m[f"{key}_wheel_lift_frac"] = frac(A["lift"][M].any(axis=1))
    if sc.kind == "push":
        # A push the rollout never reached (it fell first) counts as not recovered.
        m["push_settle_s"] = [settle_time(t, tilt, tp + PUSH_S, thr("tilt_rad")) if t[-1] > tp else float("inf")
                              for tp, _ in sc.pushes]
        seen = [tilt[(t >= tp) & (t <= tp + 2.0)] for tp, _ in sc.pushes]
        m["push_max_tilt_rad"] = float(max(s.max() for s in seen if s.size)) if any(s.size for s in seen) else float("nan")
    if sc.kind == "top":
        vx = v[:, 0]
        n1 = max(1, int(round(1.0 / dt)))
        mov = np.convolve(vx, np.ones(n1) / n1, mode="valid")
        m["top_speed_mps"] = float(mov.max()) if mov.size else float("nan")
    return m


# --------------------------------------------------------------------------- #
# Gate checks.
# --------------------------------------------------------------------------- #
def checks_for(sc: Scenario, m: dict) -> list[dict]:
    C = []

    def add(rule, ok, value, key, note=""):
        C.append({"scenario": sc.name, "rule": rule, "pass": bool(ok), "value": value,
                  "threshold": THRESH[key][0], "source": THRESH[key][1], "note": note})

    add("no fall (70 deg tilt)", not m.get("fell", False), m.get("t_fall"), "fall_tilt_rad")
    if m.get("n", 0) < 3:
        return C
    add("no self-contact", m["self_contact_ticks"] == 0, m["self_contact_ticks"], "self_contact_ticks")
    add("self-clearance gap", m["min_self_clear_m"] >= thr("self_clear_m"), round(m["min_self_clear_m"], 4),
        "self_clear_m", m.get("min_clear_pair") or "")
    add("no knee/base ground touch", m["ground_touch_ticks"] == 0, m["ground_touch_ticks"], "ground_touch_ticks")
    if sc.kind == "rough":
        return C  # CaT applies style constraints only on flat ground; rough ground gets the hard checks only.

    v_ref = abs(sc.cmd_ref[0])
    slow = v_ref <= WHEEL_ROLL_LIMIT and sc.kind != "top"  # the wheels alone can do this speed
    style = sc.kind in ("stand", "move", "onset") and slow
    if sc.kind in ("stand", "move", "onset", "push") and not math.isnan(m.get("height_mean_dev_m", float("nan"))):
        add("height near stance", m["height_mean_dev_m"] <= thr("height_dev_m"), round(m["height_mean_dev_m"], 4), "height_dev_m")
    if style:
        add("no large height changes", m["height_std_m"] <= thr("height_std_m"), round(m["height_std_m"], 4), "height_std_m")
        add("calm body (orthogonal velocity)", m["orth_vel_mean"] <= thr("orth_vel"), round(m["orth_vel_mean"], 3), "orth_vel")
        add("level body (tilt RMS)", m["tilt_rms_rad"] <= thr("tilt_rad"), round(m["tilt_rms_rad"], 3), "tilt_rad")
        add("hips near 0", m["hip_p95_rad"] <= thr("hip_rad"), round(m["hip_p95_rad"], 3), "hip_rad")
        add("front wheels ahead of COM", m.get("front_wheel_ahead_of_com_min_m", -1) > thr("front_wheel_ahead_m"),
            round(m.get("front_wheel_ahead_of_com_min_m", float("nan")), 3), "front_wheel_ahead_m")
        add("front wheels not behind hips", m.get("front_wheel_behind_hip_max_m", 1) <= thr("wheel_behind_m"),
            round(m.get("front_wheel_behind_hip_max_m", float("nan")), 3), "wheel_behind_m")
        for key, rule, tk in (("joint_speed_viol", "joint speed <= 75% no-load", "joint_speed_frac"),
                              ("torque_viol", "torque <= 75% available (derating)", "torque_frac"),
                              ("target_rate_viol", "smooth targets (rate)", "target_rate_frac"),
                              ("joint_acc_viol", "smooth joints (acceleration)", "joint_acc_frac"),
                              ("wheel_force_viol", "no large contact forces", "wheel_force_x_weight")):
            add(f"{rule}: violation fraction", m[key] <= thr("viol_frac"), round(m[key], 4), "viol_frac", THRESH[tk][1])
        if sc.kind == "move" and v_ref > 0:
            add("legs quiet when wheels suffice (wheel lift)", m["wheel_lift_frac"] <= thr("viol_frac"),
                round(m["wheel_lift_frac"], 4), "viol_frac", "robot_lab Go2-W / Lee 2405.01792 drive with legs at the default pose")
    if sc.kind == "move" and not slow:
        # PDF: heavy leg use above the wheel limit is acceptable only if it reaches the command.
        e = m.get("track_err_rel", {}).get("vx")
        if e is not None:
            add("reaches the commanded speed (justifies leg use)", e <= thr("track_rel"), round(e, 3), "track_rel")
    if sc.kind in ("move", "onset"):
        for ax, e in m.get("track_err_rel", {}).items():
            if not (ax == "vx" and not slow):
                add(f"tracks {ax}", e <= thr("track_rel"), round(e, 3), "track_rel")
        if style:
            for ax, val in m.get("idle_axis_abs", {}).items():
                add(f"no drift on idle axis {ax}", val <= thr("idle_axis"), round(val, 3), "idle_axis")
    if "roll_p95_rad" in m and abs(sc.cmd_ref[1]) > 0:
        add("no roll lean in sideways motion", m["roll_p95_rad"] <= thr("tilt_rad"), round(m["roll_p95_rad"], 3), "tilt_rad")
    if sc.kind == "stand":
        add("no drift at zero command (speed)", m["drift_speed_mps"] <= thr("idle_axis"), round(m["drift_speed_mps"], 4), "idle_axis")
        add("no yaw drift at zero command", m["yaw_drift_rps"] <= thr("idle_axis"), round(m["yaw_drift_rps"], 4), "idle_axis")
        add("stance matches default_joint_pos", m["leg_dev_max_rad"] <= thr("stance_joint_rad"), round(m["leg_dev_max_rad"], 3), "stance_joint_rad")
    if sc.kind == "onset":
        for ph in ("accel", "brake"):
            if f"{ph}_max_nose_down_rad" in m:
                add(f"no nosedive ({ph})", m[f"{ph}_max_nose_down_rad"] <= thr("tilt_rad"),
                    round(m[f"{ph}_max_nose_down_rad"], 3), "tilt_rad")
                add(f"no wheel lift at command step ({ph})", m[f"{ph}_wheel_lift_frac"] <= thr("viol_frac"),
                    round(m[f"{ph}_wheel_lift_frac"], 4), "viol_frac")
    if sc.kind == "push":
        worst = max(m["push_settle_s"])
        add("recovers from 250 N push", worst <= thr("push_settle_s"), round(worst, 2), "push_settle_s")
    if sc.kind == "top" and sc.payload[0] == 0:
        add("top speed >= 5 m/s", m["top_speed_mps"] >= thr("top_speed_mps"), round(m["top_speed_mps"], 2), "top_speed_mps")
    return C


# --------------------------------------------------------------------------- #
def _worker(job):
    name, policy, deploy_cfg, act_model = job
    sc = next(s for s in battery() + force_battery() + brake_battery() + slope_battery() + slope_yaw_battery() if s.name == name)  # closures: rebuild
    ns = argparse.Namespace(actuator_model=act_model, actuator_report=False)
    try:
        return sc.name, run_scenario(sc, policy, deploy_cfg, ns), None
    except Exception as e:  # keep the battery going; report the failure
        import traceback
        return sc.name, None, traceback.format_exc()


def write_report(out: Path, policy: str, results: dict, checks: list, errors: dict):
    n_pass = sum(c["pass"] for c in checks)
    gate = n_pass == len(checks) and not errors
    top = {k: results[k].get("top_speed_mps") for k in results if k.startswith("top_speed")}
    lines = [f"# Deployability audit: `{policy}`", "",
             f"**Gate: {'PASS' if gate else 'FAIL'}**, {n_pass}/{len(checks)} checks pass. "
             f"Top speed: {', '.join(f'{k} {v:.2f} m/s' for k, v in top.items() if v is not None)}.", ""]
    fails = [c for c in checks if not c["pass"]]
    if fails:
        lines += ["## Failed checks", "", "| Scenario | Rule | Value | Threshold |", "|---|---|---|---|"]
        lines += [f"| {c['scenario']} | {c['rule']} | {c['value']} | {c['threshold']} |" for c in fails]
        lines.append("")
    if errors:
        lines += ["## Scenario errors", ""] + [f"- {k}: {v.splitlines()[-1]}" for k, v in errors.items()] + [""]
    lines += ["## Per-scenario summary", "", "| Scenario | Fell | vx | vy | wz | height dev | tilt RMS | hip p95 | min clear | power W | CoT | CG off max | CG margin min |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in results.items():
        f = lambda key, p=3: (f"{m[key]:.{p}f}" if isinstance(m.get(key), (int, float)) and m.get(key) is not None
                              and not (isinstance(m.get(key), float) and math.isnan(m.get(key))) else "-")
        lines.append(f"| {k} | {'yes' if m.get('fell') else 'no'} | {f('vx_mean', 2)} | {f('vy_mean', 2)} | {f('wz_mean', 2)} | "
                     f"{f('height_mean_dev_m')} | {f('tilt_rms_rad')} | {f('hip_p95_rad')} | {f('min_self_clear_m', 4)} | "
                     f"{f('power_w', 0)} | {f('cot_mech', 2)} | {f('cg_off_max_m')} | {f('cg_margin_min_m')} |")
    lines += ["", "## Thresholds and sources", "", "| Key | Value | Source |", "|---|---|---|"]
    lines += [f"| {k} | {v[0]:.4g} | {v[1]} |" for k, v in THRESH.items()]
    (out / "audit.md").write_text("\n".join(lines) + "\n")
    return gate, n_pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None, help="Run only scenarios whose name contains one of these strings.")
    ap.add_argument("--brake", action="store_true", help="Also run hard-braking scenarios at 5.5 m/s (brake_battery).")
    ap.add_argument("--forces", action="store_true",
                    help="Also run the section-12 stage-3 force scenarios (wheel / leg kicks, off-CoM and vertical pushes).")
    ap.add_argument("--slope-yaw", action="store_true",
                    help="yaw tracking + zero-command hold on slopes 0/15/20/25 deg (slope_yaw_battery)")
    ap.add_argument("--slopes", action="store_true",
                    help="Run ONLY the slope battery (SLOPE_PLAN.md 7.1; tilted gravity 15-33 deg, 0 / 10 kg).")
    add_actuator_args(ap)
    a = ap.parse_args()
    out = Path(a.out) if a.out else _SCRIPT_DIR.parent / "analysis" / "audit" / Path(a.policy).resolve().parent.name / Path(a.policy).stem
    out.mkdir(parents=True, exist_ok=True)
    base = slope_yaw_battery() if a.slope_yaw else slope_battery() if a.slopes else battery() + (force_battery() if a.forces else []) + (brake_battery() if a.brake else [])
    scen = [s for s in base if not a.only or any(o in s.name for o in a.only)]
    jobs = [(s.name, a.policy, a.deploy_cfg, a.actuator_model) for s in scen]
    t0 = time.perf_counter()
    results, errors = {}, {}
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for name, res, err in pool.imap_unordered(_worker, jobs):
                print(f"[audit] {name}: {'ERROR' if err else 'done'}", flush=True)
                (errors if err else results)[name] = err or res
    else:
        for j in jobs:
            name, res, err = _worker(j)
            print(f"[audit] {name}: {'ERROR' if err else 'done'}", flush=True)
            (errors if err else results)[name] = err or res
    order = [s.name for s in scen]
    results = {k: results[k] for k in order if k in results}
    checks = [c for s in scen if s.name in results for c in checks_for(s, results[s.name])]
    (out / "audit.json").write_text(json.dumps({"policy": a.policy, "results": results, "checks": checks,
                                                "errors": errors, "thresholds": THRESH}, indent=1, default=float))
    gate, n_pass = write_report(out, a.policy, results, checks, errors)
    print(f"[audit] gate {'PASS' if gate else 'FAIL'} {n_pass}/{len(checks)}  ({time.perf_counter() - t0:.0f} s) -> {out}/audit.md")


if __name__ == "__main__":
    main()
