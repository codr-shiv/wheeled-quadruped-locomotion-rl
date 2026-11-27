"""Deployability audit: score one exported policy against the organisers' review rules.

Port of ``origin/constrained_test:scripts/deploy_audit.py`` (CURRICULUM_PLAN 12.1 "Deployability audit:
22 scenarios, about 300 checks"; IMPLEMENTATION_GUIDE WP10). Every rule of the organisers' review
("XTerra Robotics Review Meet") and the problem statement is a measured MuJoCo quantity with a pass
threshold; each threshold in ``THRESH`` carries its source.

Changes from the constrained_test version:

* it audits the exported ``final.pt`` (deploy wrapper with its clamps, shaper and heading hold inside)
  through the shared check engine ``scripts/_check_sim.py``: the evaluator MJCF, deploy.yaml contract,
  **the measured leg actuator curve** (``measured_actuator`` via ``_actuator.ActuatorModel``);
* the "wheels alone suffice" limit is the measured rolling limit ``V_ROLL`` (``curriculum_cfg``,
  CP 6.4), not the free-spin 3.44 m/s;
* the joint-speed limits are the measured curve's zero-torque speeds (24.3 / 12.15 rad/s, read from the
  policy's deploy.yaml), not the old linear motor's 19.03 / 9.52;
* a fall is the evaluator's: pitch or roll >= 70 deg, or a non-wheel robot geom touching the ground;
* friction scenarios change the GROUND's friction (``_scene_builder.with_ground_friction``), never the
  robot's wheel geoms (CP 12.1: no physics-changing evaluators).

    python scripts/audit/deploy_audit.py --policy <export>/final.pt [--workers 12] [--out DIR] [--only yaw]

Writes ``audit.json`` (every metric, every check) and ``audit.md`` (the gate table) to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _check_sim as cs  # noqa: E402
from _actuator import _FALLBACK_DC  # noqa: E402

CFG = cs.CFG
G = 9.81
NOMINAL_H = CFG.STANCE_BASE_HEIGHT   # README section 5 / INIT_STATE: base height at the calibrated stance
HIP, THIGH, CALF, WHEEL = cs.HIP, cs.THIGH, cs.CALF, cs.WHEEL
LEGS = cs.LEGS
LEG_NAMES = cs.LEG_NAMES
# Fallback zero-torque joint speeds of the measured leg curve (hip, thigh, calf); deploy.yaml wins.
V_NL_LEG = np.array([_FALLBACK_DC["_hip_joint"][1], _FALLBACK_DC["_thigh_joint"][1],
                     _FALLBACK_DC["_calf_joint"][1]] * 4)
WHEEL_ROLL_LIMIT = CFG.V_ROLL        # CP 6.4: measured rolling limit (calibration/rolling.json), not 3.44

# --------------------------------------------------------------------------- #
# Thresholds, each with its source.
# --------------------------------------------------------------------------- #
THRESH = {
    "fall_tilt_rad": (math.radians(cs.FALL_TILT_DEG), "PS: 70 deg pitch or roll triggers the hardware safety (fall)"),
    "self_contact_ticks": (0, "PS: no self collisions; PDF: self-collision counts on actual touch"),
    "self_clear_m": (CFG.DEPLOY_SELF_GAP_M, "PDF: 'a distance margin may be added, leave a safe gap'; CP 10 deployability gate: 2 cm"),
    "ground_touch_ticks": (0, "PDF: knees/base must not touch the ground; PS: fall"),
    "height_dev_m": (0.05, "Lee et al. 2405.01792: base-height deadband 0.05 m around nominal; README: stance 0.44049 m"),
    "height_std_m": (0.018, "derived from Lee's 0.05 m deadband: a sinusoid with std s has peak-to-peak 2*sqrt(2)*s <= 0.05 m"),
    "orth_vel": (0.35, "Kim et al. 2308.12517: orthogonal velocity |(v_z, w_x, w_y)|_1 / 3 <= 0.35 (average constraint)"),
    "tilt_rad": (0.10, "CaT 2403.18765: base orientation |(roll, pitch)| <= 0.1 rad"),
    "hip_rad": (0.20, "CaT 2403.18765: hip angle <= 0.2 rad; PDF: keep the hip-side joint at 0"),
    "viol_frac": (0.025, "Kim et al. 2308.12517: probabilistic constraint limit 0.025 (fraction of steps violating)"),
    "joint_speed_frac": (0.75, "P3O 2309.15430: joint-speed constraint at ~75% of the physical limit (measured-curve zero-torque speed)"),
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
# Scenarios (data only, so they pickle into the worker pool).
# --------------------------------------------------------------------------- #
P10_CENTER = (10.0, 0.0, 0.0, 0.14)   # PS: >= 10 kg payload on top, COM +14 cm z
P10_CORNER = (10.0, 0.07, 0.07, 0.14)  # PS: COM shifts +-7 cm x/y, +14 cm z
PUSH_N, PUSH_S = cs.PUSH_N, cs.PUSH_S   # PS: lateral push 250 N for 0.1 s


def ramp(v_target, t0=1.0, t_ramp=1.0, vy=0.0, wz=0.0):
    """Command ramped linearly from 0 at t0 to target over t_ramp seconds
    (Hound 2312.17507 ramps the command over the first 1 s from a stop)."""
    return {"kind": "lin", "v": [v_target, vy, wz], "t0": t0, "t_ramp": t_ramp}


def steps(*segs):
    """Piecewise-constant command: segs = (t_start, (vx, vy, wz)), ... (unramped joystick steps)."""
    return {"kind": "steps", "segs": [[float(t), list(c)] for t, c in segs]}


@dataclass
class Scenario:
    name: str
    duration: float
    cmd: dict
    window: tuple                 # steady-state window [t0, t1] for the gate metrics
    payload: tuple = P10_CENTER   # (kg, x, y, z) in the base frame
    terrain: str = "flat"         # check-scene token (_scene_builder.resolve_check_scene)
    mu: float | None = None       # GROUND friction override (None = defaults; the wheel's 0.8 wins)
    pushes: tuple = ()            # ((t, +1/-1 lateral sign), ...)
    kind: str = "move"            # stand | onset | move | top | push | rough
    cmd_ref: tuple = (0.0, 0.0, 0.0)
    extra: dict = field(default_factory=dict)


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
    for kg, pl in (("0kg", (0.0, 0.0, 0.0, 0.10)), ("10kg", P10_CENTER)):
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
                      terrain="uneven:0.1:3", kind="rough", cmd_ref=(2.0, 0.0, 0.0)))
    return S


# --------------------------------------------------------------------------- #
# Self-clearance over every robot collision pair.
# --------------------------------------------------------------------------- #
def collision_pairs(model):
    """Robot collision-geom pairs that MuJoCo can bring into contact (excludes
    same-body and parent-child pairs, which MuJoCo's default exclusion skips)."""
    base = cs_base_id(model)
    root = model.body_rootid[base]
    gids = [g for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == root and model.geom_bodyid[g] > 0
            and (model.geom_contype[g] or model.geom_conaffinity[g])]
    pairs = []
    for i, a in enumerate(gids):
        for b in gids[i + 1:]:
            ba, bb = model.geom_bodyid[a], model.geom_bodyid[b]
            if ba == bb or model.body_parentid[ba] == bb or model.body_parentid[bb] == ba:
                continue
            pairs.append((a, b))
    return np.array(pairs, dtype=int).reshape(-1, 2)


def cs_base_id(model):
    import mujoco

    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")


_RNG = np.random.default_rng(0)


def _small_rot(eps):
    w = _RNG.normal(size=3)
    w = w / np.linalg.norm(w) * eps
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + K + K @ K / 2


def pair_distance(model, data, scratch, a, b, distmax, fromto):
    """Signed distance between geoms a and b (capped at distmax).

    mj_geomDistance (MuJoCo 3.10) returns exactly 0.0 for some non-touching
    box-box poses (trunk box vs thigh boxes when faces are near-parallel); an
    exact 0.0 is re-evaluated with geom a rotated by 1e-4 rad (< 0.05 mm surface
    motion) and the largest of the values is kept (constrained_test finding)."""
    import mujoco

    r = mujoco.mj_geomDistance(model, data, a, b, distmax, fromto)
    if r > 0.0:
        return r
    best = max(r, mujoco.mj_geomDistance(model, data, b, a, distmax, fromto))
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
def run_scenario(sc: Scenario, policy: str, deploy_cfg=None) -> dict:
    import mujoco

    import sim2sim_mujoco_dhav1w as drv

    rt = cs.load_runtime(policy, deploy_cfg)
    scene = sc.terrain + (f"@mu{sc.mu:g}" if sc.mu is not None else "")
    model = cs.build_model(cs.Scenario(sc.name, sc.duration, sc.cmd, scene=scene, payload=sc.payload))
    data = mujoco.MjData(model)
    base = cs_base_id(model)
    wheel_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    mass = float(model.body_subtreemass[base])
    pairs = collision_pairs(model)
    rbound = model.geom_rbound[pairs] if len(pairs) else np.zeros((0, 2))
    thigh_bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{L}_thigh_link") for L in LEG_NAMES]
    fromto = np.zeros(6)
    scratch = mujoco.MjData(model)

    T = {k: [] for k in ("t", "cmd", "v", "w", "g", "pz", "pxy", "yaw", "q", "dq", "tgt", "tau",
                         "tau_hi", "tau_lo", "act", "wheel_rel", "thigh_rel", "com_rel",
                         "fz_max", "lift", "selfc", "ground", "clear", "pair", "cg_off", "cg_margin")}

    def tick_hook(d, info):
        R = d.xmat[base].reshape(3, 3)
        bp = d.xpos[base]
        scan = info["scan"]
        cen = d.geom_xpos
        best, best_pair = 0.05, -1
        if len(pairs):
            dc = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1) - rbound.sum(axis=1)
            for k in np.nonzero(dc < 0.05)[0]:
                dist = pair_distance(model, d, scratch, int(pairs[k, 0]), int(pairs[k, 1]), 0.05, fromto)
                if dist < best:
                    best, best_pair = dist, int(k)
        T["t"].append(d.time); T["cmd"].append(info["cmd"]); T["v"].append(info["lin_vel"])
        T["w"].append(info["ang_vel"]); T["g"].append(info["proj_grav"]); T["pz"].append(bp[2])
        T["pxy"].append(bp[:2].copy()); T["yaw"].append(math.atan2(R[1, 0], R[0, 0]))
        T["q"].append(info["jpos"]); T["dq"].append(info["jvel"]); T["tgt"].append(info["targets"])
        T["tau"].append(info["tau"]); T["tau_hi"].append(info["tau_hi"]); T["tau_lo"].append(info["tau_lo"])
        T["act"].append(info["actions"])
        T["wheel_rel"].append(np.stack([R.T @ (d.geom_xpos[g] - bp) for g in wheel_gids]))
        T["thigh_rel"].append(np.stack([R.T @ (d.xpos[b] - bp) for b in thigh_bodies]))
        T["com_rel"].append(R.T @ (d.subtree_com[base] - bp))
        T["fz_max"].append(scan.fz.copy()); T["lift"].append(scan.fz < 1.0)
        T["selfc"].append(scan.self_n); T["ground"].append(scan.ground_n)
        T["clear"].append(best); T["pair"].append(best_pair)
        wxy = np.stack([d.geom_xpos[g][:2] for g in wheel_gids])[[0, 1, 3, 2]]  # FL, FR, RR, RL (cycle)
        cxy = d.subtree_com[base][:2]
        T["cg_off"].append(float(np.linalg.norm(cxy - wxy.mean(axis=0))))
        T["cg_margin"].append(polygon_margin(wxy, cxy))
        return False

    t0 = time.perf_counter()
    pushes = tuple((tp, PUSH_N, [0.0, float(sgn), 0.0], PUSH_S) for tp, sgn in sc.pushes)
    tr = cs.rollout(model, data, rt, sc.duration, lambda t: cs.cmd_at(sc.cmd, t), pushes=pushes,
                    tick_hook=tick_hook)
    A = {k: np.asarray(v) for k, v in T.items()}
    vnl = np.asarray(rt.actuator.v_nl, float)[LEGS]
    A["vnl"] = np.where(np.isfinite(vnl), vnl, V_NL_LEG)
    state = {"fell": bool(tr["fell"]), "t_fall": tr["fell_at"], "reason": tr["fall_reason"]}
    names = [f"{model.geom(int(a)).name}~{model.geom(int(b)).name}" for a, b in pairs]
    out = metrics(sc, A, mass, rt.policy_dt, rt.default_joint_pos, state, names)
    out["fall_reason"] = tr["fall_reason"]
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    out["mass_kg"] = round(mass, 2)
    return out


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

    vnl = np.asarray(A["vnl"]) if "vnl" in A else V_NL_LEG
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
    slow = v_ref <= WHEEL_ROLL_LIMIT and sc.kind != "top"  # the wheels alone can do this speed (V_ROLL, CP 6.4)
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


# --------------------------------------------------------------------------- #
def _worker(job):
    name, policy, deploy_cfg = job
    sc = next(s for s in battery() if s.name == name)
    try:
        return sc.name, run_scenario(sc, policy, deploy_cfg), None
    except Exception:  # noqa: BLE001  keep the battery going; report the failure
        import traceback

        return sc.name, None, traceback.format_exc()


def run(policy: str, out: Path, workers: int = 12, only=None, deploy_cfg: str | None = None, log=print,
        summary_only: bool = False) -> dict:
    """Run the battery; write audit.json / audit.md. Returns the gate summary (``summary_only``) or all."""
    import concurrent.futures as cf
    import multiprocessing as mp
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scen = [s for s in battery() if not only or any(o in s.name for o in only)]
    cs.prepare_scenes([cs.Scenario(s.name, 1.0, s.cmd, scene=s.terrain + (f"@mu{s.mu:g}" if s.mu is not None else ""))
                       for s in scen])
    jobs = [(s.name, str(policy), deploy_cfg) for s in scen]
    t0 = time.perf_counter()
    results, errors = {}, {}
    n = max(1, min(int(workers), cs.MAX_WORKERS, len(jobs)))
    if n > 1:
        with cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
            for name, res, err in ex.map(_worker, jobs):
                (errors if err else results)[name] = err or res
    else:
        for j in jobs:
            name, res, err = _worker(j)
            (errors if err else results)[name] = err or res
    order = [s.name for s in scen]
    results = {k: results[k] for k in order if k in results}
    checks = [c for s in scen if s.name in results for c in checks_for(s, results[s.name])]
    (out / "audit.json").write_text(json.dumps({"policy": str(policy), "results": results, "checks": checks,
                                                "errors": errors, "thresholds": THRESH,
                                                "v_roll": WHEEL_ROLL_LIMIT}, indent=1, default=float))
    gate, n_pass = write_report(out, str(policy), results, checks, errors)
    log(f"[audit] gate {'PASS' if gate else 'FAIL'} {n_pass}/{len(checks)}  ({time.perf_counter() - t0:.0f} s) -> {out}/audit.md")
    summary = {"gate": bool(gate), "n_pass": int(n_pass), "n_checks": len(checks), "errors": sorted(errors),
               "falls": [k for k, r in results.items() if r.get("fell")],
               "fails": [f"{c['scenario']}: {c['rule']}" for c in checks if not c["pass"]]}
    return summary if summary_only else {**summary, "results": results, "checks": checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="exported final.pt (deploy.yaml next to it)")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="Run only scenarios whose name contains one of these strings.")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.policy).resolve().parent / "_audit"
    s = run(a.policy, out, a.workers, a.only, a.deploy_cfg, summary_only=True)
    print(json.dumps(s))
    return 0 if s["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
