#!/usr/bin/env python3
"""200-iteration rigorous PS Domain Randomization evaluator across 0 to 7 m/s.

Evaluates a DHAV-1W policy under extreme Problem Statement domain randomization:
  - Commands stratified from 0.0 to 7.0 m/s (+ yaw/lateral controllability)
  - Terrains: flat, discrete <=10 cm obstacles, <=10 cm steps, <=9 cm uneven bumps
  - Payload: heavy bias toward >=10 kg (up to 14 kg) with forced extreme corner
    COM offsets (±7 cm X/Y, +12..+16 cm Z)
  - Wheel/surface friction: 0.25..1.25 slide, 0.003..0.05 spin, 0.001..0.025 roll
  - Motor PD/kd/effort scaling (0.75..1.25x), link mass (±8%), damping (±15%)
  - Joint encoder bias (±0.03 rad), 1.5x sensor noise, sub-step & control delay
  - 250 N (±10%) x 0.1 s push disturbance mid-run

Outputs CSVs, JSON scorecard, and summary figure under:
  analysis/ps_extreme_200/<run>/<ckpt>/

Usage:
  python scripts/eval_extreme_ps_200.py --model models/mujica_stroke4/model_499.pt
  python scripts/eval_extreme_ps_200.py --model path/to/your_model.pt --n-iters 200
  python scripts/eval_extreme_ps_200.py --model path/to/your_model.pt --terrains flat --n-iters 200
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import multiprocessing
import os
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _ps_dr as pdr  # noqa: E402

G = 9.81
SPEED_BINS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
LIMB_NAMES = ["FL", "FR", "RL", "RR"]
MOTOR_NAMES = ["hip", "thigh", "calf", "wheel"]
# Rated peak torque limits [N.m] in policy joint order: FL(40,40,80,14), FR(40,40,80,14), RL(40,40,80,14), RR(40,40,80,14)
TAU_LIMITS = np.array([
    40.0, 40.0, 80.0, 14.0,
    40.0, 40.0, 80.0, 14.0,
    40.0, 40.0, 80.0, 14.0,
    40.0, 40.0, 80.0, 14.0,
], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Schedule Builder: 200 Stratified Cases across 0..7 m/s & Terrains
# --------------------------------------------------------------------------- #
def build_eval_schedule(
    n_iters: int,
    terrains: list[str],
    rng: np.random.Generator,
    dr_mode: str = "extreme",
) -> list[dict]:
    cases: list[dict] = []
    for i in range(n_iters):
        spd = SPEED_BINS[i % len(SPEED_BINS)]
        terr = terrains[(i // len(SPEED_BINS) + i) % len(terrains)]

        u = float(rng.random())
        if spd == 0.0:
            cmd_vx, cmd_vy, cmd_wz = 0.0, 0.0, (float(rng.choice([-1.0, 1.0])) if u < 0.25 else 0.0)
            case_type = "stand_zero" if cmd_wz == 0.0 else "yaw_in_place"
        elif u < 0.65:
            cmd_vx, cmd_vy, cmd_wz = float(spd), 0.0, 0.0
            case_type = "straight_dash"
        elif u < 0.90:
            max_wz = 1.5 if spd <= 3.0 else 0.6
            wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, max_wz))
            cmd_vx, cmd_vy, cmd_wz = float(spd), 0.0, round(wz, 2)
            case_type = "forward_yaw"
        else:
            vy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0 if spd <= 2.5 else 0.5))
            cmd_vx, cmd_vy, cmd_wz = float(spd), round(vy, 2), 0.0
            case_type = "forward_strafe"

        dr = pdr.sample_dr_params(rng, mode=dr_mode)
        cases.append({
            "iter_id": i,
            "iter_seed": int(rng.integers(0, 2**31 - 1)),
            "terrain": terr,
            "case_type": case_type,
            "cmd_vx": cmd_vx,
            "cmd_vy": cmd_vy,
            "cmd_wz": cmd_wz,
            "dr": dr,
        })
    return cases


# --------------------------------------------------------------------------- #
# Single-Iteration Headless Rollout + Rigorous Metric Extraction
# --------------------------------------------------------------------------- #
def run_single_iteration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: dict,
    idx_cache: dict,
    bundle: pdr.PolicyBundle,
    case: dict,
    duration_s: float,
    transient_s: float,
    heading_hold: bool = False,
    heading_gain: float = 2.0,
) -> dict:
    rng = np.random.default_rng(case["iter_seed"])
    dr: pdr.DRParams = case["dr"]
    robot_mass = pdr.apply_dr_to_model(model, data, handles, dr)
    actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr)
    encoder_bias = pdr.sample_encoder_bias(rng, dr.encoder_bias_max_rad)

    base_id = handles["base_id"]
    bjid = idx_cache["bjid"]
    qpos_idx = idx_cache["qpos_idx"]
    dof_idx = idx_cache["dof_idx"]
    act_idx = idx_cache["act_idx"]
    is_pos_joint = idx_cache["is_pos_joint"]
    trunk_gid = idx_cache["trunk_gid"]
    robot_geom_mask = idx_cache["robot_geom_mask"]

    mujoco.mj_resetData(model, data)
    adr = model.jnt_qposadr[bjid]
    data.qpos[adr + 0] = 0.0
    data.qpos[adr + 1] = 0.0
    data.qpos[adr + 2] = bundle.init_pos_z
    data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    for i in range(drv.NUM_JOINTS):
        data.qpos[qpos_idx[i]] = bundle.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(bundle.policy_dt / sim_dt)))
    max_steps = int(round(duration_s / sim_dt))

    obs_history = np.zeros(bundle.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = bundle.default_joint_pos.copy()
    for i in range(drv.NUM_JOINTS):
        if bundle.per_joint_kind[i] == "velocity":
            targets[i] = 0.0

    delay_buf: deque[np.ndarray] = deque(maxlen=16)
    ctrl_delay_buf: deque[np.ndarray] = deque(maxlen=4)

    cmd_vel = np.array([case["cmd_vx"], case["cmd_vy"], case["cmd_wz"]], dtype=np.float32)
    cmd_pose = bundle.default_pose_cmd.copy()

    push_vec = np.array([
        dr.push_force_n * math.cos(dr.push_angle_rad),
        dr.push_force_n * math.sin(dr.push_angle_rad),
        0.0,
    ], dtype=np.float64)

    max_tilt_deg = 0.0
    fell_tilt = False
    fell_trunk = False
    self_col_steps = 0

    ss_vx: list[float] = []
    ss_vy: list[float] = []
    ss_wz: list[float] = []
    ss_power: list[float] = []
    ss_wheel_w: list[float] = []
    ss_leg_tau: list[float] = []
    ss_stance_err: list[float] = []
    ss_motor_tau: list[np.ndarray] = []

    ss_start_pos: np.ndarray | None = None
    ss_start_yaw: float | None = None
    last_pos = data.xpos[base_id].copy()
    last_yaw = 0.0

    _est = getattr(bundle.module, "estimator", None)
    if hasattr(_est, "reset"):
        _est.reset()

    leg_cols = [i for i in range(drv.NUM_JOINTS) if i not in drv.WHEEL_COLUMN_IDX]
    term_clips = bundle.term_clips
    ang_scale = bundle.ang_vel_scale
    jvel_scale = bundle.joint_vel_scale
    grav_b_ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # Training-style heading loop on the yaw-rate command slot (see
    # drv.HeadingHold); only engaged with --heading-hold.
    hold = drv.HeadingHold.from_deploy_cfg(bundle.deploy_cfg, stiffness=heading_gain) if heading_hold else None

    for step in range(max_steps):
        if step % decimation == 0:
            jpos = data.qpos[qpos_idx].astype(np.float32)
            jvel = data.qvel[dof_idx].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[base_id])
            proj_grav = (rot.T @ grav_b_ref).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)
            joint_pos_rel = jpos - bundle.default_joint_pos
            cmd_obs = hold.apply(cmd_vel, float(drv._rpy_from_rot(rot)[2])) if hold is not None else cmd_vel

            av_n, pg_n, jp_n, jv_n = pdr.apply_obs_noise_and_bias(
                ang_vel, proj_grav, joint_pos_rel, jvel,
                encoder_bias, dr.obs_noise_scale, rng,
            )
            jvel_obs = jv_n[bundle.legacy_jvel_perm] if bundle.legacy_jvel_perm is not None else jv_n

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd_obs),
                _term("base_ang_vel", av_n, ang_scale),
                _term("projected_gravity", pg_n),
                _term("joint_pos_rel", jp_n),
                _term("joint_vel_rel", jvel_obs, jvel_scale),
                _term("last_action", last_action),
            ]
            if bundle.has_pose_cmd:
                parts.append(_term("pose_commands", cmd_pose))
            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed:
                if bundle.backfill_history:
                    obs_history = np.tile(current_obs, bundle.num_obs_history // bundle.num_one_step_obs)
                else:
                    obs_history = np.concatenate([
                        current_obs,
                        obs_history[: bundle.num_obs_history - bundle.num_one_step_obs],
                    ]).astype(np.float32)
                history_primed = True
            else:
                obs_history = np.concatenate([
                    current_obs,
                    obs_history[: bundle.num_obs_history - bundle.num_one_step_obs],
                ]).astype(np.float32)

            if not bundle.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0).astype(np.float32)

            net_in = drv._policy_input(
                obs_history, bundle.history_layout, bundle.num_one_step_obs, bundle.has_pose_cmd
            )
            with torch.inference_mode():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = bundle.module.act_inference(obs_t) if bundle.kind == "mlp" else bundle.module(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(actions)):
                actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
            if bundle.raw_action_clip is not None:
                actions = np.clip(actions, -bundle.raw_action_clip, bundle.raw_action_clip)
            last_action = actions.copy()

            new_targets = targets.copy()
            for a_i in range(drv.NUM_JOINTS):
                j = int(bundle.action_to_joint[a_i])
                if bundle.per_joint_kind[j] == "position":
                    raw_t = float(bundle.default_joint_pos[j]) + float(actions[a_i]) * float(bundle.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_i]) * float(bundle.per_joint_scale[j])
                new_targets[j] = float(np.clip(raw_t, bundle.target_lo[j], bundle.target_hi[j]))

            ctrl_delay_buf.append(new_targets)
            if dr.extra_control_delay > 0 and len(ctrl_delay_buf) > dr.extra_control_delay:
                targets = ctrl_delay_buf[-1 - dr.extra_control_delay]
            else:
                targets = new_targets

        # Physics actuator step with sub-step delay
        delay_buf.append(targets.copy())
        lag = min(int(dr.physics_delay_steps), len(delay_buf) - 1)
        eff_targets = delay_buf[-1 - lag]

        _q = data.qpos[qpos_idx]
        _dq = data.qvel[dof_idx]
        tau_des = np.where(
            is_pos_joint,
            kp_arr * (eff_targets - _q) + kd_arr * (-_dq),
            kd_arr * (eff_targets - _dq),
        )
        tau_app, _, _ = actuator.clip(tau_des, _dq)
        for i in range(drv.NUM_JOINTS):
            if act_idx[i] >= 0 and np.isfinite(tau_app[i]):
                data.ctrl[act_idx[i]] = float(tau_app[i])

        if dr.push_force_n > 0.0 and (dr.push_start_s <= data.time < dr.push_start_s + dr.push_dur_s):
            data.xfrc_applied[base_id, :3] = push_vec
        else:
            data.xfrc_applied[base_id, :3] = 0.0

        mujoco.mj_step(model, data)

        # Exact self-collision & trunk-contact check from data.contact
        hit_sc = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = c.geom1, c.geom2
            if robot_geom_mask[g1] and robot_geom_mask[g2]:
                hit_sc = True
            if trunk_gid >= 0 and (g1 == trunk_gid or g2 == trunk_gid):
                fell_trunk = True
        if hit_sc:
            self_col_steps += 1

        rot = drv._rot_from_quat(data.xquat[base_id])
        rpy = drv._rpy_from_rot(rot)
        tilt_deg = float(max(abs(math.degrees(rpy[0])), abs(math.degrees(rpy[1]))))
        if tilt_deg > max_tilt_deg:
            max_tilt_deg = tilt_deg
        if tilt_deg >= 70.0 or data.xpos[base_id][2] < 0.14:
            fell_tilt = True

        if step % decimation == 0 and data.time >= transient_s:
            lin_v = drv.root_link_lin_vel_b(data, base_id, rot)
            ang_v = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)
            yaw = float(rpy[2])
            if ss_start_pos is None:
                ss_start_pos = data.xpos[base_id].copy()
                ss_start_yaw = yaw
            last_pos = data.xpos[base_id].copy()
            last_yaw = yaw

            ss_vx.append(float(lin_v[0]))
            ss_vy.append(float(lin_v[1]))
            ss_wz.append(float(ang_v[2]))
            mech_p = float(np.sum(np.abs(data.qfrc_actuator[dof_idx] * _dq)))
            ss_power.append(mech_p)
            ss_wheel_w.append(float(np.mean(np.abs(_dq[drv.WHEEL_COLUMN_IDX]))))
            ss_leg_tau.append(float(np.mean(np.abs(data.qfrc_actuator[dof_idx[leg_cols]]))))
            ss_stance_err.append(float(np.sqrt(np.mean((_q[leg_cols] - bundle.default_joint_pos[leg_cols]) ** 2))))
            ss_motor_tau.append((np.abs(tau_app.astype(np.float32)) / TAU_LIMITS) * 100.0)

    fell = bool(fell_tilt or fell_trunk)
    vx_arr = np.asarray(ss_vx, dtype=np.float64)
    vy_arr = np.asarray(ss_vy, dtype=np.float64)
    wz_arr = np.asarray(ss_wz, dtype=np.float64)

    vx_mean = float(np.mean(vx_arr)) if vx_arr.size else 0.0
    vx_peak = float(np.max(vx_arr)) if vx_arr.size else 0.0
    vx_err_rms = float(np.sqrt(np.mean((vx_arr - cmd_vel[0]) ** 2))) if vx_arr.size else float("nan")
    vy_mean = float(np.mean(vy_arr)) if vy_arr.size else 0.0
    vy_abs_mean = float(np.mean(np.abs(vy_arr))) if vy_arr.size else 0.0
    wz_mean = float(np.mean(wz_arr)) if wz_arr.size else 0.0
    wz_abs_mean = float(np.mean(np.abs(wz_arr))) if wz_arr.size else 0.0

    if ss_start_pos is not None:
        disp_x = float(last_pos[0] - ss_start_pos[0])
        disp_y = float(last_pos[1] - ss_start_pos[1])
        progress_m = float(math.hypot(disp_x, disp_y))
        c0, s0 = math.cos(float(ss_start_yaw)), math.sin(float(ss_start_yaw))
        d_fwd = c0 * disp_x + s0 * disp_y
        d_lat = -s0 * disp_x + c0 * disp_y
        if case["case_type"] == "straight_dash":
            lat_drift_m = float(d_lat)
            path_drift_deg = float(math.degrees(math.atan2(d_lat, max(abs(d_fwd), 0.25))))
        else:
            lat_drift_m = float("nan")
            path_drift_deg = float("nan")
        dyaw = (last_yaw - float(ss_start_yaw) + math.pi) % (2.0 * math.pi) - math.pi
        heading_drift_deg = float(math.degrees(dyaw))
    else:
        progress_m = 0.0
        d_fwd = 0.0
        lat_drift_m = float("nan")
        path_drift_deg = float("nan")
        heading_drift_deg = float("nan")

    abs_lat_drift_m = abs(lat_drift_m) if math.isfinite(lat_drift_m) else float("nan")
    abs_path_drift_deg = abs(path_drift_deg) if math.isfinite(path_drift_deg) else float("nan")
    lat_drift_per_10m = (
        abs_lat_drift_m / max(abs(d_fwd), 1.0) * 10.0
        if (math.isfinite(abs_lat_drift_m) and ss_start_pos is not None)
        else float("nan")
    )

    ss_dur = max(duration_s - transient_s, 1e-6)
    power_mean = float(np.mean(ss_power)) if ss_power else float("nan")
    energy_j = power_mean * ss_dur if math.isfinite(power_mean) else float("nan")
    has_lin_cmd = math.hypot(float(cmd_vel[0]), float(cmd_vel[1])) >= 0.25
    cot = (
        energy_j / (robot_mass * G * progress_m)
        if (has_lin_cmd and progress_m > 0.5 and math.isfinite(energy_j))
        else float("nan")
    )

    is_extreme_corner = (abs(dr.payload_dx) >= 0.065 and abs(dr.payload_dy) >= 0.065 and dr.payload_kg >= 9.5)
    self_col_frac = float(self_col_steps) / max(max_steps, 1)
    any_self_col = bool(self_col_steps > 0)
    passed = (not fell) and (not any_self_col)

    if ss_motor_tau:
        tau_mat = np.asarray(ss_motor_tau, dtype=np.float32)
        motor_mean_pct = np.mean(tau_mat, axis=0)
        motor_peak_pct = np.max(tau_mat, axis=0)
    else:
        motor_mean_pct = np.zeros(16, dtype=np.float32)
        motor_peak_pct = np.zeros(16, dtype=np.float32)

    motor_fields = {}
    for l_idx, l_name in enumerate(LIMB_NAMES):
        for m_idx, m_name in enumerate(MOTOR_NAMES):
            k = l_idx * 4 + m_idx
            motor_fields[f"{l_name}_{m_name}_mean_pct"] = float(motor_mean_pct[k])
            motor_fields[f"{l_name}_{m_name}_peak_pct"] = float(motor_peak_pct[k])

    return {
        "iter_id": case["iter_id"],
        "terrain": case["terrain"],
        "case_type": case["case_type"],
        "cmd_vx": case["cmd_vx"],
        "cmd_vy": case["cmd_vy"],
        "cmd_wz": case["cmd_wz"],
        "passed": passed,
        "fell": fell,
        "fell_tilt": fell_tilt,
        "fell_trunk": fell_trunk,
        "any_self_col": any_self_col,
        "self_col_steps": self_col_steps,
        "self_col_frac": self_col_frac,
        "max_tilt_deg": max_tilt_deg,
        "vx_mean": vx_mean,
        "vx_peak": vx_peak,
        "vx_err_rms": vx_err_rms,
        "vy_mean": vy_mean,
        "vy_abs_mean": vy_abs_mean,
        "wz_mean": wz_mean,
        "wz_abs_mean": wz_abs_mean,
        "heading_drift_deg": heading_drift_deg,
        "abs_heading_drift_deg": abs(heading_drift_deg) if math.isfinite(heading_drift_deg) else float("nan"),
        "path_drift_deg": path_drift_deg,
        "abs_path_drift_deg": abs_path_drift_deg,
        "lateral_drift_m": lat_drift_m,
        "abs_lateral_drift_m": abs_lat_drift_m,
        "lat_drift_per_10m": lat_drift_per_10m,
        "progress_m": progress_m,
        "power_mean": power_mean,
        "cot": cot,
        "wheel_w_mean": float(np.mean(ss_wheel_w)) if ss_wheel_w else 0.0,
        "leg_tau_mean": float(np.mean(ss_leg_tau)) if ss_leg_tau else 0.0,
        "stance_err_rms": float(np.mean(ss_stance_err)) if ss_stance_err else float("nan"),
        "robot_mass_kg": robot_mass,
        "extreme_corner_load": is_extreme_corner,
        **motor_fields,
        **asdict(dr),
    }


# --------------------------------------------------------------------------- #
# Multiprocessing Worker Context
# --------------------------------------------------------------------------- #
_WORKER_CTX: dict = {}


def _init_worker(
    policy_path: str,
    deploy_cfg: str | None,
    skill: int,
    use_selector: bool,
    scene_paths: dict[str, str],
    duration_s: float,
    transient_s: float,
    heading_hold: bool = False,
    heading_gain: float = 2.0,
) -> None:
    torch.set_num_threads(1)
    bundle = pdr.load_policy_bundle(
        policy_path, deploy_cfg, skill=skill, use_selector=use_selector
    )
    models_by_terr = {}
    for terr, sp in scene_paths.items():
        model, handles = pdr.compile_model_with_payload_slot(sp)
        data = mujoco.MjData(model)
        bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
        qpos_idx = np.asarray(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in drv.POLICY_JOINT_NAMES],
            dtype=np.intp,
        )
        dof_idx = np.asarray(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
             for jn in drv.POLICY_JOINT_NAMES],
            dtype=np.intp,
        )
        act_idx = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
            for an in drv.POLICY_ACT_NAMES
        ]
        trunk_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
        robot_geom_mask = np.asarray(model.geom_bodyid) != 0
        idx_cache = {
            "bjid": bjid,
            "qpos_idx": qpos_idx,
            "dof_idx": dof_idx,
            "act_idx": act_idx,
            "is_pos_joint": np.asarray([k == "position" for k in bundle.per_joint_kind], dtype=bool),
            "trunk_gid": trunk_gid,
            "robot_geom_mask": robot_geom_mask,
        }
        models_by_terr[terr] = (model, data, handles, idx_cache)

    _WORKER_CTX["bundle"] = bundle
    _WORKER_CTX["models"] = models_by_terr
    _WORKER_CTX["duration_s"] = duration_s
    _WORKER_CTX["transient_s"] = transient_s
    _WORKER_CTX["heading_hold"] = bool(heading_hold)
    _WORKER_CTX["heading_gain"] = float(heading_gain)


def _worker_run(case: dict) -> dict:
    m, d, h, ic = _WORKER_CTX["models"][case["terrain"]]
    return run_single_iteration(
        m, d, h, ic,
        _WORKER_CTX["bundle"],
        case,
        _WORKER_CTX["duration_s"],
        _WORKER_CTX["transient_s"],
        heading_hold=_WORKER_CTX.get("heading_hold", False),
        heading_gain=_WORKER_CTX.get("heading_gain", 2.0),
    )


# --------------------------------------------------------------------------- #
# Aggregation & Plotting
# --------------------------------------------------------------------------- #
def _nanmean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize_by_key(rows: list[dict], group_key: str, order: list) -> list[dict]:
    out: list[dict] = []
    for val in order:
        sub = [r for r in rows if r[group_key] == val]
        if not sub:
            continue
        straight = [r for r in sub if r["case_type"] == "straight_dash"]
        corner = [r for r in straight if r["extreme_corner_load"]]
        out.append({
            group_key: val,
            "n_runs": len(sub),
            "pass_rate_pct": 100.0 * sum(r["passed"] for r in sub) / len(sub),
            "fall_rate_pct": 100.0 * sum(r["fell"] for r in sub) / len(sub),
            "self_col_rate_pct": 100.0 * sum(r["any_self_col"] for r in sub) / len(sub),
            "vx_mean": _nanmean([r["vx_mean"] for r in straight or sub]),
            "vx_err_rms": _nanmean([r["vx_err_rms"] for r in sub]),
            "max_tilt_deg_mean": _nanmean([r["max_tilt_deg"] for r in sub]),
            "abs_lat_drift_per_10m": _nanmean([r["lat_drift_per_10m"] for r in straight]),
            "abs_lat_drift_per_10m_corner": _nanmean([r["lat_drift_per_10m"] for r in corner]),
            "abs_heading_drift_deg": _nanmean([r["abs_heading_drift_deg"] for r in straight]),
            "abs_heading_drift_deg_corner": _nanmean([r["abs_heading_drift_deg"] for r in corner]),
            "abs_path_drift_deg": _nanmean([r["abs_path_drift_deg"] for r in straight]),
            "abs_path_drift_deg_corner": _nanmean([r["abs_path_drift_deg"] for r in corner]),
            "cot_mean": _nanmean([r["cot"] for r in sub]),
            **{
                f"{l}_{m}_mean_pct": _nanmean([r[f"{l}_{m}_mean_pct"] for r in sub if f"{l}_{m}_mean_pct" in r])
                for l in LIMB_NAMES for m in MOTOR_NAMES
            },
        })
    return out


def make_summary_plot(rows: list[dict], by_speed: list[dict], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.8))

    ax = axs[0, 0]
    straight = [r for r in rows if r["case_type"] == "straight_dash"]
    passed_r = [r for r in straight if r["passed"]]
    failed_r = [r for r in straight if not r["passed"]]
    if passed_r:
        ax.scatter([r["cmd_vx"] for r in passed_r], [r["vx_mean"] for r in passed_r],
                   s=24, alpha=0.65, color="#1f77b4", label="Passed (no fall, no self-col)")
    if failed_r:
        ax.scatter([r["cmd_vx"] for r in failed_r], [r["vx_mean"] for r in failed_r],
                   s=36, marker="x", color="#d62728", label="Failed (fall / self-col)")
    spds = [b["cmd_vx"] for b in by_speed]
    ax.plot(spds, [b["vx_mean"] for b in by_speed], "-o", color="#0b3c5d", lw=2.0, label="Bin mean vx")
    ax.plot([0, 7], [0, 7], "k--", lw=1.0, alpha=0.6, label="Ideal 1:1")
    ax.axhline(3.44, color="#888", ls=":", lw=1.0, label="Pure roll limit (3.44 m/s)")
    ax.set_xlabel("Commanded vx [m/s]")
    ax.set_ylabel("Achieved mean vx [m/s]")
    ax.set_title("Speed Tracking 0–7 m/s (Extreme PS DR)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    ax.plot(spds, [b["pass_rate_pct"] for b in by_speed], "-o", color="#2ca02c", lw=2.0, label="PS Pass % (no fall & no self-col)")
    ax.plot(spds, [b["fall_rate_pct"] for b in by_speed], "--s", color="#d62728", lw=1.6, label="Fall %")
    ax.plot(spds, [b["self_col_rate_pct"] for b in by_speed], ":^", color="#ff7f0e", lw=1.6, label="Self-Collision %")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Commanded vx [m/s]")
    ax.set_ylabel("Rate [%]")
    ax.set_title("Survival & Safety Compliance vs Speed")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    l1, = ax.plot(spds, [b["abs_lat_drift_per_10m"] for b in by_speed], "-o", color="#1f77b4", lw=2.0, label="Lat drift/10m (all)")
    l2, = ax.plot(spds, [b["abs_lat_drift_per_10m_corner"] for b in by_speed], "-s", color="#d62728", lw=1.8, label="Lat drift/10m (corner)")
    ax.set_xlabel("Commanded vx [m/s]")
    ax.set_ylabel("|Lateral drift| per 10 m [m]")
    ax.set_title("Straight-Line Drift (m/10m & Angle deg)")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    l3, = ax2.plot(spds, [b["abs_heading_drift_deg"] for b in by_speed], "--^", color="#2ca02c", lw=1.5, alpha=0.85, label="Heading drift [deg]")
    l4, = ax2.plot(spds, [b["abs_path_drift_deg"] for b in by_speed], ":d", color="#ff7f0e", lw=1.6, alpha=0.90, label="Path drift [deg]")
    ax2.set_ylabel("|Drift angle| [deg]")
    ax.legend(handles=[l1, l2, l3, l4], fontsize=7.5, loc="upper left")

    ax = axs[1, 1]
    ax.plot(spds, [b["cot_mean"] for b in by_speed], "-o", color="#9467bd", lw=2.0, label="Mean CoT")
    ax.set_xlabel("Commanded vx [m/s]")
    ax.set_ylabel("Cost of Transport  E / (m·g·d) [-]")
    ax.set_title("Cost of Transport (PS Formula) vs Speed")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def make_motor_utilization_plot(rows: list[dict], by_speed: list[dict], out_path: Path, title: str) -> None:
    """Generate a 4-subplot figure (one per limb: FL, FR, RL, RR) showing % motor torque utilization vs speed."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(14.0, 10.5))

    limb_info = [
        ("FL", "Front-Left Limb (FL)", axs[0, 0]),
        ("FR", "Front-Right Limb (FR)", axs[0, 1]),
        ("RL", "Rear-Left Limb (RL)", axs[1, 0]),
        ("RR", "Rear-Right Limb (RR)", axs[1, 1]),
    ]
    motor_specs = [
        ("hip", "Hip (Abduct 40 N·m)", "#1f77b4", "o-"),
        ("thigh", "Thigh (Pitch 40 N·m)", "#2ca02c", "s-"),
        ("calf", "Calf (Knee 80 N·m)", "#ff7f0e", "^-"),
        ("wheel", "Wheel (Drive 14 N·m)", "#d62728", "D-"),
    ]

    speeds = [b["cmd_vx"] for b in by_speed]

    for limb_key, limb_title, ax in limb_info:
        for m_key, m_label, color, style in motor_specs:
            means = []
            peaks = []
            for b in by_speed:
                sub = [r for r in rows if r["cmd_vx"] == b["cmd_vx"]]
                m_vals = [r[f"{limb_key}_{m_key}_mean_pct"] for r in sub if f"{limb_key}_{m_key}_mean_pct" in r]
                p_vals = [r[f"{limb_key}_{m_key}_peak_pct"] for r in sub if f"{limb_key}_{m_key}_peak_pct" in r]
                means.append(_nanmean(m_vals))
                peaks.append(_nanmean(p_vals))

            all_m = [r[f"{limb_key}_{m_key}_mean_pct"] for r in rows if f"{limb_key}_{m_key}_mean_pct" in r]
            all_p = [r[f"{limb_key}_{m_key}_peak_pct"] for r in rows if f"{limb_key}_{m_key}_peak_pct" in r]
            avg_val = np.nanmean(all_m) if all_m else 0.0
            pk_val = np.nanmax(all_p) if all_p else 0.0
            leg_label = f"{m_label} (avg {avg_val:.1f}%, pk {pk_val:.1f}%)"

            ax.plot(speeds, means, style, color=color, label=leg_label, linewidth=2.2, markersize=5)
            ax.plot(speeds, peaks, "--", color=color, alpha=0.35, linewidth=1.2)
            ax.fill_between(speeds, means, peaks, color=color, alpha=0.08)

        ax.axhline(100.0, color="darkred", linestyle=":", linewidth=1.5, alpha=0.75, label="100% Rated Limit")
        ax.set_title(limb_title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Commanded Speed vx [m/s]", fontsize=10)
        ax.set_ylabel("Motor Effort Utilized (% of Rated Limit)", fontsize=10)
        ax.set_xlim(-0.2, 7.2)
        ax.set_ylim(0, 115)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.92)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_motor_utilization_bars(rows: list[dict], out_path: Path, title: str) -> None:
    """Generate a 4-subplot grouped bar chart (one per limb: FL, FR, RL, RR) showing Mean & Peak % utilization."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(13.0, 9.5))

    limb_info = [
        ("FL", "Front-Left Limb (FL)", axs[0, 0]),
        ("FR", "Front-Right Limb (FR)", axs[0, 1]),
        ("RL", "Rear-Left Limb (RL)", axs[1, 0]),
        ("RR", "Rear-Right Limb (RR)", axs[1, 1]),
    ]
    motor_names = ["hip", "thigh", "calf", "wheel"]
    labels = ["Hip (40 N·m)", "Thigh (40 N·m)", "Calf (80 N·m)", "Wheel (14 N·m)"]
    x = np.arange(len(motor_names))
    width = 0.35

    for limb_key, limb_title, ax in limb_info:
        means = []
        peaks = []
        for m_key in motor_names:
            m_vals = [r[f"{limb_key}_{m_key}_mean_pct"] for r in rows if f"{limb_key}_{m_key}_mean_pct" in r]
            p_vals = [r[f"{limb_key}_{m_key}_peak_pct"] for r in rows if f"{limb_key}_{m_key}_peak_pct" in r]
            means.append(_nanmean(m_vals))
            peaks.append(_nanmean(p_vals))

        b1 = ax.bar(x - width / 2, means, width, label="Mean Utilization %", color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.8)
        b2 = ax.bar(x + width / 2, peaks, width, label="Peak Utilization %", color="#ff7f0e", alpha=0.85, edgecolor="black", linewidth=0.8)

        for bar in b1:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
        for bar in b2:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

        ax.axhline(100.0, color="darkred", linestyle=":", linewidth=1.5, alpha=0.7, label="100% Limit")
        ax.set_title(limb_title, fontsize=12, fontweight="bold", pad=8)
        ax.set_ylabel("Torque Utilized (% of Rated Limit)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 115)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    default_pol = pdr.find_default_policy()
    default_workers = max(1, os.cpu_count() or 1)
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--model", "--policy", "-m", "-p",
        dest="policy",
        type=str,
        default=str(default_pol) if default_pol else None,
        required=(default_pol is None),
        help="Path to .pt model/policy (MUJICA checkpoint, TorchScript final.pt, or stock MLP).",
    )
    ap.add_argument("--deploy-cfg", type=str, default=None, help="Optional deploy.yaml override.")
    ap.add_argument("--skill", type=int, default=0, help="MUJICA skill index (0=locomotion).")
    ap.add_argument("--selector", action="store_true", help="Use MUJICA skill selector if present.")
    ap.add_argument("--n-iters", type=int, default=200, help="Number of Monte Carlo evaluation iterations (default: 200).")
    ap.add_argument("--dr", choices=["extreme", "ps", "off"], default="extreme",
                    help="Domain Randomization severity (default: extreme).")
    ap.add_argument("--terrains", nargs="+", default=["flat", "obstacles", "uneven_long", "steps"],
                    choices=["flat", "obstacles", "steps", "uneven", "uneven_long", "stairs", "ps_gauntlet"],
                    help="Terrains rotated across the 200 iterations.")
    ap.add_argument("--duration", type=float, default=6.5, help="Episode length per iteration [s] (default: 6.5).")
    ap.add_argument("--transient", type=float, default=2.0, help="Initial acceleration transient discarded [s] (default: 2.0).")
    ap.add_argument("--workers", type=int, default=default_workers,
                    help=f"Parallel worker processes (default: all {default_workers} CPU cores; <=0 also uses all cores; 1 = serial).")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible 200-iter sweep.")
    ap.add_argument("--heading-hold", action=argparse.BooleanOptionalAction, default=False,
                    help="Close the yaw-rate command around the start heading like training's "
                         "heading_command (drv.HeadingHold). Cases with a non-zero yaw command "
                         "are unaffected.")
    ap.add_argument("--heading-gain", type=float, default=2.0,
                    help="HeadingHold stiffness [1/s] (training generator: 0.5; 2.0 measured best).")
    ap.add_argument("--out", type=str, default=None, help="Output folder.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    bundle = pdr.load_policy_bundle(
        args.policy, args.deploy_cfg, skill=args.skill, use_selector=args.selector
    )

    if args.out:
        out_dir = Path(args.out)
    else:
        run_name = bundle.policy_path.resolve().parent.name or "policy"
        ckpt_name = bundle.policy_path.stem
        out_dir = _SCRIPTS_DIR.parent / "analysis" / "ps_extreme_200" / run_name / ckpt_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-build scene XMLs on disk once so all workers read cleanly
    scene_paths = {
        terr: str(pdr.resolve_ps_scene(terr, seed=args.seed))
        for terr in args.terrains
    }
    cases = build_eval_schedule(args.n_iters, args.terrains, rng, dr_mode=args.dr)

    req_workers = default_workers if int(args.workers) <= 0 else int(args.workers)
    workers = max(1, min(req_workers, len(cases)))
    print(
        f"\n[EVAL-200] Model={bundle.policy_path} | n_iters={len(cases)} | dr={args.dr} | "
        f"terrains={args.terrains} | duration={args.duration}s | workers={workers}/{default_workers} cores\n"
        f"[EVAL-200] Writing results to {out_dir}"
    )

    t0 = time.perf_counter()
    rows: list[dict] = []

    if workers == 1:
        _init_worker(
            str(bundle.policy_path), args.deploy_cfg, args.skill, args.selector,
            scene_paths, args.duration, args.transient, args.heading_hold, args.heading_gain,
        )
        for k, case in enumerate(cases, start=1):
            rows.append(_worker_run(case))
            if k % 20 == 0 or k == len(cases):
                n_pass = sum(r["passed"] for r in rows)
                n_fall = sum(r["fell"] for r in rows)
                n_sc = sum(r["any_self_col"] for r in rows)
                print(
                    f"  [{k:3d}/{len(cases)}] pass={n_pass}/{k} ({100*n_pass/k:5.1f}%) | "
                    f"falls={n_fall} | self_col={n_sc} | elapsed={time.perf_counter()-t0:5.1f}s"
                )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(
                str(bundle.policy_path), args.deploy_cfg, args.skill, args.selector,
                scene_paths, args.duration, args.transient, args.heading_hold, args.heading_gain,
            ),
        ) as ex:
            for k, row in enumerate(ex.map(_worker_run, cases, chunksize=1), start=1):
                rows.append(row)
                if k % 20 == 0 or k == len(cases):
                    n_pass = sum(r["passed"] for r in rows)
                    n_fall = sum(r["fell"] for r in rows)
                    n_sc = sum(r["any_self_col"] for r in rows)
                    print(
                        f"  [{k:3d}/{len(cases)}] pass={n_pass}/{k} ({100*n_pass/k:5.1f}%) | "
                        f"falls={n_fall} | self_col={n_sc} | elapsed={time.perf_counter()-t0:5.1f}s"
                    )

    by_speed = summarize_by_key(rows, "cmd_vx", SPEED_BINS)
    by_terrain = summarize_by_key(rows, "terrain", args.terrains)

    write_csv(rows, out_dir / "runs.csv")
    write_csv(by_speed, out_dir / "summary_by_speed.csv")
    write_csv(by_terrain, out_dir / "summary_by_terrain.csv")

    straight = [r for r in rows if r["case_type"] == "straight_dash"]
    corner_loaded = [r for r in straight if r["extreme_corner_load"]]
    non_corner = [r for r in straight if not r["extreme_corner_load"]]
    zero_runs = [r for r in rows if r["case_type"] == "stand_zero"]

    scorecard = {
        "policy": str(bundle.policy_path),
        "n_iters": len(rows),
        "dr_mode": args.dr,
        "terrains": args.terrains,
        "pass_rate_pct": 100.0 * sum(r["passed"] for r in rows) / len(rows),
        "fall_rate_pct": 100.0 * sum(r["fell"] for r in rows) / len(rows),
        "self_collision_rate_pct": 100.0 * sum(r["any_self_col"] for r in rows) / len(rows),
        "max_achieved_mean_vx_mps": max((r["vx_mean"] for r in straight if r["passed"]), default=0.0),
        "max_achieved_peak_vx_mps": max((r["vx_peak"] for r in straight if r["passed"]), default=0.0),
        "overall_vx_err_rms": _nanmean([r["vx_err_rms"] for r in rows]),
        "overall_cot_mean": _nanmean([r["cot"] for r in rows]),
        "overall_max_tilt_deg": max((r["max_tilt_deg"] for r in rows), default=0.0),
        "straight_lat_drift_per_10m_mean": _nanmean([r["lat_drift_per_10m"] for r in straight]),
        "corner_load_lat_drift_per_10m_mean": _nanmean([r["lat_drift_per_10m"] for r in corner_loaded]),
        "non_corner_lat_drift_per_10m_mean": _nanmean([r["lat_drift_per_10m"] for r in non_corner]),
        "straight_heading_drift_deg_mean": _nanmean([r["abs_heading_drift_deg"] for r in straight]),
        "corner_load_heading_drift_deg_mean": _nanmean([r["abs_heading_drift_deg"] for r in corner_loaded]),
        "straight_path_drift_deg_mean": _nanmean([r["abs_path_drift_deg"] for r in straight]),
        "corner_load_path_drift_deg_mean": _nanmean([r["abs_path_drift_deg"] for r in corner_loaded]),
        "corner_load_pass_rate_pct": (100.0 * sum(r["passed"] for r in corner_loaded) / len(corner_loaded)) if corner_loaded else float("nan"),
        "zero_cmd_stance_err_rms": _nanmean([r["stance_err_rms"] for r in zero_runs]),
        "elapsed_s": time.perf_counter() - t0,
    }
    motor_summary = {}
    for l_key in LIMB_NAMES:
        motor_summary[l_key] = {}
        for m_key in MOTOR_NAMES:
            col_m = f"{l_key}_{m_key}_mean_pct"
            col_p = f"{l_key}_{m_key}_peak_pct"
            motor_summary[l_key][m_key] = {
                "mean_pct": _nanmean([r[col_m] for r in rows if col_m in r]),
                "peak_pct": max((r[col_p] for r in rows if col_p in r), default=0.0),
            }
    scorecard["motor_utilization_summary"] = motor_summary

    (out_dir / "report.json").write_text(json.dumps(scorecard, indent=2))

    make_summary_plot(
        rows,
        by_speed,
        out_dir / "ps_extreme_200.png",
        f"DHAV-1W 200-Iter Extreme PS DR Eval — {bundle.policy_path.name}",
    )
    make_motor_utilization_plot(
        rows,
        by_speed,
        out_dir / "motor_utilization_per_limb.png",
        f"DHAV-1W Motor Utilization (% of Rated Limit) vs Speed — {bundle.policy_path.name}",
    )
    make_motor_utilization_bars(
        rows,
        out_dir / "motor_utilization_bars.png",
        f"DHAV-1W 200-Iter Overall Motor Torque Utilization per Limb — {bundle.policy_path.name}",
    )

    print("\n" + "=" * 78)
    print("  200-ITERATION EXTREME PS DOMAIN RANDOMIZATION SCORECARD (0 -> 7 m/s)")
    print("=" * 78)
    print(f"  Overall PS Pass Rate (no fall & no self-col) : {scorecard['pass_rate_pct']:.1f}% ({sum(r['passed'] for r in rows)}/{len(rows)})")
    print(f"  Fall Rate (>=70deg tilt or trunk hit)        : {scorecard['fall_rate_pct']:.1f}%")
    print(f"  Self-Collision Rate                          : {scorecard['self_collision_rate_pct']:.1f}%")
    print(f"  Max Achieved Steady vx (passed runs)         : {scorecard['max_achieved_mean_vx_mps']:.2f} m/s (peak {scorecard['max_achieved_peak_vx_mps']:.2f} m/s)")
    print(f"  Mean CoT (PS formula)                        : {scorecard['overall_cot_mean']:.3f}")
    print(f"  Straight-Line Lat Drift / 10m (all)          : {scorecard['straight_lat_drift_per_10m_mean']:.2f} m | "
          f"Hdg Drift {scorecard['straight_heading_drift_deg_mean']:.1f} deg | Path Drift {scorecard['straight_path_drift_deg_mean']:.1f} deg")
    print(f"  Extreme Corner (>=10kg @ ±7,±7cm) Drift      : {scorecard['corner_load_lat_drift_per_10m_mean']:.2f} m/10m | "
          f"Hdg Drift {scorecard['corner_load_heading_drift_deg_mean']:.1f} deg | Path Drift {scorecard['corner_load_path_drift_deg_mean']:.1f} deg (pass {scorecard['corner_load_pass_rate_pct']:.1f}%)")
    print(f"  Zero-Cmd Stance Joint Err RMS                : {scorecard['zero_cmd_stance_err_rms']:.4f} rad")
    print("-" * 92)
    print("  cmd_vx | n  | pass% | fall% | sc%  | vx_meas | tilt_deg | lat/10m | corner/10m | hdg_deg | path_deg | CoT")
    for b in by_speed:
        print(
            f"  {b['cmd_vx']:5.1f}  | {b['n_runs']:2d} | {b['pass_rate_pct']:5.1f} | "
            f"{b['fall_rate_pct']:5.1f} | {b['self_col_rate_pct']:4.1f} | "
            f"{b['vx_mean']:7.2f} | {b['max_tilt_deg_mean']:8.1f} | "
            f"{b['abs_lat_drift_per_10m']:7.2f} | {b['abs_lat_drift_per_10m_corner']:10.2f} | "
            f"{b['abs_heading_drift_deg']:7.1f} | {b['abs_path_drift_deg']:8.1f} | "
            f"{b['cot_mean']:5.3f}"
        )
    print("-" * 78)
    print("  terrain     | n  | pass% | fall% | sc%  | vx_meas | tilt_deg | CoT")
    for bt in by_terrain:
        print(
            f"  {bt['terrain']:11s} | {bt['n_runs']:2d} | {bt['pass_rate_pct']:5.1f} | "
            f"{bt['fall_rate_pct']:5.1f} | {bt['self_col_rate_pct']:4.1f} | "
            f"{bt['vx_mean']:7.2f} | {bt['max_tilt_deg_mean']:8.1f} | {bt['cot_mean']:5.3f}"
        )
    print("=" * 78)
    print("\n" + "=" * 84)
    print("  MOTOR TORQUE UTILIZATION (% OF RATED LIMIT) ACROSS 200 ITERATIONS")
    print("=" * 84)
    print("  Limb | Motor Joint     | Rated Tau | 200-Run Mean % | 200-Run Peak % | At 7.0 m/s Mean %")
    print("  -----|-----------------|-----------|----------------|----------------|------------------")
    sub7 = [r for r in rows if r["cmd_vx"] == 7.0]
    for l_key, l_name in [("FL", "Front-Left"), ("FR", "Front-Right"), ("RL", "Rear-Left"), ("RR", "Rear-Right")]:
        for m_key, m_name, t_lim in [("hip", "Hip (Abduction)", 40), ("thigh", "Thigh (Pitch)", 40), ("calf", "Calf (Knee)", 80), ("wheel", "Wheel (Drive)", 14)]:
            col_m = f"{l_key}_{m_key}_mean_pct"
            col_p = f"{l_key}_{m_key}_peak_pct"
            mean_v = _nanmean([r[col_m] for r in rows if col_m in r])
            peak_v = max([r[col_p] for r in rows if col_p in r], default=0.0)
            at7_v = _nanmean([r[col_m] for r in sub7 if col_m in r])
            print(f"   {l_key}  | {m_name:15s} | {t_lim:4d} N·m  | {mean_v:13.1f}% | {peak_v:13.1f}% | {at7_v:15.1f}%")
        if l_key != "RR":
            print("  -----|-----------------|-----------|----------------|----------------|------------------")
    print("=" * 84)
    print(f"  Saved: {out_dir / 'runs.csv'}")
    print(f"         {out_dir / 'summary_by_speed.csv'}")
    print(f"         {out_dir / 'summary_by_terrain.csv'}")
    print(f"         {out_dir / 'report.json'}")
    print(f"         {out_dir / 'ps_extreme_200.png'}")
    print(f"         {out_dir / 'motor_utilization_per_limb.png'}")
    print(f"         {out_dir / 'motor_utilization_bars.png'}")


if __name__ == "__main__":
    main()
