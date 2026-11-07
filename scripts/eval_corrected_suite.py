#!/usr/bin/env python3
"""E3 Corrected Locomotion Evaluation Suite for DHAV-Hy (Baseline & ATRos).

Strictly incorporates all physical parameters and corrections from E3 Stage 1:
1. Total Robot Mass: 22.914 kg (Authoritative compiled MJCF subtreemass)
2. Wheel Radius: 0.086 m (Authoritative collision cylinder radius)
3. Actuator Torque Limits: Hip=40.0, Thigh=40.0, Calf=80.0, Wheel=14.0 Nm
4. Rigorous 5-Way Outcome Classification:
   - completed: Reached evaluation duration or 100m finish line while remaining upright and within bounds
   - fallen: Base contact termination or extreme chassis pitch/roll tilt (> 60 deg)
   - out_of_bounds: Lateral drift |y - y0| exceeds corridor boundary (3.0 m)
   - timed_out: Surpassed maximum duration without finishing distance while upright
   - sim_error: NaNs / Infs detected in states
5. Respawn Masking: Fallen, out-of-bounds, or errored episodes are masked so post-termination respawns do not bias steady-state kinematics
6. Comprehensive Protocols:
   - Protocol 1: Fixed-Speed Evaluation (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0 m/s)
   - Protocol 2: 5-Second Rolling-Average Sustainable-Speed Evaluation
   - Protocol 3: 100-Meter Sprint Evaluation from Rest
7. Complete Per-Episode Telemetry: Full distribution saved in JSON.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

# ==============================================================================
# AUTHORITATIVE DHAV-1W PHYSICAL CONSTANTS
# ==============================================================================
TOTAL_MASS_KG = 22.914
GRAVITY_MSS = 9.81
WHEEL_RADIUS_M = 0.086
WHEEL_MAX_SPEED_RAD_S = 40.0

# 16 Actuated Joints: FL, FR, RL, RR x [hip, thigh, calf, wheel]
WHEEL_INDICES = [3, 7, 11, 15]
LEG_INDICES = [i for i in range(16) if i not in WHEEL_INDICES]

TORQUE_LIMITS = [
    40.0, 40.0, 80.0, 14.0,  # FL
    40.0, 40.0, 80.0, 14.0,  # FR
    40.0, 40.0, 80.0, 14.0,  # RL
    40.0, 40.0, 80.0, 14.0,  # RR
]

CORRIDOR_HALF_WIDTH_M = 3.0


def setup_eval_env(
    task_id: str,
    checkpoint_path: str,
    num_envs: int = 128,
    device: str = "cuda:0",
    corridor_length_m: float = 480.0,
    episode_length_s: float = 60.0,
    seed: int = 42,
) -> tuple[Any, Any, Any, Any]:
    """Sets up the flat corridor evaluation environment with identical seed and conditions."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = episode_length_s
    env_cfg.seed = seed

    # Flat runway corridor
    if hasattr(env_cfg.scene.terrain, "terrain_generator") and env_cfg.scene.terrain.terrain_generator is not None:
        tg = env_cfg.scene.terrain.terrain_generator
        tg.num_rows = 20  # 480m runway corridor
        tg.border_width = 50.0
    env_cfg.scene.terrain.max_init_terrain_level = 0

    # Strict aligned spawning facing +x with zero yaw
    if hasattr(env_cfg, "events") and "reset_base" in env_cfg.events:
        rb = env_cfg.events["reset_base"]
        if hasattr(rb, "params") and "pose_range" in rb.params:
            rb.params["pose_range"]["yaw"] = (0.0, 0.0)
            rb.params["pose_range"]["x"] = (-0.05, 0.05)
            rb.params["pose_range"]["y"] = (-0.05, 0.05)

    # Sanitize observation policies
    if hasattr(env_cfg, "observations"):
        if "actor" in env_cfg.observations:
            env_cfg.observations["actor"].nan_policy = "sanitize"
        if "critic" in env_cfg.observations:
            env_cfg.observations["critic"].nan_policy = "sanitize"

    agent_cfg = load_rl_cfg(task_id)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(task_id)
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(checkpoint_path, load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    return env, runner, policy, env_cfg


def pin_fixed_command(cmd_term: Any, v_cmd: float) -> None:
    """Pins velocity command strictly to (+v_cmd, 0, 0) across all environments."""
    cmd_term.cfg.ranges.lin_vel_x = (v_cmd, v_cmd)
    cmd_term.cfg.ranges.lin_vel_y = (0.0, 0.0)
    cmd_term.cfg.ranges.ang_vel_z = (0.0, 0.0)
    cmd_term.cfg.resampling_time_range = (10000.0, 10000.0)
    cmd_term.cfg.rel_standing_envs = 0.0
    cmd_term.cfg.rel_world_envs = 0.0
    cmd_term.cfg.rel_heading_envs = 0.0
    cmd_term.cfg.heading_command = False
    cmd_term.cfg.rel_probe_envs = 0.0
    cmd_term.cfg.rel_atcap_envs = 0.0
    cmd_term.cfg.rel_lowspeed_envs = 0.0

    cmd_term.vel_command_b[:, 0] = v_cmd
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = 0.0
    cmd_term.vel_command_w[:, 0] = v_cmd
    cmd_term.vel_command_w[:, 1] = 0.0
    cmd_term.vel_command_w[:, 2] = 0.0

    cmd_term.is_standing_env[:] = False
    cmd_term.is_world_env[:] = False
    cmd_term.is_heading_env[:] = False
    cmd_term.is_probe_env[:] = False
    cmd_term.is_lowspeed_env[:] = False
    cmd_term.is_atcap_env[:] = False
    cmd_term.is_forward_env[:] = True


def evaluate_fixed_commands_corrected(
    env: Any,
    policy: Any,
    speeds: list[float] = [0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0],
    num_envs: int = 128,
    duration_s: float = 12.0,
    settle_s: float = 2.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
    corridor_half_width: float = CORRIDOR_HALF_WIDTH_M,
) -> dict[str, Any]:
    """Protocol 1: Fixed-speed commands with 5-way outcome classification & per-episode stats."""
    total_steps = int(duration_s / control_dt)
    settle_steps = int(settle_s / control_dt)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    tlim_tensor = torch.tensor(TORQUE_LIMITS, device=device)
    wheel_lim = tlim_tensor[WHEEL_INDICES]
    leg_lim = tlim_tensor[LEG_INDICES]

    results: dict[str, Any] = {}

    print("\n" + "=" * 120)
    print("PROTOCOL 1: CORRECTED FIXED-SPEED EVALUATION")
    print(f"Envs: {num_envs} | Duration: {duration_s}s (Settle: {settle_s}s) | Mass: {TOTAL_MASS_KG} kg | Radius: {WHEEL_RADIUS_M} m")
    print("=" * 120)
    print(
        f"{'Cmd':>5} | {'Achieved Mean +/- SD':>22} | {'Median':>7} | {'P95':>7} | {'Max Inst':>8} | "
        f"{'Rel Err':>7} | {'CoT':>6} | {'Comp %':>7} | {'Falls':>5} | {'OOB':>5} | {'Wheel w':>8} | {'Sat %':>6}"
    )
    print("-" * 120)

    for v_cmd in speeds:
        pin_fixed_command(cmd_term, v_cmd)
        uw.reset()
        obs = env.get_observations()
        pin_fixed_command(cmd_term, v_cmd)

        vx_w_history = []
        vx_b_history = []
        w_vel_history = []
        w_util_history = []
        l_util_history = []
        sat_history = []
        cot_history = []
        lat_drift_history = []
        heading_dev_history = []

        is_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
        is_oob = torch.zeros(num_envs, dtype=torch.bool, device=device)
        is_sim_err = torch.zeros(num_envs, dtype=torch.bool, device=device)

        init_y = robot.data.root_link_pos_w[:, 1].clone()

        for step in range(total_steps):
            pin_fixed_command(cmd_term, v_cmd)

            with torch.no_grad():
                act = policy(obs)
            obs, rew, dones, infos = env.step(act)

            pos = robot.data.root_link_pos_w
            vel_w = robot.data.root_link_lin_vel_w
            vel_b = robot.data.root_link_lin_vel_b

            # Check NaNs / Infs
            if torch.isnan(pos).any() or torch.isnan(vel_w).any() or torch.isinf(pos).any() or torch.isinf(vel_w).any():
                nan_mask = torch.isnan(pos).any(dim=1) | torch.isnan(vel_w).any(dim=1) | torch.isinf(pos).any(dim=1) | torch.isinf(vel_w).any(dim=1)
                is_sim_err = is_sim_err | nan_mask

            # Check falls
            if hasattr(uw, "reset_terminated"):
                is_fallen = is_fallen | uw.reset_terminated

            # Check out of bounds (corridor lateral deviation)
            lat_dev = torch.abs(pos[:, 1] - init_y)
            is_oob = is_oob | (lat_dev > corridor_half_width)

            # Record metrics
            vx_w = vel_w[:, 0]
            vx_b = vel_b[:, 0]
            jvel = torch.abs(robot.data.joint_vel)
            torques = torch.abs(robot.data.qfrc_actuator)

            w_vel = torch.mean(jvel[:, WHEEL_INDICES], dim=1)
            w_util = torch.mean(torques[:, WHEEL_INDICES] / wheel_lim, dim=1)
            l_util = torch.mean(torques[:, LEG_INDICES] / leg_lim, dim=1)
            is_sat = (torques >= 0.95 * tlim_tensor).any(dim=1).float()
            p_mech = torch.sum(torques * jvel, dim=1)
            cot = p_mech / (TOTAL_MASS_KG * GRAVITY_MSS * torch.clamp(vx_w, min=0.05))

            heading_dev = torch.abs(robot.data.heading_w) * (180.0 / np.pi)

            vx_w_history.append(vx_w.detach())
            vx_b_history.append(vx_b.detach())
            w_vel_history.append(w_vel.detach())
            w_util_history.append(w_util.detach())
            l_util_history.append(l_util.detach())
            sat_history.append(is_sat.detach())
            cot_history.append(cot.detach())
            lat_drift_history.append(lat_dev.detach())
            heading_dev_history.append(heading_dev.detach())

        # Classification
        # Failed = fallen OR out_of_bounds OR sim_error
        is_failed = is_fallen | is_oob | is_sim_err
        is_completed = ~is_failed

        n_comp = int(is_completed.sum().item())
        n_fall = int(is_fallen.sum().item())
        n_oob = int(is_oob.sum().item())
        n_err = int(is_sim_err.sum().item())

        vx_w_tensor = torch.stack(vx_w_history, dim=0)  # (T, N)
        vx_b_tensor = torch.stack(vx_b_history, dim=0)
        w_vel_tensor = torch.stack(w_vel_history, dim=0)
        w_util_tensor = torch.stack(w_util_history, dim=0)
        l_util_tensor = torch.stack(l_util_history, dim=0)
        sat_tensor = torch.stack(sat_history, dim=0)
        cot_tensor = torch.stack(cot_history, dim=0)
        lat_drift_tensor = torch.stack(lat_drift_history, dim=0)
        heading_dev_tensor = torch.stack(heading_dev_history, dim=0)

        # Steady-state slice
        ss_vx_w = vx_w_tensor[settle_steps:]
        ss_vx_b = vx_b_tensor[settle_steps:]
        ss_w_vel = w_vel_tensor[settle_steps:]
        ss_w_util = w_util_tensor[settle_steps:]
        ss_l_util = l_util_tensor[settle_steps:]
        ss_sat = sat_tensor[settle_steps:]
        ss_cot = cot_tensor[settle_steps:]
        ss_lat_drift = lat_drift_tensor[settle_steps:]
        ss_heading_dev = heading_dev_tensor[settle_steps:]

        # Per-episode outcomes for all N envs
        per_episode_outcomes = []
        for i in range(num_envs):
            if is_sim_err[i]:
                per_episode_outcomes.append("simulation_error")
            elif is_fallen[i]:
                per_episode_outcomes.append("fallen")
            elif is_oob[i]:
                per_episode_outcomes.append("out_of_bounds")
            else:
                per_episode_outcomes.append("completed")

        per_episode_vx_w = ss_vx_w.mean(dim=0).cpu().numpy().tolist()
        per_episode_cot = ss_cot.mean(dim=0).cpu().numpy().tolist()
        per_episode_lat_drift = ss_lat_drift.mean(dim=0).cpu().numpy().tolist()
        per_episode_heading_dev = ss_heading_dev.mean(dim=0).cpu().numpy().tolist()

        if n_comp > 0:
            c_vx_w = ss_vx_w[:, is_completed]
            c_vx_b = ss_vx_b[:, is_completed]
            mean_vx_w = float(c_vx_w.mean().item())
            std_vx_w = float(c_vx_w.std().item())
            median_vx_w = float(c_vx_w.median().item())
            p95_vx_w = float(torch.quantile(c_vx_w, 0.95).item())
            max_inst_vx_w = float(c_vx_w.max().item())

            mean_vx_b = float(c_vx_b.mean().item())
            tracking_rmse = float(torch.sqrt(torch.mean((c_vx_w - v_cmd) ** 2)).item())
            rel_err = abs(mean_vx_w - v_cmd) / v_cmd

            mean_cot = float(ss_cot[:, is_completed].mean().item())
            mean_w_vel = float(ss_w_vel[:, is_completed].mean().item())
            max_w_vel = float(ss_w_vel[:, is_completed].max().item())
            mean_w_util = float(ss_w_util[:, is_completed].mean().item()) * 100.0
            mean_l_util = float(ss_l_util[:, is_completed].mean().item()) * 100.0
            mean_sat = float(ss_sat[:, is_completed].mean().item()) * 100.0
            mean_lat_drift = float(ss_lat_drift[:, is_completed].mean().item())
            mean_heading_dev = float(ss_heading_dev[:, is_completed].mean().item())
        else:
            mean_vx_w = std_vx_w = median_vx_w = p95_vx_w = max_inst_vx_w = mean_vx_b = tracking_rmse = 0.0
            rel_err = 1.0
            mean_cot = float("inf")
            mean_w_vel = max_w_vel = mean_w_util = mean_l_util = mean_sat = mean_lat_drift = mean_heading_dev = 0.0

        res_entry = {
            "cmd_speed": v_cmd,
            "achieved_mean_vx_w": mean_vx_w,
            "achieved_std_vx_w": std_vx_w,
            "achieved_median_vx_w": median_vx_w,
            "achieved_p95_vx_w": p95_vx_w,
            "achieved_max_inst_vx_w": max_inst_vx_w,
            "achieved_mean_vx_b": mean_vx_b,
            "tracking_rmse": tracking_rmse,
            "relative_tracking_error": rel_err,
            "cost_of_transport": mean_cot,
            "completion_rate_pct": (n_comp / num_envs) * 100.0,
            "wheel_vel_mean_rad_s": mean_w_vel,
            "wheel_vel_max_rad_s": max_w_vel,
            "wheel_torque_util_pct": mean_w_util,
            "leg_torque_util_pct": mean_l_util,
            "actuator_saturation_pct": mean_sat,
            "mean_lateral_drift_m": mean_lat_drift,
            "mean_heading_dev_deg": mean_heading_dev,
            "outcomes": {
                "completed_count": n_comp,
                "completed_pct": (n_comp / num_envs) * 100.0,
                "fallen_count": n_fall,
                "fallen_pct": (n_fall / num_envs) * 100.0,
                "out_of_bounds_count": n_oob,
                "out_of_bounds_pct": (n_oob / num_envs) * 100.0,
                "sim_error_count": n_err,
                "sim_error_pct": (n_err / num_envs) * 100.0,
            },
            "per_episode_achieved_vx_w": per_episode_vx_w,
            "per_episode_cot": per_episode_cot,
            "per_episode_lateral_drift_m": per_episode_lat_drift,
            "per_episode_heading_dev_deg": per_episode_heading_dev,
            "per_episode_outcomes": per_episode_outcomes,
        }
        results[f"cmd_{v_cmd}"] = res_entry
        print(
            f"{v_cmd:5.1f} | {mean_vx_w:6.3f} +/- {std_vx_w:5.3f} | {median_vx_w:7.3f} | {p95_vx_w:7.3f} | {max_inst_vx_w:8.3f} | "
            f"{rel_err:7.3f} | {mean_cot:6.2f} | {(n_comp/num_envs)*100:6.1f}% | {n_fall:5d} | {n_oob:5d} | {mean_w_vel:8.1f} | {mean_sat:6.2f}%"
        )

    return results


def evaluate_sustainable_speed_corrected(
    env: Any,
    policy: Any,
    speeds: list[float] = [2.0, 3.0, 3.5, 4.0, 4.5, 5.0],
    num_envs: int = 128,
    duration_s: float = 15.0,
    window_s: float = 5.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
    corridor_half_width: float = CORRIDOR_HALF_WIDTH_M,
) -> dict[str, Any]:
    """Protocol 2: 5-second rolling-average sustained speed with strict outcome tracking."""
    total_steps = int(duration_s / control_dt)
    window_steps = int(window_s / control_dt)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    results: dict[str, Any] = {}

    print("\n" + "=" * 120)
    print("PROTOCOL 2: 5-SECOND SUSTAINABLE-SPEED EVALUATION")
    print(f"Rolling Window: {window_s}s ({window_steps} steps) | Duration: {duration_s}s | Speeds: {speeds} m/s")
    print("=" * 120)
    print(
        f"{'Cmd':>5} | {'Mean 5s Sustained':>18} | {'Median 5s':>10} | {'Best 5s':>8} | {'Duration >= 90%':>16} | "
        f"{'Pitch SD':>9} | {'Roll SD':>8} | {'Comp %':>7} | {'Falls':>5} | {'OOB':>5}"
    )
    print("-" * 120)

    for v_cmd in speeds:
        pin_fixed_command(cmd_term, v_cmd)
        uw.reset()
        obs = env.get_observations()
        pin_fixed_command(cmd_term, v_cmd)

        vx_w_series = []
        pitch_series = []
        roll_series = []
        heading_series = []

        is_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
        is_oob = torch.zeros(num_envs, dtype=torch.bool, device=device)
        is_sim_err = torch.zeros(num_envs, dtype=torch.bool, device=device)

        init_y = robot.data.root_link_pos_w[:, 1].clone()

        for step in range(total_steps):
            pin_fixed_command(cmd_term, v_cmd)

            with torch.no_grad():
                act = policy(obs)
            obs, rew, dones, infos = env.step(act)

            pos = robot.data.root_link_pos_w
            vel_w = robot.data.root_link_lin_vel_w

            if torch.isnan(pos).any() or torch.isnan(vel_w).any():
                is_sim_err = is_sim_err | torch.isnan(pos).any(dim=1) | torch.isnan(vel_w).any(dim=1)

            if hasattr(uw, "reset_terminated"):
                is_fallen = is_fallen | uw.reset_terminated

            lat_dev = torch.abs(pos[:, 1] - init_y)
            is_oob = is_oob | (lat_dev > corridor_half_width)

            vx_w = vel_w[:, 0].detach()
            g = robot.data.projected_gravity_b.detach()
            pitch = -torch.asin(torch.clamp(g[:, 0], -1.0, 1.0)) * (180.0 / np.pi)
            roll = torch.asin(torch.clamp(g[:, 1], -1.0, 1.0)) * (180.0 / np.pi)
            heading = robot.data.heading_w.detach() * (180.0 / np.pi)

            vx_w_series.append(vx_w)
            pitch_series.append(pitch)
            roll_series.append(roll)
            heading_series.append(heading)

        vx_w_tensor = torch.stack(vx_w_series, dim=0)  # (T, N)
        pitch_tensor = torch.stack(pitch_series, dim=0)
        roll_tensor = torch.stack(roll_series, dim=0)
        heading_tensor = torch.stack(heading_series, dim=0)

        # 1D box convolution for 5s rolling average
        kernel = torch.ones(1, 1, window_steps, device=device) / float(window_steps)
        vx_perm = vx_w_tensor.T.unsqueeze(1)  # (N, 1, T)
        rolling_vx = torch.nn.functional.conv1d(vx_perm, kernel).squeeze(1).T  # (T - window_steps + 1, N)

        max_5s_per_env, best_idx_per_env = torch.max(rolling_vx, dim=0)

        sustain_thresh = 0.90 * max_5s_per_env.unsqueeze(0)
        is_sustained = (vx_w_tensor >= sustain_thresh).float()
        sustained_duration_s = is_sustained.sum(dim=0) * control_dt

        pitch_sd_list, roll_sd_list, heading_sd_list = [], [], []
        for i in range(num_envs):
            b_idx = int(best_idx_per_env[i].item())
            w_pitch = pitch_tensor[b_idx : b_idx + window_steps, i]
            w_roll = roll_tensor[b_idx : b_idx + window_steps, i]
            w_head = heading_tensor[b_idx : b_idx + window_steps, i]
            pitch_sd_list.append(float(w_pitch.std().item()))
            roll_sd_list.append(float(w_roll.std().item()))
            heading_sd_list.append(float(w_head.std().item()))

        is_failed = is_fallen | is_oob | is_sim_err
        is_completed = ~is_failed

        n_comp = int(is_completed.sum().item())
        n_fall = int(is_fallen.sum().item())
        n_oob = int(is_oob.sum().item())
        n_err = int(is_sim_err.sum().item())

        per_env_sustain = max_5s_per_env.cpu().numpy().tolist()
        per_env_duration = sustained_duration_s.cpu().numpy().tolist()

        if n_comp > 0:
            surv_sustain = max_5s_per_env[is_completed]
            mean_5s = float(surv_sustain.mean().item())
            median_5s = float(surv_sustain.median().item())
            best_5s = float(surv_sustain.max().item())
            std_5s = float(surv_sustain.std().item())
            mean_dur = float(sustained_duration_s[is_completed].mean().item())
            mean_pitch_sd = float(np.mean(np.array(pitch_sd_list)[is_completed.cpu().numpy()]))
            mean_roll_sd = float(np.mean(np.array(roll_sd_list)[is_completed.cpu().numpy()]))
            mean_head_sd = float(np.mean(np.array(heading_sd_list)[is_completed.cpu().numpy()]))
        else:
            mean_5s = median_5s = best_5s = std_5s = mean_dur = mean_pitch_sd = mean_roll_sd = mean_head_sd = 0.0

        entry = {
            "cmd_speed": v_cmd,
            "mean_5s_sustained_vx": mean_5s,
            "median_5s_sustained_vx": median_5s,
            "best_5s_sustained_vx": best_5s,
            "std_5s_sustained_vx": std_5s,
            "mean_sustained_duration_s": mean_dur,
            "pitch_sd_deg": mean_pitch_sd,
            "roll_sd_deg": mean_roll_sd,
            "heading_sd_deg": mean_head_sd,
            "completion_rate_pct": (n_comp / num_envs) * 100.0,
            "outcomes": {
                "completed_count": n_comp,
                "fallen_count": n_fall,
                "out_of_bounds_count": n_oob,
                "sim_error_count": n_err,
            },
            "per_episode_5s_sustained_vx": per_env_sustain,
            "per_episode_sustained_duration_s": per_env_duration,
        }
        results[f"cmd_{v_cmd}"] = entry
        print(
            f"{v_cmd:5.1f} | {mean_5s:6.3f} +/- {std_5s:5.3f} | {median_5s:9.3f} | {best_5s:8.3f} | {mean_dur:14.2f} s | "
            f"{mean_pitch_sd:8.2f} | {mean_roll_sd:7.2f} | {(n_comp/num_envs)*100:6.1f}% | {n_fall:5d} | {n_oob:5d}"
        )

    return results


def evaluate_100m_sprint_corrected(
    env: Any,
    policy: Any,
    target_speed: float = 5.0,
    num_envs: int = 128,
    max_duration_s: float = 35.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
    corridor_half_width: float = CORRIDOR_HALF_WIDTH_M,
) -> dict[str, Any]:
    """Protocol 3: 100 m sprint evaluation with 5-way classification and per-episode finish times."""
    max_steps = int(max_duration_s / control_dt)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    print("\n" + "=" * 120)
    print("PROTOCOL 3: 100-METER SPRINT EVALUATION (CORRECTED)")
    print(f"Target Command: {target_speed} m/s along corridor | Timeout: {max_duration_s}s | Envs: {num_envs}")
    print("=" * 120)

    pin_fixed_command(cmd_term, target_speed)
    uw.reset()
    obs = env.get_observations()
    pin_fixed_command(cmd_term, target_speed)

    start_pos_x = robot.data.root_link_pos_w[:, 0].clone()
    start_pos_y = robot.data.root_link_pos_w[:, 1].clone()

    finished_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    is_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    is_oob = torch.zeros(num_envs, dtype=torch.bool, device=device)
    is_sim_err = torch.zeros(num_envs, dtype=torch.bool, device=device)

    finish_time_s = torch.full((num_envs,), float("nan"), device=device)
    t_50pct_speed = torch.full((num_envs,), float("nan"), device=device)
    t_90pct_speed = torch.full((num_envs,), float("nan"), device=device)
    peak_speed_per_env = torch.zeros(num_envs, device=device)
    lateral_drift_at_finish = torch.zeros(num_envs, device=device)
    heading_dev_sum = torch.zeros(num_envs, device=device)
    valid_steps = torch.zeros(num_envs, device=device)

    for step in range(max_steps):
        current_time_s = step * control_dt
        pin_fixed_command(cmd_term, target_speed)

        with torch.no_grad():
            act = policy(obs)
        obs, rew, dones, infos = env.step(act)

        pos_x = robot.data.root_link_pos_w[:, 0]
        pos_y = robot.data.root_link_pos_w[:, 1]
        dist_x = pos_x - start_pos_x
        lat_dev = torch.abs(pos_y - start_pos_y)
        vx_w = robot.data.root_link_lin_vel_w[:, 0]
        heading = torch.abs(robot.data.heading_w) * (180.0 / np.pi)

        # Detect sim error
        if torch.isnan(pos_x).any() or torch.isnan(vx_w).any():
            nan_m = (torch.isnan(pos_x) | torch.isnan(vx_w)) & ~finished_mask
            is_sim_err = is_sim_err | nan_m

        # Detect falls
        if hasattr(uw, "reset_terminated"):
            new_falls = uw.reset_terminated & ~finished_mask & ~is_sim_err
            is_fallen = is_fallen | new_falls

        # Detect out of bounds
        new_oob = (lat_dev > corridor_half_width) & ~finished_mask & ~is_fallen & ~is_sim_err
        is_oob = is_oob | new_oob

        active = ~finished_mask & ~is_fallen & ~is_oob & ~is_sim_err
        if not active.any():
            break

        peak_speed_per_env[active] = torch.maximum(peak_speed_per_env[active], vx_w[active])

        hit_50 = (vx_w >= 0.50 * target_speed) & active & torch.isnan(t_50pct_speed)
        hit_90 = (vx_w >= 0.90 * target_speed) & active & torch.isnan(t_90pct_speed)
        t_50pct_speed[hit_50] = current_time_s
        t_90pct_speed[hit_90] = current_time_s

        heading_dev_sum[active] += heading[active]
        valid_steps[active] += 1

        just_finished = (dist_x >= 100.0) & active
        if just_finished.any():
            finished_mask = finished_mask | just_finished
            finish_time_s[just_finished] = current_time_s
            lateral_drift_at_finish[just_finished] = lat_dev[just_finished]

    # Outcome classification
    is_timed_out = ~finished_mask & ~is_fallen & ~is_oob & ~is_sim_err

    n_comp = int(finished_mask.sum().item())
    n_fall = int(is_fallen.sum().item())
    n_oob = int(is_oob.sum().item())
    n_tout = int(is_timed_out.sum().item())
    n_err = int(is_sim_err.sum().item())

    # Per-episode sprint outcomes
    per_episode_outcomes = []
    for i in range(num_envs):
        if is_sim_err[i]:
            per_episode_outcomes.append("simulation_error")
        elif is_fallen[i]:
            per_episode_outcomes.append("fallen")
        elif is_oob[i]:
            per_episode_outcomes.append("out_of_bounds")
        elif finished_mask[i]:
            per_episode_outcomes.append("completed")
        else:
            per_episode_outcomes.append("timed_out")

    per_episode_finish_times = [float(t) if not math.isnan(t) else None for t in finish_time_s.cpu().numpy()]
    per_episode_peak_speeds = peak_speed_per_env.cpu().numpy().tolist()
    per_episode_lat_drifts = lateral_drift_at_finish.cpu().numpy().tolist()

    if n_comp > 0:
        fin_times = finish_time_s[finished_mask]
        mean_finish_time = float(fin_times.mean().item())
        min_finish_time = float(fin_times.min().item())
        median_finish_time = float(fin_times.median().item())
        std_finish_time = float(fin_times.std().item())

        avg_sprint_speed = 100.0 / fin_times
        mean_avg_speed = float(avg_sprint_speed.mean().item())
        median_avg_speed = float(avg_sprint_speed.median().item())
        max_avg_speed = float(avg_sprint_speed.max().item())

        mean_peak_speed = float(peak_speed_per_env[finished_mask].mean().item())
        max_peak_speed = float(peak_speed_per_env[finished_mask].max().item())

        t50_valid = t_50pct_speed[finished_mask & ~torch.isnan(t_50pct_speed)]
        mean_t50 = float(t50_valid.mean().item()) if t50_valid.numel() > 0 else 0.0

        t90_valid = t_90pct_speed[finished_mask & ~torch.isnan(t_90pct_speed)]
        mean_t90 = float(t90_valid.mean().item()) if t90_valid.numel() > 0 else 0.0

        mean_lat_drift = float(lateral_drift_at_finish[finished_mask].mean().item())
        v_steps = torch.clamp(valid_steps[finished_mask], min=1)
        mean_heading_dev = float((heading_dev_sum[finished_mask] / v_steps).mean().item())
    else:
        mean_finish_time = min_finish_time = median_finish_time = std_finish_time = 0.0
        mean_avg_speed = median_avg_speed = max_avg_speed = mean_peak_speed = max_peak_speed = 0.0
        mean_t50 = mean_t90 = mean_lat_drift = mean_heading_dev = 0.0

    sprint_res = {
        "target_speed": target_speed,
        "completion_rate_pct": (n_comp / num_envs) * 100.0,
        "mean_finish_time_s": mean_finish_time,
        "median_finish_time_s": median_finish_time,
        "min_finish_time_s": min_finish_time,
        "std_finish_time_s": std_finish_time,
        "mean_sprint_speed_m_s": mean_avg_speed,
        "median_sprint_speed_m_s": median_avg_speed,
        "max_sprint_speed_m_s": max_avg_speed,
        "mean_peak_instant_speed_m_s": mean_peak_speed,
        "max_peak_instant_speed_m_s": max_peak_speed,
        "mean_time_to_50pct_s": mean_t50,
        "mean_time_to_90pct_s": mean_t90,
        "mean_lateral_drift_m": mean_lat_drift,
        "mean_heading_dev_deg": mean_heading_dev,
        "outcomes": {
            "completed_count": n_comp,
            "completed_pct": (n_comp / num_envs) * 100.0,
            "fallen_count": n_fall,
            "fallen_pct": (n_fall / num_envs) * 100.0,
            "out_of_bounds_count": n_oob,
            "out_of_bounds_pct": (n_oob / num_envs) * 100.0,
            "timed_out_count": n_tout,
            "timed_out_pct": (n_tout / num_envs) * 100.0,
            "sim_error_count": n_err,
            "sim_error_pct": (n_err / num_envs) * 100.0,
        },
        "per_episode_finish_times_s": per_episode_finish_times,
        "per_episode_peak_speeds_m_s": per_episode_peak_speeds,
        "per_episode_lateral_drift_m": per_episode_lat_drifts,
        "per_episode_outcomes": per_episode_outcomes,
    }

    print(
        f"100m Sprint: Completed: {n_comp}/{num_envs} ({(n_comp/num_envs)*100:.1f}%) | "
        f"Finish Time: {mean_finish_time:.2f} +/- {std_finish_time:.2f} s (Best: {min_finish_time:.2f} s) | "
        f"Speed: {mean_avg_speed:.2f} m/s | Falls: {n_fall} | OOB: {n_oob} | Timeouts: {n_tout}"
    )

    return sprint_res


def export_markdown_summary(full_results: dict[str, Any], out_path: str) -> None:
    """Exports structured markdown summary report."""
    lines = [
        f"# Corrected Locomotion Evaluation Report: {full_results['task']}",
        f"- **Timestamp:** {full_results['timestamp']}",
        f"- **Checkpoint:** `{full_results['checkpoint']}`",
        f"- **Fleet Size:** {full_results['num_envs']} parallel environments",
        f"- **Authoritative Mass:** {TOTAL_MASS_KG} kg | **Wheel Radius:** {WHEEL_RADIUS_M} m",
        f"- **Torque Limits:** Hip=40 Nm, Thigh=40 Nm, Calf=80 Nm, Wheel=14 Nm",
        f"- **Corridor Half-Width:** {CORRIDOR_HALF_WIDTH_M} m\n",
    ]

    # Protocol 1 Table
    if "protocol_1_fixed" in full_results:
        p1 = full_results["protocol_1_fixed"]
        lines.extend([
            "## 1. Fixed-Command Performance & 5-Way Outcomes\n",
            "| Command (m/s) | Achieved Mean +/- SD (m/s) | Median | Max Inst | Rel Error | CoT | Completed % | Falls | OOB | Wheel w (rad/s) | Sat % |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, v in p1.items():
            lines.append(
                f"| {v['cmd_speed']:.1f} | {v['achieved_mean_vx_w']:.3f} +/- {v['achieved_std_vx_w']:.3f} | "
                f"{v['achieved_median_vx_w']:.3f} | {v['achieved_max_inst_vx_w']:.3f} | {v['relative_tracking_error']:.3f} | "
                f"{v['cost_of_transport']:.2f} | {v['completion_rate_pct']:.1f}% | {v['outcomes']['fallen_count']} | "
                f"{v['outcomes']['out_of_bounds_count']} | {v['wheel_vel_mean_rad_s']:.1f} | {v['actuator_saturation_pct']:.2f}% |"
            )

    # Protocol 2 Table
    if "protocol_2_sustain" in full_results:
        p2 = full_results["protocol_2_sustain"]
        lines.extend([
            "\n## 2. 5-Second Sustainable-Speed Performance\n",
            "| Command (m/s) | Mean 5s Sustained (m/s) | Median 5s | Best 5s | Duration >= 90% (s) | Pitch SD (deg) | Roll SD (deg) | Heading SD (deg) | Comp % |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, v in p2.items():
            lines.append(
                f"| {v['cmd_speed']:.1f} | {v['mean_5s_sustained_vx']:.3f} +/- {v['std_5s_sustained_vx']:.3f} | "
                f"{v['median_5s_sustained_vx']:.3f} | {v['best_5s_sustained_vx']:.3f} | {v['mean_sustained_duration_s']:.2f} s | "
                f"{v['pitch_sd_deg']:.2f} | {v['roll_sd_deg']:.2f} | {v['heading_sd_deg']:.2f} | {v['completion_rate_pct']:.1f}% |"
            )

    # Protocol 3
    if "protocol_3_sprint" in full_results:
        p3 = full_results["protocol_3_sprint"]
        lines.extend([
            "\n## 3. 100-Meter Sprint Performance (From Rest)\n",
            f"- **Target Commanded Speed:** {p3['target_speed']:.1f} m/s",
            f"- **100m Completion Rate:** **{p3['completion_rate_pct']:.1f}%** ({p3['outcomes']['completed_count']}/{full_results['num_envs']})",
            f"- **Average Speed Across 100m:** **{p3['mean_sprint_speed_m_s']:.2f} m/s** (Median: {p3['median_sprint_speed_m_s']:.2f} m/s, Max: {p3['max_sprint_speed_m_s']:.2f} m/s)",
            f"- **100m Finish Time:** **{p3['mean_finish_time_s']:.2f} +/- {p3['std_finish_time_s']:.2f} s** (Best: {p3['min_finish_time_s']:.2f} s, Median: {p3['median_finish_time_s']:.2f} s)",
            f"- **Peak Instantaneous Speed:** {p3['mean_peak_instant_speed_m_s']:.2f} m/s (Fleet Max: {p3['max_peak_instant_speed_m_s']:.2f} m/s)",
            f"- **Time to 50% Speed (2.5 m/s):** {p3['mean_time_to_50pct_s']:.2f} s",
            f"- **Time to 90% Speed (4.5 m/s):** {p3['mean_time_to_90pct_s']:.2f} s",
            f"- **Lateral Drift at 100m Line:** {p3['mean_lateral_drift_m']:.2f} m",
            f"- **Mean Heading Deviation:** {p3['mean_heading_dev_deg']:.2f} deg",
            f"- **Outcome Breakdown:** Falls: {p3['outcomes']['fallen_count']}, Out-of-bounds: {p3['outcomes']['out_of_bounds_count']}, Timeouts: {p3['outcomes']['timed_out_count']}, Sim Errors: {p3['outcomes']['sim_error_count']}\n",
        ])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[INFO] Markdown summary written to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="E3 Corrected Locomotion Evaluation Suite")
    parser.add_argument("--task", type=str, required=True, help="Task name")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "fixed", "sustain", "sprint"], help="Evaluation mode")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0], help="Speeds to test")
    parser.add_argument("--num-envs", type=int, default=128, help="Number of parallel envs")
    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--out-json", type=str, default="audit/eval_corrected_results.json", help="Output JSON path")
    parser.add_argument("--out-md", type=str, default=None, help="Output Markdown report path")
    args = parser.parse_args()

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    env, runner, policy, env_cfg = setup_eval_env(
        task_id=args.task,
        checkpoint_path=args.checkpoint,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
    )

    full_suite: dict[str, Any] = {
        "timestamp": now_str,
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_envs": args.num_envs,
        "device": args.device,
        "seed": args.seed,
        "authoritative_constants": {
            "mass_kg": TOTAL_MASS_KG,
            "wheel_radius_m": WHEEL_RADIUS_M,
            "gravity_m_s2": GRAVITY_MSS,
            "torque_limits_nm": TORQUE_LIMITS,
            "corridor_half_width_m": CORRIDOR_HALF_WIDTH_M,
        },
    }

    try:
        if args.mode in ("all", "fixed"):
            p1_res = evaluate_fixed_commands_corrected(
                env=env,
                policy=policy,
                speeds=args.speeds,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_1_fixed"] = p1_res

        if args.mode in ("all", "sustain"):
            sustain_speeds = [s for s in args.speeds if s >= 2.0] or args.speeds
            p2_res = evaluate_sustainable_speed_corrected(
                env=env,
                policy=policy,
                speeds=sustain_speeds,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_2_sustain"] = p2_res

        if args.mode in ("all", "sprint"):
            p3_res = evaluate_100m_sprint_corrected(
                env=env,
                policy=policy,
                target_speed=5.0,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_3_sprint"] = p3_res

    finally:
        env.close()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(full_suite, f, indent=2)
    print(f"\n[INFO] Detailed corrected evaluation results saved to: {args.out_json}")

    if args.out_md:
        export_markdown_summary(full_suite, args.out_md)


if __name__ == "__main__":
    main()
