#!/usr/bin/env python3
"""Comprehensive High-Speed Locomotion Evaluation Suite for DHAV-Hy (E2).

Rigorous evaluation pipeline addressing the 4 core evaluation mandates:
1. Fixed-Command Evaluation:
   - Commands: [0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0] m/s
   - Records: mean, median, max instantaneous, p95, std, tracking RMSE,
     relative tracking error, CoT, fall rate, completion rate, wheel angular velocity,
     separate wheel and leg torque utilization, and hard saturation rate.
2. Sustainable-Speed Evaluation:
   - 5.0-second rolling-average forward velocity window.
   - Highest 5-second rolling-average speed.
   - Duration that speed is maintained within 10% of maximum.
   - Instability metrics (attitude and heading variance) and fall tracking during sustain interval.
3. 100 m Sprint Evaluation:
   - Time to finish 100 m on flat terrain corridor from rest.
   - Average speed over the full 100 m distance.
   - Peak instantaneous speed, acceleration profile (time to 50% and 90% target speed).
   - Heading deviation and lateral drift.
   - Completion rate and falls.
4. Metric Correctness:
   - Evaluates forward velocity along intended corridor direction (world +x) and body frame.
   - Excludes initial settling transient from steady-state metrics.
   - Masks fallen/terminated environments so failures do not bias steady-state kinematics.
   - Preserves complete per-environment results in JSON output.

Usage:
  python scripts/eval_fixed_speed_suite.py \
      --task xTerra-Mjlab-Velocity-ATRos-Dhav1w-E2 \
      --checkpoint <path_to_model.pt> \
      --mode all \
      --device cuda:0 \
      --num-envs 128 \
      --out-json audit/eval_results.json \
      --out-md audit/eval_summary.md
"""

from __future__ import annotations

import argparse
import json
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

# DHAV-Hy Physical Parameters
TOTAL_MASS_KG = 24.20
GRAVITY_MSS = 9.81
WHEEL_RADIUS_M = 0.105

# Joint indices: 4 corners x 4 joints = 16 DoF
# FL: 0=hip, 1=thigh, 2=calf, 3=wheel
# FR: 4=hip, 5=thigh, 6=calf, 7=wheel
# RL: 8=hip, 9=thigh, 10=calf, 11=wheel
# RR: 12=hip, 13=thigh, 14=calf, 15=wheel
WHEEL_INDICES = [3, 7, 11, 15]
LEG_INDICES = [i for i in range(16) if i not in WHEEL_INDICES]

# Actuator torque limits (Nm): hip=35, thigh=45, calf=80, wheel=14
TORQUE_LIMITS = [
    35.0, 45.0, 80.0, 14.0,
    35.0, 45.0, 80.0, 14.0,
    35.0, 45.0, 80.0, 14.0,
    35.0, 45.0, 80.0, 14.0,
]


def setup_eval_env(
    task_id: str,
    checkpoint_path: str,
    num_envs: int = 128,
    device: str = "cuda:0",
    corridor_length_m: float = 480.0,
    episode_length_s: float = 60.0,
) -> tuple[Any, Any, Any, Any]:
    """Sets up the standardized flat corridor evaluation environment."""
    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = episode_length_s

    # Ensure full 480m flat runway corridor is available
    if hasattr(env_cfg.scene.terrain, "terrain_generator") and env_cfg.scene.terrain.terrain_generator is not None:
        tg = env_cfg.scene.terrain.terrain_generator
        tg.num_rows = 20  # 20 rows x 24m = 480m corridor
        tg.border_width = 50.0
    env_cfg.scene.terrain.max_init_terrain_level = 0  # Spawn at row 0 facing +x

    # Ensure robot spawns aligned with corridor (+x) with zero yaw
    if hasattr(env_cfg, "events") and "reset_base" in env_cfg.events:
        rb = env_cfg.events["reset_base"]
        if hasattr(rb, "params") and "pose_range" in rb.params:
            rb.params["pose_range"]["yaw"] = (0.0, 0.0)
            rb.params["pose_range"]["x"] = (-0.1, 0.1)
            rb.params["pose_range"]["y"] = (-0.1, 0.1)

    # Ensure observation sanitization is active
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
    """Pins velocity command strictly to (+v_cmd, 0, 0) across ALL environments and sub-lanes."""
    # Disable sub-lane randomizations and standing modes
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

    # Force tensors strictly to forward command
    cmd_term.vel_command_b[:, 0] = v_cmd
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = 0.0
    cmd_term.vel_command_w[:, 0] = v_cmd
    cmd_term.vel_command_w[:, 1] = 0.0
    cmd_term.vel_command_w[:, 2] = 0.0

    # Clear all sub-lane flags
    cmd_term.is_standing_env[:] = False
    cmd_term.is_world_env[:] = False
    cmd_term.is_heading_env[:] = False
    cmd_term.is_probe_env[:] = False
    cmd_term.is_lowspeed_env[:] = False
    cmd_term.is_atcap_env[:] = False
    cmd_term.is_forward_env[:] = True


def evaluate_fixed_commands(
    env: Any,
    policy: Any,
    speeds: list[float] = [0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0],
    num_envs: int = 128,
    duration_s: float = 12.0,
    settle_s: float = 2.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Protocol 1: Evaluates fixed speed commands across steady-state locomotion."""
    total_steps = int(duration_s / control_dt)
    settle_steps = int(settle_s / control_dt)
    measure_steps = total_steps - settle_steps

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    tlim_tensor = torch.tensor(TORQUE_LIMITS, device=device)
    wheel_lim = tlim_tensor[WHEEL_INDICES]
    leg_lim = tlim_tensor[LEG_INDICES]

    results: dict[str, Any] = {}

    print("\n" + "=" * 120)
    print("PROTOCOL 1: FIXED-COMMAND STEADY-STATE EVALUATION")
    print(f"Commands: {speeds} m/s | Duration: {duration_s}s (Settling: {settle_s}s, Measuring: {duration_s - settle_s}s)")
    print("=" * 120)
    print(
        f"{'Cmd':>5} | {'Achieved Mean (m/s)':>19} | {'Median':>7} | {'P95':>7} | {'Max Inst':>8} | "
        f"{'RelErr':>7} | {'CoT':>6} | {'Surv (%)':>8} | {'Wheel w':>8} | {'Wheel Util':>10} | {'Leg Util':>8} | {'Sat (%)':>7}"
    )
    print("-" * 120)

    for v_cmd in speeds:
        pin_fixed_command(cmd_term, v_cmd)
        uw.reset()
        obs = env.get_observations()
        pin_fixed_command(cmd_term, v_cmd)

        # Per-environment step history across measurement window
        vx_w_history = []
        vx_b_history = []
        w_vel_history = []
        w_util_history = []
        l_util_history = []
        cot_history = []
        sat_history = []
        fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)

        for step in range(total_steps):
            pin_fixed_command(cmd_term, v_cmd)

            with torch.no_grad():
                act = policy(obs)
            obs, rew, dones, infos = env.step(act)

            # Detect falls / resets
            if hasattr(uw, "reset_terminated"):
                fell_mask = fell_mask | uw.reset_terminated

            # Record steady-state metrics only after settling period
            if step >= settle_steps:
                # Forward velocity: world +x is the corridor travel direction
                vx_w = robot.data.root_link_lin_vel_w[:, 0]
                vx_b = robot.data.root_link_lin_vel_b[:, 0]

                jvel = torch.abs(robot.data.joint_vel)
                torques = torch.abs(robot.data.qfrc_actuator)

                # Wheel & leg metrics
                w_vel = torch.mean(jvel[:, WHEEL_INDICES], dim=1)
                w_util = torch.mean(torques[:, WHEEL_INDICES] / wheel_lim, dim=1)
                l_util = torch.mean(torques[:, LEG_INDICES] / leg_lim, dim=1)

                is_sat = (torques >= 0.95 * tlim_tensor).any(dim=1).float()
                p_mech = torch.sum(torques * jvel, dim=1)
                cot = p_mech / (TOTAL_MASS_KG * GRAVITY_MSS * torch.clamp(vx_w, min=0.05))

                vx_w_history.append(vx_w.detach())
                vx_b_history.append(vx_b.detach())
                w_vel_history.append(w_vel.detach())
                w_util_history.append(w_util.detach())
                l_util_history.append(l_util.detach())
                sat_history.append(is_sat.detach())
                cot_history.append(cot.detach())

        # Stack over measurement window: shape (measure_steps, num_envs)
        vx_w_tensor = torch.stack(vx_w_history, dim=0)  # (T, N)
        vx_b_tensor = torch.stack(vx_b_history, dim=0)
        w_vel_tensor = torch.stack(w_vel_history, dim=0)
        w_util_tensor = torch.stack(w_util_history, dim=0)
        l_util_tensor = torch.stack(l_util_history, dim=0)
        cot_tensor = torch.stack(cot_history, dim=0)
        sat_tensor = torch.stack(sat_history, dim=0)

        # Separate surviving vs fallen environments
        surviving_mask = ~fell_mask
        completion_rate = float(surviving_mask.float().mean().item()) * 100.0
        fall_rate = 100.0 - completion_rate

        # Mask steady-state statistics by surviving environments to avoid zero/tumbling bias
        if surviving_mask.any():
            surv_vx_w = vx_w_tensor[:, surviving_mask]
            surv_vx_b = vx_b_tensor[:, surviving_mask]
            surv_w_vel = w_vel_tensor[:, surviving_mask]
            surv_w_util = w_util_tensor[:, surviving_mask]
            surv_l_util = l_util_tensor[:, surviving_mask]
            surv_cot = cot_tensor[:, surviving_mask]
            surv_sat = sat_tensor[:, surviving_mask]

            mean_vx_w = float(surv_vx_w.mean().item())
            std_vx_w = float(surv_vx_w.std().item())
            median_vx_w = float(surv_vx_w.median().item())
            p95_vx_w = float(torch.quantile(surv_vx_w, 0.95).item())
            max_inst_vx_w = float(surv_vx_w.max().item())

            mean_vx_b = float(surv_vx_b.mean().item())
            tracking_rmse = float(torch.sqrt(torch.mean((surv_vx_w - v_cmd) ** 2)).item())
            relative_tracking_error = abs(mean_vx_w - v_cmd) / v_cmd

            mean_cot = float(surv_cot.mean().item())
            mean_w_vel = float(surv_w_vel.mean().item())
            max_w_vel = float(surv_w_vel.max().item())
            mean_w_util = float(surv_w_util.mean().item()) * 100.0
            mean_l_util = float(surv_l_util.mean().item()) * 100.0
            mean_sat = float(surv_sat.mean().item()) * 100.0

            # Per-environment summary metrics
            per_env_vx_w = surv_vx_w.mean(dim=0).cpu().numpy().tolist()
            per_env_cot = surv_cot.mean(dim=0).cpu().numpy().tolist()
        else:
            mean_vx_w = std_vx_w = median_vx_w = p95_vx_w = max_inst_vx_w = 0.0
            mean_vx_b = tracking_rmse = 0.0
            relative_tracking_error = 1.0
            mean_cot = float("inf")
            mean_w_vel = max_w_vel = mean_w_util = mean_l_util = mean_sat = 0.0
            per_env_vx_w = []
            per_env_cot = []

        res_entry = {
            "cmd_speed": v_cmd,
            "achieved_mean_vx_w": mean_vx_w,
            "achieved_std_vx_w": std_vx_w,
            "achieved_median_vx_w": median_vx_w,
            "achieved_p95_vx_w": p95_vx_w,
            "achieved_max_inst_vx_w": max_inst_vx_w,
            "achieved_mean_vx_b": mean_vx_b,
            "tracking_rmse": tracking_rmse,
            "relative_tracking_error": relative_tracking_error,
            "cost_of_transport": mean_cot,
            "survival_rate": completion_rate,
            "fall_rate": fall_rate,
            "wheel_vel_mean_rad_s": mean_w_vel,
            "wheel_vel_max_rad_s": max_w_vel,
            "wheel_torque_util_pct": mean_w_util,
            "leg_torque_util_pct": mean_l_util,
            "actuator_saturation_pct": mean_sat,
            "per_env_vx_w": per_env_vx_w,
            "per_env_cot": per_env_cot,
        }
        results[f"cmd_{v_cmd}"] = res_entry

        print(
            f"{v_cmd:5.1f} | {mean_vx_w:6.3f} +/- {std_vx_w:5.3f} | {median_vx_w:7.3f} | {p95_vx_w:7.3f} | {max_inst_vx_w:8.3f} | "
            f"{relative_tracking_error:7.3f} | {mean_cot:6.2f} | {completion_rate:7.1f}% | {mean_w_vel:8.1f} | "
            f"{mean_w_util:9.1f}% | {mean_l_util:7.1f}% | {mean_sat:6.2f}%"
        )

    return results


def evaluate_sustainable_speed(
    env: Any,
    policy: Any,
    speeds: list[float] = [2.0, 3.0, 3.5, 4.0, 4.5, 5.0],
    num_envs: int = 128,
    duration_s: float = 15.0,
    window_s: float = 5.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Protocol 2: Evaluates 5-second rolling-average sustained speed and stability."""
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
        f"{'Cmd':>5} | {'Highest 5s Sustained':>20} | {'Duration >= 90% (s)':>19} | "
        f"{'Pitch SD (deg)':>14} | {'Roll SD (deg)':>13} | {'Heading Drift SD':>16} | {'Falls (%)':>9}"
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
        fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)

        for step in range(total_steps):
            pin_fixed_command(cmd_term, v_cmd)

            with torch.no_grad():
                act = policy(obs)
            obs, rew, dones, infos = env.step(act)

            if hasattr(uw, "reset_terminated"):
                fell_mask = fell_mask | uw.reset_terminated

            # Record kinematics
            vx_w = robot.data.root_link_lin_vel_w[:, 0].detach()
            # Projected gravity: [gx, gy, gz] = [-sin(theta), sin(phi)cos(theta), -cos(phi)cos(theta)]
            g = robot.data.projected_gravity_b.detach()
            pitch = -torch.asin(torch.clamp(g[:, 0], -1.0, 1.0)) * (180.0 / np.pi)
            roll = torch.asin(torch.clamp(g[:, 1], -1.0, 1.0)) * (180.0 / np.pi)
            heading = robot.data.heading_w.detach() * (180.0 / np.pi)

            vx_w_series.append(vx_w)
            pitch_series.append(pitch)
            roll_series.append(roll)
            heading_series.append(heading)

        # Tensor shapes: (total_steps, num_envs)
        vx_w_tensor = torch.stack(vx_w_series, dim=0)
        pitch_tensor = torch.stack(pitch_series, dim=0)
        roll_tensor = torch.stack(roll_series, dim=0)
        heading_tensor = torch.stack(heading_series, dim=0)

        # Compute 5-second rolling average forward velocity
        # 1D box convolution along time dimension: kernel size window_steps
        kernel = torch.ones(1, 1, window_steps, device=device) / float(window_steps)
        vx_perm = vx_w_tensor.T.unsqueeze(1)  # (N, 1, T)
        rolling_vx = torch.nn.functional.conv1d(vx_perm, kernel).squeeze(1).T  # (T - window_steps + 1, N)

        # For each environment, find highest 5s rolling average speed
        max_5s_per_env, best_idx_per_env = torch.max(rolling_vx, dim=0)

        # Duration maintained within 10% of maximum 5s sustained speed
        # Sustained threshold = 0.90 * max_5s_per_env
        sustain_thresh = 0.90 * max_5s_per_env.unsqueeze(0)  # (1, N)
        is_sustained = (vx_w_tensor >= sustain_thresh).float()  # (T, N)
        sustained_duration_s = (is_sustained.sum(dim=0) * control_dt)

        # Instability metrics: SD during the best 5-second window
        pitch_sd_list = []
        roll_sd_list = []
        heading_sd_list = []
        for i in range(num_envs):
            b_idx = int(best_idx_per_env[i].item())
            w_pitch = pitch_tensor[b_idx : b_idx + window_steps, i]
            w_roll = roll_tensor[b_idx : b_idx + window_steps, i]
            w_head = heading_tensor[b_idx : b_idx + window_steps, i]
            pitch_sd_list.append(float(w_pitch.std().item()))
            roll_sd_list.append(float(w_roll.std().item()))
            heading_sd_list.append(float(w_head.std().item()))

        surviving_mask = ~fell_mask
        fall_rate = float(fell_mask.float().mean().item()) * 100.0

        if surviving_mask.any():
            mean_5s_sustain = float(max_5s_per_env[surviving_mask].mean().item())
            std_5s_sustain = float(max_5s_per_env[surviving_mask].std().item())
            mean_sustain_duration = float(sustained_duration_s[surviving_mask].mean().item())
            mean_pitch_sd = float(np.mean(np.array(pitch_sd_list)[surviving_mask.cpu().numpy()]))
            mean_roll_sd = float(np.mean(np.array(roll_sd_list)[surviving_mask.cpu().numpy()]))
            mean_heading_sd = float(np.mean(np.array(heading_sd_list)[surviving_mask.cpu().numpy()]))
            per_env_sustain = max_5s_per_env[surviving_mask].cpu().numpy().tolist()
            per_env_duration = sustained_duration_s[surviving_mask].cpu().numpy().tolist()
        else:
            mean_5s_sustain = std_5s_sustain = mean_sustain_duration = 0.0
            mean_pitch_sd = mean_roll_sd = mean_heading_sd = 0.0
            per_env_sustain = []
            per_env_duration = []

        entry = {
            "cmd_speed": v_cmd,
            "mean_5s_sustained_vx": mean_5s_sustain,
            "std_5s_sustained_vx": std_5s_sustain,
            "mean_sustained_duration_s": mean_sustain_duration,
            "pitch_sd_deg": mean_pitch_sd,
            "roll_sd_deg": mean_roll_sd,
            "heading_sd_deg": mean_heading_sd,
            "fall_rate": fall_rate,
            "per_env_5s_sustained": per_env_sustain,
            "per_env_duration_s": per_env_duration,
        }
        results[f"cmd_{v_cmd}"] = entry

        print(
            f"{v_cmd:5.1f} | {mean_5s_sustain:6.3f} +/- {std_5s_sustain:5.3f} m/s | "
            f"{mean_sustain_duration:17.2f} s | {mean_pitch_sd:14.2f} | {mean_roll_sd:13.2f} | "
            f"{mean_heading_sd:16.2f} | {fall_rate:8.1f}%"
        )

    return results


def evaluate_100m_sprint(
    env: Any,
    policy: Any,
    target_speed: float = 5.0,
    num_envs: int = 128,
    max_duration_s: float = 35.0,
    control_dt: float = 0.02,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Protocol 3: Evaluates 100 m sprint performance from rest on flat terrain."""
    max_steps = int(max_duration_s / control_dt)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    print("\n" + "=" * 120)
    print("PROTOCOL 3: 100-METER SPRINT EVALUATION FROM REST")
    print(f"Target Command: {target_speed} m/s along corridor | Timeout: {max_duration_s}s | Envs: {num_envs}")
    print("=" * 120)

    pin_fixed_command(cmd_term, target_speed)
    uw.reset()
    obs = env.get_observations()
    pin_fixed_command(cmd_term, target_speed)

    # Record initial position
    start_pos_x = robot.data.root_link_pos_w[:, 0].clone()
    start_pos_y = robot.data.root_link_pos_w[:, 1].clone()

    finished_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    fell_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    finish_time_s = torch.zeros(num_envs, device=device)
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

        # Detect falls
        if hasattr(uw, "reset_terminated"):
            new_falls = uw.reset_terminated & ~finished_mask
            fell_mask = fell_mask | new_falls

        # Active non-finished, non-fallen envs
        active = ~finished_mask & ~fell_mask
        if not active.any():
            break

        pos_x = robot.data.root_link_pos_w[:, 0]
        pos_y = robot.data.root_link_pos_w[:, 1]
        dist_x = pos_x - start_pos_x
        vx_w = robot.data.root_link_lin_vel_w[:, 0]
        heading = robot.data.heading_w

        # Update peak speed
        peak_speed_per_env[active] = torch.maximum(peak_speed_per_env[active], vx_w[active])

        # Acceleration milestones
        hit_50 = (vx_w >= 0.50 * target_speed) & active & torch.isnan(t_50pct_speed)
        hit_90 = (vx_w >= 0.90 * target_speed) & active & torch.isnan(t_90pct_speed)
        t_50pct_speed[hit_50] = current_time_s
        t_90pct_speed[hit_90] = current_time_s

        # Heading deviation
        heading_dev_sum[active] += torch.abs(heading[active])
        valid_steps[active] += 1

        # Check 100 m finish line
        just_finished = (dist_x >= 100.0) & active
        if just_finished.any():
            finished_mask = finished_mask | just_finished
            finish_time_s[just_finished] = current_time_s
            lateral_drift_at_finish[just_finished] = torch.abs(pos_y[just_finished] - start_pos_y[just_finished])

    # SPRINT METRICS AGGREGATION
    completed_count = int(finished_mask.sum().item())
    completion_rate = (completed_count / num_envs) * 100.0
    fall_rate = float(fell_mask.float().mean().item()) * 100.0

    if completed_count > 0:
        fin_times = finish_time_s[finished_mask]
        mean_finish_time = float(fin_times.mean().item())
        min_finish_time = float(fin_times.min().item())
        std_finish_time = float(fin_times.std().item())

        avg_sprint_speed = 100.0 / fin_times
        mean_avg_speed = float(avg_sprint_speed.mean().item())
        max_avg_speed = float(avg_sprint_speed.max().item())

        mean_peak_speed = float(peak_speed_per_env[finished_mask].mean().item())
        max_peak_speed = float(peak_speed_per_env[finished_mask].max().item())

        t50_valid = t_50pct_speed[finished_mask & ~torch.isnan(t_50pct_speed)]
        mean_t50 = float(t50_valid.mean().item()) if t50_valid.numel() > 0 else 0.0

        t90_valid = t_90pct_speed[finished_mask & ~torch.isnan(t_90pct_speed)]
        mean_t90 = float(t90_valid.mean().item()) if t90_valid.numel() > 0 else 0.0

        mean_lat_drift = float(lateral_drift_at_finish[finished_mask].mean().item())
        mean_head_dev = float((heading_dev_sum[finished_mask] / torch.clamp(valid_steps[finished_mask], min=1)).mean().item()) * (180.0 / np.pi)

        per_env_times = fin_times.cpu().numpy().tolist()
        per_env_speeds = avg_sprint_speed.cpu().numpy().tolist()
    else:
        mean_finish_time = min_finish_time = std_finish_time = 0.0
        mean_avg_speed = max_avg_speed = mean_peak_speed = max_peak_speed = 0.0
        mean_t50 = mean_t90 = mean_lat_drift = mean_head_dev = 0.0
        per_env_times = []
        per_env_speeds = []

    results = {
        "target_speed": target_speed,
        "completion_rate_pct": completion_rate,
        "fall_rate_pct": fall_rate,
        "mean_finish_time_s": mean_finish_time,
        "min_finish_time_s": min_finish_time,
        "std_finish_time_s": std_finish_time,
        "mean_sprint_speed_m_s": mean_avg_speed,
        "max_sprint_speed_m_s": max_avg_speed,
        "mean_peak_instant_speed_m_s": mean_peak_speed,
        "max_peak_instant_speed_m_s": max_peak_speed,
        "mean_time_to_50pct_s": mean_t50,
        "mean_time_to_90pct_s": mean_t90,
        "mean_lateral_drift_m": mean_lat_drift,
        "mean_heading_deviation_deg": mean_head_dev,
        "per_env_finish_times": per_env_times,
        "per_env_sprint_speeds": per_env_speeds,
    }

    print(f"100m Completion Rate : {completion_rate:5.1f}% ({completed_count}/{num_envs})")
    print(f"Fall Rate            : {fall_rate:5.1f}%")
    print(f"Average 100m Speed   : {mean_avg_speed:5.2f} +/- {float(avg_sprint_speed.std().item() if completed_count > 1 else 0.0):4.2f} m/s (Max: {max_avg_speed:5.2f} m/s)")
    print(f"100m Finish Time     : {mean_finish_time:5.2f} +/- {std_finish_time:4.2f} s (Best: {min_finish_time:5.2f} s)")
    print(f"Peak Instant Speed   : {mean_peak_speed:5.2f} m/s (Max fleet instant: {max_peak_speed:5.2f} m/s)")
    print(f"Accel Time to 2.5m/s : {mean_t50:5.2f} s")
    print(f"Accel Time to 4.5m/s : {mean_t90:5.2f} s")
    print(f"Lateral Drift at 100m: {mean_lat_drift:5.2f} m")
    print(f"Heading Dev Mean     : {mean_head_dev:5.2f} deg")
    print("=" * 120)

    return results


def export_markdown_summary(full_results: dict[str, Any], out_path: str) -> None:
    """Exports structured markdown summary report."""
    task = full_results.get("task", "Unknown Task")
    ckpt = full_results.get("checkpoint", "Unknown Checkpoint")

    lines = [
        f"# Locomotion Evaluation Report: {task}",
        f"\n**Checkpoint:** `{ckpt}`  ",
        f"**Date:** {full_results.get('timestamp', 'N/A')}  ",
        f"**Environments:** {full_results.get('num_envs', 'N/A')} on `{full_results.get('device', 'N/A')}`\n",
    ]

    # Protocol 1: Fixed Commands
    if "protocol_1_fixed" in full_results:
        p1 = full_results["protocol_1_fixed"]
        lines.extend([
            "## 1. Fixed-Command Steady-State Performance\n",
            "| Command (m/s) | Achieved Mean (m/s) | Median (m/s) | P95 (m/s) | Max Instant (m/s) | Rel Error | CoT | Survival | Wheel (rad/s) | Wheel Util | Leg Util | Saturation |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, v in p1.items():
            lines.append(
                f"| {v['cmd_speed']:.1f} | {v['achieved_mean_vx_w']:.3f} +/- {v['achieved_std_vx_w']:.3f} | "
                f"{v['achieved_median_vx_w']:.3f} | {v['achieved_p95_vx_w']:.3f} | {v['achieved_max_inst_vx_w']:.3f} | "
                f"{v['relative_tracking_error']:.3f} | {v['cost_of_transport']:.2f} | {v['survival_rate']:.1f}% | "
                f"{v['wheel_vel_mean_rad_s']:.1f} | {v['wheel_torque_util_pct']:.1f}% | {v['leg_torque_util_pct']:.1f}% | "
                f"{v['actuator_saturation_pct']:.2f}% |"
            )

    # Protocol 2: Sustained Speed
    if "protocol_2_sustain" in full_results:
        p2 = full_results["protocol_2_sustain"]
        lines.extend([
            "\n## 2. 5-Second Sustainable-Speed Performance\n",
            "| Command (m/s) | Highest 5s Sustained (m/s) | Sustained Duration (s) | Pitch SD (deg) | Roll SD (deg) | Heading SD (deg) | Fall Rate |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, v in p2.items():
            lines.append(
                f"| {v['cmd_speed']:.1f} | {v['mean_5s_sustained_vx']:.3f} +/- {v['std_5s_sustained_vx']:.3f} | "
                f"{v['mean_sustained_duration_s']:.2f} s | {v['pitch_sd_deg']:.2f} | {v['roll_sd_deg']:.2f} | "
                f"{v['heading_sd_deg']:.2f} | {v['fall_rate']:.1f}% |"
            )

    # Protocol 3: 100m Sprint
    if "protocol_3_sprint" in full_results:
        p3 = full_results["protocol_3_sprint"]
        lines.extend([
            "\n## 3. 100-Meter Sprint Performance (From Rest)\n",
            f"- **Target Commanded Speed:** {p3['target_speed']:.1f} m/s",
            f"- **100m Completion Rate:** {p3['completion_rate_pct']:.1f}%",
            f"- **Average Speed Across 100m:** **{p3['mean_sprint_speed_m_s']:.2f} m/s** (Max: {p3['max_sprint_speed_m_s']:.2f} m/s)",
            f"- **100m Finish Time:** **{p3['mean_finish_time_s']:.2f} +/- {p3['std_finish_time_s']:.2f} s** (Best: {p3['min_finish_time_s']:.2f} s)",
            f"- **Peak Instantaneous Speed:** {p3['mean_peak_instant_speed_m_s']:.2f} m/s (Fleet Max: {p3['max_peak_instant_speed_m_s']:.2f} m/s)",
            f"- **Acceleration Time to 2.5 m/s (50%):** {p3['mean_time_to_50pct_s']:.2f} s",
            f"- **Acceleration Time to 4.5 m/s (90%):** {p3['mean_time_to_90pct_s']:.2f} s",
            f"- **Lateral Drift at 100m Mark:** {p3['mean_lateral_drift_m']:.2f} m",
            f"- **Mean Heading Deviation:** {p3['mean_heading_deviation_deg']:.2f} deg",
            f"- **Sprint Fall Rate:** {p3['fall_rate_pct']:.1f}%\n",
        ])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[INFO] Markdown summary written to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DHAV-Hy Locomotion Evaluation Suite")
    parser.add_argument("--task", type=str, required=True, help="Task name")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "fixed", "sustain", "sprint"], help="Evaluation mode")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0], help="Speeds to test")
    parser.add_argument("--num-envs", type=int, default=128, help="Number of parallel envs")
    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device")
    parser.add_argument("--out-json", type=str, default="audit/eval_results.json", help="Output JSON path")
    parser.add_argument("--out-md", type=str, default=None, help="Output Markdown report path")
    args = parser.parse_args()

    import datetime
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Initialize environment
    env, runner, policy, env_cfg = setup_eval_env(
        task_id=args.task,
        checkpoint_path=args.checkpoint,
        num_envs=args.num_envs,
        device=args.device,
    )

    full_suite: dict[str, Any] = {
        "timestamp": now_str,
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_envs": args.num_envs,
        "device": args.device,
    }

    try:
        if args.mode in ("all", "fixed"):
            p1_res = evaluate_fixed_commands(
                env=env,
                policy=policy,
                speeds=args.speeds,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_1_fixed"] = p1_res

        if args.mode in ("all", "sustain"):
            sustain_speeds = [s for s in args.speeds if s >= 2.0] or args.speeds
            p2_res = evaluate_sustainable_speed(
                env=env,
                policy=policy,
                speeds=sustain_speeds,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_2_sustain"] = p2_res

        if args.mode in ("all", "sprint"):
            p3_res = evaluate_100m_sprint(
                env=env,
                policy=policy,
                target_speed=5.0,
                num_envs=args.num_envs,
                device=args.device,
            )
            full_suite["protocol_3_sprint"] = p3_res

    finally:
        env.close()

    # Save JSON
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(full_suite, f, indent=2)
    print(f"\n[INFO] Detailed evaluation results saved to: {args.out_json}")

    # Save Markdown if requested
    if args.out_md:
        export_markdown_summary(full_suite, args.out_md)


if __name__ == "__main__":
    main()
