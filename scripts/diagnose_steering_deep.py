"""Deep Steering & Actuator Saturation Diagnosis for Baseline and ATRos.

Evaluates Baseline (model_1798.pt) and ATRos (model_2098.pt) across:
v_cmd in [2.0, 3.0, 3.5, 4.0] m/s.

Logs full time-series data:
- Forward/lateral velocity (world and body)
- Heading angle and yaw rate
- Left/right wheel angular velocity (FL, FR, RL, RR)
- Policy action commands for wheels and legs
- Wheel motor torque vs maximum available motor torque at current speed
- Wheel contact state and normal force
- Wheel longitudinal slip
- Hip, thigh, and knee torques and velocities
- Per-group mechanical power (hip, thigh, calf, wheel)
- Body pitch and roll
- Lateral displacement
- Termination outcome and breach timing

Also tests an isolated inference-time steering intervention:
- Pure differential yaw damping using onboard IMU yaw rate:
  delta_a = - K_yaw * omega_z (only non-privileged IMU rate gyro)
  with inner-wheel deceleration to preserve differential authority under saturation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from typing import Any, Dict

import numpy as np
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from scripts.eval_corrected_suite import (
    TOTAL_MASS_KG,
    GRAVITY_MSS,
    WHEEL_RADIUS_M,
    WHEEL_MAX_SPEED_RAD_S,
    WHEEL_INDICES,
    LEG_INDICES,
    TORQUE_LIMITS,
    CORRIDOR_HALF_WIDTH_M,
    setup_eval_env,
    pin_fixed_command,
)

# Actuator parameters from dhav1w_constants.py
WHEEL_NL_SPEED = 45.0  # rad/s
WHEEL_SAT_EFFORT = 14.0  # Nm
HIP_EFFORT = 40.0  # Nm
THIGH_EFFORT = 40.0  # Nm
CALF_EFFORT = 80.0  # Nm

HIP_INDICES = [0, 4, 8, 12]
THIGH_INDICES = [1, 5, 9, 13]
CALF_INDICES = [2, 6, 10, 14]
LEFT_WHEEL_INDICES = [3, 11]  # FL, RL
RIGHT_WHEEL_INDICES = [7, 15]  # FR, RR


def calc_available_wheel_torque(omega: torch.Tensor) -> torch.Tensor:
    """Calculates max available forward motor torque at angular velocity omega (rad/s)."""
    # DcMotorActuator: tau_max = max(0, tau_sat * (1 - omega / omega_nl))
    ratio = torch.clamp(omega / WHEEL_NL_SPEED, min=0.0, max=1.0)
    return WHEEL_SAT_EFFORT * (1.0 - ratio)


def run_evaluation(
    task_id: str,
    checkpoint_path: str,
    speeds: list[float],
    intervention: bool = False,
    k_yaw: float = 0.5,
    num_envs: int = 16,
    duration_s: float = 10.0,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    print(f"\n================================================================================")
    tag = "WITH INTERVENTION (K_yaw={})".format(k_yaw) if intervention else "ORIGINAL UNCHANGED"
    print(f"RUNNING EVALUATION: {task_id} | {tag}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Speeds: {speeds} | Envs: {num_envs} | Duration: {duration_s}s | Seed: {seed}")
    print(f"================================================================================")

    env, runner, policy, env_cfg = setup_eval_env(task_id, checkpoint_path, num_envs=num_envs, device=device)

    dt = env.unwrapped.step_dt
    num_steps = int(duration_s / dt)
    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")
    try:
        contact_sensor = uw.scene["wheels_ground_contact"]
    except Exception:
        contact_sensor = None

    tlim_tensor = torch.tensor(TORQUE_LIMITS, device=device)

    all_speeds_results = {}

    for v_cmd in speeds:
        print(f"\n--- Evaluating Command v_cmd = {v_cmd} m/s ---")
        pin_fixed_command(cmd_term, v_cmd)
        uw.reset()
        obs = env.get_observations()
        pin_fixed_command(cmd_term, v_cmd)

        start_x = robot.data.root_link_pos_w[:, 0].clone()
        start_y = robot.data.root_link_pos_w[:, 1].clone()

        # Step tracking
        is_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
        is_oob = torch.zeros(num_envs, dtype=torch.bool, device=device)
        breach_step = [None] * num_envs

        # Time-series history sampled every 5 steps (0.10s)
        sample_interval = 5
        ts_history = {
            "time_s": [],
            "mean_x": [],
            "mean_y": [],
            "mean_lat_drift": [],
            "max_lat_drift": [],
            "mean_heading_deg": [],
            "mean_yaw_rate_deg_s": [],
            "mean_vx_w": [],
            "mean_vy_w": [],
            "mean_vx_b": [],
            "mean_vy_b": [],
            "mean_pitch_deg": [],
            "mean_roll_deg": [],
            # Wheel metrics
            "mean_omega_left": [],
            "mean_omega_right": [],
            "mean_wheel_slip_left": [],
            "mean_wheel_slip_right": [],
            "mean_action_wheel_left": [],
            "mean_action_wheel_right": [],
            "mean_torque_wheel_left": [],
            "mean_torque_wheel_right": [],
            "mean_avail_torque_wheel_left": [],
            "mean_avail_torque_wheel_right": [],
            "mean_contact_force_z_left": [],
            "mean_contact_force_z_right": [],
            # Leg torques & powers
            "mean_torque_hip": [],
            "mean_torque_thigh": [],
            "mean_torque_calf": [],
            "mean_power_wheel_w": [],
            "mean_power_legs_w": [],
            "mean_power_total_w": [],
            "oob_count": [],
            "fallen_count": [],
        }

        for step in range(num_steps):
            t_now = step * dt

            with torch.no_grad():
                actions = policy(obs)

            # Apply intervention if enabled
            if intervention:
                # Read onboard IMU yaw rate (base_ang_vel[:, 2] in rad/s)
                # Unbiased non-privileged onboard sensor
                omega_z = robot.data.root_link_ang_vel_b[:, 2]  # rad/s

                # Closed-loop differential wheel steering damping:
                # Positive omega_z means yawing left (counter-clockwise).
                # Negative omega_z means yawing right (clockwise).
                # To damp left yaw (omega_z > 0): create clockwise restoring moment by decelerating right wheels.
                # To damp right yaw (omega_z < 0): create counter-clockwise restoring moment by decelerating left wheels.
                # Steer correction in action units (action scale is 5.0 rad/s per action unit)
                steer_corr = torch.clamp(k_yaw * omega_z, -3.0, 3.0)  # positive when yawing left

                # Wheel action indices in 16-D actions:
                # 3: FL (left), 7: FR (right), 11: RL (left), 15: RR (right)
                for r_idx in [7, 15]:
                    # Right wheels: decelerate if turning left (steer_corr > 0)
                    actions[:, r_idx] = torch.clamp(actions[:, r_idx] - torch.clamp(steer_corr, min=0.0), 0.0, 100.0)
                for l_idx in [3, 11]:
                    # Left wheels: decelerate if turning right (steer_corr < 0)
                    actions[:, l_idx] = torch.clamp(actions[:, l_idx] + torch.clamp(steer_corr, max=0.0), 0.0, 100.0)

            obs, rew, dones, infos = env.step(actions)
            pin_fixed_command(cmd_term, v_cmd)

            pos_x = robot.data.root_link_pos_w[:, 0]
            pos_y = robot.data.root_link_pos_w[:, 1]
            lat_dev = torch.abs(pos_y - start_y)
            dist_x = pos_x - start_x

            # Check terminations
            if hasattr(uw, "reset_terminated"):
                is_fallen = is_fallen | uw.reset_terminated
            now_oob = lat_dev > CORRIDOR_HALF_WIDTH_M
            for i in range(num_envs):
                if breach_step[i] is None and now_oob[i].item():
                    breach_step[i] = t_now
            is_oob = is_oob | now_oob

            if step % sample_interval == 0:
                heading_deg = robot.data.heading_w * (180.0 / np.pi)
                yaw_rate_deg_s = robot.data.root_link_ang_vel_w[:, 2] * (180.0 / np.pi)
                vx_w = robot.data.root_link_lin_vel_w[:, 0]
                vy_w = robot.data.root_link_lin_vel_w[:, 1]
                vx_b = robot.data.root_link_lin_vel_b[:, 0]
                vy_b = robot.data.root_link_lin_vel_b[:, 1]

                # Pitch and roll from projected gravity
                proj_g = robot.data.projected_gravity_b
                pitch_deg = torch.atan2(-proj_g[:, 0], -proj_g[:, 2]) * (180.0 / np.pi)
                roll_deg = torch.atan2(proj_g[:, 1], -proj_g[:, 2]) * (180.0 / np.pi)

                jvel = robot.data.joint_vel
                qfrc = torch.abs(robot.data.qfrc_actuator)

                # Wheel kinematics & torques
                omega_fl = jvel[:, 3]
                omega_fr = jvel[:, 7]
                omega_rl = jvel[:, 11]
                omega_rr = jvel[:, 15]

                w_left = 0.5 * (omega_fl + omega_rl)
                w_right = 0.5 * (omega_fr + omega_rr)

                # Wheel slip: s = (w*R - vx_b) / max(w*R, vx_b, 0.1)
                slip_left = (w_left * WHEEL_RADIUS_M - vx_b) / torch.clamp(torch.maximum(w_left * WHEEL_RADIUS_M, vx_b), min=0.1)
                slip_right = (w_right * WHEEL_RADIUS_M - vx_b) / torch.clamp(torch.maximum(w_right * WHEEL_RADIUS_M, vx_b), min=0.1)

                tau_w_left = 0.5 * (qfrc[:, 3] + qfrc[:, 11])
                tau_w_right = 0.5 * (qfrc[:, 7] + qfrc[:, 15])

                avail_tau_left = 0.5 * (calc_available_wheel_torque(omega_fl) + calc_available_wheel_torque(omega_rl))
                avail_tau_right = 0.5 * (calc_available_wheel_torque(omega_fr) + calc_available_wheel_torque(omega_rr))

                act_w_left = 0.5 * (actions[:, 3] + actions[:, 11])
                act_w_right = 0.5 * (actions[:, 7] + actions[:, 15])

                # Contact forces (normal Z component)
                if contact_sensor is not None and hasattr(contact_sensor.data, "force"):
                    # force shape: [B, 4, 3]
                    cf = contact_sensor.data.force
                    f_z_fl = torch.abs(cf[:, 0, 2])
                    f_z_fr = torch.abs(cf[:, 1, 2])
                    f_z_rl = torch.abs(cf[:, 2, 2])
                    f_z_rr = torch.abs(cf[:, 3, 2])
                    f_z_left = 0.5 * (f_z_fl + f_z_rl)
                    f_z_right = 0.5 * (f_z_fr + f_z_rr)
                else:
                    f_z_left = torch.zeros(num_envs, device=device)
                    f_z_right = torch.zeros(num_envs, device=device)

                # Leg joint torques
                tau_hip = qfrc[:, HIP_INDICES].mean(dim=1)
                tau_thigh = qfrc[:, THIGH_INDICES].mean(dim=1)
                tau_calf = qfrc[:, CALF_INDICES].mean(dim=1)

                # Powers
                p_wheel = (qfrc[:, WHEEL_INDICES] * torch.abs(jvel[:, WHEEL_INDICES])).sum(dim=1)
                p_legs = (qfrc[:, LEG_INDICES] * torch.abs(jvel[:, LEG_INDICES])).sum(dim=1)
                p_total = p_wheel + p_legs

                # Append to ts_history
                ts_history["time_s"].append(round(t_now, 2))
                ts_history["mean_x"].append(float(dist_x.mean().item()))
                ts_history["mean_y"].append(float((pos_y - start_y).mean().item()))
                ts_history["mean_lat_drift"].append(float(lat_dev.mean().item()))
                ts_history["max_lat_drift"].append(float(lat_dev.max().item()))
                ts_history["mean_heading_deg"].append(float(heading_deg.mean().item()))
                ts_history["mean_yaw_rate_deg_s"].append(float(yaw_rate_deg_s.mean().item()))
                ts_history["mean_vx_w"].append(float(vx_w.mean().item()))
                ts_history["mean_vy_w"].append(float(vy_w.mean().item()))
                ts_history["mean_vx_b"].append(float(vx_b.mean().item()))
                ts_history["mean_vy_b"].append(float(vy_b.mean().item()))
                ts_history["mean_pitch_deg"].append(float(pitch_deg.mean().item()))
                ts_history["mean_roll_deg"].append(float(roll_deg.mean().item()))

                ts_history["mean_omega_left"].append(float(w_left.mean().item()))
                ts_history["mean_omega_right"].append(float(w_right.mean().item()))
                ts_history["mean_wheel_slip_left"].append(float(slip_left.mean().item()))
                ts_history["mean_wheel_slip_right"].append(float(slip_right.mean().item()))
                ts_history["mean_action_wheel_left"].append(float(act_w_left.mean().item()))
                ts_history["mean_action_wheel_right"].append(float(act_w_right.mean().item()))
                ts_history["mean_torque_wheel_left"].append(float(tau_w_left.mean().item()))
                ts_history["mean_torque_wheel_right"].append(float(tau_w_right.mean().item()))
                ts_history["mean_avail_torque_wheel_left"].append(float(avail_tau_left.mean().item()))
                ts_history["mean_avail_torque_wheel_right"].append(float(avail_tau_right.mean().item()))
                ts_history["mean_contact_force_z_left"].append(float(f_z_left.mean().item()))
                ts_history["mean_contact_force_z_right"].append(float(f_z_right.mean().item()))

                ts_history["mean_torque_hip"].append(float(tau_hip.mean().item()))
                ts_history["mean_torque_thigh"].append(float(tau_thigh.mean().item()))
                ts_history["mean_torque_calf"].append(float(tau_calf.mean().item()))
                ts_history["mean_power_wheel_w"].append(float(p_wheel.mean().item()))
                ts_history["mean_power_legs_w"].append(float(p_legs.mean().item()))
                ts_history["mean_power_total_w"].append(float(p_total.mean().item()))

                ts_history["oob_count"].append(int(now_oob.sum().item()))
                ts_history["fallen_count"].append(int(is_fallen.sum().item()))

        # Episode-level outcomes
        n_fallen = int(is_fallen.sum().item())
        n_oob = int(is_oob.sum().item())
        n_completed = num_envs - (n_fallen + n_oob)
        valid_breaches = [b for b in breach_step if b is not None]

        print(f"Summary for {v_cmd} m/s:")
        print(f"  Completed: {n_completed}/{num_envs} ({n_completed/num_envs*100:.1f}%) | Falls: {n_fallen} | OOB: {n_oob}")
        if len(valid_breaches) > 0:
            print(f"  Mean breach time: {np.mean(valid_breaches):.2f}s (Min: {np.min(valid_breaches):.2f}s, Max: {np.max(valid_breaches):.2f}s)")

        all_speeds_results[f"cmd_{v_cmd}"] = {
            "v_cmd": v_cmd,
            "completion_rate_pct": (n_completed / num_envs) * 100.0,
            "fallen_count": n_fallen,
            "oob_count": n_oob,
            "breach_times": valid_breaches,
            "history": ts_history,
        }

    return all_speeds_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--speeds", type=float, nargs="+", default=[2.0, 3.0, 3.5, 4.0])
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--output_json", type=str, default="audit/E3_STEERING_DIAGNOSIS.json")
    args = parser.parse_args()

    baseline_ckpt = "logs/him_rsl_rl/mjlab/baseline/baseline/2026-11-05_22-49-39_resume500_baseline_s42_20261105_224933/model_1798.pt"
    atros_ckpt = "logs/him_rsl_rl/mjlab/atros/atros/2026-11-05_22-49-40_resume500_atros_s42_20261105_224933/model_2098.pt"

    baseline_task = "xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2"
    atros_task = "xTerra-Mjlab-Velocity-ATRos-Dhav1w-E2"

    results = {}

    print(">>> 1. EVALUATING BASELINE (REFERENCE) <<<")
    results["baseline_reference"] = run_evaluation(
        baseline_task, baseline_ckpt, args.speeds, intervention=False,
        num_envs=args.num_envs, duration_s=args.duration, device=args.device, seed=42
    )

    print(">>> 2. EVALUATING ATROS (REFERENCE) <<<")
    results["atros_reference"] = run_evaluation(
        atros_task, atros_ckpt, args.speeds, intervention=False,
        num_envs=args.num_envs, duration_s=args.duration, device=args.device, seed=42
    )

    print(">>> 3. EVALUATING ATROS WITH INFERENCE STEERING INTERVENTION (K_yaw=1.0) <<<")
    results["atros_intervention_k10"] = run_evaluation(
        atros_task, atros_ckpt, args.speeds, intervention=True, k_yaw=1.0,
        num_envs=args.num_envs, duration_s=args.duration, device=args.device, seed=42
    )

    print(">>> 4. EVALUATING ATROS WITH INFERENCE STEERING INTERVENTION (K_yaw=3.0) <<<")
    results["atros_intervention_k30"] = run_evaluation(
        atros_task, atros_ckpt, args.speeds, intervention=True, k_yaw=3.0,
        num_envs=args.num_envs, duration_s=args.duration, device=args.device, seed=42
    )

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[SUCCESS] Steering diagnosis and intervention evaluation saved to: {args.output_json}")


if __name__ == "__main__":
    main()
