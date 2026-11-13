"""Diagnostic script to analyze ATRos vs Baseline lateral drift and yaw dynamics at 3.0 and 3.5 m/s.

Tracks time-series of:
- x(t), y(t), lateral drift |y(t) - y0|
- heading angle theta(t) (deg), yaw rate r(t) (deg/s)
- forward velocity vx_w, vx_b
- lateral velocity vy_w, vy_b
- left vs right wheel speeds omega_left, omega_right, delta_omega
- time and position of corridor breach (|y| > 3.0m)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from typing import Any, Dict

# Ensure repository root is on path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from scripts.eval_corrected_suite import (
    TOTAL_MASS_KG,
    WHEEL_RADIUS_M,
    CORRIDOR_HALF_WIDTH_M,
    setup_eval_env,
    pin_fixed_command,
)


def run_diagnostics(task_id: str, checkpoint_path: str, speeds: list[float], num_envs: int = 16, duration_s: float = 10.0, device: str = "cuda:0"):
    print(f"\n================================================================================")
    print(f"RUNNING DRIFT DIAGNOSTICS: {task_id}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Envs: {num_envs} | Duration: {duration_s}s | Speeds: {speeds}")
    print(f"================================================================================")

    env, runner, policy, env_cfg = setup_eval_env(task_id, checkpoint_path, num_envs=num_envs, device=device)

    dt = env.unwrapped.step_dt
    num_steps = int(duration_s / dt)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd_term = uw.command_manager.get_term("twist")

    all_results = {}

    for v_cmd in speeds:
        print(f"\n--- Diagnosing command v_cmd = {v_cmd} m/s ---")
        env.reset()
        pin_fixed_command(cmd_term, v_cmd)

        start_x = robot.data.root_link_pos_w[:, 0].clone()
        start_y = robot.data.root_link_pos_w[:, 1].clone()

        # Storage for time series (sampled every 0.2s = 10 steps)
        sample_interval = 10
        history = {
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
            "mean_omega_left": [],
            "mean_omega_right": [],
            "mean_delta_omega": [],
            "oob_count": [],
        }

        # Per env exit tracking
        exit_time = [None] * num_envs
        exit_x = [None] * num_envs
        exit_heading = [None] * num_envs

        obs = env.get_observations()

        for step in range(num_steps):
            t_now = step * dt

            with torch.no_grad():
                actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            pin_fixed_command(cmd_term, v_cmd)

            pos_x = robot.data.root_link_pos_w[:, 0]
            pos_y = robot.data.root_link_pos_w[:, 1]
            lat_dev = torch.abs(pos_y - start_y)
            dist_x = pos_x - start_x

            # Check exit
            for i in range(num_envs):
                if exit_time[i] is None and lat_dev[i].item() > CORRIDOR_HALF_WIDTH_M:
                    exit_time[i] = t_now
                    exit_x[i] = dist_x[i].item()
                    exit_heading[i] = (robot.data.heading_w[i].item()) * (180.0 / np.pi)

            if step % sample_interval == 0:
                heading_deg = robot.data.heading_w * (180.0 / np.pi)
                yaw_rate_deg_s = robot.data.root_link_ang_vel_w[:, 2] * (180.0 / np.pi)
                vx_w = robot.data.root_link_lin_vel_w[:, 0]
                vy_w = robot.data.root_link_lin_vel_w[:, 1]
                vx_b = robot.data.root_link_lin_vel_b[:, 0]
                vy_b = robot.data.root_link_lin_vel_b[:, 1]

                # Wheel indices: 3, 7, 11, 15 (FL, FR, RL, RR)
                joint_vel = robot.data.joint_vel
                omega_fl = joint_vel[:, 3]
                omega_fr = joint_vel[:, 7]
                omega_rl = joint_vel[:, 11]
                omega_rr = joint_vel[:, 15]

                omega_left = 0.5 * (omega_fl + omega_rl)
                omega_right = 0.5 * (omega_fr + omega_rr)
                delta_omega = omega_right - omega_left

                n_oob = int((lat_dev > CORRIDOR_HALF_WIDTH_M).sum().item())

                history["time_s"].append(round(t_now, 2))
                history["mean_x"].append(float(dist_x.mean().item()))
                history["mean_y"].append(float((pos_y - start_y).mean().item()))
                history["mean_lat_drift"].append(float(lat_dev.mean().item()))
                history["max_lat_drift"].append(float(lat_dev.max().item()))
                history["mean_heading_deg"].append(float(heading_deg.mean().item()))
                history["mean_yaw_rate_deg_s"].append(float(yaw_rate_deg_s.mean().item()))
                history["mean_vx_w"].append(float(vx_w.mean().item()))
                history["mean_vy_w"].append(float(vy_w.mean().item()))
                history["mean_vx_b"].append(float(vx_b.mean().item()))
                history["mean_vy_b"].append(float(vy_b.mean().item()))
                history["mean_omega_left"].append(float(omega_left.mean().item()))
                history["mean_omega_right"].append(float(omega_right.mean().item()))
                history["mean_delta_omega"].append(float(delta_omega.mean().item()))
                history["oob_count"].append(n_oob)

        valid_exits = [t for t in exit_time if t is not None]
        print(f"Breach summary for {v_cmd} m/s: {len(valid_exits)}/{num_envs} breached corridor.")
        if len(valid_exits) > 0:
            print(f"Mean breach time: {np.mean(valid_exits):.2f}s (Min: {np.min(valid_exits):.2f}s, Max: {np.max(valid_exits):.2f}s)")
            print(f"Mean breach X position: {np.mean([x for x in exit_x if x is not None]):.2f}m")
            print(f"Mean heading at breach: {np.mean([h for h in exit_heading if h is not None]):.2f}°")

        all_results[f"cmd_{v_cmd}"] = {
            "v_cmd": v_cmd,
            "breach_count": len(valid_exits),
            "total_envs": num_envs,
            "breach_times": valid_exits,
            "breach_x": [x for x in exit_x if x is not None],
            "breach_heading": [h for h in exit_heading if h is not None],
            "history": history,
        }

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, choices=["baseline", "atros"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--speeds", type=float, nargs="+", default=[3.0, 3.5])
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    task_id = "xTerra-Mjlab-Velocity-ATRos-Dhav1w-E2" if args.arch == "atros" else "xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2"
    res = run_diagnostics(task_id, args.checkpoint, args.speeds, num_envs=args.num_envs, duration_s=args.duration)

    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[INFO] Diagnostics saved to: {args.output}")


if __name__ == "__main__":
    main()
