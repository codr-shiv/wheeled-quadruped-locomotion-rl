#!/usr/bin/env python3
"""Telemetry and metric extraction script for Resume +500 training runs.

Extracts all core metrics from TensorBoard event logs for Baseline and ATRos.
"""

import glob
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BASELINE_DIR = "logs/him_rsl_rl/mjlab/baseline/baseline/2026-11-05_22-49-39_resume500_baseline_s42_20261105_224933"
ATROS_DIR = "logs/him_rsl_rl/mjlab/atros/atros/2026-11-05_22-49-40_resume500_atros_s42_20261105_224933"

def get_latest_metrics(run_dir):
    event_files = glob.glob(f"{run_dir}/events*")
    if not event_files:
        return None
    ea = EventAccumulator(event_files[0])
    ea.Reload()
    scalar_tags = ea.Tags()['scalars']
    
    data = {}
    for tag in scalar_tags:
        events = ea.Scalars(tag)
        if events:
            # list of (step, value, wall_time)
            data[tag] = [(e.step, e.value, e.wall_time) for e in events]
    return data

def print_telemetry_snapshot(name, data, target_step=None):
    if not data:
        print(f"[{name}] No data found.")
        return None
    
    steps = [e[0] for e in data.get('Train/mean_reward', [])]
    if not steps:
        steps = [e[0] for e in data.get('Curriculum/speed_levels/level_idx', [])]
    if not steps:
        print(f"[{name}] No scalar steps found.")
        return None
        
    latest_step = steps[-1]
    step = target_step if (target_step is not None and target_step <= latest_step) else latest_step
    
    def q(tag, default=np.nan):
        ev = data.get(tag)
        if not ev:
            return default
        # exact match
        match = [e[1] for e in ev if e[0] == step]
        if match:
            return match[-1]
        # nearest prior
        prior = [e[1] for e in ev if e[0] <= step]
        if prior:
            return prior[-1]
        return default

    metrics = {
        "step": step,
        "latest_step": latest_step,
        "curr_level": q('Curriculum/speed_levels/level_idx'),
        "speed_cap": q('Curriculum/speed_levels/speed_cap_x'),
        "mean_reward": q('Train/mean_reward'),
        "mean_ep_len": q('Train/mean_episode_length'),
        "fwd_vel": q('Curriculum/speed_levels/fwd_vel_mean'),
        "relerr_ema": q('Curriculum/speed_levels/relerr_ema_x'),
        "surv_ema": q('Curriculum/speed_levels/surv_ema'),
        "wheel_vel": q('Curriculum/speed_levels/wheel_vel_mean'),
        "torque_sat": q('Curriculum/speed_levels/torque_sat_ratio'),
        "accum_samples": q('Curriculum/speed_levels/accum_samples'),
        "promote_counter": q('Curriculum/speed_levels/promote_counter'),
        "demote_counter": q('Curriculum/speed_levels/demote_counter'),
        "term_base_contact": q('Episode_Termination/base_contact'),
        "term_timeout": q('Episode_Termination/time_out'),
        "term_bad_root": q('Episode_Termination/bad_root_state'),
        "track_lin_vel_x": q('Episode_Reward/track_lin_vel_x'),
        "track_lin_vel_x_lin": q('Episode_Reward/track_lin_vel_x_lin'),
        "track_lin_vel_y": q('Episode_Reward/track_lin_vel_y'),
        "track_ang_vel_z": q('Episode_Reward/track_ang_vel_z'),
        "directional_progress": q('Episode_Reward/directional_progress'),
        "joint_torques": q('Episode_Reward/joint_torques'),
        "action_rate": q('Episode_Reward/action_rate'),
        "wheel_action_rate": q('Episode_Reward/wheel_action_rate'),
        "flat_orientation": q('Episode_Reward/flat_orientation'),
        "lr": q('Loss/learning_rate'),
    }

    print(f"==================================================")
    print(f"Telemetry Snapshot: {name} (Iteration {step} / latest {latest_step})")
    print(f"==================================================")
    print(f"  Curriculum Level      : {metrics['curr_level']:.1f}")
    print(f"  Speed Ceiling (m/s)   : {metrics['speed_cap']:.2f}")
    print(f"  Mean Reward           : {metrics['mean_reward']:.4f}")
    print(f"  Mean Episode Length   : {metrics['mean_ep_len']:.1f} steps ({metrics['mean_ep_len']*0.02:.2f} s)")
    print(f"  Forward Velocity (m/s): {metrics['fwd_vel']:.4f}")
    print(f"  Rel Tracking Error EMA: {metrics['relerr_ema']:.4f}")
    print(f"  Survival EMA          : {metrics['surv_ema']:.4f}")
    print(f"  Wheel Velocity (rad/s): {metrics['wheel_vel']:.2f}")
    print(f"  Torque Sat Ratio      : {metrics['torque_sat']:.6f}")
    print(f"  Accumulated Samples   : {metrics['accum_samples']:.1f}")
    print(f"  Promote / Demote Cnt  : {metrics['promote_counter']:.0f} / {metrics['demote_counter']:.0f}")
    print(f"  Term: Base Contact    : {metrics['term_base_contact']:.4f}")
    print(f"  Term: Timeout         : {metrics['term_timeout']:.4f}")
    print(f"  Reward: Track Lin X   : {metrics['track_lin_vel_x']:.4f}")
    print(f"  Reward: Track Lin X Lin: {metrics['track_lin_vel_x_lin']:.4f}")
    print(f"  Reward: Track Ang Z   : {metrics['track_ang_vel_z']:.4f}")
    print(f"  Reward: Direct Progress: {metrics['directional_progress']:.4f}")
    print(f"  Reward: Joint Torques : {metrics['joint_torques']:.4f}")
    print(f"  Reward: Action Rate   : {metrics['action_rate']:.4f}")
    print(f"  Learning Rate         : {metrics['lr']:.2e}")
    print("--------------------------------------------------\n")
    return metrics

if __name__ == '__main__':
    b_step = int(sys.argv[1]) if len(sys.argv) > 1 else None
    a_step = int(sys.argv[2]) if len(sys.argv) > 2 else b_step
    b_data = get_latest_metrics(BASELINE_DIR)
    a_data = get_latest_metrics(ATROS_DIR)
    print_telemetry_snapshot("Baseline E2 (Seed 42)", b_data, b_step)
    print_telemetry_snapshot("ATRos E2 (Seed 42)", a_data, a_step)
