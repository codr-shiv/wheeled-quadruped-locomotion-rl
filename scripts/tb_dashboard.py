#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>
    tensorboard --logdir <logdir>        # then open the CUSTOM SCALARS tab

The charts read results written per checkpoint by the monitoring checks. <logdir> is the folder you point TensorBoard at (a run folder, or a folder of
runs). The layout is written to <logdir>/_dashboard/ and does not touch the
runs themselves, so it is safe while training is running.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

LAYOUT = {
    "1. Curriculum (robust first, then speed)": {
        "Forward command cap (m/s)": ["Multiline", [r"Curriculum/twofold/cap_x$"]],
        "Robustness level rho and speed unlock": [
            "Multiline", [r"Curriculum/twofold/rho$", r"Curriculum/twofold/speed_unlocked$"]],
        "Top-band falls in training (fraction)": ["Multiline", [r"Curriculum/twofold/hi_falls$"]],
        "Terrain level (mean)": ["Multiline", [r"Curriculum/terrain_levels/mean$"]],
    },
    "2. Speed and accuracy (measured)": {
        "Cruise at a 7 m/s command, 0 and 10 kg (m/s)": [
            "Multiline", [r"Gait/cruise_speed_0kg$", r"Gait/cruise_speed_10kg$"]],
        "Top speed, official evaluator (m/s)": ["Multiline", [r"Speed/top_speed$"]],
        "Speed reached at 1, 3, 5 m/s commands": [
            "Multiline", [r"Speed/vx_at_cmd_1$", r"Speed/vx_at_cmd_3$", r"Speed/vx_at_cmd_5$"]],
        "Mean relative speed error at 1-5 m/s": ["Multiline", [r"Checks/accuracy_err$"]],
    },
    "3. Drift (pass: 5 deg and 5 m at 100 m)": {
        "Share of drift runs passing (network alone, heading hold)": [
            "Multiline", [r"Checks/drift_net_pass$", r"Checks/drift_hh_pass$"]],
        "Worst heading at 100 m, network alone (deg)": ["Multiline", [r"Checks/drift_net_.*_heading_deg$"]],
        "Worst sideways at 100 m, network alone (m)": ["Multiline", [r"Checks/drift_net_.*_side_m$"]],
        "Training: heading-hold correction (rad/s) and filtered yaw error": [
            "Multiline", [r"Curriculum/drift/hh_corr_abs$", r"Curriculum/drift/straight_yaw_err$"]],
        "Training: world-frame error |e| (m/s) and yaw gate k": [
            "Multiline", [r"Curriculum/drift/world_err$", r"Curriculum/drift/yaw_gate_k$"]],
    },
    "4. Falls and self-collision (any one unranks the leaderboard)": {
        "Falls: suite, kerbs, randomised, battery, official": [
            "Multiline", [r"Checks/suite_falls$", r"Checks/kerb_falls$", r"Checks/robust_highspeed_falls$",
                          r"Checks/battery_falls$", r"Checks/official_falls$"]],
        "Self-collision runs in the battery": ["Multiline", [r"Checks/battery_self_collision$"]],
        "Battery gates failed": ["Multiline", [r"Checks/battery_gates_failed$"]],
        "Stopping distance from 7 m/s (m)": ["Multiline", [r"Suite/stop_.*_stop_m$"]],
    },
    "5. Gait and motors": {
        "Ground time per stride (ms)": [
            "Multiline", [r"Gait/stance_ms_FL$", r"Gait/stance_ms_FR$", r"Gait/stance_ms_RL$", r"Gait/stance_ms_RR$"]],
        "Where wheels land ahead of the hip (cm)": [
            "Multiline", [r"Gait/landing_ahead_of_hip_cm_front$", r"Gait/landing_ahead_of_hip_cm_rear$"]],
        "Motor speed at 6 m/s, % of no-load": ["Multiline", [r"Motors/.*/speed_pct_of_no_load$"]],
    },
    "6. Training health": {
        "Action noise, legs and wheels (watch first: rising = warning)": [
            "Multiline", [r"Policy/mean_std$", r"Policy/std.*"]],
        "Episode length (s) and fall terminations": [
            "Multiline", [r"Train/mean_episode_length$", r"Episode_Termination/fell_over$",
                          r"Episode_Termination/base_contact$"]],
        "Mean reward (compare only within this run)": ["Multiline", [r"Train/mean_reward$"]],
    },
}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]) / "_dashboard"
    out.mkdir(parents=True, exist_ok=True)
    w = SummaryWriter(str(out))
    w.add_custom_scalars(LAYOUT)
    w.close()
    print(f"[OK] dashboard layout written to {out}; open TensorBoard's CUSTOM SCALARS tab")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
