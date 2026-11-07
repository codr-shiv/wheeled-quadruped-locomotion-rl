#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>
    tensorboard --logdir <logdir>        # then open the CUSTOM SCALARS tab

<logdir> is the folder you point TensorBoard at (a run folder, or a folder of
runs). The layout is written to <logdir>/_dashboard/ and does not touch the
runs themselves, so it is safe while training is running.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

LAYOUT = {
    "0. Speed actually reached (scripts/speed_probe.py)": {
        "Top speed and median speed (m/s, no fall)": [
            "Multiline", [r"Speed/top_speed$", r"Speed/median_speed$"]],
        "Speed reached at each command (m/s)": ["Multiline", [r"Speed/vx_at_cmd_.*"]],
        "Peak wheel speed in the top run (rad/s; <= 40 while > 3.44 m/s = skating)": [
            "Multiline", [r"Speed/wheel_peak_at_top$"]],
    },
    "1. Speed and curriculum": {
        "Forward speed cap (m/s)": ["Multiline", [r"Curriculum/twofold/cap_x$"]],
        "Robustness level rho (0 -> 1)": ["Multiline", [r"Curriculum/twofold/rho$"]],
        "Speed unlocked (0/1) and decisions held at the 2 m/s lock": [
            "Multiline", [r"Curriculum/twofold/speed_unlocked$", r"Curriculum/twofold/locked_decisions$"]],
        "Terrain level (mean)": ["Multiline", [r"Curriculum/terrain_levels/mean$"]],
    },
    "2. Falls and stability": {
        "Top-speed fall fraction (keep <= 0.12)": ["Multiline", [r"Curriculum/twofold/hi_falls$"]],
        "Episode length (700 = no falls)": ["Multiline", [r"Train/mean_episode_length$"]],
        "Falls vs time-outs per iteration": [
            "Multiline", [r"Episode_Termination/fell_over$", r"Episode_Termination/time_out$"]],
    },
    "3. Tracking": {
        "Top-speed error (m/s)": ["Multiline", [r"Curriculum/twofold/hi_err$"]],
        "Velocity error xy (m/s)": ["Multiline", [r"Metrics/twist/error_vel_xy$"]],
        "Slow-command error and standing drift (m/s)": [
            "Multiline", [r"Curriculum/twofold/lo_err$", r"Curriculum/twofold/stand_speed$"]],
    },
    "4. Skating": {
        "Stance-leg push (rises once wheels hit their limit)": ["Multiline", [r"Episode_Reward/stance_leg_push$"]],
        "Leg utility swing / neighbour swing": [
            "Multiline", [r"Episode_Reward/leg_utility_swing$", r"Episode_Reward/neighbor_swing$",
                          r"Episode_Reward/diagonal_stroke$"]],
        "Touchdown slip / stride air time": [
            "Multiline", [r"Episode_Reward/touchdown_slip$", r"Episode_Reward/stride_air_time$"]],
        "Skate-practice lane: actual forward speed (m/s; > 3.44 = beyond rolling)": [
            "Multiline", [r"Curriculum/twofold/skate_vx$"]],
    },
    "5. Efficiency and training health": {
        "Mean reward": ["Multiline", [r"Train/mean_reward$"]],
        "Cost of transport term": ["Multiline", [r"Episode_Reward/cost_of_transport$"]],
        "Action noise (should fall slowly)": ["Multiline", [r"Policy/mean_std$"]],
        "Value loss": ["Multiline", [r"Loss/value$"]],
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
