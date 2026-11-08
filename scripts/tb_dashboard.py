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
    "1. Speed": {
        "Max speed (m/s): fastest measured run without a fall (scripts/speed_probe.py)": [
            "Multiline", [r"Speed/top_speed$"]],
        "Average speed (m/s): mean and median over 1-6 m/s commands, no-fall runs": [
            "Multiline", [r"Speed/mean_speed$", r"Speed/median_speed$"]],
        "Speed cap the curriculum has unlocked (m/s)": ["Multiline", [r"Curriculum/twofold/cap_x$"]],
    },
    "2. Stability": {
        "Top-speed fall fraction (lower is better)": ["Multiline", [r"Curriculum/twofold/hi_falls$"]],
        "Episode length (700 = no falls)": ["Multiline", [r"Train/mean_episode_length$"]],
        "Stance width penalty (0 = legs kept apart)": ["Multiline", [r"Episode_Reward/stance_width$"]],
    },
    "3. Efficiency and training health": {
        "Cost of transport term (closer to 0 = cheaper)": ["Multiline", [r"Episode_Reward/cost_of_transport$"]],
        "Mean reward": ["Multiline", [r"Train/mean_reward$"]],
        "Action noise (should stay flat or fall)": ["Multiline", [r"Policy/mean_std$"]],
    },
    "4. Run 8 limits and heading (should shrink toward 0)": {
        "Joint stop / joint overspeed penalties": [
            "Multiline", [r"Episode_Reward/joint_stop_proximity$", r"Episode_Reward/calf_overspeed$",
                          r"Episode_Reward/hip_thigh_overspeed$"]],
        "Heading hold penalty (sideways drift)": ["Multiline", [r"Episode_Reward/heading_hold$"]],
        "Low-speed linear tracking (higher is better, max ~1)": ["Multiline", [r"Episode_Reward/low_speed_linear$"]],
    },
    "5. Gait": {
        "Speed above rolling (dense speed reward)": ["Multiline", [r"Episode_Reward/speed_beyond_rolling$"]],
        "Leg strokes: stride air time / diagonal stroke / stance push": [
            "Multiline", [r"Episode_Reward/stride_air_time$", r"Episode_Reward/diagonal_stroke$",
                          r"Episode_Reward/stance_leg_push$"]],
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
