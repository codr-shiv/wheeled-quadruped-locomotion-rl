#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>
    tensorboard --logdir <logdir>        # then open the CUSTOM SCALARS tab

Four sections: speed achieved, falls, terrain difficulty, drift angle. Checks/* come from
the MuJoCo checks every 100 iterations (scripts/overnight_check.py); the rest from
training. <logdir> is the folder you point TensorBoard at (a run folder, or a folder of
runs). The layout is written to <logdir>/_dashboard/ and does not touch the
runs themselves, so it is safe while training is running.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

LAYOUT = {
    "1. Speed achieved": {
        "Measured top speed and cruise at 0 / 10 kg (MuJoCo, every 100 it) vs commanded cap (m/s)": [
            "Multiline", [r"Checks/top_speed$", r"Checks/cruise_0kg$", r"Checks/cruise_10kg$",
                          r"Curriculum/twofold/cap_x$"]],
        "Speed lock: robustness rho and unlock (cap held at 2 m/s until rho 0.8)": [
            "Multiline", [r"Curriculum/twofold/rho$", r"Curriculum/twofold/speed_unlocked$"]],
    },
    "2. Falls": {
        "Training: fall terminations and top-band fall fraction": [
            "Multiline", [r"Episode_Termination/fell_over$", r"Curriculum/twofold/hi_falls$"]],
        "MuJoCo checks: falls and self-collision runs (any one costs the leaderboard)": [
            "Multiline", [r"Checks/.*falls$", r"Checks/battery_self_collision$"]],
    },
    "3. Terrain difficulty": {
        "Terrain row, mean and max (higher = harder; held at row 5 until the speed unlock)": [
            "Multiline", [r"Curriculum/terrain_levels/mean$", r"Curriculum/terrain_levels/max$"]],
        "Terrain row per terrain type": [
            "Multiline", [r"Curriculum/terrain_levels/(?!mean$|max$).*"]],
    },
    "4. Drift angle": {
        "Training: angle between measured and desired velocity direction, straight commands (deg; signed + = left)": [
            "Multiline", [r"Curriculum/drift/vel_angle_deg$", r"Curriculum/drift/vel_angle_signed_deg$"]],
        "Training: heading off the desired heading, IMU estimate (deg)": [
            "Multiline", [r"Curriculum/drift/hh_heading_deg$"]],
        "MuJoCo drift check: course angle over 100 m, worst per speed (deg; 5 m = 2.9 deg)": [
            "Multiline", [r"Checks/drift_net_.*_course_deg$"]],
        "MuJoCo drift check: heading after 100 m, worst per speed (deg; pass 5)": [
            "Multiline", [r"Checks/drift_net_.*_heading_deg$"]],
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
