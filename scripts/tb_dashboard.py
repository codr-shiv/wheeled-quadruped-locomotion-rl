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
    "1. Speed": {
        "Cruise at a 7 m/s command, 0 and 10 kg (m/s)": [
            "Multiline", [r"Gait/cruise_speed_0kg$", r"Gait/cruise_speed_10kg$"]],
        "Short speed check, top speed (m/s)": ["Multiline", [r"Speed/top_speed$"]],
        "Accuracy: speed reached at 1, 3 and 5 m/s commands": [
            "Multiline", [r"Speed/vx_at_cmd_1$", r"Speed/vx_at_cmd_3$", r"Speed/vx_at_cmd_5$"]],
    },
    "2. Drift and stability": {
        "Sideways drift at 100 m, nobody steering (m)": ["Multiline", [r"Suite/drift_.*_y_100m$"]],
        "Low-speed drift over 12 s, nobody steering (m)": ["Multiline", [r"Suite/lowdrift_.*_y$"]],
        "Falls in the checks (real-run, randomised, kerbs)": [
            "Multiline", [r"Suite/falls$", r"Robust/falls_highspeed$", r"Robust/falls_kerb$"]],
        "Stopping distance from top speed (m)": ["Multiline", [r"Suite/stop_.*_stop_m$"]],
        "Top-speed falls in training (fraction)": ["Multiline", [r"Curriculum/twofold/hi_falls$"]],
    },
    "3. Gait and motors": {
        "Ground time per stride (ms)": [
            "Multiline", [r"Gait/stance_ms_FL$", r"Gait/stance_ms_FR$", r"Gait/stance_ms_RL$", r"Gait/stance_ms_RR$"]],
        "Where wheels land ahead of the hip (cm)": [
            "Multiline", [r"Gait/landing_ahead_of_hip_cm_front$", r"Gait/landing_ahead_of_hip_cm_rear$"]],
        "Time on the torque limit during stance (%)": [
            "Multiline", [r"Gait/torque_limited_pct_front_thigh$", r"Gait/torque_limited_pct_rear_thigh$",
                          r"Gait/torque_limited_pct_rear_calf$"]],
    },
    "4. Training health": {
        "Mean reward (compare only within this run)": ["Multiline", [r"Train/mean_reward$"]],
        "Action noise (should stay flat or fall)": ["Multiline", [r"Policy/mean_std$"]],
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
