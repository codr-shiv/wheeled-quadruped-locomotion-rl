#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>
    tensorboard --logdir <logdir>        # then open the CUSTOM SCALARS tab

Section 5 needs scripts/motor_probe.py results (written per checkpoint by the
monitoring checks). <logdir> is the folder you point TensorBoard at (a run folder, or a folder of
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
        "Straight-line reward (higher is better: no steady yaw or sideways bias)": ["Multiline", [r"Episode_Reward/straight_line_bias$"]],
        "Low-speed linear tracking (higher is better, max ~1)": ["Multiline", [r"Episode_Reward/low_speed_linear$"]],
    },
    "5. Motor usage at a 6 m/s command (scripts/motor_probe.py)": {
        "Speed used, % of each motor's no-load speed (100 % = no torque left)": [
            "Multiline", [r"Motors/hip/speed_pct_of_no_load$", r"Motors/thigh/speed_pct_of_no_load$",
                          r"Motors/calf/speed_pct_of_no_load$", r"Motors/wheel/speed_pct_of_no_load$"]],
        "Torque used, RMS % of each motor's torque limit": [
            "Multiline", [r"Motors/hip/torque_rms_pct$", r"Motors/thigh/torque_rms_pct$",
                          r"Motors/calf/torque_rms_pct$", r"Motors/wheel/torque_rms_pct$"]],
        "Time at the torque-speed limit (%)": [
            "Multiline", [r"Motors/hip/time_at_limit_pct$", r"Motors/thigh/time_at_limit_pct$",
                          r"Motors/calf/time_at_limit_pct$", r"Motors/wheel/time_at_limit_pct$"]],
        "Share of total mechanical power (%): who does the work": [
            "Multiline", [r"Motors/hip/power_share_pct$", r"Motors/thigh/power_share_pct$",
                          r"Motors/calf/power_share_pct$", r"Motors/wheel/power_share_pct$"]],
        "Calf time near its hard stop (%)": ["Multiline", [r"Motors/calf/near_stop_pct$"]],
        "Test run: forward speed (m/s) and sideways drift after 10 s (m)": [
            "Multiline", [r"Motors/test/forward_speed$", r"Motors/test/sideways_drift_m$"]],
    },
    "6. Randomised high-speed and 10 cm kerb tests (scripts/robust_probe.py)": {
        "Falls: high-speed randomised (of 12) and 10 cm kerbs (of 3)": [
            "Multiline", [r"Robust/falls_highspeed$", r"Robust/falls_kerb$"]],
        "Mean speed in the high-speed randomised worlds (m/s)": ["Multiline", [r"Robust/speed_highspeed$"]],
        "Sideways drift in those worlds over 12 s (m)": ["Multiline", [r"Robust/drift_highspeed$"]],
        "Worst body tilt (deg; 70 = fall)": ["Multiline", [r"Robust/max_tilt_deg$"]],
    },
    "9. Real-run checks (scripts/robust_suite.py)": {
        "Sideways drift at 100 m, nobody steering (m)": [
            "Multiline", [r"Suite/drift_.*_y_100m$"]],
        "Heading change at 100 m, nobody steering (deg)": [
            "Multiline", [r"Suite/drift_.*_yaw_100m_deg$"]],
        "Cruise speed in the drift runs (m/s)": ["Multiline", [r"Suite/drift_.*_cruise$"]],
        "Stopping distance from top speed (m)": ["Multiline", [r"Suite/stop_.*_stop_m$"]],
        "Tilt while stopping (deg)": ["Multiline", [r"Suite/stop_.*_tilt$"]],
        "Speed after a full-stick launch, 10 kg (m/s)": ["Multiline", [r"Suite/launch_.*_v_last3s$"]],
        "Simulated driver: largest sideways error (m)": ["Multiline", [r"Suite/driver_.*_y_max$"]],
        "Standing pose error under load (rad)": ["Multiline", [r"Suite/stand_.*_pose_err_max$"]],
        "Cruise on grass and with stick jitter (m/s)": ["Multiline", [r"Suite/(grass|stick)_.*_cruise$"]],
        "Falls in the suite": ["Multiline", [r"Suite/falls$"]],
        "Self-collision (fraction of steps)": ["Multiline", [r"Suite/self_collision_frac_max$"]],
    },
    "7. Gait": {
        "Speed above rolling (dense speed reward)": ["Multiline", [r"Episode_Reward/speed_beyond_rolling$"]],
        "Leg strokes: stride air time / diagonal stroke / stance push": [
            "Multiline", [r"Episode_Reward/stride_air_time$", r"Episode_Reward/diagonal_stroke$",
                          r"Episode_Reward/stance_leg_push$"]],
        "Coordinated stroke (thigh + knee sweep the hub back flat)": [
            "Multiline", [r"Episode_Reward/coordinated_stroke$"]],
    },
    "8. Top-speed gait, official simulator (scripts/gait_probe.py)": {
        "Cruise speed at a 7 m/s command, 0 and 10 kg (m/s)": [
            "Multiline", [r"Gait/cruise_speed_0kg$", r"Gait/cruise_speed_10kg$"]],
        "Where wheels land ahead of the hip (cm)": [
            "Multiline", [r"Gait/landing_ahead_of_hip_cm_front$", r"Gait/landing_ahead_of_hip_cm_rear$"]],
        "Ground time per stride (ms)": [
            "Multiline", [r"Gait/stance_ms_FL$", r"Gait/stance_ms_FR$", r"Gait/stance_ms_RL$", r"Gait/stance_ms_RR$"]],
        "Left-right difference in ground time (ms)": [
            "Multiline", [r"Gait/left_right_stance_diff_ms_front$", r"Gait/left_right_stance_diff_ms_rear$"]],
        "Time on the torque limit during stance (%)": [
            "Multiline", [r"Gait/torque_limited_pct_front_thigh$", r"Gait/torque_limited_pct_rear_thigh$",
                          r"Gait/torque_limited_pct_front_calf$", r"Gait/torque_limited_pct_rear_calf$"]],
        "All four wheels in the air (%)": ["Multiline", [r"Gait/no_wheel_down_pct$"]],
        "Run 18 penalties in training (closer to 0 is better)": [
            "Multiline", [r"Episode_Reward/landing_window$", r"Episode_Reward/stance_balance$"]],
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
