#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>             # skate runs
    python scripts/tb_dashboard.py <logdir> --skate10   # Skate10 fine-tune
    python scripts/tb_dashboard.py <logdir> --cg        # CG fine-tune (train_model.sh)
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
    "6. Gait": {
        "Speed above rolling (dense speed reward)": ["Multiline", [r"Episode_Reward/speed_beyond_rolling$"]],
        "Leg strokes: stride air time / diagonal stroke / stance push": [
            "Multiline", [r"Episode_Reward/stride_air_time$", r"Episode_Reward/diagonal_stroke$",
                          r"Episode_Reward/stance_leg_push$"]],
        "Coordinated stroke (thigh + knee sweep the hub back flat)": [
            "Multiline", [r"Episode_Reward/coordinated_stroke$"]],
    },
}


# Skate10 (fine-tune of 10,100): only the curves to watch. "Probe/*" come from
# scripts/skate10_probe.py watch (xTerra's MuJoCo, the exported final.pt, every
# 200 iterations); everything else is the training log.
SKATE10_LAYOUT = {
    "1. Speed (MuJoCo, exported final.pt, instant command from rest)": {
        "Forward speed at a 10 m/s command (m/s): 0 kg, 10 kg, 10 kg rough": [
            "Multiline", [r"Probe/speed_10cmd_0kg$", r"Probe/speed_10cmd_10kg$", r"Probe/speed_10cmd_10kg_rough$"]],
        "Speed cap the curriculum has unlocked (m/s, limit 10)": ["Multiline", [r"Curriculum/twofold/cap_x$"]],
        "Full-stick lane: actual speed of robots commanded 10 m/s from rest (training)": [
            "Multiline", [r"Curriculum/skate10/fullstick_vx$"]],
    },
    "2. Falls and knees (want 0)": {
        "MuJoCo checks: runs that fell (70 deg) / runs with a knee on the ground": [
            "Multiline", [r"Probe/falls$", r"Probe/knee_contact_runs$"]],
        "Training: episodes ended by a fall / by a knee contact (per reset)": [
            "Multiline", [r"Episode_Termination/fell_over$", r"Episode_Termination/knee_contact$"]],
        "Knee height above ground (m): fleet mean of the lowest front / rear knee; MuJoCo minimum": [
            "Multiline", [r"Curriculum/skate10/knee_min_front_m$", r"Curriculum/skate10/knee_min_rear_m$",
                          r"Probe/knee_min_m$"]],
        "Top-speed fall fraction in training": ["Multiline", [r"Curriculum/twofold/hi_falls$"]],
    },
    "3. Turning": {
        "Turn-rate cap reached (rad/s, stages of 0.1 up to 4)": ["Multiline", [r"Curriculum/twofold/cap_yaw$"]],
        "Achieved / commanded turn rate (MuJoCo): 2 rad/s standing, 1 rad/s at 3 m/s, 0.5 rad/s at 6 m/s": [
            "Multiline", [r"Probe/yaw_ratio_0ms_2rad$", r"Probe/yaw_ratio_0ms_m2rad$", r"Probe/yaw_ratio_3ms_1rad$",
                          r"Probe/yaw_ratio_6ms_05rad$", r"Probe/yaw_ratio_6ms_m05rad$"]],
        "Same at 6 m/s with 10 kg 7 cm to the side (left / right turn)": [
            "Multiline", [r"Probe/yaw_ratio_6ms_05rad_side$", r"Probe/yaw_ratio_6ms_m05rad_side$"]],
        "Worst tilt while turning (deg, fall at 70)": ["Multiline", [r"Probe/turn_tilt_max_deg$"]],
        "Heading error the actor sees (rad) / sideways drift with a side payload (m per 10 m)": [
            "Multiline", [r"Curriculum/skate10/heading_err_abs$", r"Probe/drift_side_payload_m10$"]],
    },
    "4. Load sharing at speed (share of time on the torque-speed curve, robots > 4.5 m/s)": {
        "Thighs front / rear (rear should take more)": [
            "Multiline", [r"Curriculum/skate10/sat_thigh_front$", r"Curriculum/skate10/sat_thigh_rear$"]],
        "Calves front / rear (should fall)": [
            "Multiline", [r"Curriculum/skate10/sat_calf_front$", r"Curriculum/skate10/sat_calf_rear$"]],
    },
    "5. Predictor (Skate10P): accuracy in training and in xTerra's MuJoCo": {
        "Velocity error (m/s): training batch / MuJoCo": [
            "Multiline", [r"Loss/predictor_vel_err_mps$", r"Probe/est_vel_err_mps$"]],
        "Payload: mass error (kg) and centre-of-mass error (cm), training; side-payload COM error in MuJoCo (cm)": [
            "Multiline", [r"Loss/predictor_mass_err_kg$", r"Loss/predictor_com_err_cm$",
                          r"Probe/est_comy_err_cm_side_payload$", r"Probe/est_mass_err_kg$"]],
        "Wheel contact accuracy / friction error (training)": [
            "Multiline", [r"Loss/predictor_contact_acc$", r"Loss/predictor_friction_err$"]],
        "Warm-up active (1 = policy frozen)": ["Multiline", [r"Loss/warmup$"]],
    },
    "6. Training health": {
        "Mean reward": ["Multiline", [r"Train/mean_reward$"]],
        "Action noise (flat or falling)": ["Multiline", [r"Policy/mean_std$"]],
        "Mirror loss (falls as the policy becomes left/right symmetric)": ["Multiline", [r"Loss/symmetry$"]],
        "Estimator loss (velocity + payload, falls as it learns)": ["Multiline", [r"Loss/estimator$"]],
    },
}


# CG fine-tune (CG_IMPLEMENTATION_PLAN.md, train_model.sh): only the curves the plan says to watch.
# "Curriculum/cg/*" are TRUE simulator values from the cg monitor; "Loss/cg_*" are P2's accuracy per
# speed band (0-1, 1-3, 3-5, 5+ m/s) and the stage machine of rl/cg_model.py.
CG_LAYOUT = {
    "0. xTerra benchmark (MuJoCo driver, exported final.pt, every 1000 iterations)": {
        "Top speed, flat, no payload, 10 m/s command (m/s): measured / best so far | IDEAL: UP, goal 6.8": [
            "Multiline", [r"Bench/flat_0kg$", r"Bench/flat_0kg_best$"]],
        "Top speed with 10 kg (m/s) | IDEAL: UP, at least 5.0": ["Multiline", [r"Bench/load_10kg$"]],
        "Battery falls / knee-contact runs | IDEAL: 0": ["Multiline", [r"Bench/falls$", r"Bench/knee_hits$"]],
        "Worst tilt in any turn (deg) | IDEAL: DOWN, below 30-35": ["Multiline", [r"Bench/tilt_max$"]],
        "Yaw ratio at 6 m/s: plain / 10 kg off-side right turn | IDEAL: UP, toward 0.8-1.0": [
            "Multiline", [r"Bench/yaw_6ms$", r"Bench/yaw_6ms_side$"]],
    },
    "1. Stage and speed": {
        "Stage (0 P2 warm-up, 1 critic warm-up, 2 fine-tune) / P2 gates ok / gate streak | IDEAL: stage reaches 2 and stays": [
            "Multiline", [r"Loss/cg_phase$", r"Loss/cg_gates_ok$", r"Loss/cg_streak$"]],
        "Speed cap the curriculum has unlocked (m/s) | IDEAL: UP, toward 10": ["Multiline", [r"Curriculum/twofold/cap_x$"]],
        "Curriculum held (1 = frozen) | IDEAL: 1 only in the warm-ups, then 0": ["Multiline", [r"Curriculum/twofold/held$"]],
        "Turn-rate cap (rad/s, limit 4) / yaw gate open (1 = cap may grow) | IDEAL: cap UP while the gate stays 1": [
            "Multiline", [r"Curriculum/twofold/cap_yaw$", r"Curriculum/cg/yaw_gate_ok$"]],
        "Full-stick lane: speed of robots told 10 m/s from standing (m/s) | IDEAL: UP": [
            "Multiline", [r"Curriculum/skate10/fullstick_vx$"]],
    },
    "2. CG band": {
        "Fraction of moving steps with the CG inside the band | IDEAL: UP, above 0.9": [
            "Multiline", [r"Curriculum/cg/band_inside_frac$"]],
        "CG height at |cmd| > 4 m/s vs the band's safe height at 2 and 6 m/s (m) | IDEAL: CG line BELOW the safe lines": [
            "Multiline", [r"Curriculum/cg/h_mean_fast$", r"Curriculum/cg/h_safe_2ms$", r"Curriculum/cg/h_safe_6ms$"]],
        "Margin below the safe height, 5th percentile (m) | IDEAL: ABOVE 0 (negative = CG too high)": [
            "Multiline", [r"Curriculum/cg/margin_to_safe_p05$"]],
        "Band table version | INFO: steps up each time the band watcher updates the table": [
            "Multiline", [r"Curriculum/cg/band_version$"]],
        "Live band (re-measured every 500 its): safe CG height at 2 / 4 / 6 m/s (m) | IDEAL: UP or steady (rising = the gait got safer)": [
            "Multiline", [r"Band/h_safe_2ms$", r"Band/h_safe_4ms$", r"Band/h_safe_6ms$"]],
        "Band update: largest change (cm) / regression flag / probe falls (checkpoint skipped if > 0) | IDEAL: small, 0, 0": [
            "Multiline", [r"Band/max_change_cm$", r"Band/regression$", r"Band/probe_falls$"]],
    },
    "3. Tipping and grip (true values, p95)": {
        "Tip ratio: lateral raw / lateral smoothed / longitudinal (1 = tipping) | IDEAL: DOWN, lateral below 0.7": [
            "Multiline", [r"Curriculum/cg/r_lat_p95$", r"Curriculum/cg/r_lat_p95_smoothed$",
                          r"Curriculum/cg/r_lon_p95$"]],
        "Load-transfer ratio / friction use (1 = sliding) | IDEAL: DOWN, both below 0.8": [
            "Multiline", [r"Curriculum/cg/ltr_p95$", r"Curriculum/cg/friction_use_p95$"]],
    },
    "4. Safety": {
        "Episodes ended by a fall / a knee contact / the trunk touching (per iteration) | IDEAL: DOWN, toward 0": [
            "Multiline", [r"Episode_Termination/fell_over$", r"Episode_Termination/knee_contact$",
                          r"Episode_Termination/base_contact$"]],
        "Lowest knee height, front / rear (m) | IDEAL: UP, above 0.08": [
            "Multiline", [r"Curriculum/skate10/knee_min_front_m$", r"Curriculum/skate10/knee_min_rear_m$"]],
        "Hip |angle| p99 (rad) | IDEAL: DOWN, at or below 0.419": ["Multiline", [r"Curriculum/cg/hip_abs_p99_rad$"]],
        "Self-collision barrier / contact count (penalties, negative) | IDEAL: toward 0": [
            "Multiline", [r"Episode_Reward/self_collision_barrier$", r"Episode_Reward/self_collision$"]],
    },
    "5. P2 predictor accuracy by speed band (0-1, 1-3, 3-5, 5+ m/s)": {
        "Velocity error (m/s) | IDEAL: DOWN, below 0.15 (0.30 at 5+)": ["Multiline", [r"Loss/cg_vel_err_"]],
        "CG xy error (cm) | IDEAL: DOWN, below 1.5": ["Multiline", [r"Loss/cg_xy_err_cm_"]],
        "CG height error (cm) | IDEAL: DOWN, below 2": ["Multiline", [r"Loss/cg_h_err_cm_"]],
        "Payload mass error (kg) | IDEAL: DOWN, below 1.0": ["Multiline", [r"Loss/cg_mass_err_"]],
        "Wheel contact accuracy on unambiguous steps | IDEAL: UP, above 0.95": ["Multiline", [r"Loss/cg_contact_acc_"]],
        "Share of wheel-steps whose contact chatters inside 20 ms | INFO: not scored; lower = cleaner contact": [
            "Multiline", [r"Loss/cg_contact_chatter_"]],
        "Normal-force error (fraction of the wheel's load) | IDEAL: DOWN, below 0.15": ["Multiline", [r"Loss/cg_fn_err_"]],
        "Friction coefficient error | IDEAL: DOWN, below 0.15": ["Multiline", [r"Loss/cg_mu_err_"]],
    },
    "6. Reward budget (new terms should be 10-20 % of the total)": {
        "New CG terms (band bonus positive, penalties negative) | IDEAL: bonus UP, penalties toward 0": [
            "Multiline", [r"Episode_Reward/cg_band_inside$", r"Episode_Reward/cg_band_violation$",
                          r"Episode_Reward/tip_margin_lateral$", r"Episode_Reward/tip_margin_longitudinal$",
                          r"Episode_Reward/load_transfer$", r"Episode_Reward/friction_use$"]],
        "Main tracking terms | IDEAL: UP": [
            "Multiline", [r"Episode_Reward/track_lin_vel_x$", r"Episode_Reward/track_lin_vel_y$",
                          r"Episode_Reward/track_ang_vel_z$", r"Episode_Reward/track_ang_vel_z_lin$"]],
        "Bank into turns (flat_orientation penalty, negative) | IDEAL: toward 0": [
            "Multiline", [r"Episode_Reward/flat_orientation$"]],
    },
    "7. Training health": {
        "Mean reward | IDEAL: UP": ["Multiline", [r"Train/mean_reward$"]],
        "Episode length (700 = the full 14 s) | IDEAL: UP, toward 700": ["Multiline", [r"Train/mean_episode_length$"]],
        "Action noise: mean / max std | IDEAL: FLAT or slowly DOWN (a jump up = instability)": [
            "Multiline", [r"Policy/mean_std$", r"Policy/std_max$"]],
        "Learning rate / P2 loss / P1 loss | IDEAL: losses DOWN; learning rate FLAT (adaptive)": [
            "Multiline", [r"Loss/learning_rate$", r"Loss/cg_p2_loss$", r"Loss/predictor$"]],
    },
}

LAYOUTS = {"default": LAYOUT, "skate10": SKATE10_LAYOUT, "cg": CG_LAYOUT}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    layout = CG_LAYOUT if "--cg" in sys.argv else SKATE10_LAYOUT if "--skate10" in sys.argv else LAYOUT
    out = Path(args[0]) / "_dashboard"
    out.mkdir(parents=True, exist_ok=True)
    w = SummaryWriter(str(out))
    w.add_custom_scalars(layout)
    w.close()
    print(f"[OK] dashboard layout written to {out}; open TensorBoard's CUSTOM SCALARS tab")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
