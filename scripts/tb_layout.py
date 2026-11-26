"""Write the TensorBoard CUSTOM SCALARS layout for the one-shot run: one chart per curve, and every
chart title says which way the curve should go.

    python scripts/tb_layout.py <tensorboard_logdir>

Writes an event file into ``<logdir>/_layout``; open TensorBoard on ``<logdir>`` and pick the
CUSTOM SCALARS tab. Training curves come from the run folders (``Curriculum/*``, ``Train/*``,
``Episode_Reward/*``, ``Loss/*``); MuJoCo goal checks from ``<run>/goal_tb`` (``Goal/*``).
Tags are regular expressions, so a chart follows the curve across resumes (each resume is a new
run folder).

Direction marks: ``UP`` = higher is better, ``DOWN`` = lower is better, ``-> x`` = should settle
near x, ``INFO`` = context, no good direction.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

UP, DOWN = "↑ higher is better", "↓ lower is better"


def near(x: str) -> str:
    return f"→ should stay near {x}"


INFO = "info (context)"

# (tag regex, title, direction)
SECTIONS: dict[str, list[tuple[str, str, str]]] = {
    "1 Speed (MuJoCo goal checks)": [
        ("Goal/top_speed_flat_0kg$", "Top speed, flat, 0 kg (m/s)", UP),
        ("Goal/top_speed_flat_10kg$", "Top speed, flat, 10 kg (m/s)", UP),
        ("Goal/top_speed_uneven_0kg$", "Top speed, 6 cm uneven ground (m/s)", UP),
        ("Goal/top_speed_kerbs_10kg$", "Top speed over 10 cm kerbs, 10 kg (m/s)", UP),
        ("Goal/kerbs_2ms_10kg_speed$", "2 m/s over 10 cm kerbs, 10 kg: speed (m/s)", near("2")),
        ("Goal/cot_flat_0kg$", "Cost of transport at top speed, 0 kg", DOWN),
        ("Goal/cot_flat_10kg$", "Cost of transport at top speed, 10 kg", DOWN),
        ("Goal/score$", "Best-model score (0 = failed the gate)", UP),
        ("Goal/deploy_gate_ok$", "xTerra deployability gate passed (1 = yes)", near("1")),
    ],
    "2 Stability (MuJoCo goal checks)": [
        ("Goal/falls$", "Falls (ramp sweeps not counted; set smoothing 0)", near("0")),
        ("Goal/falls_no_kerbs$", "Falls without the kerb runs", near("0")),
        ("Goal/push_survived$", "250 N side push while moving survived (1 = yes)", near("1")),
        ("Goal/stand_push_survived$", "150 N push while standing survived (1 = yes)", near("1")),
        ("Goal/roll_max_deg_upright$", "Max roll, runs without a fall (deg)", DOWN),
        ("Goal/pitch_max_deg_upright$", "Max pitch, runs without a fall (deg)", DOWN),
        ("Goal/yaw_ratio_spot_05rad$", "Spot turn 0.5 rad/s: yaw ratio", near("1")),
        ("Goal/yaw_ratio_spot_2rad$", "Spot turn 2 rad/s: yaw ratio", near("1")),
        ("Goal/vy_ratio_04$", "Sideways 0.4 m/s: speed ratio", near("1")),
        ("Goal/kerbs_2ms_10kg_fell$", "Fell at 2 m/s over kerbs (1 = fell)", near("0")),
        ("Goal/yaw_ratio_5ms_05rad$", "Turn at 5 m/s, 0.5 rad/s: yaw ratio", near("1")),
        ("Goal/yaw_ratio_2ms_1rad$", "Turn at 2 m/s, 1 rad/s: yaw ratio", near("1")),
        ("Goal/raw_step4_speed$", "Instant 4 m/s from rest, no shaper: speed (m/s)", near("4")),
        ("Goal/raw_side10_vy_ratio$", "Sideways 1 m/s, no shaper: vy ratio", near("1")),
        ("Goal/raw_side10_fell$", "Sideways 1 m/s, no shaper: fell (1 = yes)", near("0")),
        ("Goal/height_err_flat_0kg$", "Base height error vs stance, flat (m)", near("0")),
        ("Goal/hip_abd_mean_flat_0kg$", "Mean hip abduction, flat (rad)", DOWN),
        ("Goal/self_contact_frac_max_no_kerbs$", "Self-contact without the kerb runs (fraction of time)", near("0")),
        ("Goal/heading_drift_flat_deg$", "Heading drift on a straight run (deg)", near("0")),
    ],
    "3 CG stability (training, true state)": [
        ("Curriculum/monitor/h_minus_stance_mean_moving$", "CG height minus stance CG, moving (m)", near("0")),
        ("Curriculum/monitor/cg_h_p01$", "CG height, lowest 1 % (m)", UP),
        ("Curriculum/monitor/below_band_frac$", "Time below the lower CG curve", DOWN),
        ("Curriculum/monitor/below_half_stance_frac$", "Time below half the stance CG height", near("0")),
        ("Curriculum/monitor/band_inside_frac$", "Time inside the CG curves, moving", UP),
        ("Curriculum/cg_band/h_safe_4ms$", "CG curve: safe upper height at 4 m/s (m)", INFO),
        ("Curriculum/cg_band/h_lo_2ms$", "CG curve: lower limit at 2 m/s (m)", INFO),
        ("Curriculum/cg_band/version$", "CG curve recalibrations so far", INFO),
        ("Curriculum/monitor/cg_d_p95$", "CG distance from trunk centre, worst 5 % of moving robots (m)", DOWN),
        ("Curriculum/monitor/cg_zone1_frac$", "Moving robots with the CG inside 5 cm (zone 1)", UP),
        ("Curriculum/monitor/cg_zone3_frac$", "Moving robots with the CG beyond 8 cm, inside the wheels (zone 3)", near("0")),
        ("Curriculum/monitor/cg_zone4_frac$", "Moving robots with the CG outside the wheels (zone 4)", near("0")),
        ("Curriculum/monitor/support_p05$", "Support-polygon margin, worst 5 % (m)", UP),
        ("Curriculum/monitor/front_support_p05$", "CG distance behind front wheels, worst 5 % (m)", UP),
        ("Curriculum/monitor/r_lat_p95$", "Rollover ratio, worst 5 % (1 = tipping)", DOWN),
        ("Curriculum/monitor/friction_use_p95$", "Wheel friction use, worst 5 % (1 = slipping)", DOWN),
        ("Curriculum/monitor/post_push_vy_err$", "Sideways speed error 0.3 s after a push (m/s)", DOWN),
    ],
    "4 Deployability (training)": [
        ("Curriculum/one_shot/stage_deploy_gate_ok$", "Training deployability gate (1 = passing)", near("1")),
        ("Curriculum/one_shot/stage_kerb_success_frac$", "Kerb tiles: episodes without a fall", UP),
        ("Curriculum/one_shot/stage_yaw_err_rel$", "Turn-rate error / turn command", DOWN),
        ("Curriculum/one_shot/ylo_rel$", "Small turns 0.15-0.6 rad/s: error / command (gate <= 0.40)", DOWN),
        ("Curriculum/one_shot/fyaw_rel$", "Turns above 3.5 m/s: error / command", DOWN),
        ("Curriculum/one_shot/stage_gate_low_frac$", "Robots > 5 cm below stance", DOWN),
        ("Curriculum/one_shot/stage_gate_near_collision_frac$", "Robots with legs < 2 cm apart", DOWN),
        ("Curriculum/one_shot/stage_gate_front_support_frac$", "Robots with front wheels well ahead of CG", UP),
        ("Curriculum/one_shot/stage_gate_cg_in8_frac$", "Moving robots with the CG inside 8 cm (gate >= 0.95)", UP),
        ("Curriculum/monitor/self_gap_min$", "Smallest leg-to-leg gap (m)", UP),
        ("Curriculum/monitor/wheel_d_min$", "Smallest wheel-to-wheel distance (m)", UP),
        ("Curriculum/monitor/front_knee_h_p01$", "Front knee height, lowest 1 % (m)", UP),
        ("Curriculum/monitor/front_thigh_dz_max$", "Front knee above hip, max (m; must stay < 0)", DOWN),
        ("Curriculum/monitor/hip_abs_mean$", "Mean hip abduction (rad)", DOWN),
        ("Curriculum/monitor/fast_flight_frac$", "All four wheels in the air, fast robots", near("0")),
        ("Curriculum/monitor/fast_one_wheel_frac$", "Only one wheel down, fast robots", near("0")),
        ("Curriculum/monitor/front_power_share$", "Front legs' share of leg power", near("<= 0.40")),
    ],
    "5 Curriculum": [
        ("Curriculum/one_shot/stage_stage$", "Stage (1 stand, 2 roll, 3 trot, 4 speed, 5 polish)", UP),
        ("Curriculum/one_shot/cap_x$", "Forward speed cap (m/s)", UP),
        ("Curriculum/one_shot/stage_cap_ceiling$", "MuJoCo speed ceiling for the cap (m/s)", UP),
        ("Curriculum/one_shot/cap_y$", "Sideways speed cap (m/s)", UP),
        ("Curriculum/one_shot/cap_yaw$", "Turn-rate cap (rad/s)", UP),
        ("Curriculum/one_shot/rho$", "Robustness level rho (pushes, payload, friction)", near("1")),
        ("Curriculum/one_shot/stage_fall_frac$", "Falls, all episodes", DOWN),
        ("Curriculum/one_shot/hi_falls$", "Falls at the top of the speed range", DOWN),
        ("Curriculum/one_shot/hi_err$", "Forward speed error at the cap (m/s)", DOWN),
        ("Curriculum/one_shot/yaw_err$", "Turn-rate error (rad/s)", DOWN),
        ("Curriculum/one_shot/y_err$", "Sideways speed error (m/s)", DOWN),
        ("Curriculum/terrain_levels/mean$", "Terrain difficulty level, mean", UP),
    ],
    "6 Learning": [
        ("Train/mean_reward$", "Mean episode reward", UP),
        ("Train/mean_episode_length$", "Mean episode length (steps, max 700)", UP),
        ("Episode_Termination/fell_over$", "Episodes ended by tipping past 70 deg", DOWN),
        ("Episode_Termination/illegal_ground_contact$", "Episodes ended by a body part on the ground", DOWN),
        ("Policy/mean_std$", "Exploration noise (action std)", INFO),
        ("Loss/cg_p2_alpha$", "Predictor blend into the policy", near("1")),
        ("Loss/cg_gates_ok$", "Predictor accuracy gates passed (1 = yes)", near("1")),
        ("Loss/cg_h_err_cm_1_3$", "Predictor CG-height error at 1-3 m/s (cm)", DOWN),
        ("Loss/value$", "Critic value loss", DOWN),
    ],
    "7 Key reward terms (per episode)": [
        ("Episode_Reward/track_lin_vel_x$", "Forward speed tracking reward", UP),
        ("Episode_Reward/speed_beyond_rolling$", "Speed beyond the 3.4 m/s rolling limit reward", UP),
        ("Episode_Reward/track_ang_vel_z_lin$", "Turn-rate tracking reward", UP),
        ("Episode_Reward/track_ang_vel_z$", "Turn-rate tracking reward (precise)", UP),
        ("Episode_Reward/bank_into_turn$", "Bank into turns reward (lean for the commanded turn)", UP),
        ("Episode_Reward/cost_of_transport$", "Cost-of-transport penalty", near("0")),
        ("Episode_Reward/knee_height$", "Knee-height penalty", near("0")),
        ("Episode_Reward/cg_height_limits$", "CG height-limit penalty", near("0")),
        ("Episode_Reward/cg_vertical$", "CG up-and-down penalty", near("0")),
        ("Episode_Reward/cg_zone_reward$", "CG inside 5 cm reward", UP),
        ("Episode_Reward/cg_zone_penalty$", "CG outside 5 cm penalty (band, beyond 8 cm, outside wheels)", near("0")),
        ("Episode_Reward/diagonal_gait$", "Diagonal walking reward", UP),
        ("Episode_Reward/gait_pattern$", "Non-diagonal swing / flight penalty", near("0")),
        ("Episode_Reward/hip_posture$", "Hip 0-24 deg penalty (off when hips are needed)", near("0")),
        ("Episode_Reward/hip_limit$", "Hip beyond 24 deg penalty (always on)", near("0")),
        ("Episode_Reward/wheel_fore_aft_range$", "Wheel placement penalty", near("0")),
    ],
}


def layout() -> dict:
    return {cat: {f"{title}  [{direction}]": ["Multiline", [tag]] for tag, title, direction in items}
            for cat, items in SECTIONS.items()}


def main() -> int:
    logdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("logs")
    out = logdir / "_layout"
    for f in out.glob("events.out.tfevents.*"):
        f.unlink()  # one layout only
    w = SummaryWriter(str(out))
    w.add_custom_scalars(layout())
    w.close()
    print(f"[tb] custom-scalars layout ({sum(len(v) for v in SECTIONS.values())} charts) written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
