"""Write the TensorBoard CUSTOM SCALARS layout for the one-shot run: one chart per curve, and every
chart title says which way the curve should go.

    python scripts/tb_layout.py <tensorboard_logdir>

Writes an event file into ``<logdir>/_layout``; open TensorBoard on ``<logdir>`` and pick the
CUSTOM SCALARS tab. Training curves come from the run folders (``Curriculum/*``, ``Train/*``,
``Episode_Reward/*``, ``Loss/*``); MuJoCo goal checks from ``<run>/goal_tb`` (``Goal/*``).
Tags are regular expressions (one chart may hold several curves). The doomsday launcher resumes into one
fixed run folder, so every curve is one line across restarts.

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
    "3 Curriculum: stage and dials": [
        ("Curriculum/xt/stage/index$", "Stage (1 S1 stand, 2 S2 roll, 3 S3 trot, 4 S4 speed, 5-7 S5a/b/c polish)", UP),
        ("Curriculum/xt/dial/(cap_x|x_limit|ceiling)$", "Forward cap c_x, its limit now and the MuJoCo ceiling (m/s)", UP),
        ("Curriculum/xt/dial/cap_obs$", "Obstacle speed cap c_obs (m/s)", UP),
        ("Curriculum/xt/dial/cap_y$", "Sideways cap c_y (m/s; max 0.6)", UP),
        ("Curriculum/xt/dial/rho$", "Robustness level rho (pushes, payload, friction)", near("stage limit")),
        ("Curriculum/xt/dial/row_cap$", "Terrain row cap", UP),
        ("Curriculum/terrain_levels/mean$", "Terrain row, mean of all robots", INFO),
        ("Curriculum/xt/dial/p2_blend$", "Predictor blend into the actor", near("1")),
        ("Curriculum/xt/dial/wheel_placement_w$", "wheel_placement weight (ramp -0.3 -> -0.5 at S3 start)", INFO),
        ("Curriculum/xt/dial/frozen$", "c_x and c_obs frozen (end of S4)", INFO),
        ("Curriculum/xt/stage/exit_streak$", "Stage exit: decisions in a row with every condition met (2 = exit)", INFO),
        ("Curriculum/xt/stage/iters_in_stage$", "Iterations in the current stage", INFO),
        ("Curriculum/xt_mon/exit/.*", "Stage exit conditions (1 = met)", near("1")),
    ],
    "4 Curriculum: gates": [
        ("Curriculum/xt_mon/x/(err|bar_up|bar_down)$", "Forward error at the cap vs promote / demote bars (m/s)", DOWN),
        ("Curriculum/xt_mon/x/n$", "Forward top-band samples, pooled (>= 2,000 per window)", INFO),
        ("Curriculum/xt_mon/y/(err|bar_up|bar_down)$", "Sideways error at the cap vs bars (m/s)", DOWN),
        ("Curriculum/xt_mon/obs/(success|falls|stalls)$", "Obstacle strikes: success / falls / stalls", INFO),
        ("Curriculum/xt_mon/obs/strikes$", "Obstacle strikes scored, pooled (>= 200 per window)", INFO),
        ("Curriculum/xt_mon/obs/speed_kept$", "Speed kept past an edge / target", UP),
        ("Curriculum/xt_mon/falls/(gated|standing|stop_lane|all)$", "Falls: gated lanes / standing / stop lane / all", DOWN),
        ("Curriculum/xt_mon/row/(nonflat_falls|mean_level_nonflat)$", "Row cap gate: non-flat falls, mean non-flat row", INFO),
        ("Curriculum/xt_mon/slow/err$", "Slow band 0.15-0.5 m/s error (<= 0.25)", DOWN),
        ("Curriculum/xt_mon/standing/(drift|pose_err)$", "Standing drift (m/s) and pose error (rad)", DOWN),
        ("Curriculum/xt_mon/turn/(large_rel|small_rel|speed_rel)$", "Turn error / command: large, small, at speed", DOWN),
        ("Curriculum/xt_mon/gait/flight$", "Flight share above 3 m/s (< 0.02)", DOWN),
        ("Curriculum/xt_mon/gait/diagonal$", "Diagonal share of 2-wheels-up steps above 3 m/s (>= 0.80)", UP),
        ("Curriculum/xt_mon/bb_missing_frac$", "Steps without the commands' blackboard keys (should be 0)", near("0")),
    ],
    "5 Curriculum: interlock and monitors": [
        ("Curriculum/xt/interlock/(pause|ramp_active|noise_rising|lane_alarm)$", "Promotion blocks: pause / ramp / noise / lane alarm", INFO),
        ("Curriculum/xt/interlock/rho_streak$", "rho healthy decisions in a row (2 to step)", INFO),
        ("Curriculum/xt/interlock/(robust_lock_released|lock_decisions)$", "Robust-first lock released / decisions at it", INFO),
        ("Curriculum/xt/interlock/entropy_halve_pending$", "Noise kept rising: entropy halves at next resume", near("0")),
        ("Curriculum/xt_mon/noise/(std_legs|std_wheels)$", "Action noise, legs / wheels (watch: +15 % in 300 it)", INFO),
        ("Curriculum/xt_mon/lane_v/.*", "Achieved speed per lane (collapse alarm: -30 % in 300 it)", UP),
        ("Curriculum/xt_mon/lane_ratio/.*", "Achieved / target speed per lane", near("1")),
        ("Curriculum/xt_mon/deploy/ok$", "Training deployability gate (1 = passing)", near("1")),
        ("Curriculum/xt_mon/deploy/(low_frac|out_frac|near_frac)$", "CG > 5 cm low / CG outside wheels / legs < 2 cm", DOWN),
        ("Curriculum/xt_mon/deploy/(in7_frac|front_ok_frac)$", "CG within 7 cm / front wheels ahead of hip - 2 cm", UP),
        ("Curriculum/xt_mon/deploy/hip_p99_deg$", "Hip angle 99th percentile (deg, < 10)", DOWN),
        ("Curriculum/xt_mon/deploy/knee_p01_m$", "Front knee height, lowest 1 % (m, >= 0.19)", UP),
        ("Curriculum/cg_band/(h_safe_4ms|h_limit_4ms|h_lo_2ms)$", "CG band at 4 m/s (safe, limit) and lower curve at 2 m/s (m)", INFO),
        ("Curriculum/cg_band/(version|mode)$", "CG band version; mode 0 off (S1), 1 on, 2 frozen (S5)", INFO),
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
        ("Loss/learning_rate$", "Adaptive learning rate (floor 1e-4)", INFO),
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
