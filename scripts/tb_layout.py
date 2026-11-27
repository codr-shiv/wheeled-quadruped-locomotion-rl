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
    # Tags = the summary keys scripts/goal_watch.py writes as Goal/<key> (schema in its docstring).
    "1 Speed and tracking (MuJoCo goal checks, every 200 it)": [
        ("Goal/top_speed_0kg$", "Top speed, slow ramp, flat, 0 kg (m/s)", UP),
        ("Goal/top_speed_10kg$", "Top speed, slow ramp, flat, 10 kg (m/s)", UP),
        ("Goal/top_speed_(0|10)kg_noisy$", "Top speed with 2x sensor noise + gyro bias (m/s)", UP),
        ("Goal/fullstick_speed$", "Full stick from rest through the deploy wrapper: speed (m/s)", UP),
        ("Goal/kerb_cobs_speed_kept$", "Kerbs at c_obs: share of target speed kept", near("1")),
        ("Goal/course_speed_kept$", "Obstacle course at c_x: share of speed kept", near("1")),
        ("Goal/obstacle_gap$", "Obstacle gap c_x - c_obs (m/s)", near("0")),
        ("Goal/spot_turn_ratio_(05|2)$", "Spot turn 0.5 and 2 rad/s: yaw ratio", near("1")),
        ("Goal/sideways_ratio$", "Sideways 0.5 m/s: speed ratio", near("1")),
        ("Goal/turn_(2ms|5ms)_ratio$", "Turn at 2 m/s + 1 rad/s and 5 m/s + 0.5 rad/s: yaw ratio", near("1")),
        ("Goal/bank_(deg|target_deg)$", "Bank in the 5 m/s turn vs target (deg; D12)", INFO),
        ("Goal/raw_(step4_speed|side_ratio|spot_ratio)$", "Raw probes without the wrapper (instant 4 m/s; ratios)", INFO),
    ],
    "2 Stability and safety (MuJoCo goal checks)": [
        ("Goal/falls_count(_noisy)?$", "Falls across all scenarios, clean and noisy", near("0")),
        ("Goal/(strict_no_fall|no_kerbs_no_fall)$", "No fall anywhere / without kerbs (1 = yes)", near("1")),
        ("Goal/fullstick_no_fall(_noisy)?$", "Full-stick start survived (1 = yes)", near("1")),
        ("Goal/kerb_2ms_pass(_noisy)?$", "10 cm kerb at 2 m/s passed (1 = yes)", near("1")),
        ("Goal/kerb_cobs_pass$", "Kerb at c_obs passed (1 = yes)", near("1")),
        ("Goal/course_no_fall$", "Obstacle course without a fall (1 = yes)", near("1")),
        ("Goal/push_pass(_noisy)?$", "250 N pushes survived (1 = yes)", near("1")),
        ("Goal/self_contact_any(_noisy)?$", "Any self-contact (1 = yes)", near("0")),
        ("Goal/min_self_clearance_m$", "Smallest self-clearance (m)", UP),
        ("Goal/mu(10|16)_hip_max_deg$", "Spot turn at mu 1.0 / 1.6: max hip angle (deg)", DOWN),
        ("Goal/mu(10|16)_torque_share_p95$", "Spot turn at mu 1.0 / 1.6: torque share p95", DOWN),
        ("Goal/mu(10|16)_yaw_ratio$", "Spot turn at mu 1.0 / 1.6: yaw ratio", near("1")),
        ("Goal/drift_pass$", "Drift battery passed (1 = yes; every 400 it)", near("1")),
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
