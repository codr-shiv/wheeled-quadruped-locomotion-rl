#!/usr/bin/env python3
"""Mirror only the important curves of a CG run into ``<run>/_important``, grouped by topic.

    python scripts/tb_cg_important.py <run_dir> [--every 120]
    tensorboard --logdir <run_dir>/_important --bind_all

The training log carries ~200 curves. This copies the important ones, renamed so that
TensorBoard's SCALARS tab shows one section per topic (each curve its own graph):

    1_Speed  2_Falls  3_Yaw  4_Robustness  5_CG_stability  6_CG_predictor  7_Rewards  8_Training

and writes a CUSTOM SCALARS layout with the related curves overlaid. The run's own event files
are only read, never changed. New points are appended every ``--every`` seconds.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

# (section, display name, source tag regex). Bands in the predictor tags: 0_1 1_3 3_5 5_up (m/s).
CURVES = [
    ("1_Speed", "speed_cap_unlocked_mps", r"^Curriculum/twofold/cap_x$"),
    ("1_Speed", "top_band_target_speed_mps", r"^Curriculum/twofold/hi_tgt$"),
    ("1_Speed", "top_band_tracking_error_mps", r"^Curriculum/twofold/hi_err$"),
    ("1_Speed", "slow_band_tracking_error_mps", r"^Curriculum/twofold/lo_err$"),
    ("1_Speed", "skate_lane_speed_mps", r"^Curriculum/twofold/skate_vx$"),
    ("1_Speed", "fullstick_lane_speed_mps", r"^Curriculum/skate10/fullstick_vx$"),
    ("1_Speed", "standing_drift_speed_mps", r"^Curriculum/twofold/stand_speed$"),
    ("2_Falls", "fell_over_per_reset", r"^Episode_Termination/fell_over$"),
    ("2_Falls", "knee_contact_per_reset", r"^Episode_Termination/knee_contact$"),
    ("2_Falls", "trunk_contact_per_reset", r"^Episode_Termination/base_contact$"),
    ("2_Falls", "solver_escape_per_reset", r"^Episode_Termination/bad_root_state$"),
    ("2_Falls", "top_speed_fall_fraction", r"^Curriculum/twofold/hi_falls$"),
    ("2_Falls", "knee_height_front_m", r"^Curriculum/skate10/knee_min_front_m$"),
    ("2_Falls", "knee_height_rear_m", r"^Curriculum/skate10/knee_min_rear_m$"),
    ("2_Falls", "episode_length", r"^Train/mean_episode_length$"),
    ("2_Falls", "self_collision_per_reset", r"^Episode_Termination/self_collision$"),
    ("3_Yaw", "turn_rate_cap_unlocked_radps", r"^Curriculum/twofold/cap_yaw$"),
    ("3_Yaw", "turn_tracking_error_radps", r"^Curriculum/twofold/yaw_err$"),
    ("3_Yaw", "heading_error_actor_sees_rad", r"^Curriculum/skate10/heading_err_abs$"),
    ("3_Yaw", "lateral_tip_ratio_p95", r"^Curriculum/cg/r_lat_p95$"),
    ("4_Robustness", "rho_robustness_level", r"^Curriculum/twofold/rho$"),
    ("4_Robustness", "speed_unlocked", r"^Curriculum/twofold/speed_unlocked$"),
    ("4_Robustness", "sideways_cap_mps", r"^Curriculum/twofold/cap_y$"),
    ("4_Robustness", "sideways_tracking_error_mps", r"^Curriculum/twofold/y_err$"),
    ("5_CG_stability", "cg_inside_safe_band_frac", r"^Curriculum/cg/band_inside_frac$"),
    ("5_CG_stability", "cg_margin_to_safe_curve_p05_m", r"^Curriculum/cg/margin_to_safe_p05$"),
    ("5_CG_stability", "cg_height_at_speed_m", r"^Curriculum/cg/h_mean_fast$"),
    ("5_CG_stability", "lateral_tip_ratio_p95", r"^Curriculum/cg/r_lat_p95$"),
    ("5_CG_stability", "longitudinal_tip_ratio_p95", r"^Curriculum/cg/r_lon_p95$"),
    ("5_CG_stability", "load_transfer_ratio_p95", r"^Curriculum/cg/ltr_p95$"),
    ("5_CG_stability", "friction_use_p95", r"^Curriculum/cg/friction_use_p95$"),
    ("5_CG_stability", "hip_abs_angle_p99_rad", r"^Curriculum/cg/hip_abs_p99_rad$"),
    ("5_CG_stability", "band_h_safe_at_6mps_m", r"^Curriculum/cg/h_safe_6ms$"),
    ("5b_CG_v2_safety", "{n}", r"^Curriculum/cg_v2/(?P<n>tyre_gap_same_p01|gap_cross_p01|virtual_collision_rate|"
                               r"self_contact_rate|wheelbase_p01|trunk_clearance_p01|trunk_clearance_mean|"
                               r"trunk_clearance_obstacles_p01|trunk_clearance_curbs_p01|ramp)$"),
    ("5c_CG_v2_joints_gait", "{n}", r"^Curriculum/cg_v2/(?P<n>track_width_mean|track_width_demand_hi|"
                                    r"track_width_demand_lo|balance_demand_mean|thigh_share_grounded|"
                                    r"power_share_hip|power_share_thigh|power_share_calf|gait_n[0-4]|"
                                    r"gait2_diag|gait2_side|gait2_fore_hind|duty)$"),
    ("6_CG_predictor", "velocity_err_mps_{b}", r"^Loss/cg_vel_err_(?P<b>\w+)$"),
    ("6_CG_predictor", "cg_height_err_cm_{b}", r"^Loss/cg_h_err_cm_(?P<b>\w+)$"),
    ("6_CG_predictor", "cg_horizontal_err_cm_{b}", r"^Loss/cg_xy_err_cm_(?P<b>\w+)$"),
    ("6_CG_predictor", "mass_err_kg_{b}", r"^Loss/cg_mass_err_(?P<b>\w+)$"),
    ("6_CG_predictor", "contact_accuracy_{b}", r"^Loss/cg_contact_acc_(?P<b>\w+)$"),
    ("6_CG_predictor", "wheel_force_err_frac_{b}", r"^Loss/cg_fn_err_(?P<b>\w+)$"),
    ("6_CG_predictor", "friction_err_{b}", r"^Loss/cg_mu_err_(?P<b>\w+)$"),
    ("6_CG_predictor", "gates_all_ok", r"^Loss/cg_gates_ok$"),
    ("6_CG_predictor", "p2_loss", r"^Loss/cg_p2_loss$"),
    ("7_Rewards", "{n}", r"^Episode_Reward/(?P<n>track_lin_vel_x|track_ang_vel_z|track_lin_vel_y|directional_progress|"
                         r"speed_beyond_rolling|low_speed_linear|com_forward_progress|heading_hold|fall|"
                         r"cg_band_inside|cg_band_violation|tip_margin_lateral|tip_margin_longitudinal|"
                         r"load_transfer|friction_use|self_collision_barrier|self_collision|knee_clearance|self_collision_skin|"
                         r"virtual_self_collision|wheelbase_floor|trunk_clearance|stance_width_adaptive|coordinated_stroke|"
                         r"stride_air_time|"
                         r"flat_orientation|cost_of_transport)$"),
    ("8_Training", "mean_reward", r"^Train/mean_reward$"),
    ("8_Training", "action_noise_std", r"^Policy/mean_std$"),
    ("8_Training", "value_loss", r"^Loss/value$"),
    ("8_Training", "surrogate_loss", r"^Loss/surrogate$"),
    ("8_Training", "learning_rate", r"^Loss/learning_rate$"),
    ("8_Training", "mirror_loss", r"^Loss/symmetry$"),
    ("8_Training", "steps_per_s", r"^Perf/total_fps$"),
    ("8_Training", "collection_time_s", r"^Perf/collection_time$"),
    ("8_Training", "learning_time_s", r"^Perf/learning_time$"),
]
RX = [(sec, name, re.compile(rx)) for sec, name, rx in CURVES]

# Good direction of every curve, appended to its name so a degradation is visible at a glance:
#   __UP  should rise   __DOWN  should fall   __TO_0 / __TO_1  should reach / stay at 0 / 1
#   __IN_BAND  stay between the CG band's curves   __INFO  context only (no good direction)
DIRECTION = {
    "speed_cap_unlocked_mps": "UP", "top_band_target_speed_mps": "UP", "top_band_tracking_error_mps": "DOWN",
    "slow_band_tracking_error_mps": "DOWN", "skate_lane_speed_mps": "UP", "fullstick_lane_speed_mps": "UP",
    "standing_drift_speed_mps": "DOWN", "max_speed_reached_mps": "UP", "top_speed_this_iteration_mps": "UP",
    "fell_over_per_reset": "DOWN", "knee_contact_per_reset": "TO_0", "trunk_contact_per_reset": "TO_0",
    "solver_escape_per_reset": "TO_0", "top_speed_fall_fraction": "DOWN", "knee_height_front_m": "UP",
    "knee_height_rear_m": "UP", "episode_length": "UP",
    "turn_rate_cap_unlocked_radps": "UP", "turn_tracking_error_radps": "DOWN", "heading_error_actor_sees_rad": "DOWN",
    "lateral_tip_ratio_p95": "DOWN",
    "rho_robustness_level": "TO_1", "speed_unlocked": "TO_1", "sideways_cap_mps": "UP",
    "sideways_tracking_error_mps": "DOWN",
    "cg_inside_safe_band_frac": "UP", "cg_margin_to_safe_curve_p05_m": "UP", "cg_height_at_speed_m": "IN_BAND",
    "longitudinal_tip_ratio_p95": "DOWN", "load_transfer_ratio_p95": "DOWN", "friction_use_p95": "DOWN",
    "hip_abs_angle_p99_rad": "DOWN", "band_h_safe_at_6mps_m": "INFO",
    "velocity_err_mps": "DOWN", "cg_height_err_cm": "DOWN", "cg_horizontal_err_cm": "DOWN", "mass_err_kg": "DOWN",
    "contact_accuracy": "UP", "wheel_force_err_frac": "DOWN", "friction_err": "DOWN", "gates_all_ok": "TO_1",
    "p2_loss": "DOWN",
    "mean_reward": "UP", "action_noise_std": "DOWN", "value_loss": "DOWN", "surrogate_loss": "INFO",
    "learning_rate": "INFO", "mirror_loss": "DOWN", "steps_per_s": "UP", "collection_time_s": "DOWN",
    "learning_time_s": "DOWN",
    "top_speed_flat_0kg": "UP", "top_speed_flat_0kg_peak": "UP", "top_speed_flat_10kg": "UP",
    "yaw_ratio_spot_2rad": "TO_1", "yaw_ratio_5ms_05rad": "TO_1",
    "yaw_ratio_spot_05rad": "TO_1", "yaw_ratio_spot_1rad": "TO_1", "vy_ratio_05": "TO_1", "vy_ratio_03_10kg": "TO_1",
    "n_regressions": "TO_0", "falls": "TO_0", "push_survived": "TO_1",
    "goal_speed_met": "TO_1",
}
# rewards: positive terms should rise; penalties are negative and should rise toward 0
POSITIVE_REWARDS = {"track_lin_vel_x", "track_ang_vel_z", "track_lin_vel_y", "directional_progress",
                    "speed_beyond_rolling", "low_speed_linear", "com_forward_progress", "cg_band_inside"}


def direction(sec: str, name: str) -> str:
    if sec == "7_Rewards":
        return "UP" if name in POSITIVE_REWARDS else "UP_TO_0"
    if name in DIRECTION:
        return DIRECTION[name]
    for k, v in DIRECTION.items():  # per-speed-band predictor tags: <name>_<band>
        if name.startswith(k + "_"):
            return v
    return "INFO"


LABEL = {"UP": "▲ UP", "DOWN": "▼ DOWN", "TO_0": "→ 0", "TO_1": "→ 1", "UP_TO_0": "▲ toward 0",
         "IN_BAND": "↔ in band", "INFO": "· info"}


def tagged(sec: str, name: str) -> str:
    """Card title: the good direction FIRST, so it shows on the graph itself (titles are truncated at the end)."""
    return f"{sec}/{LABEL[direction(sec, name)]} | {name}"


LEGEND = """### How to read these curves: each graph title starts with its GOOD direction
| title starts with | meaning | degradation looks like |
|---|---|---|
| `▲ UP` | should rise over training | a sustained drop |
| `▼ DOWN` | should fall | a sustained rise |
| `→ 0` | should reach and stay at 0 | anything above 0 that persists |
| `→ 1` | should reach and stay at 1 | falling away from 1 |
| `▲ toward 0` | a penalty (negative): should rise toward 0 | getting more negative |
| `↔ in band` | CG height: stay between the floor (0.28 m; CG v2: 0.25 m) and the safe curve (about 0.48 m) | leaving the band either way |
| `· info` | context only | (no good direction) |

**Goals:** `0_Goal_MuJoCo/▲ UP | top_speed_flat_0kg` >= **6.8 m/s**, `→ 0 | falls`, `→ 1 | push_survived`,
yaw ratios `→ 1`. Short dips right after a curriculum step (speed / turn cap up) are normal; judge
the trend over a few hundred iterations.
"""

LAYOUT = {
    "Speed": {
        "▲ UP: MAX SPEED REACHED (m/s), running max and this iteration": [
            "Multiline", [r"1_Speed/.*max_speed_reached", r"1_Speed/.*top_speed_this_iteration"]],
        "▲ UP: speed cap vs target vs actual lane speeds (m/s)": ["Multiline", [r"1_Speed/.*(speed_cap|top_band_target|skate_lane|fullstick)"]],
        "▼ DOWN: speed tracking errors (m/s)": ["Multiline", [r"1_Speed/.*error"]],
    },
    "Falls": {
        "▼ DOWN: falls / knee / trunk terminations per reset": ["Multiline", [r"2_Falls/.*per_reset"]],
        "▲ UP: knee height above ground (m), keep > 0.12": ["Multiline", [r"2_Falls/.*knee_height"]],
    },
    "Yaw": {"turn cap ▲ UP, turn error ▼ DOWN": ["Multiline", [r"3_Yaw/.*turn"]]},
    "CG stability": {
        "▼ DOWN: tip ratios / load transfer (1 = tipping, keep < 0.7)": ["Multiline", [r"5_CG_stability/.*tip_ratio", r"5_CG_stability/.*load_transfer"]],
        "CG band: inside fraction ▲ UP, margin ▲ UP, CG height ↔ in band": ["Multiline", [r"5_CG_stability/.*cg_"]],
    },
    "CG predictor (per speed band)": {
        "▼ DOWN: velocity error per speed band (m/s)": ["Multiline", [r"6_CG_predictor/.*velocity_err"]],
        "▼ DOWN: CG height error per speed band (cm)": ["Multiline", [r"6_CG_predictor/.*cg_height_err"]],
        "▼ DOWN: mass error per speed band (kg)": ["Multiline", [r"6_CG_predictor/.*mass_err"]],
        "▲ UP: wheel contact accuracy per speed band": ["Multiline", [r"6_CG_predictor/.*contact_accuracy"]],
    },
    "Training": {"▲ UP: mean reward": ["Multiline", [r"8_Training/.*mean_reward"]], "▼ DOWN (slowly): action noise": ["Multiline", [r"8_Training/.*action_noise"]]},
}


def rename(tag: str) -> str | None:
    for sec, name, rx in RX:
        m = rx.match(tag)
        if m:
            return tagged(sec, name.format(**m.groupdict()))
    return None


def run_chain(run: Path) -> list[Path]:
    """This run folder plus the earlier folders of the same run (each resume makes a new folder
    named <stamp>_<run_name>), oldest first."""
    suffix = run.name.split("_", 2)[-1] if run.name.count("_") >= 2 else run.name
    sibs = sorted(p for p in run.parent.iterdir() if p.is_dir() and p.name.endswith("_" + suffix) and p.name <= run.name)
    return sibs or [run]


def merged_scalars(chain: list[Path]) -> dict[str, list[tuple[int, float]]]:
    """Scalars of the whole chain on one iteration axis: a folder's points count only below the first
    iteration of the next folder (a resume restarts from a checkpoint; later points of the older folder
    were discarded by that restart)."""
    data: list[dict[str, list[tuple[int, float]]]] = []
    for d in chain:
        ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
        ea.Reload()
        data.append({t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags().get("scalars", [])})
    out: dict[str, list[tuple[int, float]]] = {}
    for i, sc in enumerate(data):
        # first ITERATION of the next folder (Train/*/time tags are stepped by wall-clock seconds; skip them)
        # cut at the earliest start of ANY later folder: a resume from an older checkpoint (rollback to
        # the best point) discards everything the earlier folders logged from that iteration on
        starts = [min((v[0][0] for t, v in later.items() if v and not t.endswith("/time")), default=None)
                  for later in data[i + 1:]]
        starts = [x for x in starts if x is not None]
        nxt = min(starts) if starts else None
        for t, pts in sc.items():
            out.setdefault(t, []).extend(p for p in pts if nxt is None or p[0] < nxt)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--every", type=float, default=120.0)
    a = ap.parse_args()
    w = SummaryWriter(str(a.run / "_important"))
    w.add_custom_scalars(LAYOUT)
    w.add_text("Legend/how_to_read", LEGEND, 0)
    last: dict[str, int] = {}
    best = {"v": float("-inf")}
    while True:
        sc = merged_scalars(run_chain(a.run))
        for tag, pts in sc.items():
            new = rename(tag)
            if new is None:
                continue
            for step, val in sorted(pts):
                if step > last.get(new, -1):
                    w.add_scalar(new, val, step)
                    last[new] = step
        # top speed actually reached: best of the full-stick and skate lanes, and its running maximum
        lanes = {}
        for tag in ("Curriculum/skate10/fullstick_vx", "Curriculum/twofold/skate_vx"):
            for step, val in sc.get(tag, []):
                lanes[step] = max(lanes.get(step, float("-inf")), val)
        for step in sorted(lanes):
            if step > last.get("1_Speed/max_speed_reached_mps", -1):
                best["v"] = max(best["v"], lanes[step])
                w.add_scalar(tagged("1_Speed", "top_speed_this_iteration_mps"), lanes[step], step)
                w.add_scalar(tagged("1_Speed", "max_speed_reached_mps"), best["v"], step)
                last["1_Speed/max_speed_reached_mps"] = step
        # MuJoCo goal checks (scripts/cg_goal_probe.py): <folder>/_goal/<N>.json across the chain
        for d in run_chain(a.run):
            for f in sorted((d / "_goal").glob("*.json")) if (d / "_goal").is_dir() else []:
                try:
                    g = json.loads(f.read_text())
                except ValueError:
                    continue
                n = int(g["iteration"])
                for k in ("top_speed_flat_0kg", "top_speed_flat_0kg_peak", "top_speed_flat_10kg",
                          "yaw_ratio_spot_2rad", "yaw_ratio_5ms_05rad", "yaw_ratio_spot_05rad", "yaw_ratio_spot_1rad",
                          "vy_ratio_05", "vy_ratio_03_10kg", "falls", "push_survived", "goal_speed_met",
                          "n_regressions"):
                    tag = tagged("0_Goal_MuJoCo", k)
                    if g.get(k) is not None and n > last.get(tag, -1):
                        w.add_scalar(tag, float(g[k]), n)
                        last[tag] = n
        w.flush()
        time.sleep(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
