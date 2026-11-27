"""Reward table for DHAV-1W (REWARD_REFERENCE.md v2.4, "RR"): the one place reward weights and parameters live.

Exactly 44 rows, one per RR term, named as in RR; the functions are in ``mdp/rewards.py`` (one each), the
shared gates in ``mdp/gates.py``, the true CG state in ``mdp/cg_state.py``. The reward manager adds
``weight * f * dt`` per term (dt = 0.02 s), so weights are per second; every f >= 0 and the sign is in the
weight (RR 0.2).

**Dynamic weights.** mjlab weights are static, so the three weights RR changes during training keep a
fixed static weight here and the function multiplies by the dynamic part (one rule for all three):

==================  ==============  ==========================================================================
term                static weight   dynamic part inside the function
==================  ==============  ==========================================================================
wheel_placement     -1.0            x |curr(env)["wheel_placement_w"]|: -0.3, ramped to -0.5 at the start of S3
                                    by the curriculum (``curriculum_cfg.WHEEL_PLACEMENT_W``; RR 7.1, 12.3)
wheel_slip_low_mu   -1.0            x |curriculum_cfg.WHEEL_SLIP_W[stage]|: 0 before S5a, 0.05 in S5a-b,
                                    0.1 in S5c (RR 11.2, 12.3)
straight_yaw_bias   +2.5            x [stage >= curriculum_cfg.STRAIGHT_YAW_BIAS_FROM = S2] (RR 12.3)
==================  ==============  ==========================================================================

**Penalty sum cap (D19).** The 13 penalties of RR sections 4, 5, 7 and 9 (all but ``fall``) share one
scale factor so that their summed |w| f stays <= ``curriculum_cfg.PENALTY_SUM_CAP`` (60 per second); see
``rewards.capped_penalties``. It reads these weights from the live reward manager.

Flags (``curriculum_cfg``, IMPLEMENTATION_GUIDE 0.4, defaults = decided values): D3 yaw gate, D6 hips free
in turns, D8 rate hinge, D13 standing gate with yaw, D14 omega*, D15 cadence cap, D16 stop profile,
D17 progress factor, D18 kerb_lift past the edge and the single-wheel kerb exception, D19 the cap.

This module imports nothing from ``mdp`` at import time (the config package imports the env, which
imports ``mdp``); ``build_rewards`` imports the functions when called.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- weights (per second, RR)
WEIGHTS: dict[str, float] = {
    # 1. High speed and forward tracking
    "track_lin_vel_x": 2.0,                 # RR 1.1
    "low_speed_linear": 4.0,                # RR 1.2
    "speed_beyond_rolling": 2.0,            # RR 1.3
    "coordinated_stroke": 5.0,              # RR 1.4
    # 2. Sideways, turning, straight line
    "track_lin_vel_y": 3.0,                 # RR 2.1
    "hip_sidestep": 1.0,                    # RR 2.2
    "track_ang_vel_z": 3.0,                 # RR 2.3
    "track_ang_vel_z_lin": 3.0,             # RR 2.4
    "heading_hold": -5.0,                   # RR 2.5
    "straight_yaw_bias": 2.5,               # RR 2.6 (x [stage >= S2])
    # 3. Stopping and standing still
    "stopping_speed": -1.0,                 # RR 3.1
    "stance_hold": -0.5,                    # RR 3.2
    "no_command_motion": -0.05,             # RR 3.3
    # 4. CG bounds, vertical (capped, D19)
    "cg_height_band": -10.0,                # RR 4.1
    "cg_vertical": -4.0,                    # RR 4.2
    "knee_height": -8.0,                    # RR 4.3
    "front_trunk_height_floor": -5.0,       # RR 4.4
    # 5. CG bounds, horizontal (the penalty is capped, the reward is not)
    "cg_xy_zone_reward": 1.0,               # RR 5.1
    "cg_xy_zone_penalty": -1.0,             # RR 5.2
    # 6. Gait
    "diagonal_gait": 1.0,                   # RR 6.1 (event)
    "non_diagonal_gait": -1.5,              # RR 6.2
    "wheel_air_dwell": -1.0,                # RR 6.3
    "soft_landing": -0.006,                 # RR 6.4 (per step)
    "leg_motion_when_rolling": -0.01,       # RR 6.5
    # 7. Leg geometry (capped, D19)
    "wheel_placement": -1.0,                # RR 7.1 (x |curriculum weight|: -0.3 -> -0.5)
    "front_knee_limit": -5.0,               # RR 7.2
    "front_thigh_above_parallel": -2.0,     # RR 7.3
    "hip_posture": -1.0,                    # RR 7.4
    "hip_limit": -1.0,                      # RR 7.5
    # 8. Body stability and smoothness
    "flat_orientation": -2.5,               # RR 8.1
    "tip_margin_lateral": -3.0,             # RR 8.2
    "tip_margin_longitudinal": -1.5,        # RR 8.3
    "ang_vel_xy": -0.05,                    # RR 8.4
    "action_rate": -0.3,                    # RR 8.5 (rate hinge inside at 1/15, D8)
    "smoothness": -0.03,                    # RR 8.6
    "wheel_action_rate": -0.01,             # RR 8.7
    # 9. Safety, limits, self-collision (capped except fall, D19)
    "fall": -250.0,                         # RR 9.1 (event)
    "self_collision": -2.0,                 # RR 9.2
    "wheel_min_distance": -2.0,             # RR 9.3
    "joint_stop_proximity": -5.0,           # RR 9.4
    # 10. Energy and actuators
    "cost_of_transport": -0.4,              # RR 10.1
    "actuator_saturation": -0.3,            # RR 10.2
    # 11. Terrain, kerbs, low friction
    "kerb_lift": 2.0,                       # RR 11.1 (event)
    "wheel_slip_low_mu": -1.0,              # RR 11.2 (x |WHEEL_SLIP_W[stage]|: 0, 0.05, 0.1)
}
assert len(WEIGHTS) == 44

# --------------------------------------------------------------------------- term parameters (RR)
PARAMS: dict[str, dict] = {
    "track_lin_vel_x": {"k": 0.25, "sigma_min": 0.1, "sigma_max": 2.5},
    "low_speed_linear": {"narrow_k": 0.3, "width_floor": 0.5, "narrow_share": 0.75},
    "speed_beyond_rolling": {"margin": 0.2},
    "coordinated_stroke": {"v_max": 3.5, "sigma_z": 0.8, "cmd_ramp": (0.4, 1.0), "body_ramp": (0.0, 0.6)},
    "track_lin_vel_y": {"k": 0.4, "sigma_min": 0.08, "sigma_max": 0.15},
    "hip_sidestep": {"lever_m": 0.46, "vy_on": 0.05},
    "track_ang_vel_z": {"k": 0.4, "sigma_min": 0.1, "sigma_max": 0.8},
    "track_ang_vel_z_lin": {"floor": 0.3, "k": 0.6},   # + wide part k 1.5, share 0.25 (RR 2.4 v2.6)
    "heading_hold": {"clip": 0.5},
    "straight_yaw_bias": {"std": 0.05},
    "stopping_speed": {"cmd_off": 0.1},
    "stance_hold": {"std": 0.08, "clip": 4.0, "settle_s": 0.4},
    "no_command_motion": {"lin_cap": 3.0, "yaw_cap": 2.0, "wheel_cap": 45.0},
    "wheel_air_dwell": {"grace": 0.01, "width": 0.04},
    "soft_landing": {"sensor_name": "wheels_ground_contact", "max_force": 500.0},
    "leg_motion_when_rolling": {"cap": 25.0, "front_w": 2.0, "rear_w": 1.0},
    "tip_margin_lateral": {"start": 0.5},
    "tip_margin_longitudinal": {"start": 0.5},
    "wheel_action_rate": {"cap": 3.0},
    "cost_of_transport": {"copper_k": 0.02, "cap": 3.0},
    "wheel_slip_low_mu": {"mu_max": 0.35, "cap": 3.0},
}

# Gates (RR 0.2, 0.4, 2.5, 6.1, 6.2, 11.1); read by mdp/gates.py. Strike force / tilt come from
# curriculum_cfg (STRIKE_FORCE_N, STRIKE_TILT_DEG: CP 5 uses the same detector), V_ROLL too.
GATE: dict[str, float] = {
    "speed_width": 0.4,            # leg_need: clamp((v^c_x - v_roll) / 0.4, 0, 1)
    "speed_guard": 0.5,            # [v_x >= v_roll - 0.5]
    "side_full": 0.15,             # clamp(|v^c_y| / 0.15, 0, 1)
    "turn_on": 0.8,                # clamp((|w^c_z| - 0.8) / 0.4, 0, 1)
    "turn_width": 0.4,
    "kerb_step_m": 0.06,           # [kerb]: a step >= 6 cm within +-10 cm of a wheel
    "kerb_min_cmd": 0.3,           # [|v^c_xy| >= 0.3]
    "stall_progress": 0.1,         # t_stall counts while progress < 0.1 m/s
    "stall_budget_s": 2.0,         # [t_stall <= 2 s]
    "single_grace_s": 0.06,        # G_gait single-wheel grace
    "struck_window_s": 0.3,        # K_i window
    "hip_vy_full": 0.05,           # hip_need: clamp(|v^c_y| / 0.05, 0, 1)
    "hip_wz_on": 0.1,              # [|w^c_z| >= 0.1] (D6)
    "turn_cmd_on": 0.1,            # "no turn command" = |w^c_z| < 0.1 (2.5, 3.2, 3.3); latch at |w_z| < 0.1
    "still_cmd": 0.1,              # standing = |v^c_xy| < 0.1, |w^c_z| < 0.1, not inside a stop profile (RR 3.2 v2.5)
    "progress_on": 0.5,            # P with |v^c_xy| >= 0.5 (D17)
    "liftoff_sync_s": 0.06,        # diagonal lift-off: both partners within 0.06 s
    "liftoff_min_period_s": 0.2,   # diagonal_gait pays >= 0.2 s after the previous lift-off
    "cadence_cap_s": 0.35,         # D15: x min(dt_prev, 0.35) / 0.35
    "repeat_window_s": 1.5,        # non_diagonal_gait: same pair again within 1.5 s
    "kerb_min_vx": 0.3,            # kerb_lift: [v^c_x >= 0.3 or |v^c_y| >= 0.1]
    "kerb_min_vy": 0.1,
    "kerb_rear_scale": 0.5,        # kappa_rear
    "kerb_target_m": 0.12,         # clamp(dz / 0.12, 0, 1)
    "past_body_m": 0.15,           # past: body advanced >= 0.15 m along the command ...
    "past_body_window_s": 1.0,     # ... within 1 s of the strike
}

# RR 7.1 placement windows (trunk yaw frame); FRONT_HIP_X / TRUNK_FRONT_X as in RR 0.3.
PLACEMENT: dict = {"front_hip_x": 0.224, "behind_hip": 0.02, "trunk_front_x": 0.178, "reach": 0.15,
                   "rear_window": (-0.20, 0.04)}
# RR 4.3 knee floors (front, rear), m.
KNEE: dict = {"floor": (0.21, 0.25), "floor_legs": (0.19, 0.23), "floor_turn": (0.17, 0.21), "turn_on": 0.3}
# RR 6.2 v(S).
NON_DIAGONAL: dict = {"single": 0.5, "pair": 2.0, "three": 3.0, "four": 5.0}
# RR 9.3 wheel-centre minimum distances.
WHEEL_MIN: dict = {"left_right": 0.30, "front_rear": 0.40, "diagonal": 0.45}


def build_rewards() -> dict:
    """The 44 ``RewardTermCfg`` rows, in RR order."""
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R

    assert tuple(WEIGHTS) == R.TERMS, "reward_weights.WEIGHTS and rewards.TERMS must list the same 44 terms"
    return {name: RewardTermCfg(func=getattr(R, name), weight=w, params=dict(PARAMS.get(name, {})))
            for name, w in WEIGHTS.items()}
