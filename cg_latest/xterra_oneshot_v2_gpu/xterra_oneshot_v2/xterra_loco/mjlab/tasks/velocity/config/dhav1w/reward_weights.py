"""Reward table for the DHAV-1W one-shot task (v2): the single place reward weights and parameters live.

Every active reward term is one row of ``build_rewards()``: its name, its function from
``xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`` (the only file with reward code), its weight and
its parameters. To add, remove or retune a term, edit this file only.

The reward manager adds ``weight * f * step_dt`` per term every control step (dt = 0.02 s), so weights
are per second. Penalty functions return a positive value and take a negative weight.

v2 (2026-11-24, ``docs/ONE_SHOT_V2_PLAN.md``): 36 terms, down from v1's 58. The professor's four changes
(diagonal walking when the legs are needed, CG vertical motion, hips only for sideways and pushes, a
7 cm CG circle), the turning fix from v1's diagnosis, and only the terms that did real work in v1.
Purpose at every step: maximum speed, xTerra's stability gate, minimum CoT. ``# P<n>`` marks a
professor's change, ``# XR`` xTerra's review, ``# R<n>`` the user's original requirements.
"""

from __future__ import annotations

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R

from .env_cfg import AXLE_SITES, LEG_JOINT_NAMES, POS_ACTION_TERMS, WHEEL_JOINT_NAMES

WHEEL_ACTION_TERMS = tuple(t.replace("Pos_", "Vel_") for t in POS_ACTION_TERMS)

_C = "wheels_ground_contact"
_T = "twist"
_WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)
_AXLES = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)


def _term(func, weight: float, **params) -> RewardTermCfg:
    return RewardTermCfg(func=func, weight=weight, params=params)


def build_rewards() -> dict[str, RewardTermCfg]:
    """The 36 active reward terms."""
    return {
        # ------------------------------------------------------------------ #
        # Tracking: speed is the main score; turning and sideways for control #
        # ------------------------------------------------------------------ #
        "track_lin_vel_x": _term(R.track_lin_vel_x_percmd_exp, 1.0, command_name=_T, k=0.25, std_min=0.1, std_max=2.5),
        "low_speed_linear": _term(R.low_speed_linear, 4.0, command_name=_T, scale=1.0, max_cmd=10.0, scale_k=0.3),
        "speed_beyond_rolling": _term(R.speed_beyond_rolling, 2.0, command_name=_T, v_roll=3.2),
        # 2026-11-25 sideways: standing still earned 64 % of this at the 0.2 m/s cap (std 0.3); now std 0.08-0.15
        # (standing earns ~2 % at 0.3 m/s) and weight 1.5 -> 3.0
        "track_lin_vel_y": _term(R.track_lin_vel_y_percmd_exp, 3.0, command_name=_T, k=0.4, std_min=0.08, std_max=0.15),
        # 2026-11-25 user: reward vy done with the hips (replaces sideways_swing): lifted legs' hips swing toward
        # the command, planted legs' hips push the body, x the body's sideways progress
        "hip_sidestep": _term(R.hip_sidestep, 1.0, sensor_name=_C, command_name=_T),
        "track_ang_vel_z_lin": _term(R.track_ang_vel_z_lin, 3.0, command_name=_T, scale=1.0),
        "track_ang_vel_z": _term(R.track_ang_vel_z_percmd_exp, 1.5, command_name=_T, k=0.4, std_min=0.3, std_max=0.8),
        "heading_hold": _term(R.heading_hold_all, -5.0, command_name=_T, lo=0.1, hi=0.5, clip=0.5),
        # ------------------------------------------------------------------ #
        # Upright                                                            #
        # ------------------------------------------------------------------ #
        # R7: tilt > 70 deg, any non-wheel body on the ground, blown-up state end the episode: -5 + the rest of it
        "fall": _term(envs_mdp.is_terminated, -250.0),
        "flat_orientation": _term(R.orientation_lean, -2.5, command_name="base_pose", lean_k0=0.6, lean_k1=0.9,
                                  k1_stage=3, lean_max=0.20),
        "ang_vel_xy": _term(R.ang_vel_xy_speed_scaled, -0.05, command_name=_T, k=3.0, lo=2.0, hi=5.0),
        # ------------------------------------------------------------------ #
        # CG                                                                 #
        # ------------------------------------------------------------------ #
        "cg_vertical": _term(R.cg_vertical, -4.0, command_name=_T, tau_s=1.0, band_m=0.02, step_ease=0.5),  # P2
        # P4 / R9 CG zones around the trunk centre: +1 inside 5 cm; 5-8 cm linear; beyond 8 cm quadratic;
        # outside the contact quadrilateral x10 on top
        "cg_zone_reward": _term(R.cg_zone_reward, 1.0, inner_m=0.05),
        "cg_zone_penalty": _term(R.cg_zone_penalty, -3.0, inner_m=0.05, radius_m=0.08),
        "cg_height_limits": _term(R.cg_height_limits, -10.0, command_name=_T, max_drop=0.05, max_rise=0.04),  # R3 / XR
        "tip_margin_lateral": _term(R.tip_margin_lateral, -3.0, start=0.5),
        "tip_margin_longitudinal": _term(R.tip_margin_longitudinal, -1.5, start=0.5),  # XR nose-dive
        # ------------------------------------------------------------------ #
        # Posture                                                            #
        # ------------------------------------------------------------------ #
        # P3 hip rule: 0-5 deg low, 5-24 deg heavy, both off when the hips are needed (vy, push + 1 s, CG at 8 cm)
        # 2026-11-25 user: no penalty up to 10 deg (was low 0-5 deg, heavy 5-24 deg); now 0 to 10 deg, then 0 -> 3.0 at 24 deg
        "hip_posture": _term(R.hip_posture, -1.0, command_name=_T, low_rad=0.1745, low_cost=0.0, limit=0.419,
                             limit_cost=3.0),
        "hip_limit": _term(R.hip_limit, -1.0, limit=0.419, base=5.0, cap=50.0),  # theta/2 = 24 deg, always on
        "stance_hold": _term(R.thigh_calf_hold, -0.5, command_name=_T, cmd_thr=0.15, settle_s=0.4, std=0.08),  # R5
        # R4 / XR; 2026-11-24 knees too close to the ground at speed: -2 -> -8, 4 -> 2 cm width, speed and
        # turn easing 4 -> 2 cm (forward knee floor never below 19 cm)
        "knee_height": _term(R.knee_height, -8.0, command_name=_T, floor_roll=(0.21, 0.25), floor_stroke=(0.19, 0.23),
                             ramp=(2.5, 3.4), width=0.02, turn_drop=0.02, vy_ref=0.3, wz_ref=0.5),
        "front_thigh_above_parallel": _term(R.front_thigh_above_parallel, -2.0, start_m=-0.02, width=0.05),  # R2
        # ------------------------------------------------------------------ #
        # Wheel placement (XR)                                               #
        # ------------------------------------------------------------------ #
        "wheel_fore_aft_range": _term(R.wheel_fore_aft_range, -1.0, front=(-0.06, 0.15), rear=(-0.20, 0.04),
                                      width=0.05, early_scale=0.25, full_stage=3, command_name=_T,
                                      agility_relax=0.7, vy_ref=0.3, wz_ref=0.5),  # R10
        "stance_width": _term(R.stance_width, -1.0, asset_cfg=_AXLES, near_m=0.34, far_m=0.46, band_m=0.05,
                              command_name=_T, agility_relax=0.7, vy_ref=0.3, wz_ref=0.5),
        # ------------------------------------------------------------------ #
        # Gait (P1: diagonal walking whenever the legs are needed)           #
        # ------------------------------------------------------------------ #
        "diagonal_gait": _term(R.diagonal_gait, 1.0, sensor_name=_C, command_name=_T),
        "gait_pattern": _term(R.gait_pattern, -1.5, sensor_name=_C, flight_cost=2.0),
        "swing_clearance": _term(R.swing_clearance_need, 0.3, contact_sensor=_C, terrain_sensor="foot_terrain_patch",
                                 command_name=_T, target=0.06),
        "stride_air_time": _term(R.stride_air_time_need, 1.0, sensor_name=_C, command_name=_T, threshold_s=0.1, max_s=0.3),
        "wheel_air_dwell": _term(R.wheel_air_dwell_need, -1.0, sensor_name=_C, command_name=_T, grace=0.01, ramp=0.04),
        "coordinated_stroke": _term(R.coordinated_stroke, 5.0, sensor_name=_C, asset_cfg=_AXLES, command_name=_T,
                                    v_max=3.5, sigma_z=0.8, cmd_ramp=(3.4, 4.0), body_ramp=(3.2, 3.8), first_stage=3),
        # ------------------------------------------------------------------ #
        # Safety                                                             #
        # ------------------------------------------------------------------ #
        "self_collision": _term(R.self_collision_v2, -2.0, inflation=0.05, overlap_cost=1.0),  # R8 (hard)
        "wheel_min_distance": _term(R.wheel_min_distance, -2.0, d_min=0.26, width=0.04),  # R10 (hard)
        "joint_stop_proximity": _term(R.joint_stop_proximity, -5.0, margin=0.1,
                                      asset_cfg=SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)),
        # ------------------------------------------------------------------ #
        # Energy and smoothness (CoT is scored, from battery power)          #
        # ------------------------------------------------------------------ #
        "cost_of_transport": _term(R.cost_of_transport_phased, -0.4, command_name=_T, v_floor=0.5, clip=3.0,
                                   cmd_ramp=(3.5, 4.5), dip=1.0, copper_k=0.02),
        # 2026-11-24 jitter in spot turns (leg targets 6.7 deg per step): leg rate -0.06 -> -0.3, wheel rate
        # and body acceleration back, small
        "action_rate": _term(R.action_rate_speed_relaxed, -0.3, action_term_names=POS_ACTION_TERMS,
                             command_name=_T, relax=0.6, ramp=(4.0, 5.5)),
        "wheel_action_rate": _term(R.action_rate_l2_term, -0.01, action_term_names=WHEEL_ACTION_TERMS,
                                   max_delta=3.0),
        "base_acceleration": _term(R.base_acceleration, -0.02, max_lin=20.0, max_ang=50.0, w_ang=0.02),
        "joint_acc_legs": _term(R.joint_acc_legs, -2.5e-7, max_acc=500.0),
        "actuator_saturation": _term(R.actuator_saturation, -0.3, start=0.8),
        "no_command_motion": _term(R.no_command_base_velocity, -0.05, command_name=_T, command_threshold=0.1,
                                   wheel_asset_cfg=_WHEELS, max_lin_vel=3.0, max_ang_vel=2.0, max_wheel_vel=45.0),
    }
