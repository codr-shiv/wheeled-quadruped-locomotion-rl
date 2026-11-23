"""Reward table for the DHAV-1W tasks: the single place reward weights and parameters live.

Every active reward term is one row of ``build_rewards()``: its name, its function from
``xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`` (the only file with reward code), its
weight and its parameters. To add, remove or retune a term, edit this file only; no other
file sets or overrides reward weights or parameters.

The reward manager adds ``weight * f * step_dt`` per term every control step (dt = 0.02 s),
so weights are per second. Penalty functions return a positive value and take a negative
weight. ``REWARD_FUNCTION_CATALOG.md`` (repo root) gives each function's formula.
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R

from .env_cfgs import (
    LEG_JOINT_NAMES,
    POS_ACTION_TERMS,
    VEL_ACTION_TERMS,
    WHEEL_JOINT_NAMES,
)

_LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
_HIPS = SceneEntityCfg("robot", joint_names=(".*_hip_joint",))
_WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)
_WHEEL_CONTACT = "wheels_ground_contact"


def _term(func, weight: float, **params) -> RewardTermCfg:
    return RewardTermCfg(func=func, weight=weight, params=params)


def build_rewards() -> dict[str, RewardTermCfg]:
    """The 25 active reward terms."""
    return {
        # ------------------------------------------------------------------ #
        # Velocity tracking                                                    #
        # ------------------------------------------------------------------ #
        # The exp kernels' width is clip(k * |cmd|, std_min, std_max). KEEP
        # std_max TIED TO THE SPEED CEILING (0.4 = k 0.4 x x_max 1.0 of the
        # speed curriculum): raise the ceiling without raising std_max and the
        # kernel saturates, the gradient vanishes at the top of the box and
        # standing still wins.
        "track_lin_vel_x": _term(
            R.track_lin_vel_x_percmd_exp, 1.0,
            command_name="twist", k=0.4, std_min=0.1, std_max=0.4,
        ),
        "track_lin_vel_x_lin": _term(
            R.track_lin_vel_x_lin, 0.3,
            command_name="twist", scale=5.0,
        ),
        "track_lin_vel_y": _term(
            R.track_lin_vel_y_percmd_exp, 1.0,
            command_name="twist", k=0.4, std_min=0.1, std_max=0.25,
        ),
        "track_lin_vel_y_lin": _term(
            R.track_lin_vel_y_lin, 0.3,
            command_name="twist", scale=2.5,
        ),
        "track_avg_lin_vel_xy": _term(
            R.track_avg_lin_vel_xy_percmd_exp, 0.5,
            command_name="twist", k=0.4, std_min=0.1, std_max=0.27, window_s=1.0,
        ),
        "track_ang_vel_z": _term(
            R.track_ang_vel_z_percmd_exp, 1.0,
            command_name="twist", k=0.4, std_min=0.1, std_max=0.25,
        ),

        # ------------------------------------------------------------------ #
        # Progress along the commanded direction                              #
        # ------------------------------------------------------------------ #
        # max_progress_rate = the forward speed ceiling (3.0 m/s), so the top
        # of the command box is paid.
        "directional_progress": _term(
            R.directional_progress, 1.0,
            command_name="twist", command_threshold=0.1, max_progress_rate=3.0,
        ),
        "off_direction": _term(
            R.off_direction_penalty, -0.5,
            command_name="twist", lateral_scale=0.5, dead_zone=0.1, max_rate=1.5,
            command_threshold=0.1,
        ),

        # ------------------------------------------------------------------ #
        # Base motion, orientation and height                                 #
        # ------------------------------------------------------------------ #
        "lin_vel_z": _term(R.lin_vel_z_l2, -2.0),
        "ang_vel_xy": _term(R.ang_vel_xy_l2, -0.05),
        # sensor_names=() -> tilt is measured against gravity, not the slope.
        "flat_orientation": _term(
            R.orientation_command_terrain_relative, -2.5,
            command_name="base_pose", sensor_names=(), max_slope_deg=40.0,
        ),
        "base_height": _term(
            R.base_height_command, -5.0,
            command_name="base_pose", height_sensor_name=None,
        ),

        # ------------------------------------------------------------------ #
        # Joint posture                                                        #
        # ------------------------------------------------------------------ #
        "joint_pos_penalty": _term(
            R.joint_pos_penalty, -0.5,
            command_name="twist", asset_cfg=_LEGS, stand_still_scale=3.0,
            velocity_threshold=0.1, command_threshold=0.1,
        ),
        "joint_deviation_hip": _term(R.joint_deviation_l1, -0.1, asset_cfg=_HIPS),
        "stand_still": _term(
            R.stand_still, -0.5,
            command_name="twist", command_threshold=0.1, velocity_threshold=0.1,
            asset_cfg=_LEGS,
        ),
        "no_command_motion": _term(
            R.no_command_base_velocity, -0.005,
            command_name="twist", command_threshold=0.1, wheel_asset_cfg=_WHEELS,
        ),

        # ------------------------------------------------------------------ #
        # Effort and action smoothness                                         #
        # ------------------------------------------------------------------ #
        "joint_torques": _term(R.joint_torques_l2, -2.0e-5, asset_cfg=_LEGS),
        "action_rate": _term(
            R.action_rate_l2_term, -0.08, action_term_names=POS_ACTION_TERMS,
        ),
        "smoothness": _term(
            R.smoothness_term, -0.04, action_term_names=POS_ACTION_TERMS,
        ),
        "wheel_action_rate": _term(
            R.action_rate_l2_term, -0.01, action_term_names=VEL_ACTION_TERMS,
        ),
        "wheel_action_smoothness": _term(
            R.smoothness_term, -0.005, action_term_names=VEL_ACTION_TERMS,
        ),

        # ------------------------------------------------------------------ #
        # Wheel contact                                                        #
        # ------------------------------------------------------------------ #
        "wheel_air_dwell": _term(
            R.wheel_air_dwell, -1.0,
            sensor_name=_WHEEL_CONTACT, grace=0.01, ramp=0.04, command_name="twist",
            relax_max=0.5, vy_ref=0.7, wz_ref=2.0,
        ),
        "wheel_contact_cycles": _term(
            R.wheel_touchdown_rate, -0.005, sensor_name=_WHEEL_CONTACT,
        ),
        "soft_landing": _term(
            R.soft_landing, -0.002,
            sensor_name=_WHEEL_CONTACT, command_name="twist", command_threshold=0.12,
        ),
        "ground_reaction_force_moving": _term(
            R.ground_reaction_force_when_moving, -2.0e-5,
            sensor_name=_WHEEL_CONTACT, command_name="twist", command_threshold=0.1,
            reference_force=100.0, max_excess=150.0,
        ),
    }
