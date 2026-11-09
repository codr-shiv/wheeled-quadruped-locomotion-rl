"""Run 19: how fast can this gait go when speed is nearly the only goal?

An upper-bound test, not a submission candidate. It resumes from a normal
checkpoint on flat ground with no randomisation or payload, straight-line
targets near the top of the range, and only the rewards that pay for speed or
keep the robot upright and on course. The robot model, motor limits, PD gains,
observations and actions are unchanged, so a result here is physically valid.
"""

from __future__ import annotations

import copy

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_skate_env_cfg
from .twofold_curriculum_cfg import SKATE, TWOFOLD_CURRICULUM

WHEEL_FRICTION = 0.8  # the MJCF's own value, used by the official simulator
SPEED_TARGETS = (6.5, 7.5)  # m/s, straight ahead
KEEP_REWARDS = (
    "fall", "alive",
    "low_speed_linear", "speed_beyond_rolling", "directional_progress",
    "track_lin_vel_x", "track_lin_vel_x_filtered", "track_lin_vel_x_lin", "track_avg_lin_vel_xy",
    "track_lin_vel_y", "track_ang_vel_z",
    "flat_orientation", "ang_vel_xy", "heading_hold", "straight_line_bias",
    "self_collision", "joint_stop_proximity",
    "action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness",
)


def dhav1w_speed_only_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-SpeedOnly``."""
    sk = copy.deepcopy(SKATE)
    tf = copy.deepcopy(TWOFOLD_CURRICULUM)
    sk.friction_hi_range = (WHEEL_FRICTION, WHEEL_FRICTION)
    sk.payload_min_kg = sk.payload_max_kg = 0.0
    sk.skate_frac = sk.turn_lane_frac = sk.atcap_frac = 0.0
    sk.w_speed_beyond_rolling = 5.0
    sk.landing_window = sk.stance_balance = False
    tf.friction_lo_range = (WHEEL_FRICTION, WHEEL_FRICTION)
    tf.push_force_lo_range = tf.push_force_hi_range = (0.0, 0.0)
    tf.com_xy_range = tf.com_z_max_range = (0.0, 0.0)
    tf.leash_frac = tf.dash_frac = 0.0
    tf.speed_only_vx = SPEED_TARGETS
    cfg = dhav1w_highspeed_twofold_skate_env_cfg(play=play, tf=tf, sk=sk)
    if play:
        return cfg

    cfg.rewards = {k: v for k, v in cfg.rewards.items() if k in KEEP_REWARDS}
    missing = set(KEEP_REWARDS) - set(cfg.rewards)
    assert not missing, f"speed-only rewards missing from the skate task: {missing}"

    ev = cfg.events["base_inertia"]
    ev.params["t1_range"] = ev.params["t2_range"] = ev.params["t3_range"] = (0.0, 0.0)
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    cfg.observations["actor"].enable_corruption = False

    twist = cfg.commands["twist"]
    twist.rel_standing_envs = twist.rel_lowspeed_envs = twist.rel_probe_envs = 0.0

    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.pop("terrain_levels", None)
    return cfg
