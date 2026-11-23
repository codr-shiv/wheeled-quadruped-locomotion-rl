"""High-speed task with the two-fold curriculum and the shared environment fixes.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold``. Built on top of
:func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`, so the policy
contract is unchanged: actor 360-d (6 x 60), critic 414-d, action 16-d, same
gains, scales, clips and actuator model. Nothing physical is edited (no
MJCF/URDF, masses, limits or gains).

Every value comes from ``twofold_curriculum_cfg.py``. ``apply_common_fixes`` is
curriculum-agnostic, so another curriculum (e.g. the grid branch) can call it
with one line to get the same environment.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import FULL_COLLISION
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp import common_fix_rewards as cfr
from xterra_loco.mjlab.tasks.velocity.mdp import skate_rewards as skr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.disturbances import horizontal_push_impulse
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import TwoFoldVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import (
    lerp,
    terrain_levels_tracking,
    twofold_command_curriculum,
)

from .env_cfgs import AXLE_SITES
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .twofold_curriculum_cfg import (
    COMMON_FIXES,
    SKATE,
    TWOFOLD_CURRICULUM,
    CommonFixesCfg,
    SkateCfg,
    TwoFoldCurriculumCfg,
)

_LEG_BODIES = (r"[FR][LR]_thigh_link", r"[FR][LR]_calf_link", r"[FR][LR]_wheel")


def _set_params(cfg: ManagerBasedRlEnvCfg, name: str, **kw) -> None:
    r = cfg.rewards.get(name)
    if r is not None:
        r.params = {**r.params, **kw}


def _gate(cfg, name: str, func, fx: CommonFixesCfg, relax: float, extra: dict | None = None) -> None:
    r = cfg.rewards.get(name)
    if r is None:
        return
    r.func = func
    r.params = {
        **r.params,
        **(extra or {}),
        "gate_lo": fx.speed_gate_lo,
        "gate_hi": fx.speed_gate_hi,
        "relax": relax,
    }


def apply_common_fixes(
    cfg: ManagerBasedRlEnvCfg,
    fx: CommonFixesCfg,
    x_limit: float,
    track_std_k: float,
    track_std_max_x: float,
    track_avg_std_max: float,
    play: bool = False,
    push_force_range: tuple[float, float] = (50.0, 120.0),
    friction_range: tuple[float, float] = (0.3, 1.2),
) -> None:
    R = cfg.rewards

    # ---- tracking kernels tied to the hard forward limit ----
    _set_params(cfg, "track_lin_vel_x", k=track_std_k, std_max=track_std_max_x)
    _set_params(cfg, "track_avg_lin_vel_xy", k=track_std_k, std_max=track_avg_std_max)

    # ---- segment-aware progress + averaged tracking (ramped commands) ----
    if "directional_progress" in R:
        R["directional_progress"].func = cfr.directional_progress_segmented
        _set_params(
            cfg, "directional_progress",
            max_progress_rate=x_limit, cap_to_command=fx.progress_capped_to_cmd,
        )
    if "track_avg_lin_vel_xy" in R:
        R["track_avg_lin_vel_xy"].func = cfr.track_avg_lin_vel_xy_percmd_exp_segmented

    # ---- linear forward kernel ----
    if "track_lin_vel_x_lin" in R:
        if fx.x_lin_percmd:
            R["track_lin_vel_x_lin"].func = cfr.track_lin_vel_x_lin_percmd
            R["track_lin_vel_x_lin"].params = {"command_name": "twist"}
        else:
            _set_params(cfg, "track_lin_vel_x_lin", scale=x_limit)

    # ---- linear yaw kernel (mini-task fix 3) ----
    if fx.yaw_lin:
        R["track_ang_vel_z_lin"] = RewardTermCfg(
            func=cfr.track_ang_vel_z_lin,
            weight=fx.w_yaw_lin,
            params={"command_name": "twist", "scale": fx.yaw_lin_scale},
        )

    # ---- leg propulsion: speed-gated anti-lift terms ----
    if fx.speed_gate:
        _gate(cfg, "wheel_air_dwell", cfr.wheel_air_dwell_speed_gated, fx, fx.relax_air_dwell)
        _gate(
            cfg, "wheel_contact_cycles", cfr.wheel_touchdown_rate_speed_gated, fx,
            fx.relax_touchdown, extra={"command_name": "twist"},
        )
        _gate(cfg, "ground_reaction_force_moving", cfr.grf_when_moving_speed_gated, fx, fx.relax_grf)
        _gate(cfg, "joint_pos_penalty", cfr.joint_pos_penalty_speed_gated, fx, fx.relax_joint_pos_moving)

    # ---- cost of transport (judged) ----
    if fx.cot_penalty:
        R["cost_of_transport"] = RewardTermCfg(
            func=cfr.cost_of_transport,
            weight=fx.w_cot,
            params={"mass_kg": fx.robot_mass_kg, "v_floor": fx.cot_v_floor, "clip": fx.cot_clip},
        )

    # ---- falls: 70 deg trip + penalty (mini-task fix 5) ----
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(fx.fall_termination_deg)},
    )
    R["fall"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=fx.w_fall, params={})

    # ---- NaN guard: one corrupted env must not end the run ----
    # Non-finite obs are zeroed, logged, and the env is reset next step as a
    # TRUNCATION (time_out=True: no fall penalty, value bootstrapped).
    wrap_obs_terms(cfg)
    cfg.terminations["nonfinite_obs"] = TerminationTermCfg(
        func=nonfinite_obs_reset, params={}, time_out=True
    )

    # ---- posture (README stance) and clamps (mini-task fixes 6, 7, round-2 8.2) ----
    if "joint_deviation_hip" in R:
        R["joint_deviation_hip"].weight = fx.w_hip_dev
    if "base_height" in R:
        R["base_height"].weight = fx.w_base_height
    if fx.clamps:
        _set_params(cfg, "no_command_motion", max_lin_vel=3.0, max_ang_vel=2.0, max_wheel_vel=45.0)
        _set_params(cfg, "lin_vel_z", max_vel=1.0)
        _set_params(cfg, "base_height", max_error=0.3)
        _set_params(cfg, "soft_landing", max_force=500.0)

    # ---- self-collision: match the MJCF (contype 1 / conaffinity 1) ----
    if fx.self_collision:
        robot = cfg.scene.entities["robot"]
        robot.collisions = tuple(
            dataclasses.replace(c, conaffinity=1) if c == FULL_COLLISION else c
            for c in robot.collisions
        )
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (
            ContactSensorCfg(
                name="self_contact",
                primary=ContactMatch(mode="body", pattern=_LEG_BODIES, entity="robot"),
                secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
                fields=("found",),
                reduce="none",
                num_slots=1,
            ),
        )
        R["self_collision"] = RewardTermCfg(
            func=cfr.self_collision_count,
            weight=fx.w_self_collision,
            params={"sensor_name": "self_contact"},
        )

    if play:
        return

    # ---- disturbances: the PS push instead of 1-3 s velocity kicks ----
    if fx.push_impulse:
        cfg.events.pop("push_robot", None)
        cfg.events["push_impulse"] = EventTermCfg(
            func=horizontal_push_impulse,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "force_range": push_force_range,  # the curriculum raises it with rho
                "duration_s": fx.push_duration_s,
                "cooldown_s": fx.push_cooldown_s,
                "lateral_frac": fx.push_lateral_frac,
                "offset_z": fx.push_offset_z,
            },
        )
    if fx.friction_reset_mode and "foot_friction" in cfg.events:
        ev = cfg.events["foot_friction"]
        ev.mode = "reset"
        ev.params["ranges"] = friction_range  # the curriculum widens it with rho


def _terrain(cfg: ManagerBasedRlEnvCfg, fx: CommonFixesCfg, border_m: float) -> None:
    gen = cfg.scene.terrain.terrain_generator
    slope = math.tan(math.radians(fx.slope_deg))
    gen.border_width = border_m
    # Shares: flat + uneven dominate (the dash is on a football field); discrete
    # obstacles for the PS's ~10 cm; slopes kept mild; the cliff capped at 0.3 m
    # (team decision). Gate evidence excludes "drop" and "obstacles".
    gen.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=0.25),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.30, noise_range=(0.005, 0.10), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, slope), platform_width=3.0, horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, slope), platform_width=3.0, inverted=True,
            horizontal_scale=0.2,
        ),
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.15, obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=fx.obstacle_height_m, num_obstacles=150, platform_width=2.0,
            horizontal_scale=0.2,
        ),
        "drop": HfDropPlatformTerrainCfg(
            proportion=0.10, drop_height=fx.drop_range_m[1], min_drop=fx.drop_range_m[0],
            platform_size=3.0, horizontal_scale=0.2,
        ),
    }


def dhav1w_highspeed_twofold_env_cfg(
    play: bool = False,
    tf: TwoFoldCurriculumCfg | None = None,
    fx: CommonFixesCfg | None = None,
) -> ManagerBasedRlEnvCfg:
    tf = copy.deepcopy(tf or TWOFOLD_CURRICULUM)
    fx = copy.deepcopy(fx or COMMON_FIXES)
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    apply_common_fixes(
        cfg, fx, tf.x_limit, tf.track_std_k, tf.track_std_max_x, tf.track_avg_std_max,
        play=play,
        push_force_range=(lerp(tf.push_force_lo_range, 0.0), lerp(tf.push_force_hi_range, 0.0)),
        friction_range=(lerp(tf.friction_lo_range, 0.0), lerp(tf.friction_hi_range, 0.0)),
    )
    if play:
        return cfg

    if fx.terrain:
        _terrain(cfg, fx, tf.terrain_border_m)
    cfg.episode_length_s = tf.episode_length_s

    # ---- Fold 2: the command generator ----
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraVelocityCommandCfg)
    twist = TwoFoldVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        twofold=tf,
    )
    twist.resampling_time_range = (tf.resampling_s, tf.resampling_s)
    twist.ranges.lin_vel_x = (-tf.x_start, tf.x_start)
    twist.ranges.lin_vel_y = (-tf.y_start, tf.y_start)
    twist.ranges.ang_vel_z = (-tf.yaw_start, tf.yaw_start)
    twist.rel_heading_envs = 0.0  # the radio commands a yaw RATE
    twist.rel_world_envs = 0.0
    twist.rel_lowspeed_envs = 0.15  # mini-task 8.1: slow commands thinned out
    twist.rel_probe_envs = 0.05  # a little above the cap, never certified
    twist.init_velocity_prob = 0.0  # every episode starts from rest (the dash)
    cfg.commands["twist"] = twist

    # ---- Folds 1 + 3, then terrain (order matters: terrain moves the env) ----
    cfg.curriculum = {
        "twofold": CurriculumTermCfg(
            func=twofold_command_curriculum,
            params={"command_name": "twist", "friction_phased": fx.friction_reset_mode},
        ),
        "terrain_levels": CurriculumTermCfg(
            func=terrain_levels_tracking if fx.tracking_terrain_curriculum else mjlab_mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        ),
    }
    return cfg


# --------------------------------------------------------------------------- #
# Skate task: TwoFold + leg-propulsion and obstacle terms (SkateCfg)           #
# --------------------------------------------------------------------------- #
def apply_skate(cfg: ManagerBasedRlEnvCfg, sk: SkateCfg, fx: CommonFixesCfg) -> None:
    """Add the skate terms (``mdp/skate_rewards.py``) to a TwoFold env cfg.

    Rewards only (plus anti-lift/hip parameters): observations, actions, gains
    and the robot model are untouched, so the 360-d / 16-d contract holds.
    """
    R = cfg.rewards
    contact = "wheels_ground_contact"
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheels = SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")),
        preserve_order=True,
    )

    if sk.utility:
        R["leg_utility_swing"] = RewardTermCfg(
            func=skr.leg_utility_swing,
            weight=sk.w_utility_swing,
            params={"sensor_name": contact, "asset_cfg": axles,
                    "lam_par": sk.lam_par, "lam_perp": sk.lam_perp, "u_bar": sk.u_bar},
        )
    if sk.neighbor_rule:
        R["neighbor_swing"] = RewardTermCfg(
            func=skr.neighbor_swing, weight=sk.w_neighbor_swing, params={"sensor_name": contact},
        )
    if sk.diagonal_stroke:
        R["diagonal_stroke"] = RewardTermCfg(
            func=skr.diagonal_stroke,
            weight=sk.w_diagonal_stroke,
            params={"sensor_name": contact, "command_name": "twist",
                    "gate_lo": sk.diagonal_gate[0], "gate_hi": sk.diagonal_gate[1]},
        )
    if sk.stance_push:
        R["stance_leg_push"] = RewardTermCfg(
            func=skr.stance_leg_push,
            weight=sk.w_stance_push,
            params={"sensor_name": contact, "asset_cfg": axles, "wheel_cfg": wheels,
                    "command_name": "twist", "w_lo": sk.push_wheel_speed[0],
                    "w_hi": sk.push_wheel_speed[1], "v_max": sk.push_v_max,
                    "min_cmd": sk.push_min_cmd},
        )
    if sk.thigh_stroke:
        R["thigh_stroke"] = RewardTermCfg(
            func=skr.thigh_stroke,
            weight=sk.w_thigh_stroke,
            params={"sensor_name": contact,
                    "thigh_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint",)),
                    "calf_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
                    "wheel_cfg": wheels, "command_name": "twist",
                    "w_lo": sk.push_wheel_speed[0], "w_hi": sk.push_wheel_speed[1],
                    "v_max": sk.thigh_stroke_v_max, "cmd_ramp": sk.thigh_stroke_ramp},
        )
    if sk.coordinated_stroke:
        R["coordinated_stroke"] = RewardTermCfg(
            func=skr.coordinated_stroke,
            weight=sk.w_coordinated_stroke,
            params={"sensor_name": contact, "asset_cfg": axles, "command_name": "twist",
                    "v_max": sk.coord_v_max, "sigma_z": sk.coord_sigma_z,
                    "cmd_ramp": sk.coord_ramp, "body_ramp": sk.coord_body_ramp},
        )
    if sk.position_goal:
        R["segment_position_goal"] = RewardTermCfg(
            func=skr.segment_position_goal,
            weight=sk.w_position_goal,
            params={"command_name": "twist", "t_r": sk.goal_window_s,
                    "sigma": sk.goal_sigma_m, "e_max": sk.goal_e_max_m},
        )
    if sk.stall:
        R["position_stall"] = RewardTermCfg(
            func=skr.position_stall,
            weight=sk.w_stall,
            params={"command_name": "twist", "speed_thr": sk.stall_speed,
                    "dist_thr": sk.stall_dist, "cmd_thr": sk.stall_cmd, "e_max": sk.goal_e_max_m},
        )
    if sk.position_progress:
        R["position_progress"] = RewardTermCfg(
            func=skr.position_progress,
            weight=sk.w_position_progress,
            params={"command_name": "twist", "clip": sk.position_progress_clip, "e_max": sk.goal_e_max_m},
        )
    if sk.cot_phase and "cost_of_transport" in R:
        r = R["cost_of_transport"]
        r.func = skr.cost_of_transport_phased
        r.params = {**r.params, "caps": sk.cot_phase_caps, "dip": sk.cot_dip_scale}
        if sk.cot_by_command:
            r.params = {**r.params, "command_name": "twist", "cmd_ramp": sk.cot_cmd_ramp}
    if sk.touchdown_slip:
        R["touchdown_slip"] = RewardTermCfg(
            func=skr.touchdown_slip,
            weight=sk.w_touchdown_slip,
            params={"sensor_name": contact, "asset_cfg": axles, "wheel_cfg": wheels,
                    "radius": sk.wheel_radius, "clip": sk.touchdown_slip_clip,
                    "min_air_s": sk.touchdown_min_air_s, "command_name": "twist",
                    "gate_lo": sk.touchdown_gate[0], "gate_hi": sk.touchdown_gate[1]},
        )
    if sk.stride_air:
        R["stride_air_time"] = RewardTermCfg(
            func=skr.stride_air_time,
            weight=sk.w_stride_air,
            params={"sensor_name": contact, "command_name": "twist",
                    "threshold_s": sk.stride_air_threshold_s, "max_s": sk.stride_air_max_s,
                    "gate_lo": sk.stride_air_gate[0], "gate_hi": sk.stride_air_gate[1]},
        )
    if sk.stance_width:
        R["stance_width"] = RewardTermCfg(
            func=skr.stance_width,
            weight=sk.w_stance_width,
            params={"asset_cfg": axles, "near_m": sk.stance_near_m, "far_m": sk.stance_far_m},
        )
    if sk.speed_beyond_rolling:
        R["speed_beyond_rolling"] = RewardTermCfg(
            func=skr.speed_beyond_rolling,
            weight=sk.w_speed_beyond_rolling,
            params={"command_name": "twist", "v_roll": sk.v_roll},
        )
    if sk.lateral_yaw:
        if "track_lin_vel_y" in R:
            R["track_lin_vel_y"].weight = sk.w_track_y
            _set_params(cfg, "track_lin_vel_y", std_min=sk.y_std_min, std_max=sk.y_std_max)
        if "track_lin_vel_y_lin" in R:
            R["track_lin_vel_y_lin"].weight = sk.w_track_y_lin
        if "track_ang_vel_z" in R:
            R["track_ang_vel_z"].weight = sk.w_track_yaw
            _set_params(cfg, "track_ang_vel_z", std_min=sk.yaw_std_min, std_max=sk.yaw_std_max)
        if "track_ang_vel_z_lin" in R:
            R["track_ang_vel_z_lin"].weight = sk.w_track_yaw_lin
        _set_params(cfg, "wheel_air_dwell", relax_max=sk.air_dwell_agility_relax, vy_ref=sk.air_dwell_vy_ref)
        ag = {"vy_ref": sk.air_dwell_vy_ref, "wz_ref": 2.0}
        if "joint_deviation_hip" in R and R["joint_deviation_hip"].func is skr.joint_deviation_speed_gated:
            _set_params(cfg, "joint_deviation_hip", agility_relax=sk.agility_relax_hip, **ag)
        if "joint_pos_penalty" in R:
            R["joint_pos_penalty"].func = skr.joint_pos_penalty_agility
            _set_params(cfg, "joint_pos_penalty", agility_relax=sk.agility_relax_joint_pos, **ag)
        if "wheel_contact_cycles" in R:
            R["wheel_contact_cycles"].func = skr.wheel_touchdown_rate_agility
            _set_params(cfg, "wheel_contact_cycles", agility_relax=sk.agility_relax_touchdown, **ag)
        if "leg_utility_swing" in R:
            _set_params(cfg, "leg_utility_swing", command_name="twist", agility_relax=sk.agility_relax_utility, **ag)
    if sk.low_speed_precision:
        R["low_speed_precision"] = RewardTermCfg(
            func=skr.low_speed_precision,
            weight=sk.w_low_speed_precision,
            params={"command_name": "twist", "sigma": sk.low_speed_sigma, "max_cmd": sk.low_speed_max_cmd},
        )
    if sk.low_speed_linear:
        R["low_speed_linear"] = RewardTermCfg(
            func=skr.low_speed_linear,
            weight=sk.w_low_speed_linear,
            params={"command_name": "twist", "scale": sk.low_speed_linear_scale,
                    "max_cmd": sk.low_speed_linear_max_cmd, "scale_k": sk.low_speed_linear_scale_k},
        )
    if sk.joint_stop:
        R["joint_stop_proximity"] = RewardTermCfg(
            func=skr.joint_stop_proximity,
            weight=sk.w_joint_stop,
            params={"margin": sk.joint_stop_margin,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))},
        )
    if sk.joint_overspeed:
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _dc

        R["hip_thigh_overspeed"] = RewardTermCfg(
            func=skr.joint_speed_over_no_load,
            weight=sk.w_joint_overspeed,
            params={"no_load_speed": _dc.HIP_NO_LOAD_SPEED, "frac": sk.overspeed_frac,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint"))},
        )
        R["calf_overspeed"] = RewardTermCfg(
            func=skr.joint_speed_over_no_load,
            weight=sk.w_joint_overspeed,
            params={"no_load_speed": _dc.KNEE_NO_LOAD_SPEED, "frac": sk.overspeed_frac,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
        )
    if sk.straight_bias:
        R["straight_line_bias"] = RewardTermCfg(
            func=skr.straight_line_bias,
            weight=sk.w_straight_bias,
            params={"command_name": "twist", "tau_s": sk.straight_bias_tau_s, "ramp": sk.straight_bias_ramp},
        )
    if sk.heading_hold:
        R["heading_hold"] = RewardTermCfg(
            func=skr.heading_hold,
            weight=sk.w_heading_hold,
            params={"command_name": "twist", "ramp": sk.heading_hold_ramp, "clip": sk.heading_hold_clip},
        )
    if sk.alive_bonus:
        R["alive"] = RewardTermCfg(func=envs_mdp.is_alive, weight=sk.w_alive, params={})
    if sk.filtered_tracking:
        R["track_lin_vel_x_filtered"] = RewardTermCfg(
            func=skr.track_lin_vel_x_filtered,
            weight=sk.w_filtered_tracking,
            params={"command_name": "twist", "alpha": sk.filtered_alpha},
        )
    for name in ("action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness"):
        if name in R:
            R[name].weight *= sk.smoothness_scale
    for name, fn in (("action_rate", skr.action_rate_speed_relaxed), ("smoothness", skr.smoothness_speed_relaxed)):
        if name in R and sk.action_relax > 0.0:
            R[name].func = fn
            R[name].params = {**R[name].params, "command_name": "twist", "relax": sk.action_relax,
                              "ramp": sk.action_relax_ramp}
    if sk.ang_vel_xy_speed_scale and "ang_vel_xy" in R:
        r = R["ang_vel_xy"]
        r.func = skr.ang_vel_xy_speed_scaled
        r.params = {**r.params, "command_name": "twist", "k": sk.ang_vel_xy_k,
                    "lo": sk.ang_vel_xy_ramp[0], "hi": sk.ang_vel_xy_ramp[1]}
    # Stepping onto an obstacle happens at low speed, where the speed gate is off.
    _set_params(
        cfg, "wheel_air_dwell",
        stall_relax=sk.stall_relax,
        stall_relax_hold=sk.stall_relax_hold_s,
        stall_velocity_threshold=sk.stall_relax_speed,
    )
    if sk.hip_gate and "joint_deviation_hip" in R:
        r = R["joint_deviation_hip"]
        r.func = skr.joint_deviation_speed_gated
        r.params = {
            **r.params, "command_name": "twist",
            "gate_lo": fx.speed_gate_lo, "gate_hi": fx.speed_gate_hi, "relax": sk.relax_hip,
            "agility_relax": sk.agility_relax_hip if sk.lateral_yaw else 0.0,
            "vy_ref": sk.air_dwell_vy_ref, "wz_ref": 2.0,
        }


def dhav1w_highspeed_twofold_skate_env_cfg(
    play: bool = False,
    tf: TwoFoldCurriculumCfg | None = None,
    fx: CommonFixesCfg | None = None,
    sk: SkateCfg | None = None,
) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate``."""
    sk = copy.deepcopy(sk or SKATE)
    tf = copy.deepcopy(tf or TWOFOLD_CURRICULUM)
    fx = copy.deepcopy(fx or COMMON_FIXES)
    tf.friction_hi_range = sk.friction_hi_range
    tf.rho_step = sk.rho_step
    if sk.robust_first:
        tf.rho_first = True
        tf.rho_full_before_cap_x = sk.rho_full_before_cap_x
        tf.rho_unlock_at = sk.rho_unlock_at
        tf.lock_max_decisions = sk.lock_max_decisions
        tf.rho_healthy_fall_frac = sk.rho_healthy_fall_frac
    tf.max_fall_frac_fast = sk.max_fall_frac_fast
    tf.skate_frac = sk.skate_frac
    tf.turn_frac = sk.turn_lane_frac if sk.lateral_yaw else 0.0
    tf.skate_vx_range = sk.skate_vx_range
    cfg = dhav1w_highspeed_twofold_env_cfg(play=play, tf=tf, fx=fx)
    apply_skate(cfg, sk, fx)
    _payload(cfg, sk)
    if not play:
        cfg.commands["twist"].rel_atcap_envs = sk.atcap_frac
    if not play and "terrain_levels" in cfg.curriculum and sk.robust_first:
        tl = cfg.curriculum["terrain_levels"]
        if tl.func is terrain_levels_tracking:
            tl.params = {**tl.params, "max_row_until_unlock": sk.terrain_max_row_until_unlock}
    return cfg


_TRUNK_KG = 7.312  # nominal trunk mass the payload alpha is relative to (env_cfgs.py)


def payload_alpha(kg: float) -> float:
    """pseudo_inertia's log-mass parameter for ``kg`` added to the trunk."""
    return 0.5 * math.log((_TRUNK_KG + kg) / _TRUNK_KG)


def _payload(cfg: ManagerBasedRlEnvCfg, sk: SkateCfg) -> None:
    """Payload mass band from the problem statement (>= 10 kg on top)."""
    ev = cfg.events.get("base_inertia")
    if ev is None:
        return
    ev.params["alpha_range"] = (payload_alpha(sk.payload_min_kg), payload_alpha(sk.payload_max_kg))
    ev.params["zero_frac"] = sk.payload_zero_frac


# --------------------------------------------------------------------------- #
# Skate10: fine-tune of run 14's 10,100 (Finetune10Cfg)                       #
# --------------------------------------------------------------------------- #
_KNEE_TOUCH_GEOMS = (r".*_thigh_collision[0-9]", r".*_calf_collision[12]")


def apply_finetune10(cfg: ManagerBasedRlEnvCfg, ft, play: bool = False) -> None:
    """Add the Skate10 terms (``mdp/finetune10.py``) to a skate env cfg.

    Observation WIDTHS are unchanged for the actor (360-d): the heading error
    rides in the four wheel slots of ``joint_pos``, which the contract fills
    with zeros. The critic gains the 8-d payload descriptor at its END and an
    ``est_target`` group (body velocity + payload) feeds the estimator's
    supervised loss; both are training-only.
    """
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from mjlab.sensor import GridPatternCfg, ObjRef, TerrainHeightSensorCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import finetune10 as f10
    from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

    R = cfg.rewards

    # ---- solver-escape guard above the new top speed ----
    if "bad_root_state" in cfg.terminations:
        p = cfg.terminations["bad_root_state"].params
        p["max_lin_vel"] = max(float(p.get("max_lin_vel", 0.0)), ft.max_lin_vel)

    # ---- knee: ray-cast clearance under each knee + hard contact = fall ----
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        TerrainHeightSensorCfg(
            name="knee_terrain",
            frame=tuple(ObjRef(type="body", name=f"{leg}_calf_link", entity="robot") for leg in f10.LEGS),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.1, 0.1), resolution=0.05), origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="none",
        ),
        ContactSensorCfg(
            name="knee_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=_KNEE_TOUCH_GEOMS),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )
    if ft.knee_termination:
        cfg.terminations["knee_contact"] = TerminationTermCfg(
            func=mjlab_mdp.illegal_contact,
            params={"sensor_name": "knee_ground_touch", "force_threshold": ft.knee_contact_force_n},
        )
    R["knee_clearance"] = RewardTermCfg(
        func=f10.knee_clearance,
        weight=ft.w_knee_clearance,
        params={"sensor_name": "knee_terrain", "radius": ft.knee_radius_m, "knee_offset": ft.knee_offset_m},
    )

    # ---- turning: lean into the turn, heading charged at every speed ----
    if ft.lean and "flat_orientation" in R:
        r = R["flat_orientation"]
        r.func = f10.orientation_command_lean
        r.params = {"command_name": r.params.get("command_name", "base_pose"),
                    "lean_k": ft.lean_k, "lean_max": ft.lean_max_rad}
    if ft.heading_all_speeds and "heading_hold" in R:
        r = R["heading_hold"]
        r.func = f10.heading_hold_all
        r.params = {"command_name": "twist", "lo": ft.heading_gate[0], "hi": ft.heading_gate[1],
                    "clip": r.params.get("clip", 0.5)}

    # ---- kachua terms ----
    R["com_forward_progress"] = RewardTermCfg(
        func=f10.com_forward_progress, weight=ft.w_com_forward_progress, params={"command_name": "twist"})
    R["com_off_direction"] = RewardTermCfg(
        func=f10.com_off_direction, weight=ft.w_com_off_direction, params={"command_name": "twist"})
    R["self_collision_proximity"] = RewardTermCfg(
        func=f10.self_collision_proximity, weight=ft.w_self_collision_proximity,
        params={"min_m": ft.self_collision_min_m})

    if ft.w_actuator_saturation != 0.0:
        R["actuator_saturation"] = RewardTermCfg(
            func=f10.actuator_saturation, weight=ft.w_actuator_saturation,
            params={"start": ft.saturation_start})

    # ---- learned heading hold: heading error in the wheel slots ----
    hs = {"command_name": "twist", "gyro_bias": ft.gyro_bias, "e_max": ft.heading_e_max}
    if ft.heading_slots:
        actor = cfg.observations["actor"].terms
        actor["base_ang_vel"].func = f10.biased_gyro_shared
        actor["base_ang_vel"].params = {**actor["base_ang_vel"].params, **hs}
        for group, biased in (("actor", True), ("critic", False)):
            t = cfg.observations[group].terms["joint_pos"]
            t.func = f10.joint_pos_heading_slots
            t.params = {**t.params, **hs, "biased": biased, "k_slot": ft.k_slot}

    # ---- privileged payload (critic, appended LAST) + estimator targets ----
    payload = ObservationTermCfg(func=xo.payload_system_privileged, clip=(-100.0, 100.0))
    if ft.critic_payload:
        cfg.observations["critic"].terms["payload"] = copy.deepcopy(payload)
    if ft.estimator:
        cfg.observations["est_target"] = ObservationGroupCfg(
            terms={
                "base_lin_vel": ObservationTermCfg(func=f10.est_body_vel, clip=(-100.0, 100.0)),
                "payload": copy.deepcopy(payload),
            },
            concatenate_terms=True,
            enable_corruption=False,
        )

    # NaN guard on every term set or added here (apply_common_fixes wrapped the
    # earlier functions before they were replaced).
    from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import _make_safe

    for group in ("actor", "critic", "est_target"):
        g = cfg.observations.get(group)
        if g is None:
            continue
        for name, t in g.terms.items():
            if not getattr(t.func, "__name__", "").startswith("nan_safe_"):
                t.func = _make_safe(t.func, group, name)

    if not play:
        cfg.curriculum["skate10"] = CurriculumTermCfg(
            func=f10.skate10_monitor,
            params={"sensor_name": "knee_terrain", "knee_offset": ft.knee_offset_m},
        )


def dhav1w_highspeed_twofold_skate10_env_cfg(play: bool = False, ft=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10``: skate + Finetune10Cfg."""
    from .twofold_curriculum_cfg import FINETUNE10

    ft = copy.deepcopy(ft or FINETUNE10)
    tf = copy.deepcopy(TWOFOLD_CURRICULUM)
    sk = copy.deepcopy(SKATE)
    tf.x_limit = ft.x_limit
    tf.terrain_border_m = ft.terrain_border_m
    tf.fullstick_frac = ft.fullstick_frac
    tf.yaw_limit = ft.yaw_limit
    tf.yaw_step = ft.yaw_step
    tf.yaw_up_rel = ft.yaw_up_rel
    sk.low_speed_linear_max_cmd = ft.x_limit
    cfg = dhav1w_highspeed_twofold_skate_env_cfg(play=play, tf=tf, sk=sk)
    apply_finetune10(cfg, ft, play=play)
    return cfg


# --------------------------------------------------------------------------- #
# Skate10P: Skate10 + 50-frame CNN predictor (Predictor10Cfg)                  #
# --------------------------------------------------------------------------- #
def apply_predictor10(cfg: ManagerBasedRlEnvCfg, pc) -> None:
    """Actor history -> pc.history_frames; predictor targets (velocity, payload,
    wheel contact, wheel friction); privileged friction appended to the critic."""
    from mjlab.envs import mdp as _mdp
    from mjlab.managers.observation_manager import ObservationTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import finetune10 as f10
    from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import _make_safe

    cfg.observations["actor"].history_length = int(pc.history_frames)
    est = cfg.observations["est_target"].terms
    est["foot_contact"] = ObservationTermCfg(
        func=_make_safe(_mdp.foot_contact if hasattr(_mdp, "foot_contact") else mjlab_mdp.foot_contact,
                        "est_target", "foot_contact"),
        params={"sensor_name": "wheels_ground_contact"}, clip=(-100.0, 100.0))
    fr = ObservationTermCfg(func=_make_safe(f10.est_wheel_friction, "est_target", "friction"),
                            params={"asset_cfg": SceneEntityCfg("robot", geom_names=(".*_wheel_collision",))},
                            clip=(-100.0, 100.0))
    est["friction"] = fr
    if pc.critic_friction:
        cfg.observations["critic"].terms["friction"] = copy.deepcopy(fr)


def dhav1w_highspeed_twofold_skate10p_env_cfg(play: bool = False, ft=None, pc=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P``: Skate10 + Predictor10Cfg."""
    from .twofold_curriculum_cfg import PREDICTOR10

    pc = copy.deepcopy(pc or PREDICTOR10)
    cfg = dhav1w_highspeed_twofold_skate10_env_cfg(play=play, ft=ft)
    apply_predictor10(cfg, pc)
    return cfg


# --------------------------------------------------------------------------- #
# Fresh start (branch privileged_predictor): Skate10P from scratch             #
# --------------------------------------------------------------------------- #
def dhav1w_highspeed_twofold_skate10p_scratch_env_cfg(play: bool = False, fs=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P-Scratch`` (FreshStartCfg)."""
    from .twofold_curriculum_cfg import FINETUNE10, FRESH_START, PREDICTOR10

    fs = copy.deepcopy(fs or FRESH_START)
    ft = copy.deepcopy(FINETUNE10)
    ft.w_com_forward_progress = fs.w_com_forward_progress
    cfg = dhav1w_highspeed_twofold_skate10_env_cfg(play=play, ft=ft)
    apply_predictor10(cfg, copy.deepcopy(PREDICTOR10))
    if getattr(cfg.commands["twist"], "twofold", None) is not None:  # not in play mode
        cfg.commands["twist"].twofold.fullstick_margin = fs.fullstick_margin
    R = cfg.rewards
    if "heading_hold" in R:
        R["heading_hold"].weight = fs.w_heading_hold
    if "straight_line_bias" in R:
        R["straight_line_bias"].weight = fs.w_straight_bias
    if "joint_pos_penalty" in R:
        R["joint_pos_penalty"].params = {**R["joint_pos_penalty"].params, "stand_still_scale": fs.stand_still_scale}
    ev = cfg.events.get("base_inertia")
    if ev is not None:
        ev.params["alpha_range"] = (payload_alpha(fs.payload_min_kg), ev.params["alpha_range"][1])
        ev.params["zero_frac"] = fs.payload_zero_frac
    return cfg


# --------------------------------------------------------------------------- #
# CG task: Skate10P + physics wrapper / P2 labels, CG rewards, hip clip (CgCfg) #
# --------------------------------------------------------------------------- #
def apply_cg(cfg: ManagerBasedRlEnvCfg, cc, play: bool = False) -> None:
    """CG_IMPLEMENTATION_PLAN.md sections 3-6 on top of Skate10P."""
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import cg_terms as cgt
    from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import _make_safe

    # ---- N9 hip clip (action-side target clip; emitted to deploy.yaml per-joint clip) ----
    for name, act in cfg.actions.items():
        if name.startswith("Pos_"):
            act.clip = {".*_hip_joint": (-cc.hip_clip_rad, cc.hip_clip_rad)}

    # ---- observations: critic extras (appended LAST) + P2 labels ----
    cfg.observations["critic"].terms["cg_privileged"] = ObservationTermCfg(
        func=_make_safe(cgt.cg_privileged, "critic", "cg_privileged"), clip=(-100.0, 100.0))
    cfg.observations["cg_target"] = ObservationGroupCfg(
        terms={"cg_label": ObservationTermCfg(func=_make_safe(cgt.cg_label, "cg_target", "cg_label"),
                                              clip=(-1000.0, 1000.0))},
        concatenate_terms=True, enable_corruption=False)

    # ---- rewards ----
    R = cfg.rewards
    R.pop("self_collision_proximity", None)
    R["cg_band_inside"] = RewardTermCfg(func=cgt.cg_band_inside, weight=cc.w_band_inside,
                                        params={"command_name": "twist"})
    R["cg_band_violation"] = RewardTermCfg(func=cgt.cg_band_violation, weight=cc.w_band_violation,
                                           params={"low_scale": cc.band_low_scale})
    cgt.FAST_H_LO = cc.fast_h_lo_m
    cgt.H_LO_OVERRIDE = None          # CG v2 settings (apply_cg_v2) must not leak into another task
    cgt.FAST_LOW_SCALE_CONTACT = None
    cgt.FAST_LOW_SCALE = cc.fast_low_scale if cc.fast_h_lo_m is not None else cc.band_low_scale
    cgt.FAST_RAMP = tuple(cc.fast_ramp_mps)
    w_air = cc.w_stride_air_time_fast if getattr(cc, "w_stride_air_time_fast", None) is not None \
        else cc.w_stride_air_time
    for name, w in (("diagonal_stroke", cc.w_diagonal_stroke), ("stance_leg_push", cc.w_stance_leg_push),
                    ("stride_air_time", w_air)):
        if w is not None and name in R:
            R[name].weight = w
    if getattr(cc, "lin_vel_z_fast_relax", None) is not None and "lin_vel_z" in R:
        r = R["lin_vel_z"]
        r.func = cgt.lin_vel_z_speed_relaxed
        r.params = {**(r.params or {}), "command_name": "twist", "relax": cc.lin_vel_z_fast_relax,
                    "ramp": tuple(cc.lin_vel_z_fast_ramp)}
    ff = cfg.events.get("foot_friction") if hasattr(cfg.events, "get") else None
    if ff is not None and cc.per_wheel_friction_frac > 0.0:
        ff.func = cgt.wheel_friction_mixed
        ff.params = {**ff.params, "per_wheel_frac": cc.per_wheel_friction_frac}
    tg = getattr(getattr(cfg.scene, "terrain", None), "terrain_generator", None)
    if tg is not None and cc.flat_terrain_share is not None and "flat" in tg.sub_terrains:
        rest = sum(v.proportion for k, v in tg.sub_terrains.items() if k != "flat")
        scale = (1.0 - cc.flat_terrain_share) / rest
        for k, v in tg.sub_terrains.items():
            v.proportion = cc.flat_terrain_share if k == "flat" else v.proportion * scale
    if tg is not None and getattr(cc, "obstacle_height_range", None) is not None and "obstacles" in tg.sub_terrains:
        tg.sub_terrains["obstacles"].obstacle_height_range = tuple(cc.obstacle_height_range)
    tl = cfg.curriculum.get("terrain_levels") if hasattr(cfg.curriculum, "get") else None
    if tl is not None and cc.terrain_max_row is not None:
        tl.params = {**(tl.params or {}), "max_row": cc.terrain_max_row}
    tw = getattr(cfg.commands.get("twist"), "twofold", None)
    if tw is not None and cc.lane_skate_vx_range is not None:
        tw.skate_vx_range = tuple(cc.lane_skate_vx_range)
    if tw is not None and cc.lane_fullstick_frac is not None:
        tw.fullstick_frac = cc.lane_fullstick_frac
    if tw is not None and cc.x_up_rel is not None:
        tw.x_up_rel = cc.x_up_rel
    if tw is not None and getattr(cc, "yaw_lat_accel_train", None) is not None:
        tw.yaw_lat_accel = cc.yaw_lat_accel_train
    if tw is not None and getattr(cc, "gate_max_terrain_row", None) is not None:
        tw.gate_max_terrain_row = cc.gate_max_terrain_row
    if tw is not None and getattr(cc, "gate_track_terrains", None) is not None:
        tw.gate_track_terrains = tuple(cc.gate_track_terrains)
    R["tip_margin_lateral"] = RewardTermCfg(func=cgt.tip_margin_lateral, weight=cc.w_tip_lateral)
    R["tip_margin_longitudinal"] = RewardTermCfg(func=cgt.tip_margin_longitudinal, weight=cc.w_tip_longitudinal)
    R["load_transfer"] = RewardTermCfg(func=cgt.load_transfer, weight=cc.w_load_transfer)
    R["friction_use"] = RewardTermCfg(func=cgt.friction_use, weight=cc.w_friction_use)
    R["self_collision_barrier"] = RewardTermCfg(
        func=cgt.self_collision_barrier, weight=cc.w_self_collision_barrier,
        params={"d_same": cc.d_same_side_m, "d_cross": cc.d_cross_m})
    if cc.w_hip_excess != 0.0:
        R["hip_excess"] = RewardTermCfg(func=cgt.hip_excess, weight=cc.w_hip_excess, params={"limit": cc.hip_clip_rad})
    if "flat_orientation" in R:
        r = R["flat_orientation"]
        r.func = cgt.orientation_lean_ramped
        r.params = {"command_name": r.params.get("command_name", "base_pose"), "lean_k0": cc.lean_k0,
                    "lean_k1": cc.lean_k1, "ramp_iters": cc.lean_ramp_iters, "lean_max": cc.lean_max_rad}
    if "base_height" in R:
        r = R["base_height"]
        r.func = cgt.base_height_speed_gated
        r.params = {**r.params, "relax": cc.base_height_relax}
    if cc.hips_only_posture and "joint_pos_penalty" in R:
        R["joint_pos_penalty"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*_hip_joint",))
    if "stance_width" in R:
        R["stance_width"].params.update({"near_m": cc.stance_near_m, "band_m": cc.stance_band_m})

    # ---- curricula: speed caps only move in the fine-tune stage; CG monitor ----
    if "twofold" in cfg.curriculum:
        cfg.curriculum["twofold"].func = cgt.twofold_curriculum_staged
    if not play:
        cfg.curriculum["cg"] = CurriculumTermCfg(func=cgt.cg_monitor, params={"command_name": "twist"})


def dhav1w_highspeed_twofold_cg_env_cfg(play: bool = False, cc=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG``: Skate10P + CgCfg."""
    from .twofold_curriculum_cfg import CG, FINETUNE10

    cc = copy.deepcopy(cc or CG)
    ft = copy.deepcopy(FINETUNE10)
    ft.yaw_up_rel = cc.yaw_up_rel
    ft.x_limit = cc.x_limit
    cfg = dhav1w_highspeed_twofold_skate10p_env_cfg(play=play, ft=ft)
    apply_cg(cfg, cc, play=play)
    return cfg


def dhav1w_highspeed_twofold_cg_scratch_env_cfg(play: bool = False, cc=None, fs=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch``: the CG task trained FROM SCRATCH
    (iteration 0): FreshStartCfg (exploration, progress / heading / posture weights, payload mix,
    full-stick lane at cap + 3 m/s) + CgCfg (physics wrapper, P2 labels, CG rewards, hip clip)."""
    from .twofold_curriculum_cfg import CG, FINETUNE10, FRESH_START, PREDICTOR10

    cc = copy.deepcopy(cc or CG)
    fs = copy.deepcopy(fs or FRESH_START)
    ft = copy.deepcopy(FINETUNE10)
    ft.w_com_forward_progress = fs.w_com_forward_progress
    ft.yaw_up_rel = cc.yaw_up_rel
    ft.x_limit = cc.x_limit
    cfg = dhav1w_highspeed_twofold_skate10_env_cfg(play=play, ft=ft)
    apply_predictor10(cfg, copy.deepcopy(PREDICTOR10))
    if getattr(cfg.commands["twist"], "twofold", None) is not None:  # not in play mode
        cfg.commands["twist"].twofold.fullstick_margin = fs.fullstick_margin
    R = cfg.rewards
    if "heading_hold" in R:
        R["heading_hold"].weight = fs.w_heading_hold
    if "straight_line_bias" in R:
        R["straight_line_bias"].weight = fs.w_straight_bias
    if "joint_pos_penalty" in R:
        R["joint_pos_penalty"].params = {**R["joint_pos_penalty"].params, "stand_still_scale": fs.stand_still_scale}
    ev = cfg.events.get("base_inertia")
    if ev is not None:
        ev.params["alpha_range"] = (payload_alpha(fs.payload_min_kg), ev.params["alpha_range"][1])
        ev.params["zero_frac"] = fs.payload_zero_frac
    apply_cg(cfg, cc, play=play)
    return cfg


# --------------------------------------------------------------------------- #
# CG v2: CG-Scratch + the fixes for the 34,900 videos (CgV2Cfg, CG_V2_PLAN.md) #
# --------------------------------------------------------------------------- #
_TRUNK_GEOMS = ("trunk_collision", r"trunk_(front|rear)_(left|right)_collision")


def apply_cg_v2(cfg: ManagerBasedRlEnvCfg, v2, play: bool = False) -> None:
    """CG_V2_PLAN.md section 3 on top of the CG-Scratch env. Rewards, terminations, a sensor
    pattern, the pose-command range, one terrain column and a monitor; no observation, action,
    MJCF or actuator change."""
    from xterra_loco.mjlab.terrains import CurbRingsTerrainCfg
    from xterra_loco.mjlab.tasks.velocity.mdp import cg_v2_terms as v2t

    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    contact = "wheels_ground_contact"
    ramp = {"ramp_iters": v2.ramp_iters}
    cfg.xt_v2_ramp_from_start = bool(getattr(v2, "ramp_from_start", False))  # read by v2t.new_terms_ramp
    sensor_names = {s.name for s in cfg.scene.sensors or ()}

    # ---- A: legs and wheels apart ----
    if v2.skin:
        R.pop("self_collision_barrier", None)
        R["self_collision_skin"] = RewardTermCfg(
            func=v2t.self_collision_skin, weight=v2.w_skin,
            params={"gap_same": v2.skin_gap_same_m, "gap_cross": v2.skin_gap_cross_m,
                    "width": v2.skin_width_m, "clip": v2.skin_clip, **ramp})
    if v2.virtual_collision:
        R["virtual_self_collision"] = RewardTermCfg(
            func=v2t.virtual_self_collision, weight=v2.w_virtual_collision,
            params={"gap_m": v2.virtual_gap_m, **ramp})
    if v2.w_self_collision is not None and "self_collision" in R:
        R["self_collision"].weight = v2.w_self_collision
    if v2.self_contact_terminate:
        if "self_contact" not in sensor_names:
            raise RuntimeError("CG-V2: self_contact sensor missing (CommonFixesCfg.self_collision must be on)")
        tp = {"sensor_name": "self_contact"}
        if getattr(v2, "self_contact_after_ramp", False):
            tp["ramp_iters"] = v2.ramp_iters  # armed once the barriers have ramped in (section 14)
        if getattr(v2, "self_contact_arm_rate", None) is not None:  # section 19: adaptive arming
            tp.update(arm_rate=v2.self_contact_arm_rate, arm_hold_iters=v2.self_contact_arm_hold_iters,
                      arm_max_iters=v2.self_contact_arm_max_iters)
        cfg.terminations["self_collision"] = TerminationTermCfg(func=v2t.self_contact_termination, params=tp)
    if getattr(v2, "knee_trunk", False):
        R["knee_trunk_clearance"] = RewardTermCfg(
            func=v2t.knee_trunk_clearance, weight=v2.w_knee_trunk,
            params={"margin_m": v2.knee_trunk_margin_m, "width_m": v2.knee_trunk_width_m, **ramp})
    if v2.wheelbase:
        R["wheelbase_floor"] = RewardTermCfg(
            func=v2t.wheelbase_floor, weight=v2.w_wheelbase,
            params={"asset_cfg": axles, "min_m": v2.wheelbase_min_m, "gate": tuple(v2.wheelbase_gate),
                    "command_name": "twist", "agility_relax": v2.wheelbase_agility_relax,
                    "vy_ref": v2.agility_vy_ref, "wz_ref": v2.agility_wz_ref, **ramp})

    # ---- B: trunk off the ground ----
    if v2.trunk_clearance:
        if "terrain_scan" not in sensor_names:
            raise RuntimeError("CG-V2: terrain_scan sensor missing")
        R["trunk_clearance"] = RewardTermCfg(
            func=v2t.trunk_clearance_barrier, weight=v2.w_trunk_clearance,
            params={"sensor_name": "terrain_scan", "safe_m": v2.trunk_safe_m, "hard_m": v2.trunk_hard_m,
                    "hard_scale": v2.trunk_hard_scale, **ramp})
    if v2.trunk_contact_all_geoms:
        new = []
        for s in cfg.scene.sensors or ():
            if s.name == "trunk_ground_touch":
                s = dataclasses.replace(s, primary=dataclasses.replace(s.primary, pattern=_TRUNK_GEOMS))
            new.append(s)
        cfg.scene.sensors = tuple(new)
    pose = cfg.commands.get("base_pose")
    if pose is not None and v2.pose_height_range is not None:
        pose.ranges.height = tuple(v2.pose_height_range)
    tg = getattr(getattr(cfg.scene, "terrain", None), "terrain_generator", None)
    if v2.curbs and tg is not None and "flat" in tg.sub_terrains and "curbs" not in tg.sub_terrains:
        tg.sub_terrains["curbs"] = CurbRingsTerrainCfg(
            proportion=v2.curbs_proportion, height_range=tuple(v2.curbs_height_range))
        flat = tg.sub_terrains["flat"].proportion  # keep CgCfg.flat_terrain_share
        rest = sum(v.proportion for k, v in tg.sub_terrains.items() if k != "flat")
        for k, v in tg.sub_terrains.items():
            if k != "flat":
                v.proportion = v.proportion * (1.0 - flat) / rest
    tw = getattr(cfg.commands.get("twist"), "twofold", None)
    if tw is not None and v2.curbs and "curbs" not in tuple(tw.gate_exclude_terrains):
        tw.gate_exclude_terrains = tuple(tw.gate_exclude_terrains) + ("curbs",)
    if tw is not None and getattr(v2, "agility_lane_frac", 0.0) > 0.0:
        tw.agility_frac = float(v2.agility_lane_frac)

    # ---- C: joints by role ----
    if v2.stance_adaptive:
        R["stance_width_adaptive"] = RewardTermCfg(
            func=v2t.stance_width_adaptive, weight=v2.w_stance_adaptive,
            params={"asset_cfg": axles, "w0": v2.stance_w0_m, "w_max": v2.stance_wmax_m,
                    "deadband": v2.stance_deadband_m, "band": v2.stance_band_m, "command_name": "twist",
                    "agility_relax": v2.stance_agility_relax, "vy_ref": v2.agility_vy_ref,
                    "wz_ref": v2.agility_wz_ref, **ramp})
    if v2.thigh_stroke_share and "coordinated_stroke" in R:
        r = R["coordinated_stroke"]
        r.func = v2t.coordinated_stroke_thigh
        r.params = {**r.params, "share_base": v2.thigh_share_base, "share_gain": v2.thigh_share_gain,
                    "leg_w": tuple(v2.stroke_leg_w)}
    if v2.stride_air_fast and "stride_air_time" in R:
        r = R["stride_air_time"]
        r.func = v2t.stride_air_time_fast
        r.params = {**r.params, "max_s_fast": v2.stride_air_max_fast_s,
                    "fast_ramp": tuple(v2.stride_air_fast_ramp)}

    # ---- D: CG floor = robot height / 2 at every speed ----
    if v2.cg_floor_m is not None:
        from xterra_loco.mjlab.tasks.velocity.mdp import cg_terms as cgt

        cgt.H_LO_OVERRIDE = float(v2.cg_floor_m)
        cgt.FAST_H_LO = float(v2.cg_floor_m)
        cgt.FAST_LOW_SCALE_CONTACT = v2.cg_floor_fast_scale_contact
    # ---- E: dynamic CG point over the wheel contacts ----
    if v2.cg_over_contacts:
        R["cg_over_contacts"] = RewardTermCfg(
            func=v2t.cg_over_contacts, weight=v2.w_cg_over_contacts,
            params={"margin_m": v2.support_margin_m, "band_m": v2.support_band_m,
                    "line_tol_m": v2.support_line_tol_m, "line_band_m": v2.support_line_band_m,
                    "line_w": v2.support_line_w, **ramp})
    # ---- F: rear drive ----
    if v2.front_thigh_economy:
        R["front_thigh_economy"] = RewardTermCfg(
            func=v2t.front_thigh_economy, weight=v2.w_front_thigh_economy,
            params={"command_name": "twist", "share_max": v2.front_thigh_share_max, "band": v2.front_thigh_band,
                    "cmd_ramp": tuple(v2.front_thigh_cmd_ramp), "tau_s": v2.front_thigh_tau_s, **ramp})

    # ---- H: rear-thigh drive (section 15) ----
    if getattr(v2, "rear_thigh_drive", False):
        R["rear_thigh_drive"] = RewardTermCfg(
            func=v2t.rear_thigh_drive, weight=v2.w_rear_thigh_drive,
            params={"sensor_name": contact, "command_name": "twist", "p_ref": v2.rear_thigh_p_ref_w,
                    "cmd_ramp": tuple(v2.rear_thigh_cmd_ramp), **ramp})
    if getattr(v2, "stance_push_v_max", None) is not None and "stance_leg_push" in R:
        R["stance_leg_push"].params = {**R["stance_leg_push"].params, "v_max": float(v2.stance_push_v_max)}

    # ---- I: neighbour-legs rule off above the rolling regime (section 17) ----
    if getattr(v2, "neighbor_gate", False) and "neighbor_swing" in R:
        r = R["neighbor_swing"]
        r.func = v2t.neighbor_swing_gated
        r.params = {**r.params, "command_name": "twist", "cmd_ramp": tuple(v2.neighbor_gate_cmd_ramp)}

    # ---- G: skid-steer through the deadzone ----
    if getattr(v2, "skid_steer_shaping", False):
        R["skid_steer_shaping"] = RewardTermCfg(
            func=v2t.skid_steer_shaping, weight=v2.w_skid_steer,
            params={"command_name": "twist", "vx_max": v2.skid_vx_max, "wz_min": v2.skid_wz_min})

    if not play:
        cfg.curriculum["cg_v2"] = CurriculumTermCfg(
            func=v2t.cg_v2_monitor, params={"command_name": "twist", "sensor_name": contact, "axle_cfg": axles})


def dhav1w_highspeed_twofold_cg_v2_ft_env_cfg(play: bool = False, cc=None, fs=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2-FT``: the CG-V2 env, warm-started from 34,900
    (CG_V2_PLAN.md section 12): new terms ramp in from the first iteration of the fine-tune."""
    from .twofold_curriculum_cfg import CG_V2_FT

    return dhav1w_highspeed_twofold_cg_v2_env_cfg(play=play, cc=cc, fs=fs, v2=CG_V2_FT)


def dhav1w_highspeed_twofold_cg_v2_env_cfg(play: bool = False, cc=None, fs=None, v2=None) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2``: CG-Scratch (FreshStartCfg + CgCfg)
    + CgV2Cfg, trained from scratch."""
    from .twofold_curriculum_cfg import CG_V2

    v2 = copy.deepcopy(v2 or CG_V2)
    cfg = dhav1w_highspeed_twofold_cg_scratch_env_cfg(play=play, cc=cc, fs=fs)
    apply_cg_v2(cfg, v2, play=play)
    return cfg
