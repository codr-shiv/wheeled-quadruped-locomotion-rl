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
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg, HfDropTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp import common_fix_rewards as cfr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import skate_rewards as skr
from xterra_loco.mjlab.tasks.velocity.mdp import world_frame_rewards as wfr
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
    WORLD_FRAME,
    CommonFixesCfg,
    SkateCfg,
    TwoFoldCurriculumCfg,
    WorldFrameCfg,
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
        "flat": BoxFlatTerrainCfg(proportion=0.20),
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
            proportion=0.10, obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=fx.obstacle_height_m, num_obstacles=150, platform_width=2.0,
            horizontal_scale=0.2,
        ),
        "drop": HfDropPlatformTerrainCfg(
            proportion=0.10, drop_height=fx.drop_range_m[1], min_drop=fx.drop_range_m[0],
            platform_size=3.0, horizontal_scale=0.2,
        ),
        # Contiguous ground rise/fall (not stairs, not a small pedestal): a
        # continuous plateau-to-apron face spanning half the tile, capped at the
        # PS's ~10 cm envelope. Reuses HfDropTerrainCfg (previously unused).
        "ground_shift": HfDropTerrainCfg(
            proportion=0.10, drop_height=fx.ground_shift_range_m[1],
            min_drop=fx.ground_shift_range_m[0], plateau_frac=0.5, horizontal_scale=0.2,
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
    if sk.thigh_torque_reserve:
        # Bounded utilization shoulder (xr.torque_reserve), NOT a blanket torque
        # penalty: zero below thigh_torque_u0, rising only as the thigh
        # approaches its (hip-shared) actuator's torque-speed limit. Distinct
        # from the flat thigh penalty tried in run 18 and rejected (it fought
        # the gait instead of just protecting headroom).
        R["thigh_torque_reserve"] = RewardTermCfg(
            func=xr.torque_reserve,
            weight=sk.w_thigh_torque_reserve,
            params={"u0": sk.thigh_torque_u0,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint",))},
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


# --------------------------------------------------------------------------- #
# World-frame tracking: vector velocity error + gated yaw (WorldFrameCfg)      #
# --------------------------------------------------------------------------- #
def apply_world_frame(cfg: ManagerBasedRlEnvCfg, wf: WorldFrameCfg) -> None:
    """Swap the body-frame exp velocity kernels for one world-frame vector kernel.

    Removes ``track_lin_vel_x`` and ``track_lin_vel_y`` (exp, body frame), adds
    ``track_lin_vel_world`` (exp) and ``track_lin_vel_world_lin`` (linear) on
    ``e = v_w - R(psi_ref) cmd_xy``, and gates ``track_ang_vel_z`` and
    ``track_ang_vel_z_lin`` by |e|. Every other term is unchanged.
    """
    R = cfg.rewards
    for name in ("track_lin_vel_x", "track_lin_vel_y"):
        R.pop(name, None)
    R["track_lin_vel_world"] = RewardTermCfg(
        func=wfr.track_lin_vel_world_exp,
        weight=wf.w_world_exp,
        params={"command_name": "twist", "k": wf.world_std_k,
                "std_min": wf.world_std_min, "std_max": wf.world_std_max},
    )
    if wf.w_world_lin:
        R["track_lin_vel_world_lin"] = RewardTermCfg(
            func=wfr.track_lin_vel_world_lin,
            weight=wf.w_world_lin,
            params={"command_name": "twist", "v_floor": wf.world_lin_v_floor},
        )
    if not wf.yaw_gate:
        return
    gate = {"lo_abs": wf.gate_lo_abs, "lo_rel": wf.gate_lo_rel,
            "hi_abs": wf.gate_hi_abs, "hi_rel": wf.gate_hi_rel}
    swaps = (("track_ang_vel_z", wfr.track_ang_vel_z_exp_gated),
             ("track_ang_vel_z_lin", wfr.track_ang_vel_z_lin_gated))
    for name, fn in swaps:
        if name not in R:
            continue
        r = R[name]
        if r.func.__name__ not in ("track_ang_vel_z_percmd_exp", "track_ang_vel_z_lin"):
            raise ValueError(f"world frame: cannot gate {name} with func {r.func.__name__}")
        r.func = fn
        r.params = {**r.params, "gate": gate}


def dhav1w_highspeed_twofold_skate_world_env_cfg(
    play: bool = False,
    wf: WorldFrameCfg | None = None,
) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World``: the skate task
    with world-frame vector velocity tracking and a gated yaw reward."""
    cfg = dhav1w_highspeed_twofold_skate_env_cfg(play=play)
    apply_world_frame(cfg, copy.deepcopy(wf or WORLD_FRAME))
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
    # Corner-COM stress lane: a share of (non-zero-payload) envs gets the
    # COM offset pinned at the current rho-scaled corner (full xy magnitude,
    # max z) instead of sampled uniformly inside the box, so the worst-case
    # PS corner is actually trained against rather than just statistically
    # possible. Static here; twofold_curriculum._apply keeps rewriting
    # t1_range/t2_range/t3_range with the live rho-scaled magnitude each
    # decision, and pseudo_inertia_with_zero_frac reads the corner from
    # those same ranges, so the pinned corner tracks rho automatically.
    ev.params["corner_frac"] = sk.com_corner_frac
