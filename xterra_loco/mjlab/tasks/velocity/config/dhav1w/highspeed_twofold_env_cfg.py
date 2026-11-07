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
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.disturbances import horizontal_push_impulse
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import TwoFoldVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import (
    lerp,
    terrain_levels_tracking,
    twofold_command_curriculum,
)

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .twofold_curriculum_cfg import (
    COMMON_FIXES,
    TWOFOLD_CURRICULUM,
    CommonFixesCfg,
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
