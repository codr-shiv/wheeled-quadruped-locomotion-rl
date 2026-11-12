"""``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait``: the from-scratch task.

Built on :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`, so the
policy contract is the organisers': actor 360-d (6 x 60, term-major, oldest first),
critic 414-d, action 16-d, same gains, scales, clips and actuator model. Nothing
physical is edited. Every value comes from ``gait_cfg.py``.

What it adds, in build order:

1. Environment fixes (runs 1-14): 70 deg fall trip and penalty, NaN guard,
   self-collision and body-terrain contact penalties (Yang et al. arXiv
   2601.10723), the PS push (a force for 0.1 s), friction
   and payload re-drawn at reset so ``rho`` can widen them.
2. Terrain: flat, rough, slopes, 2-10 cm obstacles, a 0.1-0.3 m drop and a stairs
   column (3-12 cm steps, about 10 % of robots).
3. The two-fold curriculum: command generator (Fold 2) and the cap / rho
   curriculum (Folds 1 and 3), plus the tracking-based terrain curriculum held at
   row <= 5 until speed unlocks.
4. Rewards (``RewardCfg``), with the body-frame x / y exp kernels replaced by
   world-frame vector tracking and the yaw rewards gated by |e| (``DriftCfg``).
5. Real-run randomisation: payload 0-12 kg, gyro noise, stick jitter, soft
   ground; grass drag only when ``RobustCfg.grass_drag`` is set.
6. Decimation 2 at a 0.01 s physics step (``SimCfg``; the starter code uses 4 at
   0.005 s), policy still at 50 Hz.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_ACTION_SCALE
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp import common_fix_rewards as cfr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import skate_rewards as skr
from xterra_loco.mjlab.tasks.velocity.mdp import world_frame_rewards as wfr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.disturbances import (
    ground_rolling_drag,
    horizontal_push_impulse,
    wheel_contact_softness,
)
from xterra_loco.mjlab.tasks.velocity.mdp.drift_metrics import drift_metrics, gait_metrics
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import TwoFoldVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import (
    lerp,
    terrain_levels_tracking,
    twofold_command_curriculum,
)

from .env_cfgs import AXLE_SITES, VEL_ACTION_TERMS
from .gait_cfg import GAIT, CurriculumCfg, DriftCfg, GaitCfg, RewardCfg, RobustCfg, SimCfg
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

_LEG_BODIES = (r"[FR][LR]_thigh_link", r"[FR][LR]_calf_link", r"[FR][LR]_wheel")
_CONTACT = "wheels_ground_contact"
_BODY_GEOMS = (r"[FR][LR]_(hip|thigh|calf)_collision.*", r"trunk_(front|rear)_(left|right)_collision")
_TRUNK_KG = 7.312  # nominal trunk mass the payload alpha is relative to (env_cfgs.py)


def payload_alpha(kg: float) -> float:
    """pseudo_inertia's log-mass parameter for ``kg`` added to the trunk."""
    return 0.5 * math.log((_TRUNK_KG + kg) / _TRUNK_KG)


def resolve(g: GaitCfg) -> GaitCfg:
    """Copy ``g`` and write ``RobustCfg``'s limits into the rho = 1 end of the curriculum."""
    g = copy.deepcopy(g)
    tf, rb = g.curriculum, g.robust
    tf.com_xy_range = (tf.com_xy_range[0], rb.com_xy_max)
    tf.com_z_max_range = (tf.com_z_max_range[0], rb.com_z_max)
    tf.push_force_lo_range = (tf.push_force_lo_range[0], rb.push_force_min)
    tf.push_force_hi_range = (tf.push_force_hi_range[0], rb.push_force_max)
    tf.friction_lo_range = (tf.friction_lo_range[0], rb.friction_min)
    tf.friction_hi_range = (tf.friction_hi_range[0], rb.friction_max)
    return g


def _set(cfg: ManagerBasedRlEnvCfg, name: str, **kw) -> None:
    r = cfg.rewards.get(name)
    if r is None:
        raise KeyError(f"gait task expects reward term {name!r}")
    r.params = {**r.params, **kw}


def _swap(cfg: ManagerBasedRlEnvCfg, name: str, func, **kw) -> None:
    cfg.rewards[name].func = func
    _set(cfg, name, **kw)


# --------------------------------------------------------------------------- #
# 1. environment fixes                                                        #
# --------------------------------------------------------------------------- #
def _fixes(cfg: ManagerBasedRlEnvCfg, rw: RewardCfg, play: bool) -> None:
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(rw.fall_termination_deg)},
    )
    cfg.rewards["fall"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=rw.w_fall, params={})
    # One NaN in 4096 robots otherwise ends the run (PB 3.3): zero it, reset as a time-out.
    wrap_obs_terms(cfg)
    cfg.terminations["nonfinite_obs"] = TerminationTermCfg(func=nonfinite_obs_reset, params={}, time_out=True)
    # Self-collision: leg links against the trunk, as the leaderboard counts it.
    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(
        dataclasses.replace(c, conaffinity=1) if c == dc.FULL_COLLISION else c for c in robot.collisions
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="self_contact",
            primary=ContactMatch(mode="body", pattern=_LEG_BODIES, entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found",), reduce="none", num_slots=1,
        ),
    )
    cfg.rewards["self_collision"] = RewardTermCfg(
        func=cfr.self_collision_count, weight=rw.w_self_collision, params={"sensor_name": "self_contact"},
    )
    # Body parts other than wheels on the terrain (Yang et al. arXiv 2601.10723). The
    # trunk box itself ends the episode (base_contact); this charges the rest.
    cfg.scene.sensors = cfg.scene.sensors + (
        ContactSensorCfg(
            name="body_ground_contact",
            primary=ContactMatch(mode="geom", entity="robot", pattern=_BODY_GEOMS),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",), reduce="none", num_slots=1,
        ),
    )
    cfg.rewards["body_contact"] = RewardTermCfg(
        func=skr.body_contact_count, weight=rw.w_body_contact, params={"sensor_name": "body_ground_contact"},
    )
    if play:
        return
    cfg.events.pop("push_robot", None)  # 1-3 s velocity kicks -> the PS push
    cfg.events["push_impulse"] = EventTermCfg(
        func=horizontal_push_impulse, mode="step",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "force_range": (50.0, 120.0),  # rho sets it every step
            "duration_s": (0.08, 0.12), "cooldown_s": (4.0, 8.0),
            "lateral_frac": 0.7, "offset_z": 0.1,  # mostly lateral, at payload height
        },
    )
    ev = cfg.events["foot_friction"]
    ev.mode = "reset"  # so rho can widen it


# --------------------------------------------------------------------------- #
# 2. terrain                                                                  #
# --------------------------------------------------------------------------- #
def _terrain(cfg: ManagerBasedRlEnvCfg, tf: CurriculumCfg, rb: RobustCfg) -> None:
    gen = cfg.scene.terrain.terrain_generator
    slope = math.tan(math.radians(20.0))
    gen.border_width = tf.terrain_border_m
    # One column per sub-terrain (curriculum mode); `proportion` sets how many robots
    # spawn on each. Flat and rough dominate: the dash is on a football field.
    s = rb.stairs_share
    rest = 1.0 - s
    gen.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=0.25 * rest),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.30 * rest, noise_range=(0.005, 0.10), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.10 * rest, slope_range=(0.0, slope), platform_width=3.0, horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.10 * rest, slope_range=(0.0, slope), platform_width=3.0, inverted=True,
            horizontal_scale=0.2,
        ),
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.15 * rest, obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=rb.obstacle_height_m, num_obstacles=150, platform_width=2.0,
            horizontal_scale=0.2,
        ),
        "drop": HfDropPlatformTerrainCfg(
            proportion=0.10 * rest, drop_height=0.3, min_drop=0.1, platform_size=3.0, horizontal_scale=0.2,
        ),
        # Run 15 / leaderboard fall: ascending stairs, felt blind at low commands.
        "stairs": BoxInvertedPyramidStairsTerrainCfg(
            proportion=s, step_height_range=rb.stairs_step_m, step_width=0.3,
            platform_width=3.0, border_width=1.0,
        ),
    }


# --------------------------------------------------------------------------- #
# 3. curriculum and command generator                                         #
# --------------------------------------------------------------------------- #
def _curriculum(cfg: ManagerBasedRlEnvCfg, g: GaitCfg) -> None:
    tf = g.curriculum
    cfg.episode_length_s = tf.episode_length_s
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraVelocityCommandCfg)
    twist = TwoFoldVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        twofold=tf, drift=g.drift, gyro_noise=g.robust.gyro_noise,
    )
    twist.resampling_time_range = (tf.resampling_s, tf.resampling_s)
    twist.ranges.lin_vel_x = (-tf.x_start, tf.x_start)
    twist.ranges.lin_vel_y = (-tf.y_start, tf.y_start)
    twist.ranges.ang_vel_z = (-tf.yaw_start, tf.yaw_start)
    twist.rel_heading_envs = 0.0  # the radio commands a yaw RATE
    twist.rel_world_envs = 0.0
    twist.rel_lowspeed_envs = tf.lowspeed_frac
    twist.rel_probe_envs = tf.probe_frac
    twist.rel_atcap_envs = tf.atcap_frac
    twist.init_velocity_prob = 0.0  # every episode starts from rest (the dash)
    cfg.commands["twist"] = twist
    # Order matters: the cap / rho term reads finished episodes before terrain moves them.
    cfg.curriculum = {
        "twofold": CurriculumTermCfg(
            func=twofold_command_curriculum, params={"command_name": "twist", "friction_phased": True},
        ),
        "terrain_levels": CurriculumTermCfg(
            func=terrain_levels_tracking,
            params={"command_name": "twist", "max_row_until_unlock": tf.terrain_max_row_until_unlock},
        ),
        "drift": CurriculumTermCfg(func=drift_metrics, params={"command_name": "twist"}),
        "gait": CurriculumTermCfg(func=gait_metrics, params={"command_name": "twist"}),
    }


# --------------------------------------------------------------------------- #
# 4. rewards                                                                  #
# --------------------------------------------------------------------------- #
def _rewards(cfg: ManagerBasedRlEnvCfg, tf: CurriculumCfg, rw: RewardCfg, dr: DriftCfg) -> None:
    R = cfg.rewards
    T = RewardTermCfg
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheels = SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")), preserve_order=True,
    )
    gate = {"gate_lo": rw.speed_gate[0], "gate_hi": rw.speed_gate[1]}
    ag = {"vy_ref": rw.agility_vy_ref, "wz_ref": 2.0}

    # ---- tracking: world-frame vector error replaces the body-frame x / y exp kernels ----
    R.pop("track_lin_vel_x")
    R.pop("track_lin_vel_y")
    R["track_lin_vel_world"] = T(
        func=wfr.track_lin_vel_world_exp, weight=dr.w_world_exp,
        params={"command_name": "twist", "k": dr.world_std_k, "std_min": dr.world_std_min,
                "std_max": dr.world_std_max},
    )
    R["track_lin_vel_world_lin"] = T(
        func=wfr.track_lin_vel_world_lin, weight=dr.w_world_lin,
        params={"command_name": "twist", "v_floor": dr.world_lin_v_floor},
    )
    yaw_gate = {"lo_abs": dr.gate_lo_abs, "lo_rel": dr.gate_lo_rel, "hi_abs": dr.gate_hi_abs, "hi_rel": dr.gate_hi_rel}
    R["track_ang_vel_z"].func = wfr.track_ang_vel_z_exp_gated
    R["track_ang_vel_z"].weight = rw.w_track_yaw
    _set(cfg, "track_ang_vel_z", std_min=rw.yaw_std[0], std_max=rw.yaw_std[1], gate=yaw_gate)
    R["track_ang_vel_z_lin"] = T(
        func=wfr.track_ang_vel_z_lin_gated, weight=rw.w_track_yaw_lin,
        params={"command_name": "twist", "scale": 1.0, "gate": yaw_gate},
    )
    R["straight_yaw_rate"] = T(
        func=skr.straight_yaw_rate, weight=dr.w_straight_yaw,
        params={"command_name": "twist", "sigma": dr.straight_sigma, "tau_s": dr.straight_tau_s,
                "speed_ratio": dr.straight_speed_ratio, "ramp": dr.straight_ramp,
                # With the PI hold in the command the shown yaw rate already turns back; without
                # it the target itself must (else the term punishes getting back on the line).
                "restore_kp": 0.0 if dr.heading_hold else dr.straight_restore_kp,
                "restore_limit": dr.straight_restore_limit},
    )
    R["world_vel_drift"] = T(
        func=wfr.world_cross_track_vel_penalty, weight=dr.w_world_vel_drift,
        params={"command_name": "twist", "dead": dr.vel_drift_dead, "knee": dr.vel_drift_knee,
                "max_err": dr.vel_drift_max},
    )
    R["world_heading_drift"] = T(
        func=wfr.world_heading_error_penalty, weight=dr.w_world_heading_drift,
        params={"command_name": "twist", "knee": dr.heading_drift_knee, "max_err": dr.heading_drift_max},
    )
    R["world_pos_drift"] = T(
        func=wfr.world_cross_track_pos_penalty, weight=dr.w_world_pos_drift,
        params={"command_name": "twist", "sat_m": dr.pos_drift_sat_m},
    )
    R["track_lin_vel_x_lin"].weight = rw.w_track_x_lin
    _swap(cfg, "track_lin_vel_x_lin", cfr.track_lin_vel_x_lin_percmd)
    R["track_lin_vel_x_lin"].params = {"command_name": "twist"}
    R["track_lin_vel_y_lin"].weight = rw.w_track_y_lin
    R["track_avg_lin_vel_xy"].weight = rw.w_track_avg
    _swap(cfg, "track_avg_lin_vel_xy", cfr.track_avg_lin_vel_xy_percmd_exp_segmented,
          k=tf.track_std_k, std_max=tf.track_avg_std_max)
    _swap(cfg, "directional_progress", cfr.directional_progress_segmented,
          max_progress_rate=tf.x_limit, cap_to_command=True)
    R["track_lin_vel_x_filtered"] = T(
        func=skr.track_lin_vel_x_filtered, weight=rw.w_filtered_tracking,
        params={"command_name": "twist", "alpha": rw.filtered_alpha},
    )
    R["low_speed_precision"] = T(
        func=skr.low_speed_precision, weight=rw.w_low_speed_precision,
        params={"command_name": "twist", "sigma": rw.low_speed_sigma, "max_cmd": rw.low_speed_max_cmd},
    )
    R["low_speed_linear"] = T(
        func=skr.low_speed_linear, weight=rw.w_low_speed_linear,
        params={"command_name": "twist", "scale": rw.low_speed_linear_scale, "max_cmd": tf.x_limit,
                "scale_k": rw.low_speed_linear_scale_k},
    )
    R["segment_position_goal"] = T(
        func=skr.segment_position_goal, weight=rw.w_position_goal,
        params={"command_name": "twist", "t_r": rw.goal_window_s, "sigma": rw.goal_sigma_m, "e_max": rw.goal_e_max_m},
    )
    if rw.w_position_progress != 0.0:
        R["position_progress"] = T(
            func=skr.position_progress, weight=rw.w_position_progress,
            params={"command_name": "twist", "clip": rw.position_progress_clip, "e_max": rw.goal_e_max_m},
        )
    R["position_stall"] = T(
        func=skr.position_stall, weight=rw.w_stall,
        params={"command_name": "twist", "speed_thr": rw.stall_speed, "dist_thr": rw.stall_dist,
                "cmd_thr": rw.stall_cmd, "e_max": rw.goal_e_max_m},
    )

    # ---- speed past rolling ----
    R["speed_beyond_rolling"] = T(
        func=skr.speed_beyond_rolling, weight=rw.w_speed_beyond_rolling,
        params={"command_name": "twist", "v_roll": rw.v_roll},
    )
    R["coordinated_stroke"] = T(
        func=skr.coordinated_stroke, weight=rw.w_coordinated_stroke,
        params={"sensor_name": _CONTACT, "asset_cfg": axles, "command_name": "twist", "v_max": rw.coord_v_max,
                "sigma_z": rw.coord_sigma_z, "cmd_ramp": rw.coord_ramp, "body_ramp": rw.coord_body_ramp,
                "balance_tau_s": rw.gait_ema_tau_s if rw.coord_balance else None},
    )
    R["gait_lr_balance"] = T(
        func=skr.gait_lr_balance_penalty, weight=rw.w_gait_lr_balance,
        params={"sensor_name": _CONTACT, "asset_cfg": axles, "command_name": "twist", "tau_s": rw.gait_ema_tau_s,
                "v_max": rw.coord_v_max, "sigma_z": rw.coord_sigma_z, "min_cmd": rw.gait_balance_min_cmd},
    )
    R["load_lr_balance"] = T(
        func=skr.load_lr_balance_penalty, weight=rw.w_load_lr_balance,
        params={"sensor_name": _CONTACT, "asset_cfg": axles, "command_name": "twist", "tau_s": rw.gait_ema_tau_s,
                "v_max": rw.coord_v_max, "sigma_z": rw.coord_sigma_z, "min_cmd": rw.gait_balance_min_cmd,
                "dead": rw.load_balance_dead},
    )
    R["air_time_variance"] = T(
        func=gpr.air_time_variance_penalty, weight=rw.w_air_time_variance,
        params={"sensor_name": _CONTACT, "command_name": "twist", "command_threshold": rw.gait_balance_min_cmd,
                "clip_time": rw.air_time_variance_clip_s},
    )
    if rw.w_stance_push != 0.0:
        R["stance_leg_push"] = T(
            func=skr.stance_leg_push, weight=rw.w_stance_push,
            params={"sensor_name": _CONTACT, "asset_cfg": axles, "wheel_cfg": wheels, "command_name": "twist",
                    "w_lo": rw.push_wheel_speed[0], "w_hi": rw.push_wheel_speed[1], "v_max": rw.push_v_max,
                    "min_cmd": rw.push_min_cmd},
        )
    R["stride_air_time"] = T(
        func=skr.stride_air_time, weight=rw.w_stride_air,
        params={"sensor_name": _CONTACT, "command_name": "twist", "threshold_s": rw.stride_air_threshold_s,
                "max_s": rw.stride_air_max_s, "gate_lo": rw.stride_air_gate[0], "gate_hi": rw.stride_air_gate[1]},
    )
    R["leg_utility_swing"] = T(
        func=skr.leg_utility_swing, weight=rw.w_utility_swing,
        params={"sensor_name": _CONTACT, "asset_cfg": axles, "lam_par": rw.lam_par, "lam_perp": rw.lam_perp,
                "u_bar": rw.u_bar, "command_name": "twist", "agility_relax": rw.agility_relax_utility, **ag},
    )
    R["neighbor_swing"] = T(func=skr.neighbor_swing, weight=rw.w_neighbor_swing, params={"sensor_name": _CONTACT})
    R["diagonal_stroke"] = T(
        func=skr.diagonal_stroke, weight=rw.w_diagonal_stroke,
        params={"sensor_name": _CONTACT, "command_name": "twist",
                "gate_lo": rw.diagonal_gate[0], "gate_hi": rw.diagonal_gate[1],
                "max_air_s": rw.diagonal_max_air_s},
    )
    R["wheel_nominal_velocity"] = T(
        func=skr.wheel_nominal_velocity, weight=rw.w_wheel_nominal,
        params={"command_name": "twist", "sensor_name": _CONTACT, "asset_cfg": axles,
                "action_term_names": VEL_ACTION_TERMS, "action_scale": DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"],
                "radius": dc.DHAV1W_WHEEL_RADIUS, "wheel_limit": dc.WHEEL_MAX_SPEED,
                "sigma": rw.wheel_nominal_sigma, "fade": rw.wheel_nominal_fade, "vy_ref": rw.agility_vy_ref},
    )
    R["touchdown_slip"] = T(
        func=skr.touchdown_slip, weight=rw.w_touchdown_slip,
        params={"sensor_name": _CONTACT, "asset_cfg": axles, "wheel_cfg": wheels, "radius": 0.086,
                "clip": rw.touchdown_slip_clip, "min_air_s": rw.touchdown_min_air_s, "command_name": "twist",
                "gate_lo": rw.touchdown_gate[0], "gate_hi": rw.touchdown_gate[1]},
    )

    # ---- motor abuse, safety, stopping ----
    legs = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
    R["joint_stop_proximity"] = T(
        func=skr.joint_stop_proximity, weight=rw.w_joint_stop,
        params={"margin": rw.joint_stop_margin, "asset_cfg": legs},
    )
    R["hip_thigh_overspeed"] = T(
        func=skr.joint_speed_over_no_load, weight=rw.w_joint_overspeed,
        params={"no_load_speed": dc.HIP_NO_LOAD_SPEED, "frac": rw.overspeed_frac,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint"))},
    )
    R["calf_overspeed"] = T(
        func=skr.joint_speed_over_no_load, weight=rw.w_calf_overspeed,
        params={"no_load_speed": dc.KNEE_NO_LOAD_SPEED, "frac": rw.calf_overspeed_frac,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
    )
    R["hip_range"] = T(
        func=skr.joint_range_soft, weight=rw.w_hip_range,
        params={"soft": rw.hip_range_soft, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",))},
    )
    R["stopping_speed"] = T(func=skr.stopping_speed, weight=rw.w_stopping_speed, params={"command_name": "twist"})
    R["alive"] = T(func=envs_mdp.is_alive, weight=rw.w_alive, params={})
    R["stance_width"] = T(
        func=skr.stance_width, weight=rw.w_stance_width,
        params={"asset_cfg": axles, "near_m": rw.stance_near_m, "far_m": rw.stance_far_m},
    )
    R["cost_of_transport"] = T(
        func=skr.cost_of_transport_phased, weight=rw.w_cot,
        params={"mass_kg": rw.robot_mass_kg, "v_floor": rw.cot_v_floor, "clip": rw.cot_clip,
                "caps": rw.cot_phase_caps, "dip": rw.cot_dip_scale, "command_name": "twist",
                "cmd_ramp": rw.cot_cmd_ramp},
    )

    # ---- posture, anti-lift terms relaxed with speed and agility ----
    R["joint_deviation_hip"].weight = rw.w_hip_dev
    _swap(cfg, "joint_deviation_hip", skr.joint_deviation_speed_gated, command_name="twist",
          relax=rw.hip_relax_at_speed, agility_relax=rw.agility_relax_hip, **gate, **ag)
    R["base_height"].weight = rw.w_base_height
    _set(cfg, "base_height", max_error=0.3)
    _set(cfg, "no_command_motion", max_lin_vel=3.0, max_ang_vel=2.0, max_wheel_vel=45.0)
    _set(cfg, "lin_vel_z", max_vel=1.0)
    _set(cfg, "soft_landing", max_force=500.0)
    # gait_v2: nothing charges a wheel for leaving the ground while a move is commanded
    # (gait_v1 never left rolling; both terms taxed every lift below 3.4 m/s). At a zero
    # command the wheels must be down and share the load.
    R.pop("wheel_air_dwell", None)
    R.pop("wheel_contact_cycles", None)
    R["stance_contact_when_still"] = T(
        func=xr.stance_contact_when_still, weight=rw.w_stance_when_still,
        params={"sensor_name": _CONTACT, "command_name": "twist", "command_threshold": 0.05,
                "grace": 0.15, "ramp": 0.15},
    )
    R["ground_reaction_force_stalled"] = T(
        func=xr.ground_reaction_force_when_stalled, weight=rw.w_grf_stalled,
        params={"sensor_name": _CONTACT, "command_name": "twist", "command_threshold": 0.05,
                "max_deviation": rw.grf_stalled_max_dev},
    )
    _swap(cfg, "ground_reaction_force_moving", cfr.grf_when_moving_speed_gated, relax=rw.relax_grf,
          reference_force=rw.grf_reference_force, **gate)
    _swap(cfg, "joint_pos_penalty", skr.joint_pos_penalty_moving_scaled, relax=rw.relax_joint_pos_moving,
          agility_relax=rw.agility_relax_joint_pos, stand_still_scale=rw.stand_still_scale,
          moving_scale=rw.joint_pos_moving_scale, **gate, **ag)
    R["wheel_action_saturation"] = T(
        func=xr.action_saturation_l2_term, weight=rw.w_wheel_saturation,
        params={"action_term_names": VEL_ACTION_TERMS,
                "threshold": dc.DHAV1W_WHEEL_VEL_LIMIT / DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"],
                "max_excess": rw.wheel_saturation_max_excess},
    )
    for name in ("action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness"):
        R[name].weight *= rw.smoothness_scale
    for name, fn in (("action_rate", skr.action_rate_speed_relaxed), ("smoothness", skr.smoothness_speed_relaxed)):
        _swap(cfg, name, fn, command_name="twist", relax=rw.action_relax, ramp=rw.action_relax_ramp)
    _swap(cfg, "ang_vel_xy", skr.ang_vel_xy_speed_scaled, command_name="twist", k=rw.ang_vel_xy_k,
          lo=rw.ang_vel_xy_ramp[0], hi=rw.ang_vel_xy_ramp[1])


# --------------------------------------------------------------------------- #
# 5. real-run randomisation                                                   #
# --------------------------------------------------------------------------- #
def _randomisation(cfg: ManagerBasedRlEnvCfg, rb: RobustCfg) -> None:
    ev = cfg.events["base_inertia"]
    ev.params["alpha_range"] = (payload_alpha(rb.payload_min_kg), payload_alpha(rb.payload_max_kg))
    ev.params["zero_frac"] = rb.payload_zero_frac
    terms = cfg.observations["actor"].terms
    noise = type(terms["base_ang_vel"].noise)
    terms["base_ang_vel"].noise = noise(n_min=-rb.gyro_noise, n_max=rb.gyro_noise)
    terms["command"].noise = noise(n_min=-rb.stick_noise, n_max=rb.stick_noise)
    if rb.soft_ground:
        cfg.events["wheel_contact_softness"] = EventTermCfg(
            func=wheel_contact_softness, mode="reset",
            params={"time_const_range": rb.soft_time_const,
                    "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_wheel_collision",))},
        )
    if rb.grass_drag:
        cfg.events["ground_rolling_drag"] = EventTermCfg(
            func=ground_rolling_drag, mode="step",
            params={"sensor_name": _CONTACT, "crr_range": rb.grass_crr, "hard_ground_frac": rb.grass_hard_frac,
                    "asset_cfg": SceneEntityCfg("robot", body_names=(".*_wheel",), preserve_order=True)},
        )


def _heading_obs(cfg: ManagerBasedRlEnvCfg, dr: DriftCfg) -> None:
    """IMU heading error in the actor's four wheel-angle slots; true line error for the critic."""
    if not dr.heading_obs:
        return
    jp = cfg.observations["actor"].terms["joint_pos"]
    jp.func = xo.joint_pos_rel_heading_in_wheel_slots
    jp.params = {**jp.params, "command_name": "twist", "scale": dr.heading_obs_scale,
                 "max_rad": dr.heading_obs_max_rad}
    cfg.observations["critic"].terms["held_line_error"] = ObservationTermCfg(
        func=xo.held_line_error, params={"command_name": "twist"}, clip=(-100.0, 100.0),
    )
    # Stage 2: the critic is told the payload (mass, system COM, inertia; 8 values, last term),
    # so the value of a state no longer has to average over where the load sits.
    cfg.observations["critic"].terms["payload"] = ObservationTermCfg(
        func=xo.payload_system_privileged, params={}, clip=(-100.0, 100.0),
    )
    wrap_obs_terms(cfg)


def _sim(cfg: ManagerBasedRlEnvCfg, sc: SimCfg) -> None:
    """Decimation and physics step, keeping the 50 Hz policy (deploy.yaml records both)."""
    if abs(sc.decimation * sc.sim_dt - 0.02) > 1e-9:
        raise ValueError(f"decimation {sc.decimation} x sim_dt {sc.sim_dt} must be the 0.02 s policy period")
    cfg.decimation = sc.decimation
    cfg.sim.mujoco.timestep = sc.sim_dt
    # Contact histories are stored per physics substep and must span one policy step
    # (soft_landing reads the impact peak from them; env_cfgs.py).
    cfg.scene.sensors = tuple(
        dataclasses.replace(s, history_length=sc.decimation) if getattr(s, "history_length", 0) else s
        for s in cfg.scene.sensors
    )


def dhav1w_gait_env_cfg(play: bool = False, g: GaitCfg | None = None) -> ManagerBasedRlEnvCfg:
    g = resolve(g or GAIT)
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    _fixes(cfg, g.reward, play)
    _sim(cfg, g.sim)
    _rewards(cfg, g.curriculum, g.reward, g.drift)
    if play:
        return cfg
    _terrain(cfg, g.curriculum, g.robust)
    _curriculum(cfg, g)
    _randomisation(cfg, g.robust)
    _heading_obs(cfg, g.drift)
    tf = g.curriculum
    cfg.events["push_impulse"].params["force_range"] = (lerp(tf.push_force_lo_range, 0.0), lerp(tf.push_force_hi_range, 0.0))
    cfg.events["foot_friction"].params["ranges"] = (lerp(tf.friction_lo_range, 0.0), lerp(tf.friction_hi_range, 0.0))
    return cfg
