"""DHAV-Hy MUJICA environment (registered as ``xTerra-Mjlab-Velocity-Mujica-Dhav1w``).

Built on :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg` so the
DEPLOYED contract is untouched: the actor group is still the 6-frame, 60-d,
term-major proprioceptive history, the action layout/scales/gains/clips are the
same, and ``deploy.yaml`` describes it exactly as before. Everything MUJICA adds
lives in training-only groups and managers:

=================  =========================================================
observations       ``actor``     deploy contract (unchanged)
                   ``skill``     zeta one-hot (internal to the policy network)
                   ``critic``    phase1 privileged set + body contacts, wheel
                                 clearances, payload/COM, friction, motor gains
                   ``estimator`` targets: v_t, c_t (17 bodies), u_t (4 wheels),
                                 and the reference-encoder input o_{t+1}
rewards            Table I (R_cmdv, R_cmdw, R_gravity, R_poserr) + speed,
                   anti-drift, zero-command stance and regularization terms
metrics (= costs)  C_DC-motor, C_collision (thigh/calf/hip), self-collision,
                   tilt margin, joint limits - read by the P3O trainer
terminations       locomotion: trunk contact, tilt > 60 deg; recovery: 6 s cap
events             Table II DR + 250 N shoves + payload + recovery spawns
curriculum         terrain levels (MUJICA rule) + tracking-gated speed cap
=================  =========================================================

Self-collision: the evaluator loads the raw MJCF, where robot geoms collide
with EACH OTHER (``contype=conaffinity=1``) and any robot-robot contact is a
disqualifying "self-collision". The stock training model sets
``conaffinity=0``, so training never sees them. Here they are simulated and
constrained, so the policy learns gaits that keep the legs apart.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as K
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import UniformBasePoseCommandCfg

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, LEG_ORDER, POS_ACTION_TERMS, VEL_ACTION_TERMS
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

# --------------------------------------------------------------------------- #
# Knobs
# --------------------------------------------------------------------------- #
RECOVERY_FRACTION = 0.10
"""Share of envs training the fall-recovery skill (zeta = 1). 0 disables it."""

EPISODE_LENGTH_S = 20.0  # MUJICA: 20 s locomotion episodes, 6 s recovery episodes
SPEED_CAP_START = 1.5
SPEED_CAP_MAX = 7.0
LOCO_TILT_TERMINATION_DEG = 60.0  # eval "fell" = tilt > ~64 deg for > 5 % of the run

# Contact bodies for the collision estimate c_t (17) and the P3O collision cost.
CONTACT_BODIES = ("base",) + tuple(
    f"{leg}_{part}" for part in ("hip_link", "thigh_link", "calf_link", "wheel") for leg in LEG_ORDER
)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)

# Cost names (metrics terms) consumed by the P3O trainer, and their per-step limits.
COST_LIMITS = {
    "cost_dc_motor": 0.05,  # MUJICA reports < 3.5 %; a stroke gait runs the thighs harder
    "cost_body_collision": 0.01,  # thigh/calf/hip on terrain
    "cost_self_collision": 0.0005,  # disqualifying in evaluation: ~zero tolerance
    "cost_tilt": 0.01,  # tilt beyond 40 deg (fall margin)
    "cost_joint_limits": 0.01,
}

# Self-colliding model: identical to the stock FULL_COLLISION except robot geoms
# also collide with each other (MuJoCo still filters parent/child pairs), which
# is exactly how the raw MJCF behaves in the evaluator.
SELF_COLLISION = dataclasses.replace(
    K.FULL_COLLISION,
    conaffinity=1,
    # Wheels as in the evaluator's raw MJCF: condim 6 with torsional 0.02 and
    # rolling 0.01 friction. Torsional friction resists yaw; training without it
    # left a straight-line yaw bias (-0.05..-0.07 rad/s at 1-2 m/s) that only
    # showed up in the evaluator.
    condim={"^[FR][LR]_wheel_collision$": 6, ".*_collision": 1},
    friction={"^[FR][LR]_wheel_collision$": (0.6, 0.02, 0.01)},
)

_LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)

_TERRAIN_SUBS = {
    # The dash is on flat ground; it keeps the biggest share.
    "flat": BoxFlatTerrainCfg(proportion=0.30),
    "random_rough": HfRandomUniformTerrainCfg(
        proportion=0.20, noise_range=(0.005, 0.08), noise_step=0.005,
        downsampled_scale=0.2, horizontal_scale=0.2,
    ),
    "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
        proportion=0.08, slope_range=(0.0, math.tan(math.radians(15.0))),
        platform_width=3.0, horizontal_scale=0.2,
    ),
    "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
        proportion=0.07, slope_range=(0.0, math.tan(math.radians(15.0))),
        platform_width=3.0, inverted=True, horizontal_scale=0.2,
    ),
    # Obstacles up to ~10 cm (problem statement), no 2 m drop.
    "obstacles": HfDiscreteObstaclesTerrainCfg(
        proportion=0.15, obstacle_width_range=(0.3, 1.2), obstacle_height_range=(0.02, 0.10),
        num_obstacles=60, platform_width=2.0, horizontal_scale=0.2,
    ),
    # Stairs: 3 -> 14 cm risers with the terrain curriculum (the evaluator's
    # stairs are 8 cm risers on 0.20 m treads). Pyramid = spawn on top, go down;
    # inverted = spawn in the pit, climb out.
    "stairs_down": BoxPyramidStairsTerrainCfg(
        proportion=0.08, step_height_range=(0.03, 0.14), step_width=0.25, platform_width=3.0,
    ),
    "stairs_up": BoxInvertedPyramidStairsTerrainCfg(
        proportion=0.12, step_height_range=(0.03, 0.14), step_width=0.25, platform_width=3.0,
    ),
}
STAIR_COLUMNS = tuple(i for i, k in enumerate(_TERRAIN_SUBS) if k.startswith("stairs"))


def _m(func, skill: int, **params) -> dict:
    """Params for a skill-masked term."""
    return {"func": func, "skill": skill, "recovery_fraction": RECOVERY_FRACTION, **params}


def _rewards() -> dict[str, RewardTermCfg]:
    R = RewardTermCfg
    L, Rc = mj.LOCOMOTION, mj.RECOVERY
    return {
        # ---- Table I, locomotion (tasks i/ii) ----
        "track_lin_vel_xy": R(func=mj.masked, weight=2.0, params=_m(
            mj.track_lin_vel_xy_exp, L, command_name="twist", k=0.25, std_min=0.5, std_max=1.5)),
        "track_ang_vel_z": R(func=mj.masked, weight=1.5, params=_m(
            mj.track_ang_vel_z_exp, L, command_name="twist", std=0.5)),
        "yaw_rate_error": R(func=mj.masked, weight=-1.0, params=_m(
            mj.ang_vel_z_error_l1, L, command_name="twist")),
        "lateral_vel_error": R(func=mj.masked, weight=-0.5, params=_m(
            mj.lin_vel_y_error_l1, L, command_name="twist")),
        # ---- speed + drift ----
        "forward_progress": R(func=mj.masked, weight=1.0, params=_m(
            mj.forward_progress, L, command_name="twist")),
        "track_lin_vel_y": R(func=mj.masked, weight=0.5, params=_m(
            mj.track_lin_vel_y_exp, L, command_name="twist", std=0.3)),
        "heading_drift": R(func=mj.masked, weight=-2.0, params=_m(
            mj.heading_drift_l2, L, command_name="twist")),
        # ---- past the 3.44 m/s rolling limit: leg-assisted "skating" stroke ----
        "excess_speed": R(func=mj.masked, weight=1.5, params=_m(
            mj.excess_speed, L, command_name="twist", v_roll=3.0)),
        "stance_sweep": R(func=mj.masked, weight=1.5, params=_m(
            mj.stance_sweep_propulsion, L, sensor_name="wheels_ground_contact",
            command_name="twist", asset_cfg=SceneEntityCfg("robot", site_names=AXLE_SITES),
            speed_gate=3.2, min_speed=2.0, swing_weight=1.0)),
        "stride_air_time": R(func=mj.masked, weight=0.5, params=_m(
            mj.stride_air_time_high_speed, L, sensor_name="wheels_ground_contact",
            command_name="twist", speed_gate=3.2, target_air_time=0.08)),
        "wheel_air_low_speed": R(func=mj.masked, weight=-0.5, params=_m(
            mj.wheel_air_low_speed, L, sensor_name="wheels_ground_contact",
            command_name="twist", speed_gate=3.0, smooth_sensor="terrain_scan")),
        # ---- posture / stability (locomotion) ----
        # bounce / pitch-roll rate: a stroke gait needs some, so x0.25 above 3.2 m/s
        "lin_vel_z": R(func=mj.masked, weight=-2.0, params=_m(
            mj.relax_at_speed, L, inner=gpr.lin_vel_z_l2, command_name="twist", factor=0.25)),
        "ang_vel_xy": R(func=mj.masked, weight=-0.05, params=_m(
            mj.relax_at_speed, L, inner=gpr.ang_vel_xy_l2, command_name="twist", factor=0.25)),
        "orientation": R(func=mj.masked, weight=-2.0, params=_m(mj.orientation_l2, L)),
        "base_height": R(func=mj.masked, weight=-5.0, params=_m(
            xr.base_height_command, L, command_name="base_pose", height_sensor_name=None)),
        "zero_command_stance": R(func=mj.masked, weight=-1.0, params=_m(
            mj.zero_command_stance_l2, L, command_name="twist")),
        "lr_symmetry": R(func=mj.masked, weight=-1.0, params=_m(
            mj.left_right_symmetry_l2, L, command_name="twist")),
        "rolling_stance": R(func=mj.masked, weight=-0.5, params=_m(
            mj.rolling_stance_l2, L, command_name="twist", speed_gate=3.0,
            step_free=True, smooth_sensor="terrain_scan")),
        # ---- low-speed stepping: steps / curbs, a stall, lateral commands ----
        "low_speed_step": R(func=mj.masked, weight=1.0, params=_m(
            mj.low_speed_step, L, sensor_name="wheels_ground_contact",
            command_name="twist", speed_gate=3.0, smooth_sensor="terrain_scan")),
        # ---- hold the commanded line (PID state; see MujicaVelocityCommand) ----
        "cross_track": R(func=mj.masked, weight=-0.5, params=_m(
            mj.cross_track_l1, L, command_name="twist")),
        "joint_deviation_hip": R(func=mj.masked, weight=-0.1, params=_m(
            gpr.joint_deviation_l1, L, asset_cfg=SceneEntityCfg("robot", joint_names=(".*_hip_joint",)))),
        # ---- Table I, recovery (task iii) ----
        "gravity_alignment": R(func=mj.masked, weight=1.5, params=_m(mj.gravity_alignment_exp, Rc, std=0.5)),
        "stand_pose": R(func=mj.masked, weight=1.5, params=_m(mj.stand_pose_exp, Rc, std=0.6, upright_angle=0.5)),
        # ---- shared regularization ----
        "joint_torques": R(func=gpr.joint_torques_l2, weight=-2.0e-5, params={"asset_cfg": _LEGS}),
        "power": R(func=mj.mechanical_power, weight=-1.0e-4, params={}),
        "action_rate": R(func=xr.action_rate_l2_term, weight=-0.01, params={"action_term_names": POS_ACTION_TERMS}),
        "smoothness": R(func=xr.smoothness_term, weight=-0.005, params={"action_term_names": POS_ACTION_TERMS}),
        "wheel_action_rate": R(func=xr.action_rate_l2_term, weight=-0.001, params={"action_term_names": VEL_ACTION_TERMS}),
        "self_collision": R(func=mj.cost_self_collision, weight=-2.0, params={"sensor_name": "self_collision"}),
        "termination": R(func=mj.is_terminated_not_timeout, weight=-20.0, params={}),
    }


def _costs() -> dict[str, MetricsTermCfg]:
    M = MetricsTermCfg
    L = mj.LOCOMOTION
    return {
        "cost_dc_motor": M(func=mj.cost_dc_motor, per_substep=True, params={}),
        "cost_body_collision": M(func=mj.masked, params=_m(
            mj.cost_body_contact, L, sensor_name="body_terrain_contact")),
        "cost_self_collision": M(func=mj.cost_self_collision, params={"sensor_name": "self_collision"}),
        "cost_tilt": M(func=mj.masked, params=_m(mj.cost_tilt, L, max_tilt_deg=40.0)),
        "cost_joint_limits": M(func=mj.cost_joint_limits, params={}),
    }


def dhav1w_mujica_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    rec_frac = 0.0 if play else RECOVERY_FRACTION
    cfg.episode_length_s = EPISODE_LENGTH_S if not play else cfg.episode_length_s

    # ---- robot: simulate self-collisions like the evaluator does ----
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(SELF_COLLISION,))

    # ---- sensors ----
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="body_terrain_contact",
            primary=ContactMatch(mode="body", pattern=CONTACT_BODIES, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=cfg.decimation,
        ),
    )

    # ---- commands ----
    old = cfg.commands["twist"]
    twist = mj.MujicaVelocityCommandCfg(**{f.name: getattr(old, f.name) for f in dataclasses.fields(old)})
    twist.recovery_fraction = rec_frac
    twist.slow_terrain_columns = STAIR_COLUMNS
    twist.slow_terrain_max_vx = 2.0
    twist.heading_command = False
    twist.rel_heading_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.resampling_time_range = (10.0, 10.0)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.5, 1.5)
    twist.ranges.heading = None
    if not play:
        twist.ranges.lin_vel_x = (-SPEED_CAP_START, SPEED_CAP_START)
        twist.rel_standing_envs = 0.10
        twist.rel_atcap_envs = 0.30
        twist.atcap_band_frac = 0.10
        twist.rel_probe_envs = 0.10
        twist.probe_gain = 1.25
        twist.probe_abs = 1.0
        twist.rel_lowspeed_envs = 0.10
    cfg.commands["twist"] = twist
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    if not play:
        pose.rel_default_envs = 0.7  # the evaluator drives the nominal pose

    # ---- observations ----
    obs = cfg.observations
    obs["skill"] = ObservationGroupCfg(
        terms={"skill": ObservationTermCfg(func=mj.skill_one_hot, params={"recovery_fraction": rec_frac})},
        concatenate_terms=True,
        enable_corruption=False,
    )
    critic = obs["critic"].terms
    critic["contacts"] = ObservationTermCfg(func=mj.contact_labels, params={"sensor_name": "body_terrain_contact"})
    critic["wheel_clearance"] = ObservationTermCfg(func=mj.wheel_clearance, params={"sensor_name": "foot_terrain_patch"})
    critic["payload"] = ObservationTermCfg(func=xo.payload_system_privileged, params={})
    critic["wheel_friction"] = ObservationTermCfg(
        func=mj.wheel_friction, params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)})
    critic["motor_gains"] = ObservationTermCfg(func=mj.motor_gain_scale, params={})
    obs["estimator"] = ObservationGroupCfg(
        terms={
            "est_lin_vel": ObservationTermCfg(func=mj.base_lin_vel_b, params={}),
            "est_contact": ObservationTermCfg(func=mj.contact_labels, params={"sensor_name": "body_terrain_contact"}),
            "est_clearance": ObservationTermCfg(func=mj.wheel_clearance, params={"sensor_name": "foot_terrain_patch"}),
            "est_reference": ObservationTermCfg(func=mj.reference_obs, params={}),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    for group in ("critic", "estimator", "skill"):
        for term in obs[group].terms.values():
            term.clip = (-100.0, 100.0)
    # Privileged terms: a rare non-finite value (ray grazing a stair edge) must not
    # abort training; it is zeroed and logged (mj.finite_obs).
    for group in ("critic", "estimator"):
        for name, term in obs[group].terms.items():
            term.params = {"func": term.func, "term_name": f"{group}/{name}", **term.params}
            term.func = mj.finite_obs

    # ---- rewards & costs ----
    cfg.rewards = _rewards()
    cfg.metrics = {**(cfg.metrics or {}), **_costs()}

    # ---- terminations ----
    term = cfg.terminations
    base_contact = term.pop("base_contact")
    term["base_contact"] = TerminationTermCfg(func=mj.masked, params=_m(base_contact.func, mj.LOCOMOTION, **base_contact.params))
    term["fell_over"] = TerminationTermCfg(func=mj.masked, params=_m(
        envs_mdp.bad_orientation, mj.LOCOMOTION, limit_angle=math.radians(LOCO_TILT_TERMINATION_DEG)))
    if rec_frac > 0.0:
        term["recovery_time_out"] = TerminationTermCfg(
            func=mj.skill_time_out, time_out=True, params={"recovery_fraction": rec_frac, "recovery_duration_s": 6.0})
    if not play:
        # A fast robot can outrun the grid (7 m/s x 20 s = 140 m); leaving it is a
        # truncation, not a failure, or the termination penalty would punish speed.
        term["out_of_terrain_bounds"] = TerminationTermCfg(
            func=mjlab_mdp.out_of_terrain_bounds, time_out=True, params={"margin": 2.0})
    if "bad_root_state" in term:
        term["bad_root_state"].params = {**term["bad_root_state"].params, "max_ang_vel": 30.0}

    # ---- events: Table II + challenge envelope ----
    ev = cfg.events
    if "foot_friction" in ev:
        ev["foot_friction"].params["ranges"] = (0.4, 1.25)
        wheels = SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)
        ev["wheel_torsional_friction"] = EventTermCfg(
            func=envs_mdp.dr.geom_friction, mode="startup",
            params={"asset_cfg": wheels, "ranges": (0.005, 0.04), "operation": "abs", "axes": [1], "shared_random": True})
        ev["wheel_rolling_friction"] = EventTermCfg(
            func=envs_mdp.dr.geom_friction, mode="startup",
            params={"asset_cfg": wheels, "ranges": (0.002, 0.02), "operation": "abs", "axes": [2], "shared_random": True})
    if "base_inertia" in ev:  # payload up to +10 kg, COM shift
        ev["base_inertia"].params = {**ev["base_inertia"].params,
                                     "t1_range": (-0.05, 0.05), "t2_range": (-0.05, 0.05), "t3_range": (-0.03, 0.12)}
    if "push_robot" in ev:
        ev["push_robot"].interval_range_s = (6.0, 10.0)
        ev["push_robot"].params["velocity_range"] = {
            "x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-0.3, 0.3),
            "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.8, 0.8),
        }
    if not play:
        ev["base_shove"] = EventTermCfg(  # the 250 N x 0.1 s lateral push of the test
            func=xdr.foot_impulse,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "max_force_n": 250.0,
                "duration_s": (0.08, 0.12),
                "cooldown_s": (3.0, 8.0),
            },
        )
        ev["motor_gains"] = EventTermCfg(func=mj.randomize_motor_gains, mode="reset",
                                         params={"kp_range": (0.8, 1.2), "kd_range": (0.8, 1.2)})
        if rec_frac > 0.0:
            ev["recovery_spawn"] = EventTermCfg(func=mj.reset_recovery_state, mode="reset",
                                                params={"recovery_fraction": rec_frac})

    # ---- terrain ----
    gen = cfg.scene.terrain.terrain_generator
    if gen is not None:
        gen = copy.deepcopy(gen)
        gen.sub_terrains = copy.deepcopy(_TERRAIN_SUBS)
        cfg.scene.terrain.terrain_generator = gen

    # ---- curriculum ----
    if not play:
        cfg.curriculum["speed_levels"] = CurriculumTermCfg(
            func=mj.speed_cap_from_tracking,
            params={"command_name": "twist", "x_start": SPEED_CAP_START, "x_max": SPEED_CAP_MAX},
        )
    else:
        twist.ranges.lin_vel_x = (0.0, SPEED_CAP_MAX)
    return cfg


def dhav1w_mujica_selector_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Training S2: same world and fallen starts, ONE unified reward for every env
    (upright-gated velocity tracking). The selector must discover when to recover."""
    cfg = dhav1w_mujica_env_cfg(play=play)
    R = RewardTermCfg
    cfg.rewards = {
        "track_lin_vel_xy": R(func=mj.upright_gated, weight=2.0, params={
            "func": mj.track_lin_vel_xy_exp, "command_name": "twist", "k": 0.25, "std_min": 0.25, "std_max": 1.5}),
        "track_ang_vel_z": R(func=mj.upright_gated, weight=1.0, params={
            "func": mj.track_ang_vel_z_exp, "command_name": "twist", "std": 0.3}),
        "termination": R(func=mj.is_terminated_not_timeout, weight=-20.0, params={}),
    }
    cfg.curriculum.pop("speed_levels", None)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-1.5, 3.0)
    return cfg
