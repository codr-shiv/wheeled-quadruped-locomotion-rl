"""``xTerra-Mjlab-Velocity-Dhav1w-Deploy``: Stage 1 of DEPLOYABILITY_RESEARCH.md.

Goal: pass the organisers' deployability gate (stable posture near stance, hips
at 0, no self-collision, smooth motion, vx/vy/yaw tracking, pushes), driving on
the wheels with the legs held near the calibrated stance, up to the wheel
rolling limit (3.44 m/s). Speed beyond that is Stage 3.

Built on the organisers' ``dhav1w_phase1_env_cfg`` (scene, 16-d interleaved
action, 6 x 60 actor observation, 414-d privileged critic, delayed actuators,
encoder bias), so the deploy contract is untouched. Everything this file
changes is listed below with its source:

Rewards: robot_lab Unitree Go2-W wheeled config (github.com/fan-ziqi/robot_lab,
``config/wheeled/unitree_go2w/rough_env_cfg.py``; same action scales as ours:
hip 0.125, thigh/calf 0.25, wheel 5.0), weights copied as written there, plus:
  * flat_orientation -2.0 (arXiv 2601.10723 Go1-wheeled; PDF: no leaning),
  * base height penalised outside a +-0.05 m deadband (Lee et al. 2405.01792),
    weight -100 (UniLab Go2-W flat, arXiv 2605.30313),
  * 2nd-order action smoothness -0.01 on legs (HIMLoco go1_config),
  * hip deviation -0.1 (organisers' phase1 value; PDF: keep the hip at 0),
  * soft torque limit at 0.75 of the DC-curve torque (legged_gym torque_limits
    form; P3O 2309.15430 75%; PDF: motors derated), weight -5 = robot_lab's
    joint_pos_limits weight for the analogous soft-limit term.
  * contact-force threshold 150 N: robot_lab's 100 N on Go2-W (~15 kg, ~2.7x
    static per-foot load) scaled to our 22.9 kg robot (2.7 x 56 N).
Terminations: time-out, trunk contact (organisers), 70 deg tilt (PS), any
self-contact (PS: no self collisions), divergence guard (organisers).
Commands: start +-1 m/s / +-0.5 m/s / +-1 rad/s, widened by legged_gym's
command curriculum (mean tracking reward > 0.8 x weight) to vx -1.5..3.44,
vy +-1.0, yaw +-1.5 (Lee et al. ranges: vy +-1.2, yaw +-1.5). 15 % standing
envs (Spot/robot_lab zero-command practice). Pose command pinned to nominal.
DR: wheel friction 0.3-1.6 (PDF: yaw is tested at high friction), payload
-1..+12 kg with base COM +-4.5 cm x/y, -3..+10 cm z (= 10 kg at +-7/+14 cm,
PS), 50-300 N x 0.08-0.12 s base pushes every 4-8 s at all speeds (PS 250 N x
0.1 s, trained to 1.2x).
Terrain: flat + random rough up to 0.10 m (PS: up to ~10 cm), no stairs, no
slopes, no drops (not in the PS).
Self-collision physics: the robot's collision geoms get conaffinity 1, as in
the organisers' evaluation MJCF (dhav1w.xml: contype 1 / conaffinity 1). With
the starter's conaffinity 0 the training sim never generates robot-robot
contacts, so legs could pass through each other unseen. No physical constant
changes.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import BoxFlatTerrainCfg, BoxRandomSpreadTerrainCfg, HfRandomUniformTerrainCfg, TerrainGeneratorCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import FULL_COLLISION
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
    upgrade_to_ramp_command_cfg,
)

from .env_cfgs import LEG_JOINT_NAMES, PAYLOAD_ZERO_FRAC, POS_ACTION_TERMS, WHEEL_JOINT_NAMES
from .phase1_env_cfg import dhav1w_phase1_env_cfg

STANCE_HEIGHT_M = 0.44049  # README section 5 / INIT_STATE
WHEEL_ROLL_LIMIT = 3.44    # README section 5: 40 rad/s x 0.086 m

# Payload: trunk 7.312 kg; mass multiple e^(2 alpha). -1 kg -> -0.0735, +12 kg -> 0.4856.
PAYLOAD_ALPHA = (-0.0735, 0.4856)
# 10 kg at +-7 cm moves the (7.3 + 10) kg base COM by 0.07 * 10 / 17.3 = 0.040 m.
PAYLOAD_T_XY = (-0.045, 0.045)
PAYLOAD_T_Z = (-0.03, 0.10)    # 10 kg at +14 cm -> +0.081 m

CMD_START = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}
CMD_MAX = {"lin_vel_x": (-1.5, WHEEL_ROLL_LIMIT), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.5, 1.5)}
# legged_gym widens lin_vel_x by 0.5 m/s per step; y and yaw use half-steps
# (their ranges are half as wide).
CMD_STEP = {"lin_vel_x": 0.5, "lin_vel_y": 0.25, "ang_vel_z": 0.25}

_LEG_BODIES = (r"[FR][LR]_thigh_link", r"[FR][LR]_calf_link", r"[FR][LR]_wheel")
_LEG_GROUND_GEOMS = tuple(f"{l}_{p}_collision{i}" for l in ("FL", "FR", "RL", "RR")
                          for p, n in (("thigh", 2), ("calf", 3)) for i in range(1, n + 1))

_TERRAIN = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=2,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.5),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.5,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
    },
)


def _rewards() -> dict[str, RewardTermCfg]:
    R = RewardTermCfg
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    wheels = SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)
    return {
        # --- task (robot_lab Go2-W) ---
        "track_lin_vel_xy_exp": R(func=gpr.track_lin_vel_xy_exp, weight=3.0,
                                  params={"command_name": "twist", "std": math.sqrt(0.25)}),
        "track_ang_vel_z_exp": R(func=gpr.track_ang_vel_z_exp, weight=1.5,
                                 params={"command_name": "twist", "std": math.sqrt(0.25)}),
        # --- body (robot_lab; flat_orientation 2601.10723; height Lee/UniLab) ---
        "lin_vel_z_l2": R(func=gpr.lin_vel_z_l2, weight=-2.0, params={}),
        "ang_vel_xy_l2": R(func=gpr.ang_vel_xy_l2, weight=-0.05, params={}),
        "flat_orientation_l2": R(func=gpr.flat_orientation_l2, weight=-2.0, params={}),
        "upward": R(func=dt.upward, weight=1.0, params={}),
        "base_height": R(func=dt.base_height_deadband, weight=-100.0,
                         params={"target_height": STANCE_HEIGHT_M, "deadband": 0.05,
                                 "sensor_name": "terrain_scan"}),
        # --- effort / limits (robot_lab; soft torque limit legged_gym/P3O) ---
        "joint_torques_l2": R(func=gpr.joint_torques_l2, weight=-2.5e-5, params={"asset_cfg": legs}),
        "joint_acc_l2": R(func=gpr.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": legs}),
        "joint_acc_wheel_l2": R(func=gpr.joint_acc_l2, weight=-2.5e-9, params={"asset_cfg": wheels}),
        "joint_pos_limits": R(func=gpr.joint_pos_limits, weight=-5.0, params={"asset_cfg": legs}),
        "joint_power": R(func=dt.joint_power_abs, weight=-2e-5, params={"asset_cfg": legs}),
        "soft_torque_limit": R(func=dt.soft_torque_limit, weight=-5.0, params={"frac": 0.75, "asset_cfg": legs}),
        # --- posture (robot_lab; hip: organisers' phase1) ---
        "stand_still": R(func=dt.stand_still_l1, weight=-2.0,
                         params={"command_name": "twist", "command_threshold": 0.1, "asset_cfg": legs}),
        "joint_pos_penalty": R(func=xr.joint_pos_penalty, weight=-1.0,
                               params={"command_name": "twist", "asset_cfg": legs, "stand_still_scale": 5.0,
                                       "velocity_threshold": 0.5, "command_threshold": 0.1}),
        "joint_deviation_hip": R(func=gpr.joint_deviation_l1, weight=-0.1,
                                 params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",))}),
        "joint_mirror": R(func=gpr.joint_mirror, weight=-0.05,
                          params={"asset_cfg": SceneEntityCfg("robot"),
                                  "mirror_joints": [["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                                                    ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"]]}),
        # --- smoothness (robot_lab action rate; HIMLoco 2nd order) ---
        "action_rate_l2": R(func=gpr.action_rate_l2, weight=-0.01, params={}),
        "smoothness_legs": R(func=xr.smoothness_term, weight=-0.01,
                             params={"action_term_names": POS_ACTION_TERMS}),
        # --- contacts (robot_lab) ---
        "undesired_contacts": R(func=gpr.undesired_contacts, weight=-1.0,
                                params={"sensor_name": "leg_ground_touch", "threshold": 1.0}),
        "contact_forces": R(func=dt.wheel_contact_force_excess, weight=-1.5e-4,
                            params={"sensor_name": "wheels_ground_contact", "threshold": 150.0}),
    }


def dhav1w_deploy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_env_cfg(play=play)

    # ---- self-collision physics as in the evaluation MJCF ----
    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(dataclasses.replace(c, conaffinity=1) if c == FULL_COLLISION else c
                             for c in robot.collisions)
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="self_contact",
            primary=ContactMatch(mode="body", pattern=_LEG_BODIES, entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="leg_ground_touch",
            primary=ContactMatch(mode="geom", pattern=_LEG_GROUND_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            history_length=4,
        ),
    )

    # ---- terrain ----
    gen = copy.deepcopy(_TERRAIN)
    if play:
        gen.num_rows, gen.border_width = 5, 10.0
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0

    # ---- rewards, terminations ----
    cfg.rewards = _rewards()
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})
    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=mjlab_mdp.illegal_contact, params={"sensor_name": "self_contact"})
    # NaN guard (run deploy_s1 died at iteration 2830 on a NaN in the critic obs):
    # non-finite obs are zeroed and the env is reset as a time-out, instead of
    # rsl_rl's check_nan ending the whole run. Logged as [NAN-GUARD] lines.
    wrap_obs_terms(cfg)
    cfg.terminations["nonfinite_obs"] = TerminationTermCfg(func=nonfinite_obs_reset, params={}, time_out=True)

    # ---- domain randomisation ----
    if "foot_friction" in cfg.events:  # play mode drops the DR events
        cfg.events["foot_friction"].params["ranges"] = (0.3, 1.6)
    if "base_inertia" in cfg.events:
        bi = cfg.events["base_inertia"]
        assert bi.func is xdr.pseudo_inertia_with_zero_frac
        bi.params = {**bi.params, "alpha_range": PAYLOAD_ALPHA, "t1_range": PAYLOAD_T_XY,
                     "t2_range": PAYLOAD_T_XY, "t3_range": PAYLOAD_T_Z, "zero_frac": PAYLOAD_ZERO_FRAC}
    cfg.events.pop("push_robot", None)
    if not play:
        cfg.events["push_base"] = EventTermCfg(
            func=dt.lateral_push_impulse,
            mode="step",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    "force_range": (50.0, 300.0), "duration_s": (0.08, 0.12),
                    "cooldown_s": (4.0, 8.0), "lateral_frac": 0.7},
        )

    # ---- commands ----
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    for a, v in CMD_START.items():
        setattr(twist.ranges, a, v)
    twist.resampling_time_range = (10.0, 10.0)
    twist.rel_standing_envs = 0.15
    twist.rel_atcap_envs = 0.0
    twist.rel_probe_envs = 0.0
    twist.rel_lowspeed_envs = 0.0
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    pose.default_height = STANCE_HEIGHT_M
    pose.rel_default_envs = 1.0
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)

    # ---- curriculum ----
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(func=mjlab_mdp.terrain_levels_vel, params={"command_name": "twist"}),
        "command_levels": CurriculumTermCfg(
            func=dt.command_levels_tracking,
            params={"command_name": "twist", "lin_term": "track_lin_vel_xy_exp",
                    "ang_term": "track_ang_vel_z_exp", "maxima": CMD_MAX, "steps": CMD_STEP,
                    "threshold": 0.8}),
    }

    if play:
        cfg.curriculum = {}
        twist.ranges.lin_vel_x = (1.0, 1.0)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.ranges.heading = None
        twist.heading_command = False
        twist.rel_standing_envs = 0.0
    return cfg


# --------------------------------------------------------------------------- #
# Stage 2: structured stepping for sideways and turning (DEPLOYABILITY_RESEARCH.md section 7).
# --------------------------------------------------------------------------- #
STEP_GATE = {"vx_max": 1.0, "vy_min": 0.2, "wz_min": 0.3}  # 2601.10723: trot for vy/yaw, drive otherwise
TROT_SWING_S = 0.4 / 1.2                                   # 2601.10723 Table I trot: swing duty 0.4 at 1.2 Hz


def dhav1w_deploy_step_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Step``: Stage 1 plus
    * per-axis tracking exp(-4 e^2): vx 2, vy 2, yaw 3 (arXiv 2601.10723), replacing
      robot_lab's combined xy (3.0) and yaw (1.5) terms;
    * legged_gym feet_air_time (1.0), threshold = the paper's trot swing time 0.33 s,
      paid only for yaw/lateral commands at |vx| < 1 m/s (the paper's trot lanes);
    * robot_lab Go2 feet_air_time_variance (-1.0) on the diagonal pairs.
    """
    cfg = dhav1w_deploy_env_cfg(play=play)
    R = cfg.rewards
    R.pop("track_lin_vel_xy_exp")
    R.pop("track_ang_vel_z_exp")
    std = math.sqrt(0.25)  # exp(-e^2 / 0.25) = exp(-4 e^2)
    R["track_lin_vel_x_exp"] = RewardTermCfg(func=xr.track_lin_vel_x_exp, weight=2.0,
                                             params={"command_name": "twist", "std": std})
    R["track_lin_vel_y_exp"] = RewardTermCfg(func=xr.track_lin_vel_y_exp, weight=2.0,
                                             params={"command_name": "twist", "std": std})
    R["track_ang_vel_z_exp"] = RewardTermCfg(func=gpr.track_ang_vel_z_exp, weight=3.0,
                                             params={"command_name": "twist", "std": std})
    R["feet_air_time_step"] = RewardTermCfg(
        func=dt.feet_air_time_gated, weight=1.0,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                "threshold": TROT_SWING_S, **STEP_GATE})
    R["feet_air_time_variance"] = RewardTermCfg(
        func=gpr.air_time_variance_penalty, weight=-1.0,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist"})
    if "command_levels" in cfg.curriculum:
        cfg.curriculum["command_levels"].params.update(
            {"lin_term": "track_lin_vel_x_exp", "lat_term": "track_lin_vel_y_exp"})
    return cfg


# --------------------------------------------------------------------------- #
# Obstacle stage (DEPLOYABILITY_RESEARCH.md section 10).
# --------------------------------------------------------------------------- #
EVAL_WHEEL_SOLIMP = (0.9, 0.95, 0.001)

_OBSTACLE_TERRAIN = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=3,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.2),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.3, noise_range=(0.005, 0.10), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2),
        # Sharp-edged boxes like Terrain.py's platforms/stones (2.5-10 cm, 0.2-2.8 m), heights
        # x(0.2 + 0.8 difficulty) -> 2.4 cm at row 0 up to 12 cm at the top row (PS: ~10 cm obstacles).
        "boxes": BoxRandomSpreadTerrainCfg(
            proportion=0.5, num_boxes=40, box_width_range=(0.15, 1.5), box_length_range=(0.15, 2.5),
            box_height_range=(0.025, 0.12), box_yaw_range=(0.0, 360.0), platform_width=1.5),
    },
)


def dhav1w_deploy_obstacle_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Obstacle``: Stage 2 plus
    * discrete sharp-edged boxes up to 12 cm under the terrain curriculum (the mechanism
      legged_gym, arXiv 2109.11978, and the ETH wheeled ANYmal, arXiv 2405.01792, use for
      obstacles; neither adds an obstacle-specific reward);
    * self-clearance margin 2 cm, weight -1 (PDF "safe gap"; robot_lab undesired_contacts scale);
    * stepping reward made positive-only (Stage 2 finding: the legged_gym form was net negative).
    """
    cfg = dhav1w_deploy_step_env_cfg(play=play)
    # Wheel contact stiffness as in the organisers' evaluation MJCF (dhav1w.xml, scene_flat.xml:
    # wheel solimp 0.9 0.95 0.001) instead of the starter's training value (0.9 0.95 0.023), so
    # obstacle impacts are as hard in training as in evaluation (user decision 2026-11-24).
    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(
        dataclasses.replace(c, solimp={**(c.solimp or {}), r"^[FR][LR]_wheel_collision$": EVAL_WHEEL_SOLIMP})
        if isinstance(c.solimp, dict) else c for c in robot.collisions)
    gen = copy.deepcopy(_OBSTACLE_TERRAIN)
    if play:
        gen.num_rows, gen.border_width = 5, 10.0
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0
    R = cfg.rewards
    R["feet_air_time_step"] = RewardTermCfg(
        func=dt.feet_air_time_positive_gated, weight=1.0,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                "threshold": TROT_SWING_S, **STEP_GATE})
    R["self_clearance"] = RewardTermCfg(func=dt.self_clearance_margin, weight=-1.0, params={"margin": 0.02})
    # Impact-triggered leg-lift reflex (CTBC 2509.02986: trigger 3 frames, clearance bonus 2.0).
    # Evaluated FIRST so the masked pose penalty sees this step's stumble windows.
    reflex = {"stumble_reflex": RewardTermCfg(
        func=dt.stumble_reflex, weight=2.0,
        params={"sensor_name": "wheels_ground_contact", "force_min": 30.0, "ratio": 2.0,
                "frames": 3, "window_s": 0.3, "h_target": 0.12})}
    jp = R["joint_pos_penalty"]
    R["joint_pos_penalty"] = RewardTermCfg(func=dt.joint_pos_penalty_masked, weight=jp.weight, params=dict(jp.params))
    # One-sided anti-nosedive (wheeled ANYmal 2405.01792 pitch-rate scale -0.4).
    R["nose_down_rate"] = RewardTermCfg(func=dt.nose_down_rate, weight=-0.4, params={})
    cfg.rewards = {**reflex, **R}
    return cfg


# --------------------------------------------------------------------------- #
# Speed stage (DEPLOYABILITY_RESEARCH.md section 11).
# --------------------------------------------------------------------------- #
SPEED_CMD_MAX_X = 5.5


def dhav1w_deploy_speed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed``: the obstacle stage plus
    * forward command range widened to 5.5 m/s by the same curriculum, 20 % at-cap lane;
    * leg-pose penalty scaled 1 -> 0.2 between 3.0 m/s and the 3.44 m/s wheel limit;
    * the professor's CG guard (7 cm circle quadratic -1, offset rate -1 per m/s,
      outside the wheel rectangle -10 per 5 cm)."""
    cfg = dhav1w_deploy_obstacle_env_cfg(play=play)
    if "command_levels" in cfg.curriculum:
        mx = dict(cfg.curriculum["command_levels"].params["maxima"])
        mx["lin_vel_x"] = (mx["lin_vel_x"][0], SPEED_CMD_MAX_X)
        cfg.curriculum["command_levels"].params["maxima"] = mx
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.2
    twist.atcap_band_frac = 0.1
    # 1 s linear-command ramp, 20 % instant-step envs (section 11.6; Hound 2312.17507).
    if not play:
        upgrade_to_ramp_command_cfg(cfg, ramp_time_s=1.0, rel_step_envs=0.2)
    R = cfg.rewards
    jp = R["joint_pos_penalty"]
    R["joint_pos_penalty"] = RewardTermCfg(func=dt.joint_pos_penalty_speed, weight=jp.weight,
                                           params={**jp.params, "v_lo": 3.0, "v_hi": WHEEL_ROLL_LIMIT, "s_min": 0.2})
    R["cg_circle"] = RewardTermCfg(func=dt.cg_guard, weight=-1.0, params={"component": "quad", "r_circle": 0.07})
    R["cg_rate"] = RewardTermCfg(func=dt.cg_guard, weight=-1.0, params={"component": "rate"})
    R["cg_outside"] = RewardTermCfg(func=dt.cg_guard, weight=-10.0, params={"component": "outside", "out_scale": 0.05})
    # High-speed research (section 11.2): speed-scaled forward tracking above the wheel limit
    # (Spot / Hound) and Hound's diagonal-pair gait term (+1.2), gated to vx_cmd > 3.44 m/s.
    tx = R["track_lin_vel_x_exp"]
    R["track_lin_vel_x_exp"] = RewardTermCfg(func=dt.track_lin_vel_x_speed_scaled, weight=tx.weight,
                                             params={**tx.params, "v0": WHEEL_ROLL_LIMIT, "k": 0.5})
    R["diagonal_pair_gait"] = RewardTermCfg(func=dt.diagonal_pair_gait, weight=1.2,
                                            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                                                    "v0": WHEEL_ROLL_LIMIT})
    # Driven-wheel stroke signal (section 11.2), weight ~1/3 of forward tracking (2.0).
    R["stroke_headroom"] = RewardTermCfg(func=dt.stroke_headroom, weight=0.7,
                                         params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                                                 "v_wheel_target": 3.0, "sigma": 0.5, "v0": WHEEL_ROLL_LIMIT})
    if "command_levels" in cfg.curriculum:
        cfg.curriculum["command_levels"].params["fine_steps"] = {"lin_vel_x": (WHEEL_ROLL_LIMIT, 0.25)}
        # Promotion on UNSCALED forward tracking (section 11.3 fix).
        cfg.curriculum["command_levels"].params["lin_unscaled_attr"] = "_xt_trk_x_unscaled"
        # Top-band promotion above the wheel limit (section 11.4).
        cfg.curriculum["command_levels"].params.update(
            {"x_band_from": WHEEL_ROLL_LIMIT, "x_band_rel_err": 0.2, "x_band_min_steps": 500.0})
    return cfg


# --------------------------------------------------------------------------- #
# Speed stage v6 (DEPLOYABILITY_RESEARCH.md section 11.7).
# --------------------------------------------------------------------------- #
# Lateral-acceleration envelope: 0.3 g = the training friction floor (mu 0.3), ~0.6 x the
# static rollover limit with the 10 kg evaluation payload (g t / h = 4.9 m/s^2).
LAT_ACC_MAX = 0.3 * 9.81


def dhav1w_deploy_speed2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed2``: the speed stage plus
    * A: capped linear forward progress (Extreme Parkour 2309.14341 Eq. 2), weight 2.0;
    * B: lateral-acceleration command envelope |wz| <= 0.3 g / |vx| on the training command;
    * C: top-band curriculum statistics pooled over every reset between checks."""
    cfg = dhav1w_deploy_speed_env_cfg(play=play)
    if not play:
        cfg.commands["twist"].lat_acc_max = LAT_ACC_MAX
    cfg.rewards["track_lin_vel_x_progress"] = RewardTermCfg(
        func=dt.track_lin_vel_x_progress, weight=2.0, params={"command_name": "twist", "v_gate": 1.0})
    if "command_levels" in cfg.curriculum:
        cfg.curriculum["command_levels"].params["pool_band"] = True
    return cfg


# --------------------------------------------------------------------------- #
# Speed stage v7 (DEPLOYABILITY_RESEARCH.md section 11.11).
# --------------------------------------------------------------------------- #
SPEED3_CMD_MAX_X = 6.0
TURN_LANE_ENVS = 0.1


def dhav1w_deploy_speed3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed3``: Speed2 plus
    * forward cap 6.0 m/s (same pooled top-band curriculum: a 0.25 m/s step opens only when
      the pooled relative error in the top band is below 0.2);
    * turn-in-place rehearsal lane: 10 % of free envs per resample get vx = vy = 0,
      |wz| in [0.5, yaw cap] (v6 lost the high-friction turn-in-place between 2000 and 4000)."""
    cfg = dhav1w_deploy_speed2_env_cfg(play=play)
    if "command_levels" in cfg.curriculum:
        mx = dict(cfg.curriculum["command_levels"].params["maxima"])
        mx["lin_vel_x"] = (mx["lin_vel_x"][0], SPEED3_CMD_MAX_X)
        cfg.curriculum["command_levels"].params["maxima"] = mx
    if not play:
        cfg.commands["twist"].rel_turn_envs = TURN_LANE_ENVS
    return cfg


# --------------------------------------------------------------------------- #
# Speed stage v8 (DEPLOYABILITY_RESEARCH.md section 11.12).
# --------------------------------------------------------------------------- #
BAND_DEMOTE_ERR = 0.30   # promote < 0.20 (unchanged), hold 0.20-0.30, demote > 0.30
BAND_MIN_WINDOWS = 3     # judge a level on >= 3 pooled windows (~125 iterations), not one
BAND_FLOOR_X = 5.0       # never demote below the team's 5 m/s top-speed floor


def dhav1w_deploy_speed4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed4``: Speed3 plus curriculum hysteresis.
    v7 ratcheted the cap to 6.0 on one lucky window while the band error stayed 0.25-0.33,
    and v7 5000 learned to give up at its own cap (6.0 -> 3.3 m/s; section 11.12a)."""
    cfg = dhav1w_deploy_speed3_env_cfg(play=play)
    if "command_levels" in cfg.curriculum:
        cfg.curriculum["command_levels"].params.update(
            {"x_band_demote_err": BAND_DEMOTE_ERR, "x_band_min_windows": BAND_MIN_WINDOWS,
             "x_band_floor": BAND_FLOOR_X})
    return cfg


# --------------------------------------------------------------------------- #
# Run A: obstacle exposure at speed (DEPLOYABILITY_RESEARCH.md 11.13).
# --------------------------------------------------------------------------- #
FAST_CMD_MAX_X = 5.5                 # = the deployed clamp; fixed, no speed curriculum (11.13c step 3)
WHEEL_MU_RANGE = (0.15, 1.6)         # Terrain.py gamma 1: per-wheel 0.15-1.25, plus the 1.6 yaw test
WHEEL_MU_INTERVAL_S = (2.5, 4.0)     # Terrain.py re-samples every 2.5-4 s
_BOX_COLS = ("boxes_a", "boxes_b", "boxes_c", "boxes_d")

_FAST_OBSTACLE_TERRAIN = TerrainGeneratorCfg(
    seed=42,
    size=(10.0, 10.0),
    border_width=10.0,
    num_rows=10,
    num_cols=6,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.1),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.005, 0.10), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2),
        # Same sharp-edged boxes as the obstacle stage at the same density (40 per 64 m^2 -> 60 per 100 m^2),
        # four columns so ~70 % of the grid is obstacles (curriculum mode: one column per sub-terrain).
        **{k: BoxRandomSpreadTerrainCfg(
            proportion=0.7 / len(_BOX_COLS), num_boxes=60, box_width_range=(0.15, 1.5), box_length_range=(0.15, 2.5),
            box_height_range=(0.025, 0.12), box_yaw_range=(0.0, 360.0), platform_width=1.5) for k in _BOX_COLS},
    },
)


def dhav1w_deploy_obstacle_fast_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-ObstacleFast`` (run A): Speed3 (turn lane, lat-acc envelope,
    progress reward) with
    * 100 x 60 m grid, ~70 % box-obstacle columns, and an off-grid time-out reset, so envs commanded
      >= 4.5 m/s drive on obstacles instead of the flat border (v7: 21 % on obstacles, 49 % on the border);
    * per-wheel friction 0.15-1.6 re-sampled every 2.5-4 s (was once at startup, shared by all wheels);
    * forward command fixed at -1.5..5.5 m/s from the start (= the deployed clamp, no ratchet)."""
    cfg = dhav1w_deploy_speed3_env_cfg(play=play)
    gen = copy.deepcopy(_FAST_OBSTACLE_TERRAIN)
    if play:
        gen.num_rows, gen.border_width = 5, 10.0
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0
    mx = {"lin_vel_x": (-1.5, FAST_CMD_MAX_X), "lin_vel_y": CMD_MAX["lin_vel_y"], "ang_vel_z": CMD_MAX["ang_vel_z"]}
    if "command_levels" in cfg.curriculum:
        cfg.curriculum["command_levels"].params["maxima"] = dict(mx)
    if not play:
        for a, v in mx.items():
            setattr(cfg.commands["twist"].ranges, a, v)
        cfg.terminations["off_grid"] = TerminationTermCfg(func=dt.off_terrain_grid, params={"margin": 0.5}, time_out=True)
        fr = cfg.events.pop("foot_friction")
        cfg.events["wheel_friction"] = EventTermCfg(
            func=fr.func, mode="interval", interval_range_s=WHEEL_MU_INTERVAL_S,
            params={**fr.params, "ranges": WHEEL_MU_RANGE, "shared_random": False})
    return cfg


# --------------------------------------------------------------------------- #
# Run B: legs as an active suspension, ride-quality term (DEPLOYABILITY_RESEARCH.md 11.14).
# --------------------------------------------------------------------------- #
RIDE_DEADBAND = 0.8    # rad/s: impact peaks 1.5-1.65, stroking-gait peaks 0.9-1.2 (measured, 11.14a)
# -2.462 = the value calibrated for the submitted run-B model (v10, iteration 500) in the run-B env with run A's
# best policy (analysis/audit/suspension/calibrate_ride.py: 12 % of the forward reward inside impact windows).
# XT_RIDE_WEIGHT overrides it for a fresh calibration.
RIDE_WEIGHT = float(__import__("os").environ.get("XT_RIDE_WEIGHT", "-2.462"))


def dhav1w_deploy_ride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`` (run B): run A plus the roll/pitch-rate excess penalty.
    Height already has a +-5 cm deadband (the suspension travel); leg-pose penalties are masked in stumble
    windows, so the legs are free to fold; no reward is placed on leg motion itself."""
    cfg = dhav1w_deploy_obstacle_fast_env_cfg(play=play)
    # Edge-strike detector for the gate: strongest wheel contact, its normal in the world frame.
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (ContactSensorCfg(
        name="wheels_edge_contact",
        primary=ContactMatch(mode="geom", pattern=tuple(f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR")), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "normal"), reduce="maxforce", num_slots=1),)
    cfg.rewards["ride_attitude_rate"] = RewardTermCfg(
        func=dt.attitude_rate_excess_gated, weight=RIDE_WEIGHT,
        params={"deadband": RIDE_DEADBAND, "hold_s": 0.6, "sensor_name": "wheels_edge_contact",
                "force_min": 30.0, "tilt_deg": 45.0})
    assert list(cfg.rewards)[0] == "stumble_reflex", "the ride gate reads this step's stumble windows"
    return cfg


# --------------------------------------------------------------------------- #
# Run C: smoothness, low power, steady CG height (DEPLOYABILITY_RESEARCH.md 11.16).
# --------------------------------------------------------------------------- #
_env = __import__("os").environ
# Calibrated in training mode (30 iterations warm-started from B 500, all four at -1; mean of iterations 20-29):
# forward reward F = track_lin_vel_x_exp + progress = 1.198; raw sums 572 / 38083 / 71.5 / 0.00153; weight =
# -share x F / raw with shares 0.05 / 0.02 / 0.04 / 0.04 (RUN_C_D_INSTRUCTIONS.md 1.4). Env vars override.
SMOOTH_RATE_WEIGHT = float(_env.get("XT_SMOOTH_RATE_W", "-1.05e-4"))
SMOOTH_ACC_WEIGHT = float(_env.get("XT_SMOOTH_ACC_W", "-6.3e-7"))
LEG_POWER_WEIGHT = float(_env.get("XT_LEG_POWER_W", "-6.7e-4"))
HEAVE_WEIGHT = float(_env.get("XT_HEAVE_W", "-31.3"))
HEAVE_DEADBAND = 0.15   # m/s: steady-driving bobbing is ~0.5 cm at ~3 Hz (~0.1 m/s)


def dhav1w_deploy_smooth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Smooth`` (run C): run B plus joint-specific target-rate and
    acceleration hinges at the P3O limits, a positive leg-power penalty and heave damping in the impact window."""
    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    R = cfg.rewards
    R["smooth_target_rate"] = RewardTermCfg(func=dt.leg_target_rate_excess, weight=SMOOTH_RATE_WEIGHT,
                                            params={"frac": 0.5, "power": 2.0})
    R["smooth_joint_acc"] = RewardTermCfg(func=dt.leg_joint_acc_excess, weight=SMOOTH_ACC_WEIGHT,
                                          params={"frac": 0.5})
    R["leg_power_pos"] = RewardTermCfg(func=dt.leg_positive_power, weight=LEG_POWER_WEIGHT,
                                       params={"asset_cfg": legs})
    R["ride_heave"] = RewardTermCfg(func=dt.heave_rate_excess_gated, weight=HEAVE_WEIGHT,
                                    params={"sensor_name": "terrain_scan", "deadband": HEAVE_DEADBAND})
    names = list(R)
    assert names[0] == "stumble_reflex" and names.index("ride_heave") > names.index("ride_attitude_rate")
    return cfg


# --------------------------------------------------------------------------- #
# Run C2: run C's style terms only where the style rules apply (DEPLOYABILITY_RESEARCH.md 11.16b).
# --------------------------------------------------------------------------- #
def dhav1w_deploy_smooth2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Smooth2`` (run C2): run C with
    * target-rate, joint-acceleration and positive-power penalties applied only where the organisers' style
      rules apply: |vx cmd| <= WHEEL_ROLL_LIMIT (deploy_audit.py checks smoothness only when the wheels alone can
      do the speed; above it heavy leg use is accepted if it reaches the command) and outside obstacle impacts
      (0.6 s ride gate or stumble window), where a blocked leg must move fast;
    * heave charged only when sinking.
    Measured on run C (headless Terrain.py, 8 seeds x 4 schedules): C 500 15/32 falls vs B 500 2/32, all front
    trips at 1.4-3.5 m/s that start with a 5-8 cm body drop; C 1000 10 kg top speed 3.18 vs 5.12 m/s.
    Weights unchanged from run C, so the pressure inside the style regime is the same."""
    cfg = dhav1w_deploy_smooth_env_cfg(play=play)
    R = cfg.rewards
    for k in ("smooth_target_rate", "smooth_joint_acc", "leg_power_pos"):
        R[k].params["style_vmax"] = WHEEL_ROLL_LIMIT
    R["ride_heave"].params["down_only"] = True
    return cfg


# --------------------------------------------------------------------------- #
# Run G: run B with the deployed slow-down governor in the loop (DEPLOYABILITY_RESEARCH.md 11.17).
# --------------------------------------------------------------------------- #
# v_safe, hold_s, release m/s^2, gyro threshold rad/s. Hold 0.6 = the candidate chosen in the 24-seed governor
# re-tune of B 500 (candidates/b500_gov_hold06: falls 2/72 vs 7/72 with hold 1.0, audit unchanged).
GOV_PARAMS = tuple(float(v) for v in _env.get("XT_GOV", "3.0,0.6,1.5,1.5").split(","))


def dhav1w_deploy_gov_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Gov`` (run G): run B (``dhav1w_deploy_ride_env_cfg``) with the
    actor's command observation passed through the deployed IMU governor (``dt.governed_commands``). Rewards
    and the critic keep the driver's command. Nothing else changes: no reward, weight, terrain or posture edit."""
    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    vs, hs, rt, th = GOV_PARAMS
    old = cfg.observations["actor"].terms["command"]
    cfg.observations["actor"].terms["command"] = dataclasses.replace(
        old, func=dt.governed_commands,
        params={"command_name": "twist", "v_safe": vs, "hold_s": hs, "rate": rt, "thr": th, "noise": 0.2})
    return cfg


# --------------------------------------------------------------------------- #
# Run S: speed above 5.5 m/s on run B's env (DEPLOYABILITY_RESEARCH.md 11.18).
# --------------------------------------------------------------------------- #
SPEED5_CMD_MAX_X = 7.0   # curriculum ceiling, above the 6.5 m/s goal so it is never the binding limit
SPEED5_FLOOR_X = 5.5     # = run B's fixed cap and the deployed clamp: demotion can never go below B


def dhav1w_deploy_speed5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed5`` (run S): run B's env (``dhav1w_deploy_ride_env_cfg``)
    with ONE change: the forward cap is no longer pinned at 5.5 m/s. It starts at 5.5 and moves by 0.25 m/s
    under the Speed4 hysteresis rule (promote when the mean pooled top-band error of the last 3 check windows
    is < 0.20, demote when > 0.30, hold between), floor 5.5, ceiling 7.0.

    Measured before the run (B 500): at 5.5 m/s the calf is at 0.89-0.92 of its no-load speed and torque-
    saturated 16-29 % of the time while the thigh sits at 0.39-0.45 and is never saturated; B's training never
    commanded above 5.5. In this env B tracks the 5.5 cap with top-band error 0.149 and an untrained 6.0 with
    0.208, on box and flat tiles alike, so the rule starts promoting and stops where tracking fails.
    Rewards, weights, terrain, DR, lanes, the lateral-acceleration envelope and PPO settings are run B's."""
    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    cl = cfg.curriculum.get("command_levels")
    if cl is not None:
        mx = dict(cl.params["maxima"])
        mx["lin_vel_x"] = (mx["lin_vel_x"][0], SPEED5_CMD_MAX_X)
        cl.params["maxima"] = mx
        cl.params.update({"x_band_demote_err": BAND_DEMOTE_ERR, "x_band_min_windows": BAND_MIN_WINDOWS,
                          "x_band_floor": SPEED5_FLOOR_X})
    return cfg


# --------------------------------------------------------------------------- #
# Stage 1 of section 12: fit the official XTerra leg curve (Akkaya et al. 2019 ADR on the blend factor).
# --------------------------------------------------------------------------- #
# Algorithm 1 settings: Table 15 of arXiv 1910.07113 (p_b 0.5, m 240); Delta 0.1 on alpha in [0, 1] (the approved
# plan); t_lo / t_hi / track_min are success-rate bounds calibrated on B 500 at the nominal plant (section 12).
HW_ADR_DIMS = {"xt_alpha": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 1.0, "delta": 0.1}}
HW_ADR = {
    "p_b": float(_env.get("XT_ADR_PB", "0.5")),
    "m": int(_env.get("XT_ADR_M", "240")),
    # Phase 0 calibration (2026-11-28, outputs/runc/sanity/sto_a*.json): B 500 with SAMPLED actions (as in training
    # rollouts and ADR evaluation), 1024 envs x 60 s in this env. Tracking minima = the 5th percentile of surviving
    # episodes; with them B 500 succeeds in 0.854 of episodes at alpha 0 and 0.853 at alpha 1.
    # t_hi = 0.95 x 0.854, t_lo = 0.80 x 0.854 (approved plan).
    "t_lo": float(_env.get("XT_ADR_TLO", "0.68")),
    "t_hi": float(_env.get("XT_ADR_THI", "0.81")),
    "track_min": {"x": 0.24, "y": 0.81, "z": 0.66},
}


def dhav1w_deploy_hwcurve_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwCurve`` (section 12, stage 1): run B's env
    (``dhav1w_deploy_ride_env_cfg``) on the official XTerra leg curve.

    * Leg actuators -> ``XtCurveDcMotorActuatorCfg`` (same gains, effort, DC parameters, armature and delays;
      motoring side blended onto the official curve by a per-robot alpha; braking side and wheels unchanged).
    * ADR (Akkaya et al. 2019, ``mdp/adr.py``) on alpha: the range starts at the point 0 (the curve B 500 was
      trained on) and only phi^H widens, by 0.1, when boundary robots succeed; at phi^H = 1 every robot drives the
      official curve.
    * ``soft_torque_limit`` measures available torque on the plant's own curve (``law="plant"``).
    Rewards, weights, terrain, DR, lanes, the 5.5 m/s cap and PPO settings are run B's.
    Play mode: alpha = XT_HW_ALPHA (default 1.0), no ADR."""
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
    from xterra_loco.mjlab.tasks.velocity.mdp import adr

    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    if art == C.DHAV1W_ARTICULATION_DELAYED:
        robot.articulation = C.DHAV1W_ARTICULATION_XT_DELAYED
    elif art == C.DHAV1W_ARTICULATION:
        robot.articulation = C.DHAV1W_ARTICULATION_XT
    else:
        raise RuntimeError("unexpected robot articulation; refusing to guess the actuator swap")
    cfg.rewards["soft_torque_limit"].params["law"] = _env.get("XT_SOFT_LAW", "plant")   # diagnosis E2b: "dc"
    # Fix 2 (handover/AUTONOMOUS_RUN_REPORT.md): 30 % of payload draws are the problem statement's / Terrain.py's
    # heavy corner payload (8-12 kg at +-7 / +-7 cm, 10-16 cm up), which the uniform DR box samples ~1 % of the time.
    # Fix 3 candidate (handover/AUTONOMOUS_RUN_REPORT.md): an explicit cost for falls / self-collisions / trunk
    # contact (``terminated``; time-outs excluded), XT_TERM_PEN reward units per event (dt-scaled weight).
    pen = float(_env.get("XT_TERM_PEN", "0"))
    if pen > 0:
        cfg.rewards["termination_penalty"] = RewardTermCfg(
            func=mjlab_mdp.is_terminated, weight=-pen / (cfg.sim.mujoco.timestep * cfg.decimation))
    corner = float(_env.get("XT_CORNER_LANE", "0.3"))
    if "base_inertia" in cfg.events and corner > 0:
        bi = cfg.events["base_inertia"]
        assert bi.func is xdr.pseudo_inertia_with_zero_frac
        cfg.events["base_inertia"] = dataclasses.replace(
            bi, func=xdr.pseudo_inertia_corner_lane, params={**bi.params, "corner_frac": corner})
    if play:
        a = float(_env.get("XT_HW_ALPHA", "1.0"))
        dims = {"xt_alpha": {"nominal": a, "lim_lo": a, "lim_hi": a, "delta": 0.1}}
        cfg.events["xt_adr_sample"] = EventTermCfg(func=adr.adr_sample, mode="reset", params={"dims": dims, "p_b": 0.0})
        return cfg
    dims = HW_ADR_DIMS
    pin = _env.get("XT_HW_ALPHA_PIN")
    if pin is not None:
        # Fix 1 (handover/AUTONOMOUS_RUN_REPORT.md): after ADR reached alpha = 1 the boundary success fell only with
        # the terrain level, not with alpha, so the remaining run trains on the official curve alone.
        a = float(pin)
        dims = {"xt_alpha": {"nominal": a, "lim_lo": a, "lim_hi": a, "delta": 0.1}}
    cfg.events["xt_adr_sample"] = EventTermCfg(
        func=adr.adr_sample, mode="reset",
        params={"dims": dims, "p_b": HW_ADR["p_b"], "collapse_at_limit": ("xt_alpha",)})
    cfg.curriculum["xt_adr"] = CurriculumTermCfg(
        func=adr.adr_curriculum,
        params={"dims": dims, "m": HW_ADR["m"], "t_lo": HW_ADR["t_lo"], "t_hi": HW_ADR["t_hi"],
                "track_min": HW_ADR["track_min"]})
    return cfg


# --------------------------------------------------------------------------- #
# Stage 2 of section 12: motor / body / sensor DR on the official leg curve (ADR, Akkaya et al. 2019).
# --------------------------------------------------------------------------- #
# Each dimension starts as the point at its nominal (calibrated) value and widens by Delta per ADR step up to its
# limit. Limits: Terrain.py's own DR, extreme mode (xterra_ultimate_test/scripts/_ps_dr.py), plus motor noise
# sized from the scatter of the organisers' torque-sensor sweep around the P50 line (handover/image.png: about
# +-2-3 N.m on 25-38 N.m -> sigma limit 0.08). Wheel torsional / rolling friction: nominal = the evaluation MJCF
# (dhav1w.xml wheel geoms: friction "0.8 0.02 0.01", condim 6), range = Terrain.py extreme.
HWDR_DIMS = {
    "xt_alpha": {"nominal": 1.0, "lim_lo": 1.0, "lim_hi": 1.0, "delta": 0.1},   # the plant: official curve
    "kp_scale": {"nominal": 1.0, "lim_lo": 0.75, "lim_hi": 1.25, "delta": 0.05},
    "kd_scale": {"nominal": 1.0, "lim_lo": 0.75, "lim_hi": 1.25, "delta": 0.05},
    "effort_scale": {"nominal": 1.0, "lim_lo": 0.85, "lim_hi": 1.15, "delta": 0.03},
    "motor_noise": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 0.08, "delta": 0.016},
    "link_mass_scale": {"nominal": 1.0, "lim_lo": 0.92, "lim_hi": 1.08, "delta": 0.016},
    "joint_damping_scale": {"nominal": 1.0, "lim_lo": 0.85, "lim_hi": 1.15, "delta": 0.03},
    "wheel_mu_spin": {"nominal": 0.02, "lim_lo": 0.003, "lim_hi": 0.05, "delta": 0.006},
    "wheel_mu_roll": {"nominal": 0.01, "lim_lo": 0.001, "lim_hi": 0.025, "delta": 0.003},
    "obs_noise_scale": {"nominal": 1.0, "lim_lo": 1.0, "lim_hi": 1.5, "delta": 0.1},
}
# Relative scoring (fix 1): boundary success / reference success on the same terrain level, 10 % reference
# robots at the nominal plant; thresholds = the plan's 0.95 x / 0.80 x nominal.
HWDR_ADR = {
    "p_b": float(_env.get("XT_ADR_PB", "0.5")),
    "m": int(_env.get("XT_ADR_M", "240")),
    "t_lo": float(_env.get("XT_DR_TLO", "0.80")),
    "t_hi": float(_env.get("XT_DR_THI", "0.95")),
    "p_ref": float(_env.get("XT_ADR_PREF", "0.1")),
    "track_min": {"x": 0.24, "y": 0.81, "z": 0.66},
}


def dhav1w_deploy_hwdr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwDR`` (section 12, stage 2): the stage 1 env pinned to the official
    leg curve (alpha = 1) with ADR over motor / body / sensor randomisation (``HWDR_DIMS``). The wheel collision
    geoms get the evaluation MJCF's contact model (condim 6, torsional 0.02, rolling 0.01) so torsional / rolling
    friction exist in training as they do in the evaluation; their values are ADR dimensions. Nominal PD gains,
    effort limits, posture and I/O are unchanged; kp / kd / effort are scaled around them per robot."""
    from xterra_loco.mjlab.tasks.velocity.mdp import adr

    cfg = dhav1w_deploy_hwcurve_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    wheel = r"^[FR][LR]_wheel_collision$"
    new_cols = []
    for c in robot.collisions:
        if isinstance(c.condim, dict) and wheel in c.condim:
            cd = dict(c.condim); cd[wheel] = 6
            fr = dict(c.friction or {}); fr[wheel] = (0.6, 0.02, 0.01)
            c = dataclasses.replace(c, condim=cd, friction=fr)
        new_cols.append(c)
    robot.collisions = tuple(new_cols)
    # obs-noise scale: wrap the noisy actor terms (adds (s - 1) x their own U noise per robot)
    for name, term in cfg.observations["actor"].terms.items():
        nz = getattr(term, "noise", None)
        if nz is not None and hasattr(nz, "n_min"):
            cfg.observations["actor"].terms[name] = dataclasses.replace(
                term, func=adr.obs_noise_scaled(term.func, float(nz.n_min), float(nz.n_max)))
    if play:
        dims = {k: {**v, "lim_lo": v["nominal"], "lim_hi": v["nominal"]} for k, v in HWDR_DIMS.items()}
        cfg.events["xt_adr_sample"] = EventTermCfg(func=adr.adr_sample_dr, mode="reset", params={"dims": dims, "p_b": 0.0})
        return cfg
    cfg.events["xt_adr_sample"] = EventTermCfg(
        func=adr.adr_sample_dr, mode="reset",
        params={"dims": HWDR_DIMS, "p_b": HWDR_ADR["p_b"], "p_ref": HWDR_ADR["p_ref"]})
    cfg.curriculum["xt_adr"] = CurriculumTermCfg(
        func=adr.adr_curriculum,
        params={"dims": HWDR_DIMS, "m": HWDR_ADR["m"], "t_lo": HWDR_ADR["t_lo"], "t_hi": HWDR_ADR["t_hi"],
                "track_min": HWDR_ADR["track_min"], "relative": True})
    return cfg


# --------------------------------------------------------------------------- #
# Stage 3 of section 12: forces in any direction at any point, wheels included (ADR).
# --------------------------------------------------------------------------- #
HWF_FORCE_DIMS = {
    "push_offset": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 1.0, "delta": 0.2},      # fraction of the trunk box
    "push_vertical": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 0.7, "delta": 0.14},   # sin(elevation) bound
    "kick_force": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 100.0, "delta": 20.0},    # N on a thigh/calf/wheel
    "pull_force": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 60.0, "delta": 12.0},     # N sustained on the base
}
STAGE2_RANGES_JSON = _env.get("XT_STAGE2_RANGES", "outputs/runc/stage2_final_ranges.json")


def carried_dims(path: str) -> dict:
    """Stage 2's achieved ADR ranges, frozen ("fixed": sampled, never moved) for the later stages."""
    import json
    rng = json.load(open(path))
    out = {}
    for k, v in HWDR_DIMS.items():
        lo, hi = rng.get(k, [v["nominal"], v["nominal"]])
        out[k] = {**v, "fixed": True, "init_lo": float(lo), "init_hi": float(hi)}
    return out


def dhav1w_deploy_hwforces_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwForces`` (section 12, stage 3): the stage 2 env with stage 2's
    achieved DR ranges frozen, run B's base push replaced by ``forces.omni_forces`` (identical at nominal), and ADR
    over the force dimensions (``HWF_FORCE_DIMS``) with stage 2's relative scoring."""
    import os as _os

    from xterra_loco.mjlab.tasks.velocity.mdp import adr, forces

    cfg = dhav1w_deploy_hwdr_env_cfg(play=play)
    carried = carried_dims(STAGE2_RANGES_JSON) if _os.path.exists(STAGE2_RANGES_JSON) else {
        k: {**v, "fixed": True} for k, v in HWDR_DIMS.items()}
    if play:
        return cfg
    pb = cfg.events.pop("push_base")
    pp = pb.params
    cfg.events["omni_forces"] = EventTermCfg(
        func=forces.omni_forces, mode="step",
        params={"push_force_range": pp["force_range"], "push_duration_s": pp["duration_s"],
                "push_cooldown_s": pp["cooldown_s"], "push_lateral_frac": pp["lateral_frac"]})
    dims = {**carried, **HWF_FORCE_DIMS}
    cfg.events["xt_adr_sample"] = EventTermCfg(
        func=adr.adr_sample_dr, mode="reset", params={"dims": dims, "p_b": HWDR_ADR["p_b"], "p_ref": HWDR_ADR["p_ref"]})
    cfg.curriculum["xt_adr"] = CurriculumTermCfg(
        func=adr.adr_curriculum,
        params={"dims": dims, "m": HWDR_ADR["m"], "t_lo": HWDR_ADR["t_lo"], "t_hi": HWDR_ADR["t_hi"],
                "track_min": HWDR_ADR["track_min"], "relative": True})
    return cfg


# --------------------------------------------------------------------------- #
# Stage 4 of section 12: speed on the official curve, every earlier randomisation kept.
# --------------------------------------------------------------------------- #
STAGE3_RANGES_JSON = _env.get("XT_STAGE3_RANGES", "outputs/runc/stage3_final_ranges.json")


def dhav1w_deploy_hwspeed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwSpeed`` (section 12, stage 4): the stage 3 env with stage 2's DR
    ranges and stage 3's force ranges frozen ("fixed" ADR dims: sampled, never moved), and the forward cap free to
    rise 5.5 -> 7.0 m/s under run S's top-band rule (an ADR-style boundary test: robots commanded in the top band,
    promote 0.25 m/s when the mean band error of 3 windows < 0.20, demote > 0.30, floor 5.5). Yaw range, turn lane
    and lateral-acceleration envelope unchanged."""
    import json
    import os as _os

    from xterra_loco.mjlab.tasks.velocity.mdp import adr

    cfg = dhav1w_deploy_hwforces_env_cfg(play=play)
    cl = cfg.curriculum.get("command_levels")
    if cl is not None:
        mx = dict(cl.params["maxima"])
        mx["lin_vel_x"] = (mx["lin_vel_x"][0], SPEED5_CMD_MAX_X)
        cl.params["maxima"] = mx
        cl.params.update({"x_band_demote_err": BAND_DEMOTE_ERR, "x_band_min_windows": BAND_MIN_WINDOWS,
                          "x_band_floor": SPEED5_FLOOR_X})
        # Fix 5 (handover/AUTONOMOUS_RUN_REPORT.md): the cap is judged on flat / rough tiles only. On box tiles
        # (70 % of the grid) the obstacles, not the cap, limit tracking (nominal-DR band error 0.25 > 0.20).
        cl.params["x_band_terrain"] = tuple(_env.get("XT_BAND_TERRAIN", "flat,random_rough").split(","))
        # Fix 7: a FIXED forward cap (run A / B practice: cap = deployed clamp). Untrained above 5.5 the policies
        # already reach 5.8-6.0 m/s at 6.0-6.5 commands on the official curve, so 6.5 is within reach; the promote
        # rule (top-band error < 0.20 incl. acceleration ramps) kept the cap at 5.5.
        fixed = _env.get("XT_SPEED_FIXED_CAP")
        if fixed:
            fx = float(fixed)
            mx = dict(cl.params["maxima"]); mx["lin_vel_x"] = (mx["lin_vel_x"][0], fx); cl.params["maxima"] = mx
            cl.params["x_band_floor"] = fx
            if not play:
                cfg.commands["twist"].ranges.lin_vel_x = (cfg.commands["twist"].ranges.lin_vel_x[0], fx)
    # Fix 10 (stage 4 diagnosis): gated wide x-tracking kernel, XT_WIDE_KX="std,weight" (phase 1: "2.0,3.0").
    wk = _env.get("XT_WIDE_KX")
    if wk:
        std, w = (float(x) for x in wk.split(","))
        cfg.rewards["track_lin_vel_x_wide"] = RewardTermCfg(
            func=dt.track_lin_vel_x_wide_gated, weight=w, params={"command_name": "twist", "std": std, "v0": 3.44})
    if play:
        return cfg
    dims = dict(cfg.events["xt_adr_sample"].params["dims"])
    if _os.path.exists(STAGE3_RANGES_JSON):
        rng = json.load(open(STAGE3_RANGES_JSON))
        for k, v in HWF_FORCE_DIMS.items():
            lo, hi = rng.get(k, [v["nominal"], v["nominal"]])
            dims[k] = {**v, "fixed": True, "init_lo": float(lo), "init_hi": float(hi)}
    else:
        for k, v in HWF_FORCE_DIMS.items():
            dims[k] = {**v, "fixed": True, "init_lo": v["lim_lo"], "init_hi": v["lim_hi"]}
    # Fix 6: 20 % reference robots with EVERY randomisation at nominal; the cap's top-band statistic is computed on
    # them only (and on flat / rough tiles, fix 5): "can the policy track a higher command under normal conditions".
    pref = float(_env.get("XT_SPEED_PREF", "0.2"))
    cfg.events["xt_adr_sample"].params = {**cfg.events["xt_adr_sample"].params, "dims": dims, "p_b": 0.0,
                                          "p_ref": pref, "ref_all_nominal": True}
    if cl is not None and pref > 0:
        cl.params["x_band_mask_attr"] = "_xt_adr_ref"
    cfg.curriculum.pop("xt_adr", None)   # nothing left for ADR to move; the speed cap is the curriculum
    # Fix 11 (stage 4): minimum front-wheel lateral gap, XT_WHEEL_GAP="d_min,weight" (negative weight added here).
    wg = _env.get("XT_WHEEL_GAP")
    if wg:
        d_min, w = (float(x) for x in wg.split(","))
        cfg.rewards["front_wheel_gap"] = RewardTermCfg(func=dt.front_wheel_gap, weight=-abs(w), params={"d_min": d_min})
    # Stage 5 (actuator latency, user request): XT_ACT_LAG="max_lag,p_low,low_max" in 5 ms physics substeps.
    # Leg delay buffers get capacity 8 (40 ms) and hold_prob 1 (no self-resampling); a reset event fixes each
    # robot's lag per episode: p_low of robots in the base's own 5-20 ms band, the rest U(5 ms .. max_lag x 5 ms).
    al = _env.get("XT_ACT_LAG")
    if al:
        mx, p_low, low_max = al.split(",")
        robot = cfg.scene.entities["robot"]
        acts = []
        for a in robot.articulation.actuators:
            if getattr(a, "delay_max_lag", 0) > 0:
                a = dataclasses.replace(a, delay_min_lag=1, delay_max_lag=8, delay_hold_prob=1.0, delay_update_period=0)
            acts.append(a)
        robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
        cfg.events["actuator_lag"] = EventTermCfg(func=dt.actuator_lag_reset, mode="reset",
                                                  params={"max_lag": int(mx), "p_low": float(p_low), "low_max": int(low_max)})
        cfg.curriculum["actuator_lag"] = CurriculumTermCfg(func=dt.actuator_lag_log, params={})
    if _env.get("XT_TERRAIN_LOG", "0") == "1":   # fix 5 revised: per-terrain tracking in the training log
        cfg.curriculum["terrain_tracking"] = CurriculumTermCfg(func=dt.terrain_tracking_log,
                                                               params={"command_name": "twist"})
    return cfg


# --------------------------------------------------------------------------- #
# Stage 5 of section 12: sensor-to-actuation latency 0-40 ms (ADR on an observation delay), every earlier
# randomisation kept; added 2026-11-28 after the sensitivity sweep (falls 0 % at 20 ms, 8 % at 40 ms, 94 % at 60 ms).
# --------------------------------------------------------------------------- #
STAGE4_RANGES_JSON = _env.get("XT_STAGE4_RANGES", "")
LATENCY_DIM = {"obs_delay_ticks": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 2.0, "delta": 0.5}}
_DELAY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")


def dhav1w_deploy_hwlatency_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwLatency`` (stage 5): the stage 4 env (official curve, stage 2 DR
    frozen, forces nominal, cap curriculum with fixes 5 / 6) plus a per-robot observation delay of 0-2 control
    ticks (0-40 ms) on every sensor term (gyro, gravity, joint position, joint velocity), widened by ADR with
    stage 2's relative scoring. Actions / commands are not delayed (the policy knows its own last action)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import adr

    cfg = dhav1w_deploy_hwspeed_env_cfg(play=play)
    for name in _DELAY_TERMS:
        t = cfg.observations["actor"].terms[name]
        cfg.observations["actor"].terms[name] = dataclasses.replace(t, func=adr.obs_delayed(t.func, name))
    if play:
        return cfg
    ev = cfg.events["xt_adr_sample"]
    dims = {**ev.params["dims"], **LATENCY_DIM}
    cfg.events["xt_adr_sample"].params = {**ev.params, "dims": dims, "p_b": HWDR_ADR["p_b"], "p_ref": 0.2,
                                          "ref_all_nominal": True}
    cfg.curriculum["xt_adr"] = CurriculumTermCfg(
        func=adr.adr_curriculum,
        params={"dims": dims, "m": HWDR_ADR["m"], "t_lo": HWDR_ADR["t_lo"], "t_hi": HWDR_ADR["t_hi"],
                "track_min": HWDR_ADR["track_min"], "relative": True})
    return cfg
