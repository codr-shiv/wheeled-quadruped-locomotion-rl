"""Environment config for the DHAV-1W one-shot task: the single place the env is built.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-OneShot`` (the starter's
``...-Phase1`` id points to the same builder). ``dhav1w_env_cfg()`` starts from mjlab's
``make_velocity_env_cfg()`` and sets every part of the task once: robot, sensors, terrain,
actions, observations, commands, events, terminations, curricula and simulation settings.
Rewards come from ``reward_weights.py``. The plan behind it: ``docs/ONE_SHOT_PLAN.md``.

Purpose at every step: maximum forward speed, no falls, minimum cost of transport.

**Actions (16)**: eight per-leg terms, a position term (hip, thigh, calf) and a velocity term
(wheel) per leg in leg order FL, FR, RL, RR: the interleaved hardware order. Hip targets are
clipped to +-0.419 rad (half the joint limit, the professor's rule); wheel targets to the
no-load speed. ``rl_cfg._assert_dhav1w_deploy_contract`` checks the order at startup.

**Actor observation (60 per frame x 50 frames = 3000)**, term-major, oldest frame first:
command 3, base_ang_vel 3, projected_gravity 3, joint_pos 16, joint_vel 16, last action 16,
pose_commands 3. The 60-d frame is the deploy contract; the history length is ours (README
section 8). The four wheel slots of joint_pos carry the heading error (learned heading hold;
``final.pt`` computes the same from its own inputs). The CG actor (``rl/cg_model.py``) reads
the 50 frames through a physics wrapper and the P2 predictor and runs its LSTM on the newest 6.

**Critic observation** (training only): the actor's newest frame noise-free, true velocity,
height scan, wheel air time / contact / forces, foot terrain history, payload descriptor 8,
wheel friction 1, CG extras 23 (``cg_privileged``), hard-limit extras 10 (``stability_privileged``).

**Predictor targets** (training only): ``est_target`` (P1: velocity, payload, contact, friction)
and ``cg_target`` (P2: ``cg_label``, 24).
"""

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from xterra_loco.mjlab.assets.dhav1w import (
    DHAV1W_ACTION_SCALE,
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_VEL_LIMIT,
    get_dhav1w_robot_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
    upgrade_twist_command_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    BandCalibCfg,
    OneShotStageCfg,
    cg_band_calibration,
    one_shot_curriculum,
    one_shot_monitor,
)
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import TwoFoldVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import TwoFoldCurriculumCfg, terrain_levels_tracking
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg, KerbRingsTerrainCfg

# --------------------------------------------------------------------------- #
# Names                                                                         #
# --------------------------------------------------------------------------- #
LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_JOINT_NAMES = (".*_wheel_joint",)
LEG_ORDER = ("FL", "FR", "RL", "RR")
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)  # non-spinning wheel-centre frames
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
# Every collision geom that is not a wheel: touching the ground with any of them is a fall (R7).
NON_WHEEL_GEOMS = (r"trunk.*_collision", r".*_hip_collision", r".*_thigh_collision[0-9]", r".*_calf_collision[0-9]")
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEG_ORDER)
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEG_ORDER)

# --------------------------------------------------------------------------- #
# Tunables                                                                      #
# --------------------------------------------------------------------------- #
ACTOR_HISTORY_LEN = 50  # 1 s, about 3 strides: an off-centre payload shows over whole strides
LSTM_FRAMES = 6
EPISODE_LENGTH_S = 14.0  # two 7 s command segments
STANCE_HEIGHT_M = 0.44049  # base height of the default stance, all wheels grounded
# Hip action clip: theta/2 = half the +-0.8378 rad joint range = 0.419 rad (24 deg). The hip rule (user,
# 2026-11-24) never allows more, needed or not: ``hip_limit`` charges |q| > 0.419 rad at all times (the
# hips get there only if a push or the ground forces them).
HIP_CLIP_RAD = 0.419

# Payload: added on top of the trunk, re-drawn for the whole fleet every 4-6 s. alpha is
# pseudo_inertia's log-mass parameter, mass = e^(2 alpha) x the base body mass (8.079 kg in
# dhav1w.xml; the gallop branch used 7.312 kg, so its "12 kg" was really ~13.3 kg).
TRUNK_KG = 8.079
PAYLOAD_KG = (0.0, 12.0)  # PS: >= 10 kg; 12 kg = margin
PAYLOAD_ZERO_FRAC = 0.30  # unloaded top speed stays practised
PAYLOAD_RESAMPLE_S = (4.0, 6.0)
# Crouch command (base_pose height deviation): -0.15 m keeps the CG well above h0/2 (R3).
POSE_HEIGHT_RANGE = (-0.15, 0.05)


def payload_alpha(kg: float) -> float:
    return 0.5 * math.log((TRUNK_KG + kg) / TRUNK_KG)


# Two-fold command curriculum (Folds 1-3), the gallop_experiment values except where noted.
TWOFOLD = TwoFoldCurriculumCfg(
    x_limit=10.0, x_reverse_limit=2.0,
    y_limit=2.0,  # user 2026-11-23: v_y capped at 2 m/s
    yaw_limit=2.0,  # user 2026-11-23: yaw rate capped at 2 rad/s
    x_start=1.0, y_start=0.3, yaw_start=0.3,  # v2: small first turns and sideways steps, trained from S1 x_step=0.2, y_step=0.1, yaw_step=0.1,
    x_up_rel=0.20, max_fall_frac_fast=0.08, yaw_up_rel=0.25,  # 0.40 -> 0.25 (8,500: cap ran 0.3 -> 2.0, spot turns 1.0 -> 0.5)
    gate_max_terrain_row=10, gate_exclude_terrains=("drop", "obstacles", "kerbs"), gate_track_terrains=("flat",),
    skate_frac=0.10, skate_vx_range=(4.5, 6.5), turn_frac=0.20,  # 2026-11-24 turning fix (was 0.10)
    kerb_vx_max=2.5,  # 7,600: kerb tiles run at <= 2.5 m/s so the kerb rows can climb to 10 cm
    fullstick_frac=0.10, fullstick_margin=3.0,
    yaw_cap_fixed=True, speed_turn_frac=0.15, speed_turn_wz=(0.3, 0.8),  # user 2026-11-26: turning fix A + B
    yaw_lat_accel=3.0,  # 4.0 -> 3.0 (8,500): fast lanes asked turns they could not follow, which zeroed the yaw-gated speed rewards
    rho_step=0.025, rho_healthy_fall_frac=0.12, rho_retreat_fall_frac=0.25, rho_first=True, rho_max=0.85,  # 2026-11-25 user: hold rho at 0.85 until CG and falls recover
   
    rho_full_before_cap_x=2.0, rho_unlock_at=0.8, lock_max_decisions=60,
    # rho 0 -> 1: COM shift, push force, wheel friction (beyond the PS: COM +-10 cm, +18 cm, 300 N)
    com_xy_range=(0.025, 0.10), com_z_max_range=(0.10, 0.18),
    push_force_lo_range=(50.0, 150.0), push_force_hi_range=(120.0, 300.0),
    friction_lo_range=(0.3, 0.15), friction_hi_range=(1.2, 1.25),
    episode_length_s=EPISODE_LENGTH_S, resampling_s=7.0, terrain_border_m=150.0, track_std_k=0.25,
)
STAGES = OneShotStageCfg()

# --------------------------------------------------------------------------- #
# Terrain (no stairs anywhere: user 2026-11-23)                                 #
# --------------------------------------------------------------------------- #
# 24 m tiles, 20 rows of difficulty; horizontal_scale 0.2 is the measured MJ_MAXCONPAIR bound.
TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(24.0, 24.0),
    border_width=TWOFOLD.terrain_border_m,  # 10 m/s x 14 s
    num_rows=20,
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.20),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.005, 0.10), noise_step=0.005, downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.075, slope_range=(0.0, math.tan(math.radians(20.0))), platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.075, slope_range=(0.0, math.tan(math.radians(20.0))), platform_width=3.0, inverted=True,
            horizontal_scale=0.2,
        ),
        # PS: obstacles up to ~10 cm; 4-14 cm for margin.
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.15, obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=(0.04, 0.14), num_obstacles=150, platform_width=2.0, horizontal_scale=0.2,
        ),
        # v2: kerb rings around the spawn (every heading meets one), 7 cm at row 0 -> 10 cm at row 10 ->
        # 13 cm at row 19: stepping over kerbs practised from the first stage (v1 fell at every 10 cm kerb).
        "kerbs": KerbRingsTerrainCfg(proportion=0.25,  # 0.15 -> 0.25 at 4,800 (flat 0.25 -> 0.20, rough 0.20 -> 0.15)
                                     min_height=0.07, max_height=0.13),
        # Kerb-like step-downs only (user 2026-11-23: keep small drops, 5-10 cm).
        "drop": HfDropPlatformTerrainCfg(
            proportion=0.10, drop_height=0.10, min_drop=0.05, platform_size=3.0, horizontal_scale=0.2,
        ),
    },
)


EVAL_WHEEL_SOLIMP = (0.9, 0.95, 0.001)  # MuJoCo default = the evaluation model (dhav1w.xml sets none)


def dhav1w_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the training env (``play=False``) or the viewer/eval env (``play=True``)."""
    cfg = make_velocity_env_cfg()
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ---- simulation ----
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.mujoco.impratio = 10
    cfg.sim.mujoco.cone = "elliptic"

    # ---- robot (actuator delay 1-4 physics steps in training) ----
    cfg.scene.entities = {"robot": get_dhav1w_robot_cfg(delayed=not play)}
    # Wheel contact stiffness as in the organisers' evaluation model (user OK 2026-11-25, 8,5xx): dhav1w.xml sets no
    # solimp, so MuJoCo's default (0.9, 0.95, 0.001) applies there and in our goal checks; the starter's 0.023 m
    # width made every kerb hit a cushioned bump in training. Ported from constrained_test (EVAL_WHEEL_SOLIMP).
    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(
        dataclasses.replace(c, solimp={**(c.solimp or {}), r"^[FR][LR]_wheel_collision$": EVAL_WHEEL_SOLIMP})
        if isinstance(c.solimp, dict) else c for c in robot.collisions)
    cfg.viewer.body_name = "base"
    cfg.viewer.distance = 2.0
    cfg.viewer.elevation = -10.0

    # ---- terrain ----
    terrain = copy.deepcopy(TERRAIN_CFG)
    if play:
        terrain.num_rows, terrain.num_cols, terrain.border_width = 5, 5, 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = terrain.num_rows - 1 if play else 0

    # ---- sensors ----
    terrain_scan = next(s for s in cfg.scene.sensors or () if s.name == "terrain_scan")
    assert isinstance(terrain_scan, RayCastSensorCfg) and isinstance(terrain_scan.frame, ObjRef)
    terrain_scan.frame.name = "base"
    terrain_scan.debug_vis = False
    patch = lambda size, res: xo.ElevatedPatternCfg(  # noqa: E731
        inner=GridPatternCfg(size=(size, size), resolution=res), origin_height=2.0)
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="wheels_ground_contact",
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True,
            history_length=4,  # per physics substep (= decimation): soft_landing reads the peak
        ),
        # Edge-strike detector (ported from constrained_test run B, 2026-11-25): each wheel's strongest terrain
        # contact with its normal; a kerb face pushes along a normal tilted > 45 deg from vertical. Rewards only.
        ContactSensorCfg(
            name="wheels_edge_contact",
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "normal"), reduce="maxforce", num_slots=1,
        ),
        terrain_scan,
        TerrainHeightSensorCfg(  # 3x3 patch under each wheel: critic terrain memory, swing clearance
            name="foot_terrain_patch",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES),
            pattern=patch(0.2, 0.1), max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw",
            reduction="none",
        ),
        TerrainHeightSensorCfg(  # knee height above the ground under it (R4 + knee clearance)
            name="knee_terrain",
            frame=tuple(ObjRef(type="body", name=f"{leg}_calf_link", entity="robot") for leg in LEG_ORDER),
            pattern=patch(0.1, 0.05), max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw",
            reduction="none",
        ),
        ContactSensorCfg(  # R7: any non-wheel body on the ground
            name="body_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=NON_WHEEL_GEOMS),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
        ),
    )

    # ---- actions: eight per-leg terms in deploy (interleaved) order ----
    cfg.actions = {}
    for leg in LEG_ORDER:
        cfg.actions[f"Pos_{leg}"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"),
            scale=DHAV1W_ACTION_SCALE,
            use_default_offset=True,
            clip={".*_hip_joint": (-HIP_CLIP_RAD, HIP_CLIP_RAD)},
        )
        cfg.actions[f"Vel_{leg}"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=DHAV1W_WHEEL_ACTION_SCALE,
            use_default_offset=True,
            clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)},
        )

    # ---- observations ----
    all_joints = SceneEntityCfg("robot")
    hslot = {"command_name": "twist", "gyro_bias": 0.01, "e_max": 0.5}
    T = ObservationTermCfg
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={
            "command": T(func=mdp.generated_commands, params={"command_name": "twist"}),
            "base_ang_vel": T(func=xo.biased_gyro_shared, params={"sensor_name": "robot/imu_ang_vel", **hslot},
                              scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2)),
            "projected_gravity": T(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
            "joint_pos": T(func=xo.joint_pos_heading_slots,
                           params={"asset_cfg": all_joints, "biased": True, "k_slot": 2.0, **hslot},
                           noise=Unoise(n_min=-0.01, n_max=0.01)),
            "joint_vel": T(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.5, n_max=0.5)),
            "actions": T(func=mdp.last_action),
            "pose_commands": T(func=mdp.generated_commands, params={"command_name": "base_pose"}),
        },
        concatenate_terms=True,
        enable_corruption=not play,
        history_length=ACTOR_HISTORY_LEN,
    )
    friction = T(func=xo.est_wheel_friction,
                 params={"asset_cfg": SceneEntityCfg("robot", geom_names=(".*_wheel_collision",))})
    cfg.observations["critic"] = ObservationGroupCfg(
        terms={
            "command": T(func=mdp.generated_commands, params={"command_name": "twist"}),
            "base_ang_vel": T(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}, scale=0.25),
            "projected_gravity": T(func=mdp.projected_gravity),
            "joint_pos": T(func=xo.joint_pos_heading_slots,
                           params={"asset_cfg": all_joints, "biased": False, "k_slot": 2.0, **hslot}),
            "joint_vel": T(func=mdp.joint_vel_rel, scale=0.05),
            "actions": T(func=mdp.last_action),
            "pose_commands": T(func=mdp.generated_commands, params={"command_name": "base_pose"}),
            "base_lin_vel": T(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}, scale=2.0),
            "height_scan": T(func=envs_mdp.height_scan, params={"sensor_name": "terrain_scan"}),
            "foot_air_time": T(func=mdp.foot_air_time, params={"sensor_name": "wheels_ground_contact"}),
            "foot_contact": T(func=mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}),
            "foot_contact_forces": T(func=mdp.foot_contact_forces, params={"sensor_name": "wheels_ground_contact"}),
            "foot_terrain_history": T(
                func=xo.foot_terrain_height_history,
                params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                        "sensor_name": "foot_terrain_patch", "history_len": 4, "stride": 2},
            ),
            "payload": T(func=xo.payload_system_privileged),
            "friction": copy.deepcopy(friction),
            "cg_privileged": T(func=xo.cg_privileged),
            "stability_privileged": T(func=xo.stability_privileged),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["est_target"] = ObservationGroupCfg(  # P1 labels
        terms={
            "base_lin_vel": T(func=xo.est_body_vel),
            "payload": T(func=xo.payload_system_privileged),
            "foot_contact": T(func=mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}),
            "friction": copy.deepcopy(friction),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["cg_target"] = ObservationGroupCfg(  # P2 labels
        terms={"cg_label": T(func=xo.cg_label, clip=(-1000.0, 1000.0))},
        concatenate_terms=True,
        enable_corruption=False,
    )
    for group in ("actor", "critic", "est_target"):
        for term in cfg.observations[group].terms.values():
            term.clip = (-100.0, 100.0)
    # NaN guard: a non-finite value is zeroed, logged, and its env reset as a time-out.
    wrap_obs_terms(cfg, groups=("actor", "critic", "est_target", "cg_target"))

    # ---- commands ----
    twist = cfg.commands["twist"]
    twist.heading_control_stiffness = 0.5
    upgrade_twist_command_cfg(cfg)
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraVelocityCommandCfg)
    if play:
        cfg.commands["twist"] = old
    else:
        tw = TwoFoldVelocityCommandCfg(**{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
                                       twofold=copy.deepcopy(TWOFOLD))
        tw.resampling_time_range = (TWOFOLD.resampling_s, TWOFOLD.resampling_s)
        tw.ranges.lin_vel_x = (-TWOFOLD.x_start, TWOFOLD.x_start)
        tw.ranges.lin_vel_y = (-TWOFOLD.y_start, TWOFOLD.y_start)
        tw.ranges.ang_vel_z = (-TWOFOLD.yaw_start, TWOFOLD.yaw_start)
        tw.rel_heading_envs = 0.0  # the radio commands a yaw RATE
        tw.rel_world_envs = 0.0
        tw.rel_standing_envs = STAGES.s1_standing_frac  # the stage machine lowers it after S1
        tw.rel_lowspeed_envs = 0.15
        tw.rel_probe_envs = 0.05
        tw.rel_atcap_envs = 0.35
        tw.atcap_band_frac = 0.10
        tw.init_velocity_prob = 0.0  # every episode starts from rest (the dash)
        cfg.commands["twist"] = tw
    pose_cmd = UniformBasePoseCommandCfg(
        resampling_time_range=(10.0, 10.0), debug_vis=False, height_sensor_name=None,
        default_height=STANCE_HEIGHT_M,
    )
    pose_cmd.ranges.height = POSE_HEIGHT_RANGE
    cfg.commands["base_pose"] = pose_cmd

    # ---- events (domain randomisation; the robustness level rho widens them) ----
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_com", None)
    cfg.events["foot_friction"] = EventTermCfg(
        func=xdr.wheel_friction_mixed,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS), "operation": "abs",
                "ranges": (TWOFOLD.friction_lo_range[0], TWOFOLD.friction_hi_range[0]), "shared_random": True,
                "per_wheel_frac": 0.5,
                "high_frac": 0.2, "high_range": (1.0, 1.5)},  # xTerra review: turns tested at high grip
    )
    cfg.events["base_inertia"] = EventTermCfg(
        func=xdr.pseudo_inertia_with_zero_frac,
        mode="interval",
        interval_range_s=PAYLOAD_RESAMPLE_S,
        is_global_time=True,  # the whole fleet re-draws together
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "alpha_range": (payload_alpha(PAYLOAD_KG[0]), payload_alpha(PAYLOAD_KG[1])),
            "t1_range": (-TWOFOLD.com_xy_range[0], TWOFOLD.com_xy_range[0]),
            "t2_range": (-TWOFOLD.com_xy_range[0], TWOFOLD.com_xy_range[0]),
            "t3_range": (-0.03, TWOFOLD.com_z_max_range[0]),
            "zero_frac": PAYLOAD_ZERO_FRAC,
            "fixed_zero": True,
        },
    )
    if not play:
        cfg.events["push_impulse"] = EventTermCfg(  # R6: any direction, any body, at rest and moving
            func=xdr.omni_push_impulse,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=("base", ".*_hip_link", ".*_thigh_link", ".*_calf_link", ".*_wheel")),
                "force_range": (TWOFOLD.push_force_lo_range[0], TWOFOLD.push_force_hi_range[0]),
                "duration_s": (0.08, 0.12),
                "cooldown_s": (2.5, 6.0),
                "base_frac": 0.4,  # 0.6 -> 0.4 (2026-11-25): more pushes on legs and wheels
                "leg_scale": 0.5, "sphere_frac": 0.4, "lateral_frac": 0.4,
                "long_frac": 0.2, "long_duration_s": (0.3, 1.0), "long_scale": 0.35,
                "base_box": ((-0.25, 0.25), (-0.12, 0.12), (-0.06, 0.25)),  # trunk + payload volume
            },
        )

    # ---- rewards ----
    from .reward_weights import build_rewards  # imported here: it imports the names above

    cfg.rewards = build_rewards()

    # ---- terminations (R7) ----
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})
    cfg.terminations.pop("base_contact", None)
    cfg.terminations["illegal_ground_contact"] = TerminationTermCfg(
        func=mdp.illegal_contact, params={"sensor_name": "body_ground_touch", "force_threshold": 1.0})
    cfg.terminations["bad_root_state"] = TerminationTermCfg(
        func=xt.bad_root_state, params={"max_ang_vel": 20.0, "max_lin_vel": 14.0})
    cfg.terminations["nonfinite_obs"] = TerminationTermCfg(func=nonfinite_obs_reset, params={}, time_out=True)

    # ---- curricula: two-fold command curriculum + stages S1-S5, terrain, monitor ----
    if play:
        _apply_play(cfg)
    else:
        cfg.curriculum = {
            "one_shot": CurriculumTermCfg(
                func=one_shot_curriculum,
                params={"command_name": "twist", "friction_phased": True, "cfg": copy.deepcopy(STAGES)}),
            "terrain_levels": CurriculumTermCfg(
                func=terrain_levels_tracking,
                params={"command_name": "twist", "max_row_until_unlock": 5, "max_row": 10}),
            "monitor": CurriculumTermCfg(func=one_shot_monitor, params={"command_name": "twist"}),
            # CG limit curves re-measured from the training rollouts every 250 iterations, written to
            # $XTERRA_CG_BAND (CgPPO copies them into the actor's Layer C band)
            "cg_band": CurriculumTermCfg(func=cg_band_calibration,
                                         params={"command_name": "twist", "cfg": BandCalibCfg()}),
        }
    return cfg


def _apply_play(cfg: ManagerBasedRlEnvCfg) -> None:
    """Viewer/eval variant: fixed 1 m/s forward command, no randomisation, no curricula."""
    cfg.curriculum = {}
    cfg.events.pop("base_inertia", None)
    cfg.events.pop("foot_friction", None)
    cfg.events["randomize_terrain"] = EventTermCfg(func=envs_mdp.randomize_terrain, mode="reset", params={})
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_x = (1.0, 1.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.ranges.heading = None
    twist.heading_command = False
    twist.rel_standing_envs = 0.0
    twist.resampling_time_range = (10.0, 10.0)
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0
