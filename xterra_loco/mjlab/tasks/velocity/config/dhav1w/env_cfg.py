"""Environment config for the DHAV-1W high-speed task: the single place the env is built.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``. ``dhav1w_env_cfg()``
starts from mjlab's ``make_velocity_env_cfg()`` and sets every part of the task once:
robot, sensors, terrain, actions, observations, commands, events, terminations,
curricula and simulation settings. Rewards come from ``reward_weights.py``.

**Actions (16)** are eight per-leg terms, one position and one velocity term per
leg in leg order ``FL -> FR -> RL -> RR``::

    [FL_h, FL_t, FL_c, FL_w,  FR_h, FR_t, FR_c, FR_w,
     RL_h, RL_t, RL_c, RL_w,  RR_h, RR_t, RR_c, RR_w]

the interleaved hip/thigh/calf/wheel hardware order. mjlab concatenates action
terms in registration order and resolves joints in model order, which for this
MJCF is exactly that order; ``rl_cfg._assert_dhav1w_deploy_contract`` checks it at
startup. Leg terms are position targets (scale hip 0.125, thigh/calf 0.25), wheel
terms velocity targets (scale 5.0, clipped to the wheel no-load speed).

**Actor observation (60 per frame x 6 frames = 360)**, term-major, oldest frame
first: command 3, base_ang_vel 3, projected_gravity 3, joint_pos 16 (wheel slots
zeroed: a spinning wheel's angle is meaningless), joint_vel 16, last action 16,
pose_commands 3.

**Critic observation (414, training only)**::

    [  0: 60]  the actor's newest frame, noise-free
    [ 60: 63]  base_lin_vel x 2.0 (true velocity)
    [ 63:250]  height_scan, 187 rays
    [250:270]  wheel air time 4, contact flag 4, contact forces 12
    [270:414]  foot_terrain_history: 3x3 patch per wheel x 4 frames

**Wheel "feet" frames** are the ``*_axle`` sites, anchored in the calf bodies at the
wheel centre: same point as the wheel, but non-spinning, so ``ray_alignment="yaw"``
stays well-defined. Heights read from them carry the 0.086 m wheel radius.
"""

import copy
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
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_terrain_level
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg

# --------------------------------------------------------------------------- #
# Names                                                                         #
# --------------------------------------------------------------------------- #
LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_JOINT_NAMES = (".*_wheel_joint",)
LEG_ORDER = ("FL", "FR", "RL", "RR")
# Non-spinning wheel-axle sites: the frames for all wheel-"foot" sensors.
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
# Action term names, in deploy order.
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEG_ORDER)
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEG_ORDER)

# --------------------------------------------------------------------------- #
# Tunables                                                                      #
# --------------------------------------------------------------------------- #
# Frames of actor history. Changing it changes the actor input width (60 x N).
ACTOR_HISTORY_LEN = 6

EPISODE_LENGTH_S = 14.0
"""14 s: at ~3 m/s^2 the acceleration transient is ~3.3 s, so ~76 % of an episode
is spent at speed, and it covers ~2.3 terrain tiles."""

# Default stance (hip 0.0, thigh 0.65/0.87, calf -1.44/-1.37528, from
# dhav1w_constants.INIT_STATE): base height with all four wheels grounded.
STANCE_HEIGHT_M = 0.44049

# Payload: randomized trunk mass and COM, re-drawn on a global 4-6 s timer.
# alpha is a log-scale mass parameter: mass = e^(2 alpha) x the 7.312 kg trunk.
#   lower  6.312/7.312 -> alpha -0.0735 -> -1 kg
#   upper 17.312/7.312 -> alpha +0.4309 -> +10 kg
PAYLOAD_ALPHA_RANGE = (-0.0735, 0.4309)
PAYLOAD_T_XY_RANGE = (-0.025, 0.025)  # COM shift in body x and y, m
PAYLOAD_T3_RANGE = (-0.03, 0.10)      # COM shift along body +z (payload rides on top), m
# Fraction of envs pinned at nominal mass/COM (no payload) for the whole run.
PAYLOAD_ZERO_FRAC = 0.2
PAYLOAD_RESAMPLE_S = (4.0, 6.0)

# Forward command ceiling, ramped by the fleet's mean terrain level.
SPEED_X_MIN = 0.5
SPEED_X_MAX = 1.0

# --------------------------------------------------------------------------- #
# Terrain                                                                       #
# --------------------------------------------------------------------------- #
_SLOPE_TAN = math.tan(math.radians(25.0))  # 0.46631
_DROP_M = 2.0  # cliff height at difficulty 1.0 (matches the 2 m drop eval scene)

# 24 m tiles: `terrain_levels_vel` promotes on distance > size/2 = 12 m (3 s at
# 4 m/s). Grid is 20 rows x 5 columns (one column per sub-terrain in curriculum
# mode; `num_cols` is then inert). horizontal_scale 0.2 everywhere is the measured
# MJ_MAXCONPAIR overflow bound.
TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(24.0, 24.0),
    border_width=50.0,
    num_rows=20,
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.20),
        # 0.005 m at row 0 up to 0.10 m.
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.30,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        # 25 deg up and down, under the mu = 0.6 rolling limit (31 deg).
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
        # Cliff from 0.2 m (row 0) to 2 m (row 19).
        "drop2m": HfDropPlatformTerrainCfg(
            proportion=0.20,
            drop_height=_DROP_M,
            min_drop=0.2,
            platform_size=3.0,
            horizontal_scale=0.2,
        ),
    },
)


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

    # ---- robot ----
    # Actuator delay randomization (1-4 steps) during training only.
    cfg.scene.entities = {"robot": get_dhav1w_robot_cfg(delayed=not play)}

    cfg.viewer.body_name = "base"
    cfg.viewer.distance = 2.0
    cfg.viewer.elevation = -10.0

    # ---- terrain ----
    terrain = copy.deepcopy(TERRAIN_CFG)
    if play:
        terrain.num_rows = 5
        terrain.num_cols = 5
        terrain.border_width = 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = terrain.num_rows - 1 if play else 0

    # ---- sensors ----
    terrain_scan = next(s for s in cfg.scene.sensors or () if s.name == "terrain_scan")
    assert isinstance(terrain_scan, RayCastSensorCfg)
    assert isinstance(terrain_scan.frame, ObjRef)
    terrain_scan.frame.name = "base"
    terrain_scan.debug_vis = False
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="wheels_ground_contact",
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
            # Stored per physics substep: must equal decimation (4) or the first
            # substep's impact peak is lost (soft_landing reads it).
            history_length=4,
        ),
        terrain_scan,
        TerrainHeightSensorCfg(
            name="foot_terrain_patch",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.2, 0.2), resolution=0.1),
                origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="none",
        ),
        ContactSensorCfg(
            name="trunk_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=("trunk_collision",)),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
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
        )
        cfg.actions[f"Vel_{leg}"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=DHAV1W_WHEEL_ACTION_SCALE,
            use_default_offset=True,
            # Wheel-speed limit as a clamp on the velocity target; written into
            # deploy.yaml so sim2sim and the robot clamp identically.
            clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)},
        )

    # ---- observations ----
    all_joints = SceneEntityCfg("robot")
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "twist"}
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
                noise=Unoise(n_min=-0.2, n_max=0.2),
            ),
            "projected_gravity": ObservationTermCfg(
                func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
            ),
            "joint_pos": ObservationTermCfg(
                func=xo.joint_pos_rel_without_wheel,
                # The actor sees encoder-bias-corrupted positions (encoder_bias
                # event); the critic sees the true ones.
                params={"asset_cfg": all_joints, "biased": True},
                noise=Unoise(n_min=-0.01, n_max=0.01),
            ),
            # +-0.5 noise: a wider +-1.5 band caused a zero-command wheel oscillation.
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.5, n_max=0.5)
            ),
            "actions": ObservationTermCfg(func=mdp.last_action),
            "pose_commands": ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "base_pose"}
            ),
        },
        concatenate_terms=True,
        enable_corruption=not play,
        history_length=ACTOR_HISTORY_LEN,
    )
    # Critic term ORDER is the 414 layout in the module docstring.
    cfg.observations["critic"] = ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "twist"}
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
            ),
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
            "joint_pos": ObservationTermCfg(
                func=xo.joint_pos_rel_without_wheel, params={"asset_cfg": all_joints}
            ),
            "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05),
            "actions": ObservationTermCfg(func=mdp.last_action),
            "pose_commands": ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "base_pose"}
            ),
            "base_lin_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
                scale=2.0,
            ),
            "height_scan": ObservationTermCfg(
                func=envs_mdp.height_scan, params={"sensor_name": "terrain_scan"}
            ),
            "foot_air_time": ObservationTermCfg(
                func=mdp.foot_air_time, params={"sensor_name": "wheels_ground_contact"}
            ),
            "foot_contact": ObservationTermCfg(
                func=mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}
            ),
            "foot_contact_forces": ObservationTermCfg(
                func=mdp.foot_contact_forces,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_terrain_history": ObservationTermCfg(
                func=xo.foot_terrain_height_history,
                params={
                    "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                    "sensor_name": "foot_terrain_patch",
                    "history_len": 4,
                    "stride": 2,
                },
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    # Bound every observation to +-100 so a pathological state (robot off the
    # terrain grid, solver escape) cannot inject an inf that NaNs the PPO update.
    for group in ("actor", "critic"):
        for term in cfg.observations[group].terms.values():
            term.clip = (-100.0, 100.0)

    # ---- commands ----
    twist = cfg.commands["twist"]
    twist.heading_control_stiffness = 0.5
    twist.rel_heading_envs = 0.5
    upgrade_twist_command_cfg(cfg)
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    # lin_vel_x is overwritten every step by the speed curriculum; this is its start.
    twist.ranges.lin_vel_x = (-0.5, 0.5)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    # 7 s = two command segments per 14 s episode.
    twist.resampling_time_range = (7.0, 7.0)
    twist.rel_standing_envs = 0.15
    twist.rel_probe_envs = 0.0
    twist.rel_lowspeed_envs = 0.0
    twist.rel_atcap_envs = 0.25
    twist.atcap_band_frac = 0.10

    pose_cmd = UniformBasePoseCommandCfg(
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
        height_sensor_name=None,
        default_height=STANCE_HEIGHT_M,
    )
    pose_cmd.ranges.height = (-0.30, 0.05)
    cfg.commands["base_pose"] = pose_cmd

    # ---- events (domain randomization) ----
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = WHEEL_GEOMS
    cfg.events["foot_friction"].params["ranges"] = (0.04, 1.5)
    cfg.events["foot_friction"].params["operation"] = "abs"
    # `interval_range_s` is a top-level field; inside params it would be ignored.
    push = cfg.events["push_robot"]
    push.interval_range_s = (1.0, 3.0)
    push.params["velocity_range"] = {
        "y": (-0.6, 0.6),
        "x": (-0.6, 0.6),
        "z": (-0.4, 0.4),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-1.0, 1.0),
    }
    cfg.events.pop("base_com", None)
    cfg.events["base_inertia"] = EventTermCfg(
        func=xdr.pseudo_inertia_with_zero_frac,
        mode="interval",
        interval_range_s=PAYLOAD_RESAMPLE_S,
        # One timer for the whole fleet, so payloads re-draw together.
        is_global_time=True,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "alpha_range": PAYLOAD_ALPHA_RANGE,
            "t1_range": PAYLOAD_T_XY_RANGE,
            "t2_range": PAYLOAD_T_XY_RANGE,
            "t3_range": PAYLOAD_T3_RANGE,
            "zero_frac": PAYLOAD_ZERO_FRAC,
            # Pin the same first 20 % of envs as the no-payload population, so the
            # zero set does not churn on every re-draw.
            "fixed_zero": True,
        },
    )
    # No PD-gain randomization: mjlab's pd_gains event covers all actuator groups
    # and raises on the wheels' velocity actuator.

    # ---- rewards ----
    # Imported here: reward_weights.py imports the name constants above.
    from .reward_weights import build_rewards

    cfg.rewards = build_rewards()

    # ---- terminations: time-out, trunk on the ground, blown-up state ----
    cfg.terminations.pop("fell_over", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["base_contact"] = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
    )
    # 12 m/s, above the command-box corner, so a tracked command never terminates.
    cfg.terminations["bad_root_state"] = TerminationTermCfg(
        func=xt.bad_root_state,
        params={"max_ang_vel": 20.0, "max_lin_vel": 12.0},
    )

    # ---- curricula ----
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mdp.terrain_levels_vel, params={"command_name": "twist"}
        ),
        # Forward ceiling SPEED_X_MIN -> SPEED_X_MAX with the fleet's mean terrain
        # level. Raise SPEED_X_MAX together with the tracking std_max values and
        # directional_progress's max_progress_rate in reward_weights.py.
        "speed_levels": CurriculumTermCfg(
            func=speed_from_terrain_level,
            params={"command_name": "twist", "x_min": SPEED_X_MIN, "x_max": SPEED_X_MAX},
        ),
    }

    if play:
        _apply_play(cfg)
    return cfg


def _apply_play(cfg: ManagerBasedRlEnvCfg) -> None:
    """Viewer/eval variant: fixed 1 m/s forward command, no randomization, no curricula."""
    cfg.curriculum = {}
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_inertia", None)
    cfg.events.pop("foot_friction", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
        func=envs_mdp.randomize_terrain, mode="reset", params={}
    )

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
