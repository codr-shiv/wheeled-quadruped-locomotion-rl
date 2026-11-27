"""Environment config for the DHAV-Hy task: the single place the env is built (guide WP3).

``dhav1w_env_cfg()`` starts from mjlab's ``make_velocity_env_cfg()`` and sets every part of the task once.
Every number comes from ``curriculum_cfg.py`` (CURRICULUM_PLAN v2.6, REWARD_REFERENCE v2.4). Other work
packages plug in through their builders:

* commands: ``mdp.twofold_commands.build_twist_command_cfg`` (lanes) and ``mdp.commands.build_pose_command_cfg``
  (``base_pose`` held at 0, CP 7.2);
* rewards: ``reward_weights.build_rewards``;
* curriculum: ``mdp.curriculum_machine.build_curriculum_terms`` and ``build_event_terms``.

**Robot.** ``dhav1w.xml`` untouched; at build time the spec gets a ``payload`` child body of the trunk and
three sites on the trunk's front-bottom edge (``domain_randomization.robot_spec_fn``). Collision matched to
the evaluator's MJCF (CP 6.7): conaffinity 1 (D2, ``SELF_CONTACT_PHYSICS``) and wheel solimp
``EVAL_WHEEL_SOLIMP_VALUE`` (D6), both by ``dataclasses.replace`` on the robot's CollisionCfg here.
xTerra's delayed actuators (1-4 substeps) in training.

**Actions (16)**: per leg a position term (hip, thigh, calf) and a velocity term (wheel), leg order FL, FR,
RL, RR (the interleaved hardware order). Hips clipped to +-HIP_CLIP_RAD.

**Actor observation (60 per frame x ACTOR_HISTORY_LEN frames)**, term-major, oldest frame first: command 3,
base_ang_vel 3, projected_gravity 3, joint_pos 16 (heading error in the wheel slots), joint_vel 16, last
action 16, pose_commands 3 (all zero). Noise per CP 6.1 in raw units before scaling (``observations``).

**Critic**: the frame noise-free, true velocity, height scan, wheel air time / contact / forces, foot
terrain history, payload descriptor 8, wheel friction 1, CG extras 23, hard-limit extras 10.
**Predictor labels**: ``est_target`` (P1) and ``cg_target`` (P2, ``cg_label`` 25 incl. h0, D11).

**World** (``mdp/domain_randomization.py``): payload body per episode + moving payload, per-wheel friction
(+ slippery lane), force pushes, rolling drag c F_n from iteration 0, grass in S5b. **Terrain**:
``terrains/terrain_cfg.py`` (CP 8.2). **Terminations**: ``mdp/terminations.py`` (RR 12.1).
"""

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import TerminationTermCfg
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
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from xterra_loco.mjlab.assets.dhav1w import (
    DHAV1W_ACTION_SCALE,
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_VEL_LIMIT,
    get_dhav1w_robot_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import nonfinite_obs_reset, wrap_obs_terms
from xterra_loco.mjlab.terrains.terrain_cfg import make_terrain_cfg

# --------------------------------------------------------------------------- #
# Names                                                                         #
# --------------------------------------------------------------------------- #
LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_JOINT_NAMES = (".*_wheel_joint",)
LEG_ORDER = ("FL", "FR", "RL", "RR")
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)  # non-spinning wheel-centre frames
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
FRONT_EDGE_SITES = ("front_edge_left", "front_edge_mid", "front_edge_right")
# Every collision geom that is not a wheel: touching the ground with any of them is a fall (RR 12.1).
NON_WHEEL_GEOMS = (r"trunk.*_collision", r".*_hip_collision", r".*_thigh_collision[0-9]", r".*_calf_collision[0-9]")
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEG_ORDER)
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEG_ORDER)

# v2 names kept for importers (rl_cfg, scripts)
ACTOR_HISTORY_LEN = C.ACTOR_HISTORY_LEN
LSTM_FRAMES = C.LSTM_FRAMES
EPISODE_LENGTH_S = C.EPISODE_S
STANCE_HEIGHT_M = C.STANCE_BASE_HEIGHT
HIP_CLIP_RAD = C.HIP_CLIP_RAD
EVAL_WHEEL_SOLIMP = C.EVAL_WHEEL_SOLIMP_VALUE
_WHEEL_RE = r"^[FR][LR]_wheel_collision$"


def evaluator_collisions(collisions: tuple) -> tuple:
    """The robot's CollisionCfg matched to the evaluator's MJCF (CP 6.7): conaffinity 1 (D2) and the wheel
    solimp width (D6). Nothing else changes (condim 3, friction 0.6 stay: D9)."""
    out = []
    for c in collisions:
        kw = {}
        if C.SELF_CONTACT_PHYSICS:
            kw["conaffinity"] = 1
        if C.EVAL_WHEEL_SOLIMP:
            if isinstance(c.solimp, dict):
                kw["solimp"] = {**c.solimp, _WHEEL_RE: C.EVAL_WHEEL_SOLIMP_VALUE}
        out.append(dataclasses.replace(c, **kw) if kw else c)
    return tuple(out)


def make_robot_cfg(play: bool = False):
    """The robot entity: delayed actuators in training, payload body and front-edge sites added at build
    time, collisions matched to the evaluator."""
    robot = get_dhav1w_robot_cfg(delayed=not play)
    robot.spec_fn = xdr.robot_spec_fn(robot.spec_fn)
    robot.collisions = evaluator_collisions(robot.collisions)
    return robot


def make_sensors(terrain_scan: RayCastSensorCfg) -> tuple:
    patch = lambda size, res: xo.ElevatedPatternCfg(  # noqa: E731
        inner=GridPatternCfg(size=(size, size), resolution=res), origin_height=2.0)
    wheels = ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot")
    terrain = ContactMatch(mode="body", pattern="terrain")
    return (
        ContactSensorCfg(
            name="wheels_ground_contact", primary=wheels, secondary=terrain,
            fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True,
            history_length=C.DECIMATION,  # per physics substep: soft_landing reads the peak
        ),
        # Edge-strike detector (constrained_test run B): each wheel's strongest terrain contact with its normal;
        # a kerb face pushes along a normal tilted > 45 deg from vertical. Rewards and gates only.
        ContactSensorCfg(
            name="wheels_edge_contact", primary=wheels, secondary=terrain,
            fields=("found", "force", "normal"), reduce="maxforce", num_slots=1,
        ),
        # Rolling drag (CP 6.4): per-contact NORMAL force (contact frame x) of each wheel's 3 strongest terrain
        # contacts, and the strongest one's normal for the rolling direction.
        ContactSensorCfg(
            name="wheels_drag_contact", primary=wheels, secondary=terrain,
            fields=("found", "force", "normal"), reduce="maxforce", num_slots=3,
        ),
        terrain_scan,
        TerrainHeightSensorCfg(  # 3x3 patch under each wheel: critic terrain memory, swing clearance
            name="foot_terrain_patch",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES),
            pattern=patch(0.2, 0.1), max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw",
            reduction="none",
        ),
        TerrainHeightSensorCfg(  # knee height above the ground under it (knee_height)
            name="knee_terrain",
            frame=tuple(ObjRef(type="body", name=f"{leg}_calf_link", entity="robot") for leg in LEG_ORDER),
            pattern=patch(0.1, 0.05), max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw",
            reduction="none",
        ),
        TerrainHeightSensorCfg(  # trunk front-bottom edge above the terrain under it (RR 4.4, 12.1)
            name="front_edge_terrain",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FRONT_EDGE_SITES),
            pattern=patch(0.0, 0.1), max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw",
            reduction="min",
        ),
        ContactSensorCfg(  # RR 12.1: any non-wheel body on the ground
            name="body_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=NON_WHEEL_GEOMS),
            secondary=terrain,
            fields=("found", "force"), reduce="none", num_slots=1, history_length=C.DECIMATION,
        ),
        # D2 / RR 12.1: any contact between two robot bodies (robot subtree vs robot subtree). MuJoCo never
        # generates parent-child contacts (filterparent), so adjacent bodies (wheel-own calf, calf-thigh,
        # thigh-hip, hip-trunk) are excluded by construction; the payload body has no collision geom.
        ContactSensorCfg(
            name="self_contact",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found",), reduce="none", num_slots=1,
        ),
    )


def make_actions() -> dict:
    actions = {}
    for leg in LEG_ORDER:
        actions[f"Pos_{leg}"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"),
            scale=DHAV1W_ACTION_SCALE,
            use_default_offset=True,
            clip={".*_hip_joint": (-C.HIP_CLIP_RAD, C.HIP_CLIP_RAD)},
        )
        actions[f"Vel_{leg}"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=DHAV1W_WHEEL_ACTION_SCALE,
            use_default_offset=True,
            clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)},
        )
    return actions


def make_observations(play: bool = False) -> dict:
    T = ObservationTermCfg
    all_joints = SceneEntityCfg("robot")
    twist = {"command_name": "twist"}
    actor = ObservationGroupCfg(
        terms={
            "command": T(func=mdp.generated_commands, params=twist),
            "base_ang_vel": T(func=xo.gyro_obs, params={"sensor_name": "robot/imu_ang_vel", "noisy": True, **twist},
                              scale=0.25),
            "projected_gravity": T(func=mdp.projected_gravity, noise=Unoise(n_min=-C.NOISE_GRAVITY, n_max=C.NOISE_GRAVITY)),
            "joint_pos": T(func=xo.joint_pos_obs,
                           params={"asset_cfg": all_joints, "biased": True, "noise": C.NOISE_JOINT_POS, **twist}),
            "joint_vel": T(func=xo.joint_vel_obs, scale=0.05,
                           params={"asset_cfg": all_joints, "leg_noise": C.NOISE_JOINT_VEL,
                                   "wheel_noise": C.NOISE_WHEEL_VEL}),
            "actions": T(func=mdp.last_action),
            "pose_commands": T(func=mdp.generated_commands, params={"command_name": "base_pose"}),
        },
        concatenate_terms=True,
        enable_corruption=not play,
        history_length=C.ACTOR_HISTORY_LEN,
    )
    friction = T(func=xo.est_wheel_friction,
                 params={"asset_cfg": SceneEntityCfg("robot", geom_names=(".*_wheel_collision",))})
    critic = ObservationGroupCfg(
        terms={
            "command": T(func=mdp.generated_commands, params=twist),
            "base_ang_vel": T(func=xo.gyro_obs, params={"sensor_name": "robot/imu_ang_vel", "noisy": False, **twist},
                              scale=0.25),
            "projected_gravity": T(func=mdp.projected_gravity),
            "joint_pos": T(func=xo.joint_pos_obs, params={"asset_cfg": all_joints, "biased": False, "noise": 0.0,
                                                          **twist}),
            "joint_vel": T(func=xo.joint_vel_obs, scale=0.05, params={"asset_cfg": all_joints}),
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
    est = ObservationGroupCfg(  # P1 labels
        terms={
            "base_lin_vel": T(func=xo.est_body_vel),
            "payload": T(func=xo.payload_system_privileged),
            "foot_contact": T(func=mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}),
            "friction": copy.deepcopy(friction),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cg = ObservationGroupCfg(  # P2 labels
        terms={"cg_label": T(func=xo.cg_label, clip=(-1000.0, 1000.0))},
        concatenate_terms=True,
        enable_corruption=False,
    )
    obs = {"actor": actor, "critic": critic, "est_target": est, "cg_target": cg}
    for group in ("actor", "critic", "est_target"):
        for term in obs[group].terms.values():
            term.clip = (-100.0, 100.0)
    return obs


def make_commands(play: bool = False) -> dict:
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import build_pose_command_cfg
    from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import build_twist_command_cfg

    return {"twist": build_twist_command_cfg(), "base_pose": build_pose_command_cfg(C.STANCE_BASE_HEIGHT)}


def make_events(play: bool = False, base_events: dict | None = None) -> dict:
    # obstacle-lane placement first: reset_base spawns at env_origins, which it may move (CP 7.1 lane 13)
    ev = {"obstacle_placement": EventTermCfg(func=xdr.obstacle_placement_reset, mode="reset", params={})}
    if play:
        ev = {}
    ev.update(base_events or {})
    for k in ("push_robot", "base_com", "foot_friction"):  # velocity kicks, robot-mass DR (CP 6.5), shared friction
        ev.pop(k, None)
    if "encoder_bias" in ev:  # CP 6.1: +-0.015 rad per joint, once per robot at start-up
        ev["encoder_bias"].params["bias_range"] = (-C.ENCODER_BIAS, C.ENCODER_BIAS)
        if play:
            ev.pop("encoder_bias")
    ev["payload"] = EventTermCfg(func=xdr.payload_reset, mode="reset", params={"enable": not play})
    ev["gyro_noise"] = EventTermCfg(func=xo.gyro_noise_reset, mode="reset", params={"enable": not play})
    ev["wheel_friction"] = EventTermCfg(func=xdr.WheelFriction, mode="step", params={"enable": not play})
    ev["moving_payload"] = EventTermCfg(func=xdr.moving_payload, mode="step", params={})
    ev["external_forces"] = EventTermCfg(
        func=xdr.ExternalForces, mode="step",
        params={"pushes": not play, "drag": True, "drag_sensor": "wheels_drag_contact"})
    return ev


def make_terminations(base_terms: dict | None = None) -> dict:
    TT = TerminationTermCfg
    terms = {"xt_publish": TT(func=xt.xt_publish, time_out=True)}  # first: step-start blackboard (never fires)
    if base_terms and "time_out" in base_terms:
        terms["time_out"] = base_terms["time_out"]
    terms["off_grid"] = TT(func=xt.off_grid, params={"margin": 0.0}, time_out=True)
    terms["fell_over"] = TT(func=envs_mdp.bad_orientation, params={"limit_angle": C.TILT_TERMINATE_RAD})
    terms["illegal_ground_contact"] = TT(
        func=mdp.illegal_contact, params={"sensor_name": "body_ground_touch", "force_threshold": 1.0})
    if C.SELF_CONTACT_PHYSICS:
        terms["self_contact"] = TT(func=xt.self_contact, params={"sensor_name": "self_contact"})
    terms["cg_below_floor"] = TT(func=xt.cg_below_floor, params={"sensor_name": "wheels_ground_contact"})
    terms["front_edge_low"] = TT(func=xt.front_edge_low, params={"sensor_name": "front_edge_terrain"})
    terms["bad_root_state"] = TT(func=xt.bad_root_state, params={"max_ang_vel": 20.0, "max_lin_vel": 14.0},
                                 time_out=True)
    terms["nonfinite_obs"] = TT(func=nonfinite_obs_reset, params={}, time_out=True)
    return terms


def dhav1w_env_cfg(play: bool = False, *, env_only: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the training env (``play=False``) or the viewer/eval env (``play=True``).

    ``env_only=True`` leaves out the rewards and the curriculum machine (calibration and environment
    tests build the world without the other work packages' terms)."""
    cfg = make_velocity_env_cfg()
    cfg.episode_length_s = C.EPISODE_S
    cfg.decimation = C.DECIMATION

    # ---- simulation ----
    cfg.sim.mujoco.timestep = C.SIM_DT
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.mujoco.impratio = 10
    cfg.sim.mujoco.cone = "elliptic"

    # ---- robot ----
    cfg.scene.entities = {"robot": make_robot_cfg(play)}
    cfg.viewer.body_name = "base"
    cfg.viewer.distance = 2.0
    cfg.viewer.elevation = -10.0

    # ---- terrain (CP 8.2) ----
    terrain = make_terrain_cfg(play)
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = terrain.num_rows - 1 if play else 0

    # ---- sensors ----
    terrain_scan = next(s for s in cfg.scene.sensors or () if s.name == "terrain_scan")
    assert isinstance(terrain_scan, RayCastSensorCfg) and isinstance(terrain_scan.frame, ObjRef)
    terrain_scan.frame.name = "base"
    terrain_scan.debug_vis = False
    cfg.scene.sensors = make_sensors(terrain_scan)

    # ---- actions, observations, commands ----
    cfg.actions = make_actions()
    cfg.observations = make_observations(play)
    # NaN guard: a non-finite value is zeroed, logged, and its env reset as a time-out (RR 12.1).
    wrap_obs_terms(cfg, groups=("actor", "critic", "est_target", "cg_target"))
    cfg.commands = make_commands(play)

    # ---- events (CP 6) ----
    cfg.events = make_events(play, cfg.events)

    # ---- terminations (RR 12.1) ----
    cfg.terminations = make_terminations(cfg.terminations)

    # ---- rewards and curriculum (other work packages) ----
    if env_only:
        cfg.rewards = {}
        cfg.curriculum = {}
    else:
        from .reward_weights import build_rewards  # imported here: it imports the names above

        cfg.rewards = build_rewards()
        if play:
            cfg.curriculum = {}
        else:
            from xterra_loco.mjlab.tasks.velocity.mdp.curriculum_machine import (
                build_curriculum_terms,
                build_event_terms,
            )

            cfg.curriculum = build_curriculum_terms()
            cfg.events.update(build_event_terms())
    if play:
        cfg.events["randomize_terrain"] = EventTermCfg(func=envs_mdp.randomize_terrain, mode="reset", params={})
    return cfg

