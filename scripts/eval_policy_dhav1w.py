"""Evaluate one DHAV-1W (wheeled) policy in MuJoCo across command sweeps and terrains.

Runs forward / lateral / yaw velocity sweeps (plus base-pose sweeps for pose-command
policies) on flat, uneven and stairs terrain, or the opt-in ``drop`` cliff, with the
same controller and ``deploy.yaml`` contract as the sim2sim driver. Takes a ``.pt``
checkpoint; writes ``runs.csv`` and terrain-averaged plots to
``analysis/dhav1w_benchmarked/<run>/<checkpoint>/`` (or ``--out``)::

    python scripts/eval_policy_dhav1w.py --policy runA/model_9999.pt --terrain all
    python scripts/eval_policy_dhav1w.py --policy runA/model_9999.pt \\
        --terrain stairs --stair-height 0.12 --axes forward --duration 8
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # headless: save figures, never show

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

# Reuse the driver's loaders + constants so policy loading / obs / control match.
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _actuator import ActuatorModel, add_actuator_args  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from _pose_frame import normalize_pose_command  # noqa: E402

G = 9.81
NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]
SIGMA_LIN = 0.5   # exp-kernel std for the lin-vel tracking score (reported alongside RMSE)
SIGMA_YAW = 0.5   # exp-kernel std for the yaw tracking score


# --------------------------------------------------------------------------- #
# Per-policy runtime (everything needed to roll a policy out, loaded once).
# --------------------------------------------------------------------------- #
@dataclass
class PolicyRuntime:
    label: str
    kind: str                       # 'mlp' | 'jit'
    policy: object = None           # the torch module
    num_one_step_obs: int = 0
    num_obs_history: int = 0
    per_joint_scale: np.ndarray = None
    per_joint_kind: list = field(default_factory=list)
    target_lo: np.ndarray = None
    target_hi: np.ndarray = None
    action_to_joint: np.ndarray = None
    kp: np.ndarray = None
    kd: np.ndarray = None
    effort: np.ndarray = None
    # DC-motor torque-speed law (or a flat cap under --actuator-model ideal).
    # Training clips every joint with mjlab's DcMotorActuator, so a flat
    # magnitude cap would hand the policy torque the motor cannot make at speed.
    actuator: ActuatorModel = None
    ang_vel_scale: float = drv.ANG_VEL_SCALE
    joint_vel_scale: float = drv.JOINT_VEL_SCALE
    default_joint_pos: np.ndarray = None
    spawn_z: float = 0.42
    spawn_yaw: float = 0.0          # spawn heading about world-z [rad]
    # 6-D-command policies (60-d one-step obs): the base-pose command
    # (height, pitch, roll) held constant for the whole battery.
    has_pose_cmd: bool = False
    cmd_pose: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    # Per-term raw clips from deploy.yaml, applied BEFORE the term scale
    # (training obs-manager order: func -> noise -> clip -> scale).
    term_clips: dict = field(default_factory=dict)
    # Schema v2 defines the full per-term clip contract and no global
    # post-scale clip; the ±100 clamp is legacy-only.
    is_v2: bool = False
    # Raw policy-output clamp used in training (mjlab clip_actions). None on a
    # legacy descriptor = feed the unclipped output back.
    raw_action_clip: float | None = None
    # Both trainers seed the obs history with the first live frame on reset.
    backfill_history: bool = True
    policy_dt: float = drv.POLICY_DT
    legacy_jvel_perm: np.ndarray = None
    # Normalized pose_command block from deploy.yaml (nominal_height + the
    # trained height/pitch/roll ranges); None on pre-v2 descriptors.
    pose_meta: dict | None = None
    # How the stacked history is laid out in the policy input vector:
    # 'term_major_oldest_first' (stock mjlab actor) or
    # 'step_major_newest_first' (legacy HIM / IsaacLab export). From
    # deploy.yaml; a wrong value is silent, not an error.
    history_layout: str = drv.LAYOUT_STEP_MAJOR


# Lower bound of the height sweep, as a DEVIATION from nominal_height [m]:
# -0.30 = 30 cm below the nominal stance. It replaces the descriptor's
# height_range[0], so every policy is swept to the same crouch.
HEIGHT_MIN = -0.30


def build_runtime(
    label: str,
    policy_path: str,
    deploy_override: str | None,
    legacy: bool,
    cmd_pose: list[float] | None = None,
    height_min: float | None = HEIGHT_MIN,
    actuator_args=None,
) -> PolicyRuntime:
    """Resolve every per-policy config + load the policy (mirrors driver setup).

    Action layout, per-joint gains, obs scales and per-term clips, the
    raw-action clamp, the history-backfill flag and the 57-vs-60-d command
    layout all come from ``deploy.yaml``, read the way
    :func:`sim2sim_mujoco_dhav1w.main` reads it.
    """
    deploy_cfg = drv._resolve_deploy_cfg(policy_path, deploy_override)
    legacy_jvel_perm = drv._detect_legacy_jvel_split(policy_path, deploy_cfg)

    default_joint_pos = (
        np.asarray(deploy_cfg.get("default_joint_pos", drv.DEFAULT_JOINT_POS), dtype=np.float32)
        if deploy_cfg else drv.DEFAULT_JOINT_POS.copy()
    )
    if default_joint_pos.shape[0] != NUM_JOINTS:
        raise ValueError(
            f"deploy.yaml default_joint_pos has length {default_joint_pos.shape[0]}; "
            f"expected {NUM_JOINTS} for DHAV-1W."
        )
    deploy_joint_names = deploy_cfg.get("joint_names") if deploy_cfg else None
    if deploy_joint_names and list(deploy_joint_names) != drv.POLICY_JOINT_NAMES:
        raise ValueError(
            "deploy.yaml joint_names disagrees with sim2sim POLICY_JOINT_NAMES.\n"
            f"  expected: {drv.POLICY_JOINT_NAMES}\n"
            f"  got:      {list(deploy_joint_names)}"
        )

    layout = drv._resolve_action_layout(deploy_cfg)
    kp, kd, effort = drv._per_joint_gains_from_deploy(
        deploy_cfg, layout["per_joint_kind"], NUM_JOINTS
    )
    actuator = ActuatorModel(
        drv.POLICY_JOINT_NAMES, effort, deploy_cfg, actuator_args
    )
    print(actuator.describe())

    obs_scales, obs_order, term_clips = drv._parse_obs_terms(deploy_cfg)
    # None = no yaml (decide from checkpoint dims); True/False = authoritative.
    yaml_has_pose_cmd = ("pose_commands" in obs_order) if obs_order else None
    if obs_scales:
        ang_vel_scale = float(obs_scales.get("base_ang_vel", drv.ANG_VEL_SCALE))
        joint_vel_scale = float(obs_scales.get("joint_vel_rel", drv.JOINT_VEL_SCALE))
    else:
        print("[WARN] deploy.yaml has no 'observations' block — using hard-coded "
              f"ANG_VEL_SCALE={drv.ANG_VEL_SCALE}, JOINT_VEL_SCALE={drv.JOINT_VEL_SCALE} "
              "(legacy policy?).")
        ang_vel_scale = drv.ANG_VEL_SCALE
        joint_vel_scale = drv.JOINT_VEL_SCALE

    schema_version = deploy_cfg.get("schema_version") if deploy_cfg else None
    if deploy_cfg and schema_version not in (None, 2):
        raise ValueError(
            f"deploy.yaml schema_version={schema_version!r} is not supported by "
            "this evaluation harness (known: 2 and legacy)."
        )
    is_v2 = bool(deploy_cfg) and schema_version == 2

    raw_action_clip = deploy_cfg.get("raw_action_clip") if deploy_cfg else None
    if raw_action_clip is not None:
        raw_action_clip = float(raw_action_clip)
        print(f"[INFO] Raw action clip: ±{raw_action_clip:g} (training wrapper contract)")
    backfill_history = bool(deploy_cfg.get("history_backfill_first_frame", True)) \
        if deploy_cfg else True

    policy_dt = float(deploy_cfg.get("policy_dt", drv.POLICY_DT)) if deploy_cfg else drv.POLICY_DT
    spawn_z = float(deploy_cfg["init_pos_z"]) if (deploy_cfg and "init_pos_z" in deploy_cfg) else 0.42

    rt = PolicyRuntime(
        label=label, kind="", per_joint_scale=layout["per_joint_scale"],
        per_joint_kind=layout["per_joint_kind"], target_lo=layout["per_joint_target_lo"],
        target_hi=layout["per_joint_target_hi"], action_to_joint=layout["action_to_joint"],
        kp=kp, kd=kd, effort=effort, actuator=actuator,
        ang_vel_scale=ang_vel_scale, joint_vel_scale=joint_vel_scale,
        default_joint_pos=default_joint_pos, spawn_z=spawn_z, policy_dt=policy_dt,
        legacy_jvel_perm=legacy_jvel_perm, term_clips=term_clips, is_v2=is_v2,
        raw_action_clip=raw_action_clip, backfill_history=backfill_history,
        history_layout=drv.resolve_history_layout(deploy_cfg),
    )
    print(f"[INFO] {label}: policy history layout: {rt.history_layout}")

    ext = os.path.splitext(policy_path)[1].lower()
    if ext != ".pt":
        raise ValueError(
            f"Unsupported policy format {ext!r} for {policy_path}; "
            "expected a .pt checkpoint."
        )
    kind, policy, n1, hist = drv._build_torch_policy(
        policy_path, legacy=legacy, deploy_cfg=deploy_cfg)
    rt.kind = kind
    rt.policy = policy
    rt.num_one_step_obs = n1
    rt.num_obs_history = hist * n1

    # Resolve the command layout from the (possibly checkpoint-inferred)
    # one-step obs width and cross-check it against deploy.yaml.
    if rt.num_one_step_obs == drv.NUM_ONE_STEP_OBS_POSE:
        rt.has_pose_cmd = True
    elif rt.num_one_step_obs == drv.NUM_ONE_STEP_OBS:
        rt.has_pose_cmd = False
    else:
        raise ValueError(
            f"Checkpoint one-step obs width {rt.num_one_step_obs} matches neither the "
            f"{drv.NUM_ONE_STEP_OBS}-d nor the pose-command {drv.NUM_ONE_STEP_OBS_POSE}-d "
            "dhav1w layout — this harness doesn't know how to build its obs."
        )
    if yaml_has_pose_cmd is not None and yaml_has_pose_cmd != rt.has_pose_cmd:
        raise ValueError(
            f"deploy.yaml says pose_commands={'present' if yaml_has_pose_cmd else 'absent'} "
            f"but the checkpoint's one-step obs width is {rt.num_one_step_obs} — layout "
            "mismatch between the descriptor and the policy weights."
        )

    # Pose command in the frame the policy observes: height is a DEVIATION from
    # the descriptor's nominal_height, so the nominal command (and the default)
    # is all zeros. An explicit --cmd-pose is clamped into the trained ranges.
    try:
        pose_meta = normalize_pose_command(
            deploy_cfg.get("pose_command") if deploy_cfg else None
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if pose_meta and height_min is not None:
        trained_lo = pose_meta["height_range"][0]
        if height_min < trained_lo:
            print(f"[WARN] height minimum {height_min:g} m is below the trained "
                  f"{trained_lo:g} m; the lowest height commands extrapolate.")
        pose_meta["height_range"][0] = float(height_min)
    rt.pose_meta = pose_meta
    cmd_pose_list = (
        [float(v) for v in cmd_pose] if cmd_pose is not None else [0.0, 0.0, 0.0]
    )
    if pose_meta:
        for k, (rng_key, lbl) in enumerate(
            [("height_range", "height"), ("pitch_range", "pitch"), ("roll_range", "roll")]
        ):
            lo, hi = pose_meta[rng_key]
            if not (lo <= cmd_pose_list[k] <= hi):
                clamped = float(np.clip(cmd_pose_list[k], lo, hi))
                print(f"[WARN] --cmd-pose {lbl}={cmd_pose_list[k]:g} outside the trained "
                      f"range [{lo:g}, {hi:g}]; clamping to {clamped:g}.")
                cmd_pose_list[k] = clamped
    rt.cmd_pose = np.asarray(cmd_pose_list, dtype=np.float32)
    if rt.has_pose_cmd:
        nom_h = float((pose_meta or {}).get("nominal_height", float("nan")))
        print("[INFO] 6-D command policy: pose command (height, pitch, roll) = "
              f"({cmd_pose_list[0]:+.2f} m from nominal → "
              f"{nom_h + cmd_pose_list[0]:.2f} m absolute, "
              f"{cmd_pose_list[1]:.2f} rad, {cmd_pose_list[2]:.2f} rad) "
              "— held constant across the battery.")
        if pose_meta is None:
            print("[WARN] deploy.yaml has no pose_command metadata (pre-v2 descriptor); "
                  "pose ranges are unvalidated.")
    elif cmd_pose is not None:
        print("[INFO] --cmd-pose ignored: 57-d policy has no pose command input.")
    return rt


# --------------------------------------------------------------------------- #
# Model indexing (depends only on the terrain's model, recomputed per terrain).
# --------------------------------------------------------------------------- #
@dataclass
class ModelIndex:
    qpos_idx: list
    dof_idx: list
    act_idx: list
    base_id: int
    floating_base_qadr: int
    wheel_radius: float
    mass: float


def index_model(model) -> ModelIndex:
    qpos_idx, dof_idx, act_idx = [], [], []
    for jn, an in zip(drv.POLICY_JOINT_NAMES, drv.POLICY_ACT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise RuntimeError(f"Joint {jn!r} not in scene MJCF.")
        qpos_idx.append(model.jnt_qposadr[jid])
        dof_idx.append(model.jnt_dofadr[jid])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        if aid < 0:
            raise RuntimeError(f"Actuator {an!r} not in scene MJCF.")
        act_idx.append(aid)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, drv.FOOT_GEOM_NAMES[0])
    wheel_radius = float(model.geom_size[gid][0]) if gid >= 0 else 0.0
    return ModelIndex(
        qpos_idx=qpos_idx, dof_idx=dof_idx, act_idx=act_idx, base_id=base_id,
        floating_base_qadr=int(model.jnt_qposadr[bjid]), wheel_radius=wheel_radius,
        mass=float(mujoco.mj_getTotalmass(model)),
    )


# --------------------------------------------------------------------------- #
# Rollout: one policy, one command, fixed duration. Returns logged time series.
# --------------------------------------------------------------------------- #
def _rot_pitch_roll(pitch_rad: float, roll_rad: float) -> np.ndarray:
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([
        [cp,  sp * sr, sp * cr],
        [0.0, cr,      -sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float32)


def rollout(model, data, rt: PolicyRuntime, idx: ModelIndex, cmd_vel, duration: float,
            viewer=None, probe: ContactProbe | None = None, cmd_pose=None,
            spawn_dz: float = 0.0, push=None,
            gyro_noise_std: float = 0.0, cmd_jitter_std: float = 0.0,
            joint_noise_std: float = 0.0, rng: np.random.Generator | None = None,
            action_delay_steps: int = 0,
            imu_bias_deg: tuple[float, float] = (0.0, 0.0),
            gyro_bias: tuple[float, float, float] | float = 0.0,
            cmd_schedule=None) -> dict:
    """Roll one command out for ``duration`` s and return the logged time series.

    ``viewer``: a live MuJoCo passive viewer; the rollout is synced to it once
    per policy tick and paced to wall-clock real time.

    ``probe`` samples per-wheel ground reaction forces. Impact peaks last a
    single physics tick, so the probe is read after every ``mj_step`` and
    reduced per policy tick: ``grf_total`` is the tick-mean of the summed
    normal force, ``grf_foot_max`` the tick-max of the largest single-wheel
    normal force.

    ``cmd_pose`` overrides the battery-wide ``rt.cmd_pose`` for this rollout
    (the pose-axis sweeps); None keeps the runtime default.

    ``spawn_dz`` raises the spawn by the height of the surface the robot starts
    on: ``drop`` spawns on a deck ``drop_height`` above z=0, 0 for every
    flat-start terrain.

    ``push`` = ``(t0, dur, fx_world, fy_world)`` or sequence of such tuples
    applied as horizontal forces [N] on the base link.

    ``action_delay_steps``: policy-tick FIFO latency on applied joint targets.
    ``imu_bias_deg``: ``(pitch_deg, roll_deg)`` mounting bias applied to obs gravity.
    ``gyro_bias``: constant rad/s bias added to obs base angular velocity.
    ``cmd_schedule``: optional ``[(t_switch_s, (vx, vy, wz)), ...]`` step overrides.
    """
    from collections import deque

    try:
        rt.policy.reset()
    except Exception:
        pass

    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(duration / sim_dt)
    cmd_vel_cur = np.asarray(cmd_vel, dtype=np.float32).copy()
    schedule_sorted = (
        sorted(((float(ts), tuple(float(v) for v in cv)) for ts, cv in cmd_schedule),
               key=lambda x: x[0])
        if cmd_schedule else []
    )
    if push is None:
        pushes = []
    elif len(push) == 4 and isinstance(push[0], (int, float, np.floating, np.integer)):
        pushes = [(float(push[0]), float(push[1]), float(push[2]), float(push[3]))]
    else:
        pushes = [(float(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in push]

    bp_deg, br_deg = float(imu_bias_deg[0]), float(imu_bias_deg[1])
    has_imu_bias = abs(bp_deg) > 1e-9 or abs(br_deg) > 1e-9
    imu_bias_rot = _rot_pitch_roll(math.radians(bp_deg), math.radians(br_deg)) if has_imu_bias else None

    if isinstance(gyro_bias, (int, float, np.floating, np.integer)):
        gb_arr = np.full(3, float(gyro_bias), dtype=np.float32)
    else:
        gb_arr = np.asarray(gyro_bias, dtype=np.float32)
    has_gyro_bias = bool(np.any(np.abs(gb_arr) > 1e-9))

    # Hoisted for the physics-rate torque law: position-controlled joints get a
    # PD term, velocity-controlled (wheel) joints a damping term.
    pos_mask = np.array(
        [k == "position" for k in rt.per_joint_kind], dtype=bool
    )
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    pose_cmd = (rt.cmd_pose if cmd_pose is None
                else np.asarray(cmd_pose, dtype=np.float32))

    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z + spawn_dz
    # Spawn heading (yaw about world-z). The velocity command is body-frame, so
    # rotating the spawn aims a command at a world-fixed terrain feature
    # (yaw=180° → a backward -vx command climbs the +x stairs in reverse).
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = float(np.cos(0.5 * rt.spawn_yaw))   # quat w
    data.qpos[qadr + 4] = 0.0                                  # quat x
    data.qpos[qadr + 5] = 0.0                                  # quat y
    data.qpos[qadr + 6] = float(np.sin(0.5 * rt.spawn_yaw))    # quat z
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    # False until the first post-reset frame: that frame is replicated into
    # every history slot (both trainers' reset semantics), not shifted into
    # zeros the policy never saw in training.
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets.copy()
    n_delay = max(0, int(action_delay_steps))
    delay_queue = deque([ctrl_targets.copy() for _ in range(n_delay)]) if n_delay > 0 else None

    cmd_xy_norm = math.hypot(float(cmd_vel_cur[0]), float(cmd_vel_cur[1]))
    if cmd_xy_norm > 1e-6:
        cs, sn = math.cos(rt.spawn_yaw), math.sin(rt.spawn_yaw)
        wdir_x = (cs * float(cmd_vel_cur[0]) - sn * float(cmd_vel_cur[1])) / cmd_xy_norm
        wdir_y = (sn * float(cmd_vel_cur[0]) + cs * float(cmd_vel_cur[1])) / cmd_xy_norm
    elif schedule_sorted:
        wdir_x, wdir_y = math.cos(rt.spawn_yaw), math.sin(rt.spawn_yaw)
    else:
        wdir_x = wdir_y = 0.0

    log = {k: [] for k in (
        "t", "vx", "vy", "vw_x", "vw_y", "v_cmd_w", "yaw", "yaw_w", "px", "py", "pz",
        "gx", "gy", "gz", "power", "wheel_speed", "wheel_slip",
        "leg_tau_abs", "wheel_tau_abs", "grf_total", "grf_foot_max",
    )}
    tau_hist, act_hist, grf_foot_hist = [], [], []
    # Physics-rate accumulators for the current policy-tick window.
    grf_win_total: list[float] = []
    grf_win_foot_max: list[float] = []
    grf_win_foot_sum = np.zeros(probe.n if probe is not None else 0)

    root = idx.base_id
    rootid = model.body_rootid
    wheels = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES}
    self_collisions = 0
    non_wheel_ground = 0

    if rt.kind in ("mlp", "jit"):
        import torch

    wall_start = time.perf_counter()
    sim_anchor = data.time
    step = 0
    while step < max_steps:
        if step % decimation == 0:
            if schedule_sorted:
                t_cur = float(data.time)
                for ts, cv in schedule_sorted:
                    if t_cur + 1e-9 >= ts:
                        cmd_vel_cur[:] = cv

            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            cvel = data.cvel[idx.base_id]
            offset = data.subtree_com[idx.base_id] - data.xpos[idx.base_id]
            lin_w = cvel[3:6] - np.cross(cvel[0:3], offset)
            lin_vel = (rot.T @ lin_w).astype(np.float32)
            qw, qx, qy, qz = data.xquat[idx.base_id]
            yaw_w = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            cmd_obs = cmd_vel_cur
            ang_vel_obs = ang_vel + gb_arr if has_gyro_bias else ang_vel
            proj_grav_obs = (imu_bias_rot @ proj_grav).astype(np.float32) if has_imu_bias else proj_grav
            jpos_obs = joint_pos_rel
            jvel_obs = jvel_for_obs
            if rng is not None:
                if cmd_jitter_std > 0.0:
                    cmd_obs = cmd_vel_cur + rng.normal(0.0, cmd_jitter_std, size=3).astype(np.float32)
                if gyro_noise_std > 0.0:
                    ang_vel_obs = ang_vel_obs + rng.normal(0.0, gyro_noise_std, size=3).astype(np.float32)
                if joint_noise_std > 0.0:
                    jpos_obs = joint_pos_rel + rng.normal(0.0, joint_noise_std * 0.2, size=NUM_JOINTS).astype(np.float32)
                    for j in WHEEL_COLS:
                        jpos_obs[j] = 0.0
                    jvel_obs = jvel_for_obs + rng.normal(0.0, joint_noise_std * 3.0, size=NUM_JOINTS).astype(np.float32)

            # Per-term processing mirrors the training obs manager:
            # raw -> clip (per-term, from deploy.yaml) -> scale.
            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            # Single-step obs in the trained term order (pose_cmd appended LAST
            # for 6-D-command policies — 57/60-d).
            parts = [
                _term("velocity_commands", cmd_obs),
                _term("base_ang_vel", ang_vel_obs, rt.ang_vel_scale),
                _term("projected_gravity", proj_grav_obs),
                _term("joint_pos_rel", jpos_obs),
                _term("joint_vel_rel", jvel_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed and rt.backfill_history:
                # Every slot holds the first live frame, not zeros.
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([
                    current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs],
                ])
            history_primed = True
            if not rt.is_v2:
                # Legacy-only global clip; schema v2 defines per-term clips
                # (already applied above) and no post-scale global clip.
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            # `obs_history` stays step-major/newest-first; the NET gets the
            # layout deploy.yaml says it was trained on (term-major for the
            # stock mjlab actor — see drv.term_major_from_step_major).
            net_in = drv._policy_input(
                obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                if rt.kind == "mlp":
                    a = rt.policy.act_inference(obs_t)
                else:  # jit
                    a = rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            # mjlab's RslRlVecEnvWrapper clamps the policy output to
            # ±clip_actions BEFORE env.step, so in training both the stored
            # last_action obs and the applied targets saw the clamped value.
            # None (legacy descriptor) = unclipped.
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()

            for a in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            if delay_queue is not None:
                delay_queue.append(targets.copy())
                ctrl_targets = delay_queue.popleft()
            else:
                ctrl_targets = targets.copy()

            tau_des = np.where(
                pos_mask,
                rt.kp * (ctrl_targets - jpos) + rt.kd * (-jvel),
                rt.kd * (ctrl_targets - jvel),
            )
            tau = rt.actuator.clip(tau_des, jvel)[0].astype(np.float32)

            wheel_speed = np.abs(jvel[WHEEL_COLS])
            wheel_surf = jvel[WHEEL_COLS] * idx.wheel_radius
            log["t"].append(float(data.time))
            log["vx"].append(float(lin_vel[0])); log["vy"].append(float(lin_vel[1]))
            log["vw_x"].append(float(lin_w[0])); log["vw_y"].append(float(lin_w[1]))
            log["v_cmd_w"].append(
                float(lin_w[0] * wdir_x + lin_w[1] * wdir_y) if (cmd_xy_norm > 1e-6 or schedule_sorted) else float("nan")
            )
            log["yaw"].append(float(ang_vel[2])); log["yaw_w"].append(float(yaw_w))
            log["px"].append(float(data.xpos[idx.base_id][0]))
            log["py"].append(float(data.xpos[idx.base_id][1]))
            log["pz"].append(float(data.xpos[idx.base_id][2]))
            log["gx"].append(float(proj_grav[0])); log["gy"].append(float(proj_grav[1]))
            log["gz"].append(float(proj_grav[2]))
            log["power"].append(float(np.sum(np.abs(tau * jvel))))
            log["wheel_speed"].append(float(wheel_speed.mean()))
            log["wheel_slip"].append(float(np.mean(np.abs(wheel_surf - lin_vel[0]))))
            log["leg_tau_abs"].append(float(np.abs(tau[LEG_COLS]).mean()))
            log["wheel_tau_abs"].append(float(np.abs(tau[WHEEL_COLS]).mean()))
            tau_hist.append(tau.copy()); act_hist.append(actions.copy())
            if probe is not None:
                if grf_win_total:
                    # Reduce the physics-rate window since the last tick.
                    log["grf_total"].append(float(np.mean(grf_win_total)))
                    log["grf_foot_max"].append(float(np.max(grf_win_foot_max)))
                    grf_foot_hist.append(grf_win_foot_sum / len(grf_win_total))
                    grf_win_total.clear(); grf_win_foot_max.clear()
                    grf_win_foot_sum = np.zeros(probe.n)
                else:
                    # First tick after reset: mj_forward has already solved the
                    # constraints, so a direct read is valid.
                    normal, _, _ = probe.read(model, data)
                    log["grf_total"].append(float(normal.sum()))
                    log["grf_foot_max"].append(float(normal.max()))
                    grf_foot_hist.append(normal.copy())

        if pushes:
            fx_tot = fy_tot = 0.0
            t_now = data.time
            for t0, dur, fx_w, fy_w in pushes:
                if t0 <= t_now < t0 + dur:
                    fx_tot += fx_w
                    fy_tot += fy_w
            data.xfrc_applied[idx.base_id, :3] = (fx_tot, fy_tot, 0.0)

        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (ctrl_targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mujoco.mj_step(model, data)

        for k in range(data.ncon):
            c = data.contact[k]
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            r1, r2 = rootid[b1] == root, rootid[b2] == root
            if b1 and b2 and r1 and r2 and c.dist < 0.0:
                self_collisions += 1
            elif r1 != r2 and (c.geom1 if r1 else c.geom2) not in wheels:
                non_wheel_ground += 1

        if probe is not None:
            normal, _, _ = probe.read(model, data)
            grf_win_total.append(float(normal.sum()))
            grf_win_foot_max.append(float(normal.max()))
            grf_win_foot_sum += normal

        # Live viewer: sync once per policy tick and pace to real time.
        if viewer is not None and step % decimation == 0:
            if not viewer.is_running():
                break
            viewer.sync()
            target_wall = wall_start + (data.time - sim_anchor)
            now = time.perf_counter()
            if now < target_wall:
                time.sleep(target_wall - now)
        step += 1

    out = {k: np.asarray(v, dtype=np.float64) for k, v in log.items()}
    out["tau"] = np.asarray(tau_hist, dtype=np.float64)
    out["actions"] = np.asarray(act_hist, dtype=np.float64)
    # Per-wheel tick-mean normal force, (ticks, n_wheels) — empty without a probe.
    out["grf_per_foot"] = (np.asarray(grf_foot_hist, dtype=np.float64)
                           if grf_foot_hist else np.zeros((0, 0)))
    out["self_collisions"] = int(self_collisions)
    out["non_wheel_ground"] = int(non_wheel_ground)
    return out


# --------------------------------------------------------------------------- #
# Reduction: time series -> scalar summary for one rollout.
# --------------------------------------------------------------------------- #
def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def summarize(log: dict, cmd, mass: float, wheel_radius: float, policy_dt: float,
              transient_s: float, spawn_yaw: float = 0.0,
              cmd_pose=None, nominal_height: float = float("nan")) -> dict:
    t = log["t"]
    if len(t) < 3:
        return {"fell": True, "alive_frac": 0.0}
    ss = t >= transient_s
    if ss.sum() < 3:
        ss = np.ones_like(t, dtype=bool)

    cx, cy, cw = float(cmd[0]), float(cmd[1]), float(cmd[2])
    vx, vy, yaw = log["vx"], log["vy"], log["yaw"]
    e_vx, e_vy, e_w = vx - cx, vy - cy, yaw - cw

    out = {}
    out["vx_mean"] = float(vx[ss].mean()); out["vy_mean"] = float(vy[ss].mean())
    out["v_headon_mean"] = out["vx_mean"]
    out["v_headon_ss_max"] = float(vx[ss].max())
    out["v_headon_peak"] = float(vx.max())
    out["v_headon_end"] = float(vx[-min(len(vx), 25):].mean())
    out["yaw_mean"] = float(yaw[ss].mean())
    out["vx_err_rms"] = _rms(e_vx[ss]); out["vy_err_rms"] = _rms(e_vy[ss]); out["yaw_err_rms"] = _rms(e_w[ss])
    out["track_lin_exp"] = float(np.exp(-(e_vx[ss] ** 2 + e_vy[ss] ** 2) / SIGMA_LIN ** 2).mean())
    out["track_yaw_exp"] = float(np.exp(-(e_w[ss] ** 2) / SIGMA_YAW ** 2).mean())

    speed = np.sqrt(vx ** 2 + vy ** 2)
    out["speed_mean"] = float(speed[ss].mean())

    P = log["power"]
    out["power_mean"] = float(P[ss].mean())
    out["energy_J"] = float(P[ss].sum() * policy_dt)
    out["cot"] = (out["power_mean"] / (mass * G * out["speed_mean"])
                  if out["speed_mean"] > 0.05 else float("nan"))
    tau = log["tau"]
    out["leg_tau_mean"] = float(np.abs(tau[ss][:, LEG_COLS]).mean())
    out["leg_tau_peak"] = float(np.abs(tau[:, LEG_COLS]).max())
    out["wheel_tau_mean"] = float(np.abs(tau[ss][:, WHEEL_COLS]).mean())
    out["wheel_tau_peak"] = float(np.abs(tau[:, WHEEL_COLS]).max())

    dtau = np.diff(tau, axis=0) / policy_dt
    ssd = ss[1:]
    out["leg_tau_rate_mean"] = float(np.abs(dtau[ssd][:, LEG_COLS]).mean()) if ssd.sum() else float("nan")
    out["wheel_tau_rate_mean"] = float(np.abs(dtau[ssd][:, WHEEL_COLS]).mean()) if ssd.sum() else float("nan")

    a = log["actions"]
    da = np.diff(a, axis=0)
    out["action_rate_mean"] = float(np.abs(da[ss[1:]]).mean()) if ss[1:].sum() else float("nan")
    if len(a) > 2:
        jerk = np.diff(a, n=2, axis=0)
        out["jerk_mean"] = float(np.square(jerk[ss[2:]]).sum(axis=1).mean()) if ss[2:].sum() else float("nan")
    else:
        out["jerk_mean"] = float("nan")

    out["wheel_speed_mean"] = float(log["wheel_speed"][ss].mean())
    out["wheel_speed_peak"] = float(log["wheel_speed"].max())
    out["wheel_slip_mean"] = float(log["wheel_slip"][ss].mean())

    # Ground reaction force. grf_total: summed wheel normal force (tick-mean);
    # on flat ground its steady-state mean sits near m·g, and grf_norm is that
    # ratio. grf_foot_peak: largest single-wheel normal force at the PHYSICS
    # rate (impact spikes) — the structural-loading number. grf_asym:
    # coefficient of variation of the per-wheel steady load (0 = even).
    grf = log.get("grf_total")
    if grf is not None and len(grf) == len(t):
        out["grf_total_mean"] = float(grf[ss].mean())
        out["grf_total_std"] = float(grf[ss].std())
        out["grf_norm"] = out["grf_total_mean"] / (mass * G)
        out["grf_foot_peak"] = float(log["grf_foot_max"].max())
        per_foot = log["grf_per_foot"]
        if per_foot.size:
            foot_means = per_foot[ss].mean(axis=0)
            m = foot_means.mean()
            out["grf_asym"] = float(foot_means.std() / m) if m > 1e-6 else float("nan")
        else:
            out["grf_asym"] = float("nan")
    else:
        for k in ("grf_total_mean", "grf_total_std", "grf_norm", "grf_foot_peak", "grf_asym"):
            out[k] = float("nan")

    out["height_mean"] = float(log["pz"][ss].mean())
    out["height_std"] = float(log["pz"][ss].std())
    out["pitch_rms"] = _rms(log["gx"][ss])
    out["roll_rms"] = _rms(log["gy"][ss])

    # Base-pose tracking in the training convention (mdp/rewards.py):
    # g_target = [sin(pitch), −sin(roll)·cos(pitch), −cos(roll)·cos(pitch)]
    # against projected gravity, so pitch = asin(gx), roll = atan2(−gy, −gz).
    # The height command is a DEVIATION from nominal_height on absolute base z.
    # cmd_pose=None (57-d policy) leaves every pose metric NaN.
    if cmd_pose is not None:
        pitch = np.arcsin(np.clip(log["gx"], -1.0, 1.0))
        roll = np.arctan2(-log["gy"], -log["gz"])
        out["pitch_meas"] = float(pitch[ss].mean())
        out["roll_meas"] = float(roll[ss].mean())
        out["pitch_err_rms"] = _rms(pitch[ss] - float(cmd_pose[1]))
        out["roll_err_rms"] = _rms(roll[ss] - float(cmd_pose[2]))
        if np.isfinite(nominal_height):
            out["height_dev_meas"] = out["height_mean"] - nominal_height
            out["height_err_rms"] = _rms(
                log["pz"][ss] - (nominal_height + float(cmd_pose[0])))
        else:
            out["height_dev_meas"] = float("nan")
            out["height_err_rms"] = float("nan")
    else:
        for k in ("pitch_meas", "roll_meas", "pitch_err_rms", "roll_err_rms",
                  "height_dev_meas", "height_err_rms"):
            out[k] = float("nan")

    cmd_xy = np.array([cx, cy])
    vw_x = log.get("vw_x")
    vw_y = log.get("vw_y")
    if vw_x is not None and len(vw_x) == len(t):
        out["vx_world_mean"] = float(vw_x[ss].mean())
        out["vx_world_ss_max"] = float(vw_x[ss].max())
        out["vx_world_peak"] = float(vw_x.max())
    else:
        out["vx_world_mean"] = out["vx_world_ss_max"] = out["vx_world_peak"] = float("nan")

    if np.linalg.norm(cmd_xy) > 1e-6:
        # Rotate the body-frame command into the world by the spawn yaw, so
        # progress and world-frame velocity are measured along where the command
        # pointed in the world, catching yaw curl that body-frame vx misses.
        c, s = np.cos(spawn_yaw), np.sin(spawn_yaw)
        world_dir = np.array([c * cx - s * cy, s * cx + c * cy])
        world_dir /= np.linalg.norm(world_dir)
        disp = np.array([log["px"][-1] - log["px"][0], log["py"][-1] - log["py"][0]])
        out["progress_m"] = float(disp @ world_dir)
        out["progress_speed"] = out["progress_m"] / (t[-1] - t[0]) if t[-1] > t[0] else float("nan")
        left_dir = np.array([-world_dir[1], world_dir[0]])
        disp_xy = np.column_stack([log["px"] - log["px"][0], log["py"] - log["py"][0]])
        side_series = disp_xy @ left_dir
        out["sideways_drift_m"] = float(side_series[-1])
        out["sideways_drift_max_m"] = float(np.abs(side_series).max())
        out["side_per_100m"] = (
            float(out["sideways_drift_m"] / out["progress_m"] * 100.0)
            if (np.isfinite(out["progress_m"]) and out["progress_m"] >= 1.0)
            else float("nan")
        )
        if vw_x is not None and vw_y is not None and len(vw_x) == len(t):
            v_cmd_w = vw_x * world_dir[0] + vw_y * world_dir[1]
            out["v_cmd_world_mean"] = float(v_cmd_w[ss].mean())
            out["v_cmd_world_ss_max"] = float(v_cmd_w[ss].max())
            out["v_cmd_world_peak"] = float(v_cmd_w.max())
            out["v_cmd_world_end"] = float(v_cmd_w[-min(len(v_cmd_w), 25):].mean())
        else:
            out["v_cmd_world_mean"] = out["v_cmd_world_ss_max"] = out["v_cmd_world_peak"] = out["v_cmd_world_end"] = float("nan")
    else:
        out["progress_m"] = float("nan"); out["progress_speed"] = float("nan")
        out["sideways_drift_m"] = out["sideways_drift_max_m"] = out["side_per_100m"] = float("nan")
        out["v_cmd_world_mean"] = out["v_cmd_world_ss_max"] = out["v_cmd_world_peak"] = out["v_cmd_world_end"] = float("nan")

    if np.isfinite(out.get("v_cmd_world_mean", float("nan"))):
        if abs(cy) < 1e-6 and abs(cx) > 1e-6:
            aligned_body = math.copysign(1.0, cx) * out["v_headon_mean"]
        elif abs(cx) < 1e-6 and abs(cy) > 1e-6:
            aligned_body = math.copysign(1.0, cy) * out["vy_mean"]
        else:
            aligned_body = out["speed_mean"]
        out["drift_gap_mps"] = float(aligned_body - out["v_cmd_world_mean"])
    else:
        out["drift_gap_mps"] = float("nan")

    if "yaw_w" in log and len(log["yaw_w"]) == len(t) and abs(cw) < 1e-6:
        yaw_unw = np.unwrap(log["yaw_w"])
        dyaw_deg = np.degrees(yaw_unw - yaw_unw[0])
        out["heading_drift_deg"] = float(dyaw_deg[-1])
        out["max_heading_drift_deg"] = float(np.abs(dyaw_deg).max())
    else:
        out["heading_drift_deg"] = float("nan")
        out["max_heading_drift_deg"] = float("nan")

    out["ascent_m"] = float(log["pz"].max() - log["pz"][0])
    out["self_collisions"] = int(log.get("self_collisions", 0))
    out["non_wheel_ground"] = int(log.get("non_wheel_ground", 0))

    tilt_deg = np.degrees(np.arccos(np.clip(-log["gz"], -1.0, 1.0)))
    out["max_tilt_deg"] = float(tilt_deg.max())
    out["min_height_m"] = float(log["pz"].min())

    # Uprightness from projected gravity: g_b.z = -cos(tilt).
    # Also flag falls if tilt hits hardware cut-off (70 deg) or chassis grounds (<0.10 m)
    # on any tick (catches late falls inside the final 5% of the episode).
    upright = log["gz"] < -np.sqrt(1.0 - 0.9 ** 2)
    out["alive_frac"] = float(upright.mean())
    out["fell"] = bool(
        out["alive_frac"] < 0.95
        or out["height_mean"] < 0.1
        or (tilt_deg >= 70.0).any()
        or (log["pz"] < 0.10).any()
    )
    return out


# --------------------------------------------------------------------------- #
# Battery + axis metadata.
# --------------------------------------------------------------------------- #
POSE_AXES = ["height", "pitch", "roll"]


def make_battery(axes, vx_vals, vy_vals, wz_vals, pose_meta=None):
    """Entries are ``(axis, cmd_vel, cmd_pose)``; ``cmd_pose=None`` keeps the
    battery-wide default pose. Pose axes sweep ONE pose component at ZERO
    velocity through [lo, lo/2, 0, hi/2, hi] of the trained range — both
    limits plus the nominal state — with the other two components at nominal.
    """
    cmds = []
    if "forward" in axes:
        cmds += [("forward", (v, 0.0, 0.0), None) for v in vx_vals]
    if "lateral" in axes:
        cmds += [("lateral", (0.0, v, 0.0), None) for v in vy_vals]
    if "yaw" in axes:
        cmds += [("yaw", (0.0, 0.0, v), None) for v in wz_vals]
    if pose_meta:
        for axis, rng_key, k in (("height", "height_range", 0),
                                 ("pitch", "pitch_range", 1),
                                 ("roll", "roll_range", 2)):
            if axis not in axes:
                continue
            lo, hi = pose_meta[rng_key]
            for v in sorted({round(x, 6) for x in (lo, lo / 2, 0.0, hi / 2, hi)}):
                pose = [0.0, 0.0, 0.0]
                pose[k] = v
                cmds.append((axis, (0.0, 0.0, 0.0), tuple(pose)))
    return cmds


AXIS_CMDKEY = {"forward": "cmd_vx", "lateral": "cmd_vy", "yaw": "cmd_wz",
               "height": "cmd_h", "pitch": "cmd_pitch", "roll": "cmd_roll"}
AXIS_RESPKEY = {"forward": "vx_mean", "lateral": "vy_mean", "yaw": "yaw_mean",
                "height": "height_dev_meas", "pitch": "pitch_meas", "roll": "roll_meas"}
AXIS_LABEL = {"forward": "cmd vx [m/s]", "lateral": "cmd vy [m/s]", "yaw": "cmd wz [rad/s]",
              "height": "cmd height dev [m]", "pitch": "cmd pitch [rad]", "roll": "cmd roll [rad]"}

LINE_COLOR = "#1f77b4"
BAND_COLOR = "#1f77b4"


# --------------------------------------------------------------------------- #
# Aggregation across terrain + plotting.
# --------------------------------------------------------------------------- #
def _nanmean(vals):
    """Mean of the finite values, or NaN if there are none (no RuntimeWarning)."""
    a = np.asarray(list(vals), dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _agg_vs_cmd(rows, axis, ykey):
    """Group rows of one axis by command value, aggregate ``ykey`` across terrains.

    Returns (xs, mean, lo, hi) sorted by command. ``lo``/``hi`` are the min/max
    over the terrains run at that command — the terrain-sensitivity band. Groups
    where every terrain's value is NaN (e.g. ``cot`` at zero speed, ``progress_m``
    on the yaw axis) reduce to NaN — plotted as a gap, no warning.
    """
    xkey = AXIS_CMDKEY[axis]
    by = {}
    for r in rows:
        if r["axis"] != axis:
            continue
        by.setdefault(r[xkey], []).append(r.get(ykey, np.nan))
    xs = sorted(by)
    mean, lo, hi = [], [], []
    for x in xs:
        finite = np.asarray(by[x], dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            mean.append(finite.mean()); lo.append(finite.min()); hi.append(finite.max())
        else:
            mean.append(np.nan); lo.append(np.nan); hi.append(np.nan)
    return np.array(xs), np.array(mean), np.array(lo), np.array(hi)


AXIS_ERRKEY = {"forward": "vx_err_rms", "lateral": "vy_err_rms", "yaw": "yaw_err_rms",
               "height": "height_err_rms", "pitch": "pitch_err_rms", "roll": "roll_err_rms"}


def _plot_series(ax, rows, axis, ykey, color, label, ls="-", marker="o", band=True):
    """Plot one metric vs command: mean-over-terrain line + optional min–max band."""
    xs, mean, lo, hi = _agg_vs_cmd(rows, axis, ykey)
    if len(xs) == 0:
        return
    if band:
        d = hi - lo
        if np.any(np.isfinite(d) & (d > 1e-12)):
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(xs, mean, ls=ls, marker=marker, color=color, ms=3, lw=1.5, label=label)


def _finish(ax, axis, is_bottom, title=None):
    ax.axhline(0, color="0.85", lw=0.6); ax.axvline(0, color="0.85", lw=0.6)
    ax.grid(alpha=0.25)
    if title:
        ax.set_title(title, fontsize=10)
    if is_bottom:
        ax.set_xlabel(AXIS_LABEL[axis], fontsize=9)


def _simple_grid(rows, axes, panels, suptitle, outpath, ylim=None):
    """Grid figure: one row per (ykey, ylabel) panel, one column per swept axis."""
    import matplotlib.pyplot as plt
    nrows = len(panels)
    fig, axs = plt.subplots(nrows, len(axes), figsize=(4.7 * len(axes), 3.1 * nrows + 0.4),
                            squeeze=False)
    for ri, (yk, yl) in enumerate(panels):
        for ci, axis in enumerate(axes):
            ax = axs[ri][ci]
            _plot_series(ax, rows, axis, yk, LINE_COLOR, "mean over terrain")
            _finish(ax, axis, ri == nrows - 1, title=axis if ri == 0 else None)
            if ci == 0:
                ax.set_ylabel(yl, fontsize=9)
            if ylim:
                ax.set_ylim(*ylim)
    axs[0][0].legend(fontsize=8)
    fig.suptitle(suptitle); fig.tight_layout(); fig.savefig(outpath, dpi=130); plt.close(fig)


def _safe(s):
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in str(s))


def _pose_figure(rows, pose_axes, title, outdir):
    """Base-pose command tracking at zero velocity: response vs y=x per swept
    pose component (each at the trained limits + nominal), error RMS, survival."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, len(pose_axes), figsize=(4.7 * len(pose_axes), 10.0),
                            squeeze=False)
    for ci, axis in enumerate(pose_axes):
        ax = axs[0][ci]
        _plot_series(ax, rows, axis, AXIS_RESPKEY[axis], LINE_COLOR, "mean over terrain")
        xs, *_ = _agg_vs_cmd(rows, axis, AXIS_RESPKEY[axis])
        if len(xs):
            ax.plot([xs.min(), xs.max()], [xs.min(), xs.max()], "k--", lw=0.9,
                    alpha=0.5, label="ideal (y=x)")
        _finish(ax, axis, False, title=f"{axis} tracking")
        if ci == 0:
            ax.set_ylabel("measured (deviation frame)", fontsize=9)
        axe = axs[1][ci]
        _plot_series(axe, rows, axis, AXIS_ERRKEY[axis], "#d62728", "error RMS")
        _finish(axe, axis, False)
        if ci == 0:
            axe.set_ylabel("tracking error RMS", fontsize=9)
        axa = axs[2][ci]
        _plot_series(axa, rows, axis, "alive_frac", "#2ca02c", "upright fraction")
        axa.set_ylim(-0.03, 1.05)
        _finish(axa, axis, True)
        if ci == 0:
            axa.set_ylabel("upright fraction", fontsize=9)
    axs[0][0].legend(fontsize=8); axs[1][0].legend(fontsize=8)
    fig.suptitle(f"{title} — base-pose tracking at zero velocity "
                 "(swept to the trained limits; 0 = nominal)")
    fig.tight_layout(); fig.savefig(outdir / "pose_tracking.png", dpi=130); plt.close(fig)


def make_figures(rows, ts_logs, axes, title, outdir, effort_limits, pose_axes=()):
    import matplotlib.pyplot as plt
    leg_lim, wheel_lim = effort_limits
    if pose_axes:
        _pose_figure(rows, pose_axes, title, outdir)
    if not axes:
        return

    # 1) Survival. Band lower edge = worst terrain; any dip below 1.0 is a
    #    fall (alive_frac = fraction of the run upright).
    _simple_grid(
        rows, axes, [("alive_frac", "upright fraction\n(1 = no fall)")],
        f"{title} — SURVIVAL vs command  (band: worst→best terrain; dip below 1 = fall)",
        outdir / "survival.png", ylim=(-0.03, 1.05),
    )

    # 2) Tracking: response (top, vs y=x) + on-axis error RMS (bottom), per axis.
    fig, axs = plt.subplots(2, len(axes), figsize=(4.7 * len(axes), 7.4), squeeze=False)
    for ci, axis in enumerate(axes):
        ax = axs[0][ci]
        if axis in ("forward", "lateral"):
            _plot_series(ax, rows, axis, "v_cmd_world_mean", LINE_COLOR, "world along cmd")
            _plot_series(ax, rows, axis, AXIS_RESPKEY[axis], "#ff7f0e",
                         "head-on (body)" if axis == "forward" else "body frame",
                         ls="--", band=False)
            xs, *_ = _agg_vs_cmd(rows, axis, "v_cmd_world_mean")
        else:
            _plot_series(ax, rows, axis, AXIS_RESPKEY[axis], LINE_COLOR, "mean over terrain")
            xs, *_ = _agg_vs_cmd(rows, axis, AXIS_RESPKEY[axis])
        if len(xs):
            ax.plot([xs.min(), xs.max()], [xs.min(), xs.max()], "k--", lw=0.9, alpha=0.5, label="ideal (y=x)")
        _finish(ax, axis, False, title=f"{axis} tracking")
        if ci == 0:
            ax.set_ylabel("measured (world vs body)", fontsize=9)
        axe = axs[1][ci]
        _plot_series(axe, rows, axis, AXIS_ERRKEY[axis], "#d62728", "error RMS")
        _finish(axe, axis, True)
        if ci == 0:
            axe.set_ylabel("tracking error RMS", fontsize=9)
    axs[0][0].legend(fontsize=8); axs[1][0].legend(fontsize=8)
    fig.suptitle(f"{title} — velocity tracking: world along cmd vs head-on (top), error RMS (bottom)")
    fig.tight_layout(); fig.savefig(outdir / "tracking.png", dpi=130); plt.close(fig)

    # 3) Stability: how hard the base is thrown around.
    _simple_grid(
        rows, axes, [("pitch_rms", "pitch RMS (grav-x)"),
                     ("roll_rms", "roll RMS (grav-y)"),
                     ("height_std", "base-height std [m]")],
        f"{title} — body stability vs command", outdir / "stability.png",
    )

    # 4) Torque: leg/wheel mean & peak vs the actuator limit, plus torque-rate.
    fig, axs = plt.subplots(3, len(axes), figsize=(4.7 * len(axes), 10.0), squeeze=False)
    for ci, axis in enumerate(axes):
        al = axs[0][ci]
        _plot_series(al, rows, axis, "leg_tau_mean", LINE_COLOR, "mean")
        _plot_series(al, rows, axis, "leg_tau_peak", "#ff7f0e", "peak", ls="--", marker="", band=False)
        al.axhline(leg_lim, color="0.4", ls=":", lw=1.0, label=f"limit {leg_lim:g}")
        _finish(al, axis, False, title=axis)
        if ci == 0:
            al.set_ylabel("leg |torque| [N·m]", fontsize=9)
        aw = axs[1][ci]
        _plot_series(aw, rows, axis, "wheel_tau_mean", LINE_COLOR, "mean")
        _plot_series(aw, rows, axis, "wheel_tau_peak", "#ff7f0e", "peak", ls="--", marker="", band=False)
        aw.axhline(wheel_lim, color="0.4", ls=":", lw=1.0, label=f"limit {wheel_lim:g}")
        _finish(aw, axis, False)
        if ci == 0:
            aw.set_ylabel("wheel |torque| [N·m]", fontsize=9)
        ar = axs[2][ci]
        _plot_series(ar, rows, axis, "leg_tau_rate_mean", LINE_COLOR, "leg")
        _plot_series(ar, rows, axis, "wheel_tau_rate_mean", "#2ca02c", "wheel", band=False)
        _finish(ar, axis, True)
        if ci == 0:
            ar.set_ylabel("torque-rate [N·m/s]", fontsize=9)
    for a in (axs[0][0], axs[1][0], axs[2][0]):
        a.legend(fontsize=7)
    fig.suptitle(f"{title} — torque: mean & peak vs actuator limit, and torque-rate")
    fig.tight_layout(); fig.savefig(outdir / "torque.png", dpi=130); plt.close(fig)

    # 5) Wheels: speed & slip (wheel torque lives in torque.png).
    _simple_grid(
        rows, axes, [("wheel_speed_mean", "wheel speed |ω| [rad/s]"),
                     ("wheel_slip_mean", "wheel slip |ωr − v| [m/s]")],
        f"{title} — wheel behaviour vs command", outdir / "wheels.png",
    )

    # 6) Effort: power (defined everywhere) and cost of transport (nan at v≈0).
    _simple_grid(
        rows, axes, [("power_mean", "mech power Σ|τ·ω| [W]"),
                     ("cot", "cost of transport [-]")],
        f"{title} — power & efficiency vs command", outdir / "effort.png",
    )

    # 7) Progress / climb.
    _simple_grid(
        rows, axes, [("progress_m", "progress along cmd [m]"),
                     ("ascent_m", "height gained [m]")],
        f"{title} — progress / climb vs command", outdir / "progress.png",
    )

    # 8) Smoothness: sim2real red flags the other plots hide.
    _simple_grid(
        rows, axes, [("action_rate_mean", "action rate |Δa|"),
                     ("jerk_mean", "action jerk Σ(Δ²a)²")],
        f"{title} — action smoothness vs command (sim2real)", outdir / "smoothness.png",
    )

    # 9) GRF: weight-normalized total (~1 in steady state), single-wheel
    #    PHYSICS-rate peak (structural loading), variability, load asymmetry.
    fig, axs = plt.subplots(4, len(axes), figsize=(4.7 * len(axes), 12.8), squeeze=False)
    grf_panels = [("grf_norm", "total GRF / weight [-]"),
                  ("grf_foot_peak", "per-wheel peak GRF [N]"),
                  ("grf_total_std", "GRF std [N]"),
                  ("grf_asym", "wheel-load asymmetry [-]")]
    for ri, (yk, yl) in enumerate(grf_panels):
        for ci, axis in enumerate(axes):
            ax = axs[ri][ci]
            _plot_series(ax, rows, axis, yk, LINE_COLOR, "mean over terrain")
            if yk == "grf_norm":
                ax.axhline(1.0, color="0.4", ls=":", lw=1.0, label="static weight")
            _finish(ax, axis, ri == len(grf_panels) - 1, title=axis if ri == 0 else None)
            if ci == 0:
                ax.set_ylabel(yl, fontsize=9)
    axs[0][0].legend(fontsize=8)
    fig.suptitle(f"{title} — ground reaction force: total vs weight, per-wheel peak, asymmetry")
    fig.tight_layout(); fig.savefig(outdir / "grf.png", dpi=130); plt.close(fig)

    # 10) Time series: nominal vs peak forward command (clean vs edge).
    kinds = [k for k in ("nominal", "peak") if any(k in v for v in ts_logs.values())]
    if kinds:
        fig, axs = plt.subplots(4, len(kinds), figsize=(5.6 * len(kinds), 10.4),
                                squeeze=False, sharex=True)
        series = [("v_cmd_w", "v along cmd [m/s]"), ("wheel_speed", "wheel |ω| [rad/s]"),
                  ("leg_tau_abs", "|torque| [N·m]"), ("grf_total", "total GRF [N]")]
        for ci, kind in enumerate(kinds):
            recs = [v[kind] for v in ts_logs.values() if kind in v]
            logs = [r["log"] for r in recs]
            n = min(len(lg["t"]) for lg in logs)
            t = logs[0]["t"][:n]
            cvx = recs[0]["cmd_vx"]
            for ri, (k, yl) in enumerate(series):
                ax = axs[ri][ci]
                use_k = k if k in logs[0] and np.all(np.isfinite(logs[0][k][:n])) else ("vx" if k == "v_cmd_w" else k)
                stack = np.vstack([lg[use_k][:n] for lg in logs])
                lbl = "world along cmd" if (ri == 0 and use_k == "v_cmd_w") else "mean over terrain"
                ax.plot(t, stack.mean(0), color=LINE_COLOR, lw=1.4, label=lbl)
                if stack.shape[0] > 1:
                    ax.fill_between(t, stack.min(0), stack.max(0), color=BAND_COLOR, alpha=0.15, lw=0)
                ax.grid(alpha=0.25)
                if ci == 0:
                    ax.set_ylabel(yl, fontsize=9)
            vx_stack = np.vstack([lg["vx"][:n] for lg in logs])
            axs[0][ci].plot(t, vx_stack.mean(0), color="#ff7f0e", lw=1.1, ls=":", label="head-on (body vx)")
            ws = np.vstack([lg["wheel_tau_abs"][:n] for lg in logs])
            axs[2][ci].plot(t, ws.mean(0), color="#d62728", lw=1.0, ls="--", label="wheel |torque|")
            axs[0][ci].axhline(cvx, color="k", ls="--", lw=0.8, label=f"cmd vx={cvx:g}")
            axs[0][ci].set_title(f"{kind} — forward vx={cvx:g} m/s", fontsize=10)
            axs[3][ci].set_xlabel("time [s]", fontsize=9)
        axs[2][0].set_ylabel("|torque| [N·m]\n(blue=leg, red=wheel)", fontsize=9)
        axs[0][0].legend(fontsize=7); axs[2][0].legend(fontsize=7)
        fig.suptitle(f"{title} — time series: nominal vs peak forward command (world vs head-on)")
        fig.tight_layout(); fig.savefig(outdir / "timeseries.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# CSV.
# --------------------------------------------------------------------------- #
def write_runs_csv(rows, path):
    if not rows:
        return
    keys = ["terrain", "axis", "cmd_vx", "cmd_vy", "cmd_wz", "cmd_h", "cmd_pitch", "cmd_roll"]
    keys += [k for k in rows[0] if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


SUMMARY_KEYS = ["v_headon_mean", "v_cmd_world_mean", "drift_gap_mps", "vx_err_rms", "yaw_err_rms", "track_lin_exp",
                "heading_drift_deg", "max_heading_drift_deg", "sideways_drift_m", "side_per_100m",
                "sideways_drift_max_m", "self_collisions", "non_wheel_ground",
                "leg_tau_mean", "wheel_tau_mean",
                "leg_tau_rate_mean", "wheel_tau_rate_mean", "wheel_speed_mean", "wheel_slip_mean",
                "cot", "power_mean", "pitch_rms", "height_std", "progress_m", "ascent_m",
                "height_err_rms", "pitch_err_rms", "roll_err_rms",
                "grf_norm", "grf_foot_peak", "grf_asym", "alive_frac"]


def write_summary_csv(rows, terrains, path):
    """Per-terrain means (raw data) + an aggregate-over-terrain row."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["terrain", "n_runs"] + [f"{k}_mean" for k in SUMMARY_KEYS])
        per_terr = []
        for terr in terrains:
            sub = [r for r in rows if r["terrain"] == terr]
            if not sub:
                continue
            vals = [_nanmean([r.get(k, np.nan) for r in sub]) for k in SUMMARY_KEYS]
            per_terr.append(vals)
            w.writerow([terr, len(sub)] + [f"{v:.5g}" for v in vals])
        # aggregate: mean over the per-terrain means (matches the graph band's centre)
        if per_terr:
            agg = [_nanmean([row[i] for row in per_terr]) for i in range(len(SUMMARY_KEYS))]
            w.writerow(["AGG(mean over terrain)", len(rows)] + [f"{v:.5g}" for v in agg])


# --------------------------------------------------------------------------- #
# Terrain resolution.
# --------------------------------------------------------------------------- #
def terrain_to_token(name, stair_height, uneven_height, drop_height=scenebuild.DROP_HEIGHT,
                     stair_angle=None, step_height=None):
    if name == "flat":
        return "flat"
    if name == "stairs":
        if stair_angle is not None:
            return f"stairs:{stair_height}:{stair_angle:g}"
        return "stairs" if abs(stair_height - 0.08) < 1e-9 else f"stairs:{stair_height}"
    if name == "steps":
        sh = stair_height if step_height is None else step_height
        return "steps" if abs(sh - 0.08) < 1e-9 else f"steps:{sh}"
    if name == "uneven":
        return "uneven" if abs(uneven_height - 0.06) < 1e-9 else f"uneven:{uneven_height}"
    if name == "drop":
        return ("drop" if abs(drop_height - scenebuild.DROP_HEIGHT) < 1e-9
                else f"drop:{drop_height}")
    raise ValueError(name)


def terrain_spawn_dz(name, drop_height):
    """Height of the surface the robot spawns on, above the world floor [m].

    Only ``drop`` starts off the floor: its deck top sits ``drop_height`` up.
    """
    return float(drop_height) if name == "drop" else 0.0


def expand_terrains(selected):
    # 'all' is the steady-state battery (no stairs or cliff drops; request those
    # explicitly via --terrain stairs / --terrain drop if needed).
    order = ["flat", "uneven", "steps"]
    out = []
    for t in selected:
        for name in (order if t == "all" else [t]):
            if name not in out:
                out.append(name)
    return out


# --------------------------------------------------------------------------- #
# Live viewer.
# --------------------------------------------------------------------------- #
def _setup_viewer_cam(viewer, model, base_id):
    """Lock the viewer camera onto the robot (MJCF 'tracking' cam, else track base)."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "tracking")
    if cam_id >= 0:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = cam_id
    else:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_id
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0


# --------------------------------------------------------------------------- #
# Tough domain randomisation & parallel worker execution.
# --------------------------------------------------------------------------- #
_WORKER_RT: PolicyRuntime | None = None

_CORNERS_BOX = (
    ("FL", 0.07, 0.07, 0.14),
    ("FR", 0.07, -0.07, 0.14),
    ("RL", -0.07, 0.07, 0.14),
    ("RR", -0.07, -0.07, 0.14),
)


def _sample_dr_params(args, axis: str, cmd, spawn_yaw: float, job_idx: int) -> dict:
    """Resolve physical / sensor DR settings for one rollout (deterministic by seed)."""
    rng = np.random.default_rng(args.dr_seed + job_idx)
    tough = bool(args.tough_dr)
    payload_kg = float(args.payload_kg if args.payload_kg > 0.0 else (10.0 if tough else 0.0))

    # Bias tough-DR COM sampling toward the 3D top corners (45%) while still
    # covering the interior uniform box (55%). Explicit --payload-com-* wins.
    hit_corner = tough and (rng.random() < 0.45)
    c_idx = int(rng.integers(0, len(_CORNERS_BOX))) if hit_corner else 0
    _, cx_c, cy_c, cz_c = _CORNERS_BOX[c_idx]
    com_x = (float(args.payload_com_x) if args.payload_com_x is not None
             else (cx_c if hit_corner else (round(float(rng.uniform(-0.07, 0.07)), 4) if tough else 0.0)))
    com_y = (float(args.payload_com_y) if args.payload_com_y is not None
             else (cy_c if hit_corner else (round(float(rng.uniform(-0.07, 0.07)), 4) if tough else 0.0)))
    com_z = (float(args.payload_com_z) if args.payload_com_z is not None
             else (cz_c if hit_corner else (round(float(rng.uniform(0.06, 0.14)), 4) if tough else 0.10)))

    friction = (float(args.friction) if args.friction is not None
                else (round(float(rng.uniform(0.25, 1.25)), 3) if tough else None))
    sim_dt = (float(args.sim_timestep) if args.sim_timestep is not None
              else (float(rng.choice([0.0005, 0.005, 0.01])) if tough else None))
    soft_tc = (float(args.soft_time_const) if args.soft_time_const is not None
               else (round(float(rng.uniform(0.025, 0.06)), 4) if (tough and rng.random() < 0.5) else None))

    cx, cy, _ = float(cmd[0]), float(cmd[1]), float(cmd[2])
    cmd_norm = math.hypot(cx, cy)
    if cmd_norm > 1e-6:
        cs, sn = math.cos(spawn_yaw), math.sin(spawn_yaw)
        wdir_x = (cs * cx - sn * cy) / cmd_norm
        wdir_y = (sn * cx + cs * cy) / cmd_norm
        perp_x, perp_y = -wdir_y, wdir_x
    else:
        wdir_x, wdir_y = math.cos(spawn_yaw), math.sin(spawn_yaw)
        perp_x, perp_y = -wdir_y, wdir_x

    push = None
    push_n = 0.0
    n_pushes = 0
    if abs(args.push_force) > 1e-6:
        push_n = float(args.push_force)
        push = [(float(args.push_at), float(args.push_dur),
                 push_n * perp_x, push_n * perp_y)]
        n_pushes = 1
    elif tough and axis in ("forward", "lateral", "yaw") and args.duration > 3.5:
        pushes = []
        mag1 = round(float(rng.uniform(195.0, 255.0)), 1)
        s1 = -1.0 if rng.random() < 0.5 else 1.0
        dur1 = round(float(rng.uniform(0.10, 0.12)), 2)
        obl1 = float(rng.uniform(-0.35, 0.35))
        dir1_x = s1 * perp_x + obl1 * wdir_x
        dir1_y = s1 * perp_y + obl1 * wdir_y
        dn1 = math.hypot(dir1_x, dir1_y) or 1.0
        t_lo = min(max(args.transient + 0.15, 2.4), args.duration - 1.5)
        t_hi = max(t_lo + 0.1, min(3.8, args.duration - 1.2))
        t1 = round(float(rng.uniform(t_lo, t_hi)), 2)
        pushes.append((t1, dur1, mag1 * dir1_x / dn1, mag1 * dir1_y / dn1))
        push_n = s1 * mag1
        if args.duration >= 7.0:
            mag2 = round(float(rng.uniform(195.0, 255.0)), 1)
            s2 = -s1 if rng.random() < 0.7 else s1
            dur2 = round(float(rng.uniform(0.10, 0.12)), 2)
            obl2 = float(rng.uniform(-0.35, 0.35))
            dir2_x = s2 * perp_x + obl2 * wdir_x
            dir2_y = s2 * perp_y + obl2 * wdir_y
            dn2 = math.hypot(dir2_x, dir2_y) or 1.0
            t2_lo = max(t1 + 0.9, 4.6)
            t2_hi = max(t2_lo + 0.1, args.duration - 1.1)
            if t2_lo < args.duration - 0.8:
                t2 = round(float(rng.uniform(t2_lo, t2_hi)), 2)
                pushes.append((t2, dur2, mag2 * dir2_x / dn2, mag2 * dir2_y / dn2))
        push = pushes
        n_pushes = len(pushes)

    gyro_noise = float(args.gyro_noise if args.gyro_noise > 0.0 else (0.05 if tough else 0.0))
    cmd_jitter = float(args.cmd_jitter if args.cmd_jitter > 0.0 else (0.03 if tough else 0.0))
    joint_noise = float(args.joint_noise if args.joint_noise > 0.0 else (0.05 if tough else 0.0))
    delay_steps = (int(args.action_delay) if args.action_delay is not None
                   else (int(rng.choice([0, 0, 1])) if tough else 0))
    imu_bias_deg = (
        (float(args.imu_bias_deg[0]), float(args.imu_bias_deg[1]))
        if args.imu_bias_deg is not None
        else ((round(float(rng.uniform(-1.5, 1.5)), 2),
               round(float(rng.uniform(-1.5, 1.5)), 2))
              if (tough and rng.random() < 0.5) else (0.0, 0.0))
    )
    gyro_bias = (
        tuple(float(v) for v in args.gyro_bias)
        if args.gyro_bias is not None
        else ((round(float(rng.uniform(-0.02, 0.02)), 3),
               round(float(rng.uniform(-0.02, 0.02)), 3),
               round(float(rng.uniform(-0.04, 0.04)), 3))
              if (tough and rng.random() < 0.5) else (0.0, 0.0, 0.0))
    )

    return {
        "seed": int(args.dr_seed + job_idx),
        "payload_kg": payload_kg,
        "com_x": com_x if payload_kg > 0.0 else 0.0,
        "com_y": com_y if payload_kg > 0.0 else 0.0,
        "com_z": com_z if payload_kg > 0.0 else 0.10,
        "friction": friction,
        "sim_dt": sim_dt,
        "soft_tc": soft_tc,
        "push": push,
        "push_N": push_n,
        "n_pushes": n_pushes,
        "gyro_noise": gyro_noise,
        "cmd_jitter": cmd_jitter,
        "joint_noise": joint_noise,
        "action_delay_steps": delay_steps,
        "imu_bias_deg": imu_bias_deg,
        "gyro_bias": gyro_bias,
    }


def _execute_rollout_task(rt: PolicyRuntime, task: dict, model_cache: dict | None = None,
                          viewer=None) -> tuple[dict, dict | None]:
    """Execute one eval task (used both in-process and by multiprocessing workers)."""
    dr = task["dr"]
    cache_key = (
        task["terrain_path"], dr["payload_kg"], dr["com_x"], dr["com_y"], dr["com_z"],
        dr["friction"], dr["sim_dt"], dr["soft_tc"],
    )
    if model_cache is not None and cache_key in model_cache:
        model, data, idx, probe = model_cache[cache_key]
    else:
        model = load_model(
            task["terrain_path"], dr["payload_kg"], dr["com_z"], dr["com_x"], dr["com_y"],
            friction=dr["friction"], sim_timestep=dr["sim_dt"], soft_time_const=dr["soft_tc"],
        )
        data = mujoco.MjData(model)
        idx = index_model(model)
        probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
        if model_cache is not None and not task["dr_varies_model"]:
            model_cache[cache_key] = (model, data, idx, probe)

    rt.spawn_yaw = float(task["spawn_yaw"])
    cmd = task["cmd"]
    sum_cmd = task.get("summary_cmd", cmd)
    pose = task["pose"]
    pose_used = np.asarray(pose, dtype=np.float32) if pose is not None else rt.cmd_pose
    rng = np.random.default_rng(dr["seed"]) if (
        dr["gyro_noise"] > 0.0 or dr["cmd_jitter"] > 0.0 or dr["joint_noise"] > 0.0
    ) else None

    imu_bias = dr.get("imu_bias_deg", (0.0, 0.0))
    gyro_bias = dr.get("gyro_bias", (0.0, 0.0, 0.0))
    delay_steps = int(dr.get("action_delay_steps", 0))
    cmd_sched = task.get("cmd_schedule")

    log = rollout(
        model, data, rt, idx, cmd, task["duration"], viewer=viewer,
        probe=probe, cmd_pose=pose, spawn_dz=task["spawn_dz"],
        push=dr["push"], gyro_noise_std=dr["gyro_noise"],
        cmd_jitter_std=dr["cmd_jitter"], joint_noise_std=dr["joint_noise"], rng=rng,
        action_delay_steps=delay_steps, imu_bias_deg=imu_bias,
        gyro_bias=gyro_bias, cmd_schedule=cmd_sched,
    )
    s = summarize(
        log, sum_cmd, idx.mass, idx.wheel_radius, rt.policy_dt,
        task["transient"], rt.spawn_yaw,
        cmd_pose=(pose_used if rt.has_pose_cmd else None),
        nominal_height=task["nominal_h"],
    )
    survive_ok = (not s.get("fell")) and (s.get("self_collisions", 0) == 0)
    check_drift = bool(task.get("check_drift", abs(cmd[2]) < 1e-6 and math.hypot(cmd[0], cmd[1]) > 1e-6 and not cmd_sched))
    if check_drift:
        hd = s.get("heading_drift_deg", float("nan"))
        sd100 = s.get("side_per_100m", float("nan"))
        prog = s.get("progress_m", float("nan"))
        drift_ok = bool(
            survive_ok
            and np.isfinite(hd) and abs(hd) <= 5.0
            and np.isfinite(sd100) and abs(sd100) <= 5.0
            and np.isfinite(prog) and prog >= 1.0
        )
    else:
        drift_ok = bool(survive_ok)

    gb_arr = (gyro_bias, gyro_bias, gyro_bias) if isinstance(gyro_bias, (int, float)) else gyro_bias
    row = {
        "terrain": task["terrain"], "axis": task["axis"],
        "group": task.get("group", ""), "case": task.get("case", ""),
        "cmd_vx": sum_cmd[0], "cmd_vy": sum_cmd[1], "cmd_wz": sum_cmd[2],
        "cmd_h": float(pose_used[0]), "cmd_pitch": float(pose_used[1]),
        "cmd_roll": float(pose_used[2]),
        "payload_kg": dr["payload_kg"], "com_x": dr["com_x"], "com_y": dr["com_y"],
        "com_z": dr["com_z"], "mu": dr["friction"] if dr["friction"] is not None else 0.8,
        "sim_dt": dr["sim_dt"] if dr["sim_dt"] is not None else float(model.opt.timestep),
        "soft_tc": dr["soft_tc"] if dr["soft_tc"] is not None else 0.02,
        "push_N": dr["push_N"], "n_pushes": dr.get("n_pushes", 0),
        "delay_steps": delay_steps,
        "imu_bias_deg": float(max(abs(imu_bias[0]), abs(imu_bias[1]))),
        "gyro_bias_rps": float(max(abs(x) for x in gb_arr)),
        "check_drift": check_drift,
        "drift_pass": drift_ok,
        **s,
    }
    ts_rec = ({"terrain": task["terrain"], "kind": task["ts_kind"], "log": log, "cmd_vx": sum_cmd[0]}
              if task["ts_kind"] is not None else None)
    return row, ts_rec


def _worker_init(label: str, policy_path: str, deploy_cfg: str | None, legacy: bool,
                 cmd_pose, height_min: float, args_dict: dict) -> None:
    global _WORKER_RT
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import io
    import contextlib
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    with contextlib.redirect_stdout(io.StringIO()):
        _WORKER_RT = build_runtime(
            label, policy_path, deploy_cfg, legacy, cmd_pose,
            height_min=height_min, actuator_args=argparse.Namespace(**args_dict),
        )


def _worker_exec(task: dict) -> tuple[dict, dict | None]:
    return _execute_rollout_task(_WORKER_RT, task, model_cache=None, viewer=None)


def _print_max_vx_summary(rows: list[dict], terrains: list[str]) -> None:
    fwd_pos = [r for r in rows if r["axis"] == "forward" and r["cmd_vx"] > 0]
    if not fwd_pos:
        return
    total = len(rows)
    falls_all = sum(1 for r in rows if r.get("fell"))
    sc_all = sum(1 for r in rows if r.get("self_collisions", 0) > 0)
    nwg_all = sum(1 for r in rows if r.get("non_wheel_ground", 0) > 0)
    ok_nofall = [r for r in fwd_pos if not r.get("fell")]
    ok_clean = [r for r in ok_nofall if r.get("self_collisions", 0) == 0]

    print("\n[eval] === MAX VX / WORLD-FRAME DRIFT SUMMARY ===")
    print(f"  overall battery : {total} runs | falls={falls_all} | "
          f"self_collision_runs={sc_all} | non_wheel_ground_runs={nwg_all}")
    for tag, pool in (("no-fall", ok_nofall), ("clean (no-fall & no-self-col)", ok_clean)):
        if not pool:
            print(f"  {tag:31s} : NONE survived positive forward sweep")
            continue
        best_h = max(pool, key=lambda r: r.get("v_headon_mean", float("-inf")))
        best_w = max(pool, key=lambda r: r.get("v_cmd_world_mean", float("-inf")))
        print(
            f"  {tag:31s} |\n"
            f"    Metric 1 head-on v (body +X)       : max_mean={best_h['v_headon_mean']:.2f} m/s "
            f"(peak={best_h.get('v_headon_peak', float('nan')):.2f}) at {best_h['terrain']} cmd={best_h['cmd_vx']:g} m/s "
            f"[world_cmd={best_h.get('v_cmd_world_mean', float('nan')):.2f} m/s, "
            f"gap={best_h.get('drift_gap_mps', float('nan')):+.2f}, "
            f"drift={best_h.get('heading_drift_deg', float('nan')):+.1f} deg, "
            f"side100={best_h.get('side_per_100m', float('nan')):+.2f} m]\n"
            f"    Metric 2 v along cmd (world frame) : max_mean={best_w.get('v_cmd_world_mean', float('nan')):.2f} m/s "
            f"(peak={best_w.get('v_cmd_world_peak', float('nan')):.2f}) at {best_w['terrain']} cmd={best_w['cmd_vx']:g} m/s "
            f"[head-on={best_w['v_headon_mean']:.2f} m/s, "
            f"gap={best_w.get('drift_gap_mps', float('nan')):+.2f}, "
            f"drift={best_w.get('heading_drift_deg', float('nan')):+.1f} deg, "
            f"side100={best_w.get('side_per_100m', float('nan')):+.2f} m]"
        )

    print("  per-terrain forward (no-fall runs):")
    for t in terrains:
        sub_all = [r for r in fwd_pos if r["terrain"] == t]
        sub_ok = [r for r in sub_all if not r.get("fell")]
        if not sub_all:
            continue
        t_falls = sum(1 for r in sub_all if r.get("fell"))
        t_sc = sum(1 for r in sub_all if r.get("self_collisions", 0) > 0)
        t_nwg = sum(1 for r in sub_all if r.get("non_wheel_ground", 0) > 0)
        if not sub_ok:
            print(f"    {t:8s} | FELL ON ALL {len(sub_all)} fwd runs (sc={t_sc} gnd={t_nwg})")
            continue
        bh = max(sub_ok, key=lambda r: r.get("v_headon_mean", float("-inf")))
        bw = max(sub_ok, key=lambda r: r.get("v_cmd_world_mean", float("-inf")))
        max_hd = max((abs(r.get("max_heading_drift_deg", 0.0)) for r in sub_ok if np.isfinite(r.get("max_heading_drift_deg", float("nan")))), default=float("nan"))
        max_s100 = max((abs(r.get("side_per_100m", 0.0)) for r in sub_ok if np.isfinite(r.get("side_per_100m", float("nan")))), default=float("nan"))
        print(
            f"    {t:8s} | headon={bh['v_headon_mean']:5.2f} (cmd {bh['cmd_vx']:g}) | "
            f"v_cmd_w={bw.get('v_cmd_world_mean', float('nan')):5.2f} (cmd {bw['cmd_vx']:g}) | "
            f"worst|head|={max_hd:5.1f} deg | worst|s100|={max_s100:5.2f} m | "
            f"falls={t_falls}/{len(sub_all)} sc={t_sc} gnd={t_nwg}"
        )


def _stress_dr(
    payload_kg: float,
    com_xyz: tuple[float, float, float],
    friction: float | None = 0.8,
    sim_dt: float | None = 0.0005,
    soft_tc: float | None = None,
    push=None,
    push_n: float = 0.0,
    delay: int = 0,
    imu_bias_deg: tuple[float, float] = (0.0, 0.0),
    gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    noise: bool = False,
    seed: int = 42,
) -> dict:
    return {
        "seed": int(seed),
        "payload_kg": float(payload_kg),
        "com_x": float(com_xyz[0]) if payload_kg > 0.0 else 0.0,
        "com_y": float(com_xyz[1]) if payload_kg > 0.0 else 0.0,
        "com_z": float(com_xyz[2]) if payload_kg > 0.0 else 0.10,
        "friction": friction,
        "sim_dt": sim_dt,
        "soft_tc": soft_tc,
        "push": push,
        "push_N": float(push_n),
        "n_pushes": len(push) if push else 0,
        "gyro_noise": 0.05 if noise else 0.0,
        "cmd_jitter": 0.03 if noise else 0.0,
        "joint_noise": 0.05 if noise else 0.0,
        "action_delay_steps": int(delay),
        "imu_bias_deg": imu_bias_deg,
        "gyro_bias": gyro_bias,
    }


def _build_stress_tasks(args, terrain_paths: dict, nominal_h: float) -> list[dict]:
    """Build deterministic extreme-corner drift & compounded adversarial stress suite."""
    base_kg = float(args.payload_kg) if args.payload_kg > 0.0 else 10.0
    hi_kg = max(12.0, base_kg + 2.0)
    tasks: list[dict] = []
    job_idx = 0

    def _add(group: str, case: str, terrain: str, axis: str, cmd: tuple[float, float, float],
             duration: float, transient: float, dr: dict, *,
             check_drift: bool = True, cmd_schedule=None, summary_cmd=None) -> None:
        nonlocal job_idx
        c_dir = summary_cmd if summary_cmd is not None else cmd
        syaw = (float(-np.arctan2(c_dir[1], c_dir[0]))
                if (abs(c_dir[0]) > 1e-9 or abs(c_dir[1]) > 1e-9) else 0.0)
        tasks.append({
            "job_idx": job_idx,
            "group": group,
            "case": case,
            "terrain": terrain,
            "terrain_path": str(terrain_paths[terrain]),
            "spawn_dz": 0.0,
            "spawn_yaw": syaw,
            "axis": axis,
            "cmd": tuple(float(x) for x in cmd),
            "summary_cmd": tuple(float(x) for x in c_dir),
            "cmd_schedule": cmd_sched_norm(cmd_schedule),
            "pose": None,
            "duration": float(duration),
            "transient": float(transient),
            "nominal_h": nominal_h,
            "ts_kind": None,
            "check_drift": bool(check_drift),
            "dr": dr,
            "dr_varies_model": True,
        })
        job_idx += 1

    def cmd_sched_norm(sched):
        return [(float(t), tuple(float(x) for x in cv)) for t, cv in sched] if sched else None

    # --- Group A: Clean extreme-corner flat drift matrix (12 s, 0 push) ---
    corner_specs = [
        ("0kg_nom", 0.0, (0.0, 0.0, 0.10)),
        (f"{base_kg:g}kg_ctr", base_kg, (0.0, 0.0, 0.14)),
    ]
    for cname, cx, cy, cz in _CORNERS_BOX:
        corner_specs.append((f"{base_kg:g}kg_{cname}", base_kg, (cx, cy, cz)))
    for cname, cx, cy, cz in _CORNERS_BOX:
        corner_specs.append((f"{hi_kg:g}kg_{cname}", hi_kg, (cx, cy, cz)))

    for case, kg, com in corner_specs:
        for v in (3.0, 5.5, 7.0):
            _add("corner_drift_flat", case, "flat", "forward", (v, 0.0, 0.0), 12.0, 2.5,
                 _stress_dr(kg, com, friction=0.8, sim_dt=0.0005, seed=args.dr_seed + job_idx),
                 check_drift=True)

    # Coarse timestep integrator check (dt=0.01) across all 4 12 kg corners
    for cname, cx, cy, cz in _CORNERS_BOX:
        _add("corner_drift_flat", f"{hi_kg:g}kg_corners_dt01", "flat", "forward", (5.5, 0.0, 0.0), 12.0, 2.5,
             _stress_dr(hi_kg, (cx, cy, cz), friction=0.8, sim_dt=0.01, seed=args.dr_seed + job_idx),
             check_drift=True)

    # --- Group B: Extreme corners over discrete steps (+-10 cm) & uneven terrain ---
    _add("corner_terrain", f"{base_kg:g}kg_ctr_steps", "steps", "forward", (3.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, (0.0, 0.0, 0.14), friction=0.8, sim_dt=0.0005, seed=args.dr_seed + job_idx),
         check_drift=True)
    for cname, cx, cy, cz in _CORNERS_BOX:
        for v in (2.5, 4.0):
            _add("corner_terrain", f"{base_kg:g}kg_{cname}_steps", "steps", "forward", (v, 0.0, 0.0), 8.0, 2.0,
                 _stress_dr(base_kg, (cx, cy, cz), friction=0.8, sim_dt=0.0005, seed=args.dr_seed + job_idx),
                 check_drift=True)
    for cname, cx, cy, cz in (_CORNERS_BOX[0], _CORNERS_BOX[3]):  # FL + RR on uneven
        _add("corner_terrain", f"{base_kg:g}kg_{cname}_uneven", "uneven", "forward", (3.0, 0.0, 0.0), 8.0, 2.0,
             _stress_dr(base_kg, (cx, cy, cz), friction=0.8, sim_dt=0.0005, seed=args.dr_seed + job_idx),
             check_drift=True)

    # --- Group C: Compounded adversarial stress matrix ---
    # 1. Ice / very low friction mu=0.25 with 10 kg FL corner (+ push variant)
    fl, fr, rl, rr = _CORNERS_BOX[0][1:], _CORNERS_BOX[1][1:], _CORNERS_BOX[2][1:], _CORNERS_BOX[3][1:]
    for v in (3.0, 5.5):
        _add("adv_stress", "ice_mu025_10kg_FL_flat", "flat", "forward", (v, 0.0, 0.0), 10.0, 2.5,
             _stress_dr(base_kg, fl, friction=0.25, sim_dt=0.0005, seed=args.dr_seed + job_idx),
             check_drift=True)
    _add("adv_stress", "ice_mu025_10kg_FL_push", "flat", "forward", (3.5, 0.0, 0.0), 9.0, 2.0,
         _stress_dr(base_kg, fl, friction=0.25, sim_dt=0.0005,
                    push=[(3.0, 0.10, 0.0, 220.0)], push_n=220.0, seed=args.dr_seed + job_idx),
         check_drift=False)

    # 2. Extreme friction bounds on +-10 cm steps with corners
    _add("adv_stress", "steps_mu030_10kg_FR", "steps", "forward", (3.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fr, friction=0.30, sim_dt=0.0005, seed=args.dr_seed + job_idx),
         check_drift=True)
    _add("adv_stress", "steps_mu125_12kg_RR", "steps", "forward", (3.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(hi_kg, rr, friction=1.25, sim_dt=0.0005, seed=args.dr_seed + job_idx),
         check_drift=True)

    # 3. Double alternating 250 N pushes on 12 kg corners
    for v in (4.5, 6.5):
        _add("adv_stress", "dblpush_250N_12kg_FL_flat", "flat", "forward", (v, 0.0, 0.0), 9.0, 2.0,
             _stress_dr(hi_kg, fl, friction=0.8, sim_dt=0.0005,
                        push=[(2.5, 0.12, 0.0, 250.0), (5.2, 0.12, 0.0, -250.0)], push_n=250.0,
                        seed=args.dr_seed + job_idx),
             check_drift=False)
    _add("adv_stress", "dblpush_250N_12kg_RL_steps", "steps", "forward", (3.0, 0.0, 0.0), 9.0, 2.0,
         _stress_dr(hi_kg, rl, friction=0.8, sim_dt=0.0005,
                    push=[(2.5, 0.12, 0.0, 220.0), (5.2, 0.12, 0.0, -220.0)], push_n=220.0,
                    seed=args.dr_seed + job_idx),
         check_drift=False)

    # 4. Actuation transport latency (20 ms & 40 ms) under 10 kg FR corner
    _add("adv_stress", "delay20ms_10kg_FR_flat", "flat", "forward", (5.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fr, delay=1, seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "delay40ms_10kg_FR_flat", "flat", "forward", (4.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fr, delay=2, seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "delay20ms_10kg_FR_steps", "steps", "forward", (3.0, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fr, delay=1, seed=args.dr_seed + job_idx), check_drift=True)

    # 5. IMU tilt + gyro bias + obs noise under 10 kg FL corner
    for v in (4.0, 6.0):
        _add("adv_stress", "imubias_noise_10kg_FL_flat", "flat", "forward", (v, 0.0, 0.0), 10.0, 2.5,
             _stress_dr(base_kg, fl, imu_bias_deg=(2.0, -2.0), gyro_bias=(0.03, -0.02, 0.05),
                        noise=True, seed=args.dr_seed + job_idx),
             check_drift=True)

    # 6. Soft compliant ground + coarse dt=0.01 + 12 kg RR corner
    _add("adv_stress", "soft_tc006_dt01_12kg_RR_flat", "flat", "forward", (5.5, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(hi_kg, rr, sim_dt=0.01, soft_tc=0.06, seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "soft_tc006_dt01_12kg_RR_steps", "steps", "forward", (3.5, 0.0, 0.0), 8.0, 2.0,
         _stress_dr(hi_kg, rr, sim_dt=0.01, soft_tc=0.06, seed=args.dr_seed + job_idx), check_drift=True)

    # 7. Beyond-box physical trunk overhang corners (+-0.10, +-0.08, +0.14) at 12 kg
    _add("adv_stress", "overhang_12kg_FL_flat", "flat", "forward", (5.0, 0.0, 0.0), 10.0, 2.5,
         _stress_dr(hi_kg, (0.10, 0.08, 0.14), seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "overhang_12kg_RR_flat", "flat", "forward", (5.0, 0.0, 0.0), 10.0, 2.5,
         _stress_dr(hi_kg, (-0.10, -0.08, 0.14), seed=args.dr_seed + job_idx), check_drift=True)

    # 8. Combined multi-axis commands (diagonal crab & high-speed turning) under 10 kg corner
    _add("adv_stress", "crab_pos_10kg_FL_flat", "flat", "crab", (3.5, 1.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fl, seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "crab_neg_10kg_FL_flat", "flat", "crab", (3.5, -1.0, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fl, seed=args.dr_seed + job_idx), check_drift=True)
    _add("adv_stress", "turn_pos_10kg_FL_flat", "flat", "turn", (5.0, 0.0, 0.8), 8.0, 2.0,
         _stress_dr(base_kg, fl, seed=args.dr_seed + job_idx), check_drift=False)
    _add("adv_stress", "turn_neg_10kg_FL_flat", "flat", "turn", (5.0, 0.0, -0.8), 8.0, 2.0,
         _stress_dr(base_kg, fl, seed=args.dr_seed + job_idx), check_drift=False)
    _add("adv_stress", "crab_10kg_FR_steps", "steps", "crab", (3.0, 0.5, 0.0), 8.0, 2.0,
         _stress_dr(base_kg, fr, seed=args.dr_seed + job_idx), check_drift=True)

    # 9. Abrupt full-stick radio step jumps & reversals (instant 6 -> 0 -> -2 -> +4+turn)
    _add("adv_stress", "reversal_10kg_FL_flat", "flat", "reversal", (6.0, 0.0, 0.0), 10.0, 1.0,
         _stress_dr(base_kg, fl, noise=True, seed=args.dr_seed + job_idx),
         check_drift=False, summary_cmd=(6.0, 0.0, 0.0),
         cmd_schedule=[(0.0, (6.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0)),
                       (4.5, (-2.0, 0.0, 0.0)), (7.0, (4.0, 0.0, 0.8))])
    _add("adv_stress", "reversal_10kg_FR_uneven", "uneven", "reversal", (0.0, 0.0, 0.0), 9.0, 1.0,
         _stress_dr(base_kg, fr, noise=True, seed=args.dr_seed + job_idx),
         check_drift=False, summary_cmd=(3.5, 0.0, 0.0),
         cmd_schedule=[(0.0, (0.0, 0.0, 0.0)), (1.0, (3.5, 0.0, 0.0)),
                       (4.0, (-1.5, 0.5, 0.0)), (6.5, (3.0, 0.0, 0.0))])

    return tasks


def write_stress_summary_csv(rows: list[dict], path: Path) -> None:
    """Group- and case-level summary table for --stress-suite."""
    groups_cases = []
    seen = set()
    for r in rows:
        key = (r.get("group", ""), r.get("case", ""))
        if key not in seen:
            seen.add(key)
            groups_cases.append(key)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "group", "case", "n_runs", "pass_n", "falls", "sc_runs", "gnd_runs",
            "max_abs_head_deg", "max_abs_side100_m", "max_v_cmd_w", "max_drift_gap_mps",
        ])
        for grp, cs in groups_cases:
            sub = [r for r in rows if r.get("group") == grp and r.get("case") == cs]
            pass_n = sum(1 for r in sub if r.get("drift_pass"))
            falls = sum(1 for r in sub if r.get("fell"))
            sc = sum(1 for r in sub if r.get("self_collisions", 0) > 0)
            gnd = sum(1 for r in sub if r.get("non_wheel_ground", 0) > 0)
            max_hd = max((abs(r.get("heading_drift_deg", 0.0)) for r in sub if np.isfinite(r.get("heading_drift_deg", float("nan")))), default=float("nan"))
            max_s1 = max((abs(r.get("side_per_100m", 0.0)) for r in sub if np.isfinite(r.get("side_per_100m", float("nan")))), default=float("nan"))
            max_vw = max((r.get("v_cmd_world_mean", float("-inf")) for r in sub if np.isfinite(r.get("v_cmd_world_mean", float("nan")))), default=float("nan"))
            max_gap = max((abs(r.get("drift_gap_mps", 0.0)) for r in sub if np.isfinite(r.get("drift_gap_mps", float("nan")))), default=float("nan"))
            w.writerow([
                grp, cs, len(sub), pass_n, falls, sc, gnd,
                f"{max_hd:.3f}", f"{max_s1:.3f}", f"{max_vw:.3f}", f"{max_gap:.3f}",
            ])


def _print_stress_summary(rows: list[dict]) -> None:
    if not rows:
        return
    tot = len(rows)
    tot_pass = sum(1 for r in rows if r.get("drift_pass"))
    tot_fall = sum(1 for r in rows if r.get("fell"))
    tot_sc = sum(1 for r in rows if r.get("self_collisions", 0) > 0)
    tot_gnd = sum(1 for r in rows if r.get("non_wheel_ground", 0) > 0)
    print("\n[eval] === EXTREME-CORNER DRIFT & ADVERSARIAL STRESS REPORT ===")
    print(f"  overall stress  : {tot_pass}/{tot} passed | falls={tot_fall} | "
          f"self_col_runs={tot_sc} | non_wheel_gnd_runs={tot_gnd}")

    # 1) Corner drift flat summary by case
    grp_a = [r for r in rows if r.get("group") == "corner_drift_flat"]
    if grp_a:
        print("\n  [A] Extreme-Corner Flat Drift (12s, 0 push; PASS = <=5 deg, <=5 m/100m, no fall, no SC):")
        seen_c = []
        for r in grp_a:
            if r["case"] not in seen_c:
                seen_c.append(r["case"])
        for cs in seen_c:
            sub = [r for r in grp_a if r["case"] == cs]
            ok_n = sum(1 for r in sub if r.get("drift_pass"))
            f_n = sum(1 for r in sub if r.get("fell"))
            s_n = sum(1 for r in sub if r.get("self_collisions", 0) > 0)
            g_n = sum(1 for r in sub if r.get("non_wheel_ground", 0) > 0)
            hds = [r.get("heading_drift_deg", float("nan")) for r in sub if np.isfinite(r.get("heading_drift_deg", float("nan")))]
            s1s = [r.get("side_per_100m", float("nan")) for r in sub if np.isfinite(r.get("side_per_100m", float("nan")))]
            vws = [r.get("v_cmd_world_mean", float("nan")) for r in sub if np.isfinite(r.get("v_cmd_world_mean", float("nan")))]
            gaps = [r.get("drift_gap_mps", float("nan")) for r in sub if np.isfinite(r.get("drift_gap_mps", float("nan")))]
            max_hd = max(abs(x) for x in hds) if hds else float("nan")
            max_s1 = max(abs(x) for x in s1s) if s1s else float("nan")
            max_vw = max(vws) if vws else float("nan")
            max_gap = max(gaps, key=abs) if gaps else float("nan")
            print(
                f"    {cs:18s} | pass={ok_n}/{len(sub)} | max|head|={max_hd:5.2f} deg | "
                f"max|side/100m|={max_s1:5.2f} m | max_v_w={max_vw:4.2f} m/s | "
                f"gap={max_gap:+4.2f} | fall={f_n} sc={s_n} gnd={g_n}"
            )

    # 2) Corner terrain + adversarial detail
    for grp_name, hdr in (
        ("corner_terrain", "[B] Extreme-Corner on Steps (+-10cm) & Uneven (10cm):"),
        ("adv_stress", "[C] Compounded Adversarial Stress Matrix:"),
    ):
        sub = [r for r in rows if r.get("group") == grp_name]
        if not sub:
            continue
        ok_n = sum(1 for r in sub if r.get("drift_pass"))
        print(f"\n  {hdr} ({ok_n}/{len(sub)} passed)")
        for r in sub:
            st = "PASS" if r.get("drift_pass") else "FAIL"
            hd = r.get("heading_drift_deg", float("nan"))
            s1 = r.get("side_per_100m", float("nan"))
            vw = r.get("v_cmd_world_mean", float("nan"))
            vh = r.get("v_headon_mean", float("nan"))
            hd_s = f"{hd:+5.1f}deg" if np.isfinite(hd) else "   n/a  "
            s1_s = f"{s1:+5.2f}m" if np.isfinite(s1) else "  n/a "
            print(
                f"    {st} {r['case']:28s} {r['terrain']:6s} cmd=({r['cmd_vx']:4.1f},{r['cmd_vy']:+4.1f},{r['cmd_wz']:+4.1f}) "
                f"| vh={vh:4.2f} vw={vw:4.2f} | head={hd_s} s100={s1_s} | "
                f"fell={str(bool(r.get('fell'))):5s} sc={r.get('self_collisions',0)} gnd={r.get('non_wheel_ground',0)}"
            )


def make_stress_figures(rows: list[dict], title: str, outdir: Path) -> None:
    """Plot extreme-corner heading drift, sideways drift/100m, and speed under stress."""
    import matplotlib.pyplot as plt

    grp_a = [r for r in rows if r.get("group") == "corner_drift_flat"]
    if not grp_a:
        return
    base_kg = sorted({r["payload_kg"] for r in grp_a if r["payload_kg"] > 0})
    kg_lo = base_kg[0] if base_kg else 10.0
    kg_hi = base_kg[-1] if len(base_kg) > 1 else 12.0

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # Panel 1 & 2: |heading drift| vs cmd vx for low & high mass corners
    for ax, kg, ttl in (
        (axs[0, 0], kg_lo, f"{kg_lo:g} kg extreme corners vs baseline"),
        (axs[0, 1], kg_hi, f"{kg_hi:g} kg extreme corners (incl. dt=0.01)"),
    ):
        cases = [r["case"] for r in grp_a if (
            r["case"].startswith("0kg")
            or r["case"].startswith(f"{kg:g}kg_")
        )]
        seen = []
        for c in cases:
            if c not in seen:
                seen.append(c)
        for c in seen:
            sub = sorted([r for r in grp_a if r["case"] == c], key=lambda x: x["cmd_vx"])
            xs = [r["cmd_vx"] for r in sub]
            ys = [abs(r.get("heading_drift_deg", np.nan)) for r in sub]
            ls = "--" if ("0kg" in c or "ctr" in c or "dt01" in c) else "-"
            ax.plot(xs, ys, marker="o", ls=ls, lw=1.5, ms=4, label=c)
        ax.axhline(5.0, color="r", ls=":", lw=1.2, label="5 deg limit")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("cmd vx [m/s]", fontsize=9)
        ax.set_ylabel("|heading drift| [deg]", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)

    # Panel 3: |side_per_100m| across all corner specs
    ax3 = axs[1, 0]
    seen_all = []
    for r in grp_a:
        if r["case"] not in seen_all and "dt01" not in r["case"]:
            seen_all.append(r["case"])
    for c in seen_all:
        sub = sorted([r for r in grp_a if r["case"] == c], key=lambda x: x["cmd_vx"])
        xs = [r["cmd_vx"] for r in sub]
        ys = [abs(r.get("side_per_100m", np.nan)) for r in sub]
        ax3.plot(xs, ys, marker="s", lw=1.3, ms=3.5, label=c)
    ax3.axhline(5.0, color="r", ls=":", lw=1.2, label="5 m/100m limit")
    ax3.set_title("Sideways drift scaled to 100 m (flat, 0 push)", fontsize=10)
    ax3.set_xlabel("cmd vx [m/s]", fontsize=9)
    ax3.set_ylabel("|sideways drift| [m / 100 m]", fontsize=9)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=6.5, ncol=2)

    # Panel 4: world-frame speed vs head-on speed on flat extreme corners
    ax4 = axs[1, 1]
    for c in seen_all:
        sub = sorted([r for r in grp_a if r["case"] == c], key=lambda x: x["cmd_vx"])
        xs = [r["v_headon_mean"] for r in sub if not r.get("fell")]
        ys = [r["v_cmd_world_mean"] for r in sub if not r.get("fell")]
        if xs:
            ax4.plot(xs, ys, marker="o", lw=1.3, ms=3.5, label=c)
    lim = max((r.get("v_headon_mean", 0.0) for r in grp_a if np.isfinite(r.get("v_headon_mean", np.nan))), default=6.0) + 0.3
    ax4.plot([0, lim], [0, lim], "k--", lw=0.9, alpha=0.5, label="zero curl (world = head-on)")
    ax4.set_title("World speed along cmd vs Head-on speed", fontsize=10)
    ax4.set_xlabel("head-on v (body +X) [m/s]", fontsize=9)
    ax4.set_ylabel("v along cmd (world) [m/s]", fontsize=9)
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=6.5, ncol=2)

    fig.suptitle(f"{title} — Extreme-Corner Weight Drift & Speed Analysis", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "corner_drift.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="One .pt checkpoint.")
    ap.add_argument("--label", default=None, help="Display label (default: policy filename stem).")
    ap.add_argument("--terrain", nargs="+", default=["all"],
                    choices=["flat", "uneven", "steps", "stairs", "drop", "all"],
                    help="Terrains to run each command on (graphs aggregate over them). "
                         "'all' = flat+uneven+steps; 'stairs' and 'drop' are opt-in "
                         "(e.g. '--terrain all stairs').")
    ap.add_argument("--stair-height", type=float, default=0.08, help="Step rise for the stairs terrain [m].")
    ap.add_argument("--step-height", type=float, default=None,
                    help="Max step height for the discrete 'steps' terrain [m] (default: matches --stair-height).")
    ap.add_argument("--stair-angle", "--stair_angle", type=float, default=None,
                    help="Stair pitch [deg]. The tread follows from the riser and "
                         "this angle, so --stair-height 0.35 --stair-angle 30 is a "
                         "35 cm riser on a 30 deg staircase. Unset (default) keeps "
                         f"the fixed {scenebuild.STAIR_RUN:g} m tread, which makes a "
                         "tall riser very steep (0.35 m -> 60.3 deg).")
    ap.add_argument("--payload-kg", type=float, default=0.0,
                    help="Rigidly mount this much extra mass (kg) on the base, on "
                         "every terrain. 0 (default, or 10 kg under --tough-dr) disables.")
    ap.add_argument("--payload-com-x", type=float, default=None, help="Payload COM X offset [m] (default 0 or randomized under --tough-dr).")
    ap.add_argument("--payload-com-y", type=float, default=None, help="Payload COM Y offset [m] (default 0 or randomized under --tough-dr).")
    ap.add_argument("--payload-com-z", type=float, default=None,
                    help="Payload COM height above the base origin, base frame [m] "
                         "(default 0.10, or randomized in [0.06, 0.14] under --tough-dr).")
    ap.add_argument("--friction", type=float, default=None, help="Wheel-ground friction mu override (default 0.8, or randomized in [0.35, 1.15] under --tough-dr).")
    ap.add_argument("--sim-timestep", type=float, default=None, help="Override solver dt [s] (randomized across {0.0005, 0.005, 0.01} under --tough-dr).")
    ap.add_argument("--soft-time-const", type=float, default=None, help="Wheel contact solref[0] softness [s].")
    ap.add_argument("--push-force", type=float, default=0.0, help="Fixed lateral disturbance force [N] (0 disables; --tough-dr injects 180-250 N pushes).")
    ap.add_argument("--push-dur", type=float, default=0.10, help="Push duration [s].")
    ap.add_argument("--push-at", type=float, default=3.2, help="Push start time [s].")
    ap.add_argument("--gyro-noise", type=float, default=0.0, help="Base ang-vel obs Gaussian noise std [rad/s].")
    ap.add_argument("--cmd-jitter", type=float, default=0.0, help="Velocity command obs noise std [m/s].")
    ap.add_argument("--joint-noise", type=float, default=0.0, help="Joint obs noise scale factor.")
    ap.add_argument("--action-delay", type=int, default=None,
                    help="Override action transport latency in 50 Hz policy ticks (default: 0, or sampled {0,0,1} under --tough-dr).")
    ap.add_argument("--imu-bias-deg", type=float, nargs=2, default=None, metavar=("PITCH_DEG", "ROLL_DEG"),
                    help="Override IMU mounting pitch/roll bias [deg] applied to projected_gravity obs.")
    ap.add_argument("--gyro-bias", type=float, nargs=3, default=None, metavar=("BX", "BY", "BZ"),
                    help="Override constant gyro bias [rad/s] added to base_ang_vel obs.")
    ap.add_argument("--tough-dr", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable tough domain randomisation: corner-biased payload COM (45%% extreme 3D corners, "
                         "55%% uniform +-0.07m z 0.06..0.14m), friction [0.25..1.25], solver dt {0.0005, 0.005, 0.01}, "
                         "compliant wheel contact, 1-2 oblique/opposing 195-255 N pushes, 20ms latency (33%%), IMU/gyro bias, obs noise.")
    ap.add_argument("--stress-suite", action="store_true",
                    help="Run deterministic extreme-corner weight drift matrix (10 & 12 kg FL/FR/RL/RR, flat + steps + uneven) "
                         "and compounded adversarial stress suite instead of the standard axis sweep.")
    ap.add_argument("--dr-seed", type=int, default=42, help="Deterministic RNG seed for --tough-dr.")
    ap.add_argument("--jobs", "-j", type=int, default=1, help="Parallel worker processes (disabled with --viewer).")
    ap.add_argument("--uneven-height", type=float, default=0.06, help="Peak bump height for the uneven terrain [m].")
    ap.add_argument("--drop-height", type=float, default=scenebuild.DROP_HEIGHT,
                    help="Cliff height for the 'drop' terrain [m] (default "
                         f"{scenebuild.DROP_HEIGHT:g}, the landing probe's drop).")
    ap.add_argument("--axes", nargs="+", default=["forward", "lateral", "yaw", "pose"],
                    choices=["forward", "lateral", "yaw", "pose"],
                    help="Swept axes. 'pose' adds zero-velocity base-pose sweeps "
                         "(height / pitch / roll, each to the trained limits plus "
                         "the nominal state) for 6-D-command policies; it is "
                         "skipped with a note for 57-d policies.")
    # Defaults span the high-speed task's trained envelope: lin_vel_x ramps to
    # 3.0 m/s forward with reverse fixed at -2.0, lin_vel_y to +-1.5, ang_vel_z
    # to +-2.0. The forward ceiling is the plant's: 40 rad/s * 0.086 m =
    # 3.44 m/s is free-spin, where no propulsive torque is left, so commands
    # above ~3 only measure how a policy fails past its cap.
    ap.add_argument("--vx", type=float, nargs="+",
                    default=[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--vy", type=float, nargs="+", default=[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ap.add_argument("--wz", "--vyaw", type=float, nargs="+",
                    default=[-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--spawn-yaw", type=float, default=None,
                    help="Force a FIXED spawn heading in degrees about world-z. By DEFAULT "
                         "(unset) each command is auto-oriented toward +x (the stairs) via "
                         "-atan2(vy, vx) so every command drives into the terrain feature — "
                         "+vx climbs forward, -vx climbs in reverse, ±vy climbs sideways. "
                         "Pass a number (e.g. 0) to pin the heading instead of auto-aiming.")
    ap.add_argument("--duration", type=float, default=6.0, help="Seconds per command.")
    # 2.5 s, not 1.5: reaching 3 m/s inside 1.5 s needs a sustained 2 m/s^2, so
    # a shorter transient leaks acceleration into the steady-state means.
    ap.add_argument("--transient", type=float, default=2.5, help="Seconds discarded before steady-state stats.")
    ap.add_argument("--deploy-cfg", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--cmd-pose", "--cmd_pose", type=float, nargs=3, default=None,
                    help="Base-pose command (height_dev_m, pitch_rad, roll_rad) held "
                         "constant across the whole battery, for policies trained "
                         "with the 6-D command (60-d one-step obs). Ignored (with "
                         "a note) for 57-d policies. HEIGHT IS A DEVIATION from the "
                         "descriptor's nominal_height (0 = nominal, negative = "
                         "crouch). Default: [0, 0, 0] (nominal pose); values outside "
                         "the trained ranges are clamped with a warning.")
    ap.add_argument("--height-min", type=float, default=HEIGHT_MIN,
                    help="Lowest height command, as a deviation from nominal_height [m] "
                         f"(default {HEIGHT_MIN:g} = 30 cm below nominal). Replaces the "
                         "descriptor's height_range[0] for the pose sweep and the "
                         "--cmd-pose clamp.")
    ap.add_argument("--viewer", action="store_true",
                    help="Open the live MuJoCo viewer and play each rollout in real time, "
                         "one at a time (needs a display). Metrics + figures are still written. "
                         "Close the window to stop early.")
    ap.add_argument("--out", type=str, default=None,
                    help="Output dir (default analysis/dhav1w_benchmarked/<run-dir-name>/<checkpoint>).")
    add_actuator_args(ap)
    args = ap.parse_args()

    label = args.label or Path(args.policy).stem
    terrains = ["flat", "uneven", "steps"] if args.stress_suite else expand_terrains(args.terrain)
    eff_payload = float(args.payload_kg if args.payload_kg > 0.0 else (10.0 if args.tough_dr else 0.0))

    if args.out:
        out = Path(args.out)
    else:
        run_name = _safe(Path(args.policy).resolve().parent.name) or _safe(Path(args.policy).stem)
        ckpt_name = _safe(Path(args.policy).stem)
        if args.stress_suite:
            ckpt_name += "_stress"
        elif eff_payload:
            ckpt_name += f"_payload{eff_payload:g}kg"
        if args.tough_dr and not args.stress_suite:
            ckpt_name += "_toughdr"
        out = _SCRIPT_DIR.parent / "analysis" / "dhav1w_benchmarked" / run_name / ckpt_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[eval] policy {label!r}  terrains={terrains}  -> {out}")
    if args.stress_suite:
        print(f"[eval] STRESS SUITE ON: 10 kg & 12 kg FL/FR/RL/RR extreme-corner drift matrix (12s, 0 push) "
              f"+ steps/uneven corners + compounded adversarial stress (seed={args.dr_seed})")
    else:
        if eff_payload:
            com_z_msg = f"z+{args.payload_com_z:g} m" if args.payload_com_z is not None else "COM randomized" if args.tough_dr else "z+0.1 m"
            print(f"[eval] payload {eff_payload:g} kg ({com_z_msg})")
        if args.tough_dr:
            print(f"[eval] tough DR ON (seed={args.dr_seed}: 45%% extreme 3D corners (+-0.07,+-0.07,+0.14) / 55%% interior, "
                  "mu 0.25..1.25, dt {0.0005,0.005,0.01}, compliant contact, 1-2 pushes 195-255N, 20ms latency, IMU/gyro bias, obs noise)")

    terrain_paths = {}
    for name in terrains:
        tok = terrain_to_token(name, args.stair_height, args.uneven_height,
                               args.drop_height, args.stair_angle, args.step_height)
        terrain_paths[name] = scenebuild.resolve_scene(tok)
        print(f"[eval] terrain {name!r} ({tok}) -> {terrain_paths[name]}")
    if "drop" in terrains:
        v_min = scenebuild.DROP_RUN_UP / max(args.duration, 1e-9)
        print(f"[eval] drop terrain: a {args.drop_height:g} m cliff at "
              f"x={scenebuild.DROP_RUN_UP:g} m, robot spawns on the deck. Commands "
              f"below ~{v_min:.2f} m/s cannot reach the lip in {args.duration:g} s "
              "and just measure the deck.")

    print(f"\n[eval] loading policy from {args.policy}")
    rt = build_runtime(label, args.policy, args.deploy_cfg, args.legacy, args.cmd_pose,
                       height_min=args.height_min, actuator_args=args)
    if args.actuator_report:
        return
    auto_yaw = args.spawn_yaw is None
    rt.spawn_yaw = 0.0 if auto_yaw else float(np.radians(args.spawn_yaw))
    if auto_yaw:
        print("[eval] auto-orienting each command toward +x (the terrain feature): "
              "forward/backward/lateral all drive into the stairs/steps.")
    elif args.spawn_yaw:
        print(f"[eval] fixed spawn yaw = {args.spawn_yaw:g}° (commands are body-frame; "
              "this aims them in the world)")

    vel_axes = [a for a in args.axes if a != "pose"]
    pose_axes = []
    if not args.stress_suite and "pose" in args.axes:
        if not rt.has_pose_cmd:
            print("[eval] pose axis skipped: 57-d policy has no pose command input.")
        elif not rt.pose_meta:
            print("[WARN] pose axis skipped: deploy.yaml has no pose_command "
                  "metadata, so the trained ranges are unknown.")
        else:
            pose_axes = list(POSE_AXES)
            pm = rt.pose_meta
            print("[eval] pose axes: zero-velocity sweeps to the trained limits — "
                  f"height {pm['height_range']} m (dev), pitch {pm['pitch_range']} rad, "
                  f"roll {pm['roll_range']} rad, nominal included.")
    nominal_h = (float(rt.pose_meta["nominal_height"])
                 if (rt.has_pose_cmd and rt.pose_meta) else float("nan"))

    n_jobs = 1 if args.viewer else max(1, int(args.jobs))
    if args.stress_suite:
        tasks = _build_stress_tasks(args, terrain_paths, nominal_h)
        print(f"[eval] stress suite: {len(tasks)} deterministic rollouts across {terrains} (jobs={n_jobs})")
        if args.viewer:
            est_min = sum(tk["duration"] for tk in tasks) / 60.0
            print(f"[eval] --viewer ON: rollouts play in real time (~{est_min:.1f} min total). "
                  "Close the window to stop early.")
    else:
        battery = make_battery(vel_axes + pose_axes, args.vx, args.vy, args.wz,
                               rt.pose_meta if pose_axes else None)
        print(f"[eval] battery: {len(battery)} commands × {len(terrains)} terrains "
              f"= {len(battery) * len(terrains)} rollouts (jobs={n_jobs})")

        if args.viewer:
            est_min = len(battery) * len(terrains) * args.duration / 60.0
            print(f"[eval] --viewer ON: rollouts play in real time (~{est_min:.1f} min total). "
                  "Close the window to stop early.")

        pos_vx = sorted(v for v in args.vx if v > 0) if "forward" in args.axes else []
        peak_vx = pos_vx[-1] if pos_vx else None
        nominal_vx = None
        if pos_vx:
            below = [v for v in pos_vx if v <= 0.75 * peak_vx]
            nominal_vx = below[-1] if below else pos_vx[0]
            if abs(nominal_vx - peak_vx) < 1e-9:
                nominal_vx = None

        tasks = []
        job_idx = 0
        for name in terrains:
            spawn_dz = terrain_spawn_dz(name, args.drop_height)
            for axis, cmd, pose in battery:
                syaw = (float(-np.arctan2(cmd[1], cmd[0]))
                        if (auto_yaw and (abs(cmd[0]) > 1e-9 or abs(cmd[1]) > 1e-9))
                        else (0.0 if auto_yaw else float(np.radians(args.spawn_yaw))))
                ts_kind = None
                if axis == "forward":
                    if peak_vx is not None and abs(cmd[0] - peak_vx) < 1e-9:
                        ts_kind = "peak"
                    elif nominal_vx is not None and abs(cmd[0] - nominal_vx) < 1e-9:
                        ts_kind = "nominal"
                dr = _sample_dr_params(args, axis, cmd, syaw, job_idx)
                tasks.append({
                    "job_idx": job_idx,
                    "terrain": name,
                    "terrain_path": str(terrain_paths[name]),
                    "spawn_dz": spawn_dz,
                    "spawn_yaw": syaw,
                    "axis": axis,
                    "cmd": tuple(float(x) for x in cmd),
                    "pose": tuple(float(x) for x in pose) if pose is not None else None,
                    "duration": float(args.duration),
                    "transient": float(args.transient),
                    "nominal_h": nominal_h,
                    "ts_kind": ts_kind,
                    "dr": dr,
                    "dr_varies_model": bool(args.tough_dr),
                })
                job_idx += 1

    rows = []
    ts_logs = {}
    if n_jobs > 1:
        ctx = mp.get_context("spawn")
        initargs = (label, args.policy, args.deploy_cfg, args.legacy, args.cmd_pose,
                    args.height_min, vars(args))
        with ctx.Pool(n_jobs, initializer=_worker_init, initargs=initargs) as pool:
            for row, ts_rec in pool.imap(_worker_exec, tasks):
                rows.append(row)
                if ts_rec is not None:
                    ts_logs.setdefault(ts_rec["terrain"], {})[ts_rec["kind"]] = {
                        "log": ts_rec["log"], "cmd_vx": ts_rec["cmd_vx"],
                    }
        for name in terrains:
            sub = [r for r in rows if r["terrain"] == name]
            falls = sum(int(r.get("fell", False)) for r in sub)
            sc_n = sum(int(r.get("self_collisions", 0) > 0) for r in sub)
            gnd_n = sum(int(r.get("non_wheel_ground", 0) > 0) for r in sub)
            expected_n = sum(1 for tk in tasks if tk["terrain"] == name)
            print(f"[eval] terrain {name!r}: {len(sub)}/{expected_n} runs done "
                  f"({falls} fell, {sc_n} self-collision, {gnd_n} ground-contact)")
    else:
        model_cache = {}
        stop = False
        by_terr = {t: [tk for tk in tasks if tk["terrain"] == t] for t in terrains}
        for name in terrains:
            if stop:
                break
            t_tasks = by_terr[name]
            t_path = str(terrain_paths[name])
            viewer = None
            if args.viewer:
                sample_m = load_model(t_path, eff_payload,
                                      args.payload_com_z if args.payload_com_z is not None else 0.10)
                sample_d = mujoco.MjData(sample_m)
                idx0 = index_model(sample_m)
                from mujoco import viewer as _mjviewer
                viewer = _mjviewer.launch_passive(sample_m, sample_d)
                _setup_viewer_cam(viewer, sample_m, idx0.base_id)
                model_cache[(t_path, eff_payload, 0.0, 0.0,
                             args.payload_com_z if args.payload_com_z is not None else 0.10,
                             args.friction, args.sim_timestep, args.soft_time_const)] = (
                    sample_m, sample_d, idx0, ContactProbe(sample_m, drv.FOOT_GEOM_NAMES, None)
                )
            falls = sc_n = gnd_n = done = 0
            try:
                for task in t_tasks:
                    if viewer is not None and not viewer.is_running():
                        stop = True
                        break
                    if args.viewer:
                        cmd = task["cmd"]
                        pose_used = task["pose"] if task["pose"] is not None else rt.cmd_pose
                        case_tag = f" [{task['case']}]" if task.get("case") else ""
                        print(f"    [viewer] {name}{case_tag}: {task['axis']} cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f})"
                              + (f" pose=({pose_used[0]:+.2f}, {pose_used[1]:+.2f}, {pose_used[2]:+.2f})"
                                 if rt.has_pose_cmd else "")
                              + (f"  yaw={np.degrees(task['spawn_yaw']):+.0f}°" if auto_yaw else ""))
                    row, ts_rec = _execute_rollout_task(
                        rt, task, model_cache=(None if (args.tough_dr or args.stress_suite) and args.viewer else model_cache),
                        viewer=viewer,
                    )
                    rows.append(row)
                    falls += int(row.get("fell", False))
                    sc_n += int(row.get("self_collisions", 0) > 0)
                    gnd_n += int(row.get("non_wheel_ground", 0) > 0)
                    done += 1
                    if ts_rec is not None:
                        ts_logs.setdefault(name, {})[ts_rec["kind"]] = {
                            "log": ts_rec["log"], "cmd_vx": ts_rec["cmd_vx"],
                        }
            finally:
                if viewer is not None:
                    viewer.close()
            print(f"[eval] terrain {name!r}: {done}/{len(t_tasks)} runs done "
                  f"({falls} fell, {sc_n} self-collision, {gnd_n} ground-contact)"
                  + (" — viewer closed, stopping" if stop else ""))

    write_runs_csv(rows, out / "runs.csv")
    if args.stress_suite:
        write_stress_summary_csv(rows, out / "summary.csv")
        print(f"\n[eval] wrote {out/'runs.csv'} and {out/'summary.csv'}")
        _print_stress_summary(rows)
        _print_max_vx_summary(rows, terrains)
        title = f"{label}  [stress: {'+'.join(terrains)}]"
        try:
            make_stress_figures(rows, title, out)
            print(f"[eval] stress figures written under {out}")
        except Exception as e:
            import traceback
            print(f"[WARN] stress figure generation failed: {e}\n{traceback.format_exc()}")
    else:
        write_summary_csv(rows, terrains, out / "summary.csv")
        print(f"\n[eval] wrote {out/'runs.csv'} and {out/'summary.csv'}")
        _print_max_vx_summary(rows, terrains)

        title = f"{label}  [{'+'.join(terrains)}]" + ("" if auto_yaw else f"  yaw={args.spawn_yaw:g}°")
        effort_limits = (float(np.max(rt.effort[LEG_COLS])), float(np.max(rt.effort[WHEEL_COLS])))
        try:
            make_figures(rows, ts_logs, vel_axes, title, out, effort_limits,
                         pose_axes=pose_axes)
            print(f"[eval] figures written under {out}")
        except Exception as e:
            import traceback
            print(f"[WARN] figure generation failed: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
