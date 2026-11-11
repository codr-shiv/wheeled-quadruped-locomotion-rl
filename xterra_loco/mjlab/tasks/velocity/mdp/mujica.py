"""MUJICA MDP terms for DHAV-Hy: skills, estimator targets, rewards, P3O costs.

Paper: Li et al., MUJICA (arXiv 2605.13058). Table I rewards/constraints, the
skill indicator ``zeta`` (Sec. IV-C), the estimation targets (Sec. IV-A) and the
domain randomization (Table II) live here; the env cfg wires them up
(``config/dhav1w/mujica_env_cfg.py``).

Skills (static per env, deterministic pseudo-random assignment):

* ``0`` LOCOMOTION - omnidirectional moving incl. the high-speed dash
  (R_cmdv, R_cmdw + speed/drift/regularization terms; tasks i, ii in Table I).
* ``1`` RECOVERY   - start airborne in a random posture, 2 s free fall + 4 s to
  get upright and back into the calibrated stance (R_gravity, R_poserr; task iii).

Every skill-dependent term takes ``recovery_fraction`` so the skill table is
built lazily by whichever term runs first, identically for all of them.

Costs are returned per step for the metrics manager (values in [0, 1]); the
P3O trainer reads them as the transition's constraint costs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import reset_joints_by_offset, reset_root_state_uniform
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from dataclasses import dataclass

LOCOMOTION = 0
RECOVERY = 1
NUM_SKILLS = 2

_ROBOT = SceneEntityCfg("robot")


# --------------------------------------------------------------------------- #
# Skills
# --------------------------------------------------------------------------- #
def get_skill(env: "ManagerBasedRlEnv", recovery_fraction: float) -> torch.Tensor:
    """Per-env skill id ``(N,)`` long; fixed for the life of the env."""
    sk = getattr(env, "_mujica_skill", None)
    if sk is None or sk.shape[0] != env.num_envs:
        n = env.num_envs
        sk = torch.zeros(n, dtype=torch.long, device=env.device)
        n_rec = int(round(n * float(recovery_fraction)))
        if n_rec > 0:
            g = torch.Generator(device="cpu").manual_seed(1234)
            ids = torch.randperm(n, generator=g)[:n_rec].to(env.device)
            sk[ids] = RECOVERY
        env._mujica_skill = sk
    return sk


def skill_mask(env: "ManagerBasedRlEnv", skill: int, recovery_fraction: float) -> torch.Tensor:
    return (get_skill(env, recovery_fraction) == skill).float()


def skill_one_hot(env: "ManagerBasedRlEnv", recovery_fraction: float) -> torch.Tensor:
    return torch.nn.functional.one_hot(get_skill(env, recovery_fraction), NUM_SKILLS).float()


def masked(
    env: "ManagerBasedRlEnv",
    func: Callable,
    skill: int,
    recovery_fraction: float,
    **kwargs,
) -> torch.Tensor:
    """Run any reward/termination/cost term only for envs of one skill."""
    out = func(env, **kwargs)
    m = get_skill(env, recovery_fraction) == skill
    if out.dtype == torch.bool:
        return out & m
    return out * m.to(out.dtype)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _tilt(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Angle between body z and world up, rad (= angle(g_b, g_world))."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    return torch.acos((-g[:, 2]).clamp(-1.0, 1.0))


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


# --------------------------------------------------------------------------- #
# Observations: estimator targets & privileged info
# --------------------------------------------------------------------------- #
def base_lin_vel_b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """True base linear velocity in the base frame, m/s (estimator target v_t)."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b


def contact_labels(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Per-body terrain-contact flags in {0, 1} (estimator target c_t)."""
    found = env.scene[sensor_name].data.found
    return (found > 0).float().reshape(env.num_envs, -1)


def wheel_clearance(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    wheel_radius: float = 0.086,
    max_clearance: float = 1.0,
) -> torch.Tensor:
    """Wheel-ground distance per wheel, m (estimator target u_t).

    Centre ray of the per-axle terrain patch: axle clearance minus the wheel
    radius. Ray misses read as "far" (clipped to ``max_clearance``).
    """
    sensor = env.scene[sensor_name]
    h = sensor.data.heights  # (B, F, P) axle height above terrain
    p = h.shape[-1] // 2
    d = h[:, :, p] - wheel_radius
    miss = (sensor.data.distances.view_as(h)[:, :, p] < 0)
    d = torch.where(miss, torch.full_like(d, max_clearance), d)
    return d.clamp(-0.1, max_clearance)


def reference_obs(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _ROBOT,
    ang_vel_scale: float = 0.25,
    joint_vel_scale: float = 0.05,
) -> torch.Tensor:
    """Noise-free proprioceptive frame + true velocity: reference-encoder input.

    Used at step t+1 as ``o_{t+1}`` for the SwAV target ``e_t``. Same scaling as
    the actor frame (ang vel x0.25, joint vel x0.05, wheel positions zeroed).
    """
    a: Entity = env.scene[asset_cfg.name]
    d = a.data
    jp = d.joint_pos - d.default_joint_pos
    jp = jp.clone()
    jp[:, 3::4] = 0.0  # wheel angles (interleaved order, every 4th) carry no information
    act = env.action_manager.action
    return torch.cat(
        [
            d.root_link_ang_vel_b * ang_vel_scale,
            d.projected_gravity_b,
            jp,
            d.joint_vel * joint_vel_scale,
            act,
            d.root_link_lin_vel_b,
        ],
        dim=-1,
    )


def wheel_friction(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sliding friction of the (first) wheel geom, privileged critic input."""
    gid = asset_cfg.geom_ids
    if isinstance(gid, slice):
        gid = list(range(env.sim.model.geom_friction.shape[1]))[gid]
    a: Entity = env.scene[asset_cfg.name]
    first = int(a.indexing.geom_ids[gid[0] if isinstance(gid, (list, tuple)) else gid])
    return env.sim.model.geom_friction[:, first, 0:1]


def motor_gain_scale(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """(kp, kd) multipliers drawn by :func:`randomize_motor_gains` (privileged)."""
    s = getattr(env, "_mujica_gain_scale", None)
    if s is None:
        s = torch.ones(env.num_envs, 2, device=env.device)
        env._mujica_gain_scale = s
    return s


# --------------------------------------------------------------------------- #
# Rewards - Table I
# --------------------------------------------------------------------------- #
def track_lin_vel_xy_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.25,
    std_min: float = 0.25,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """R_cmdv = exp(-||cmd_xy - v_xy||^2 / sigma^2), sigma = clip(k*|cmd|, min, max).

    The command-proportional kernel keeps a usable gradient at 6+ m/s where a
    fixed 0.25 m/s kernel is flat (exp(-16) at a 1 m/s error).
    """
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
    std = (k * torch.norm(cmd, dim=1)).clamp(std_min, std_max)
    return torch.exp(-torch.sum((cmd - v) ** 2, dim=1) / std**2)


def track_lin_vel_y_exp(
    env: "ManagerBasedRlEnv", command_name: str, std: float = 0.3, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Fixed-width lateral kernel: side-slip is penalized equally at every speed (anti-drift)."""
    cmd = env.command_manager.get_command(command_name)[:, 1]
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 1]
    return torch.exp(-((cmd - v) ** 2) / std**2)


def track_ang_vel_z_exp(
    env: "ManagerBasedRlEnv", command_name: str, std: float = 0.3, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """R_cmdw = exp(-(cmd_w - w_z)^2 / sigma^2), fixed sigma at every speed."""
    cmd = env.command_manager.get_command(command_name)[:, 2]
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    return torch.exp(-((cmd - w) ** 2) / std**2)


def gravity_alignment_exp(env: "ManagerBasedRlEnv", std: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """R_gravity = exp(-angle(g_b, g_world)^2 / sigma^2)."""
    return torch.exp(-_tilt(env, asset_cfg) ** 2 / std**2)


def stand_pose_exp(
    env: "ManagerBasedRlEnv",
    std: float = 0.5,
    upright_angle: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")),
) -> torch.Tensor:
    """R_poserr = exp(-||q - q_stand||^2 / sigma^2) once |angle(g_b, g_world)| < eps."""
    a: Entity = env.scene[asset_cfg.name]
    q = a.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = a.data.default_joint_pos[:, asset_cfg.joint_ids]
    r = torch.exp(-torch.sum((q - q0) ** 2, dim=1) / std**2)
    return r * (_tilt(env, asset_cfg) < upright_angle).float()


# --------------------------------------------------------------------------- #
# Rewards - speed, drift, stance, regularization
# --------------------------------------------------------------------------- #
def forward_progress(
    env: "ManagerBasedRlEnv", command_name: str, command_threshold: float = 0.2, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Speed along the commanded direction, capped at the commanded speed, normalized.

    Linear in speed (never saturates before the command), so it keeps pulling
    past the ~3.4 m/s rolling limit while the exp kernel is still mostly flat.
    """
    cmd = env.command_manager.get_command(command_name)[:, :2]
    speed = torch.norm(cmd, dim=1)
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
    along = torch.sum(v * cmd, dim=1) / speed.clamp_min(1e-6)
    r = torch.minimum(along, speed) / speed.clamp_min(1.0)
    return torch.where(speed > command_threshold, r, torch.zeros_like(r))


def heading_drift_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    max_error: float = 0.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Squared error between the heading and the integral of the commanded yaw rate.

    The yaw-rate kernel cannot see a small CONSISTENT bias (0.02 rad/s for 20 s is
    0.4 rad of drift); this integral term can. Privileged (world yaw), reward only.
    """
    a: Entity = env.scene[asset_cfg.name]
    yaw = a.data.heading_w
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    ref = getattr(env, "_mujica_heading_ref", None)
    if ref is None or ref.shape[0] != env.num_envs:
        ref = yaw.clone()
    fresh = env.episode_length_buf <= 1
    ref = torch.where(fresh, yaw, ref + wz_cmd * env.step_dt)
    err = _wrap(yaw - ref)
    err_c = err.clamp(-max_error, max_error)
    env._mujica_heading_ref = _wrap(yaw - err_c)  # keep the reference within reach
    return err_c**2


def zero_command_stance_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")),
) -> torch.Tensor:
    """At (near-)zero command, sit in the calibrated INIT_STATE stance (README section 5)."""
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < command_threshold
    a: Entity = env.scene[asset_cfg.name]
    err = torch.sum((a.data.joint_pos[:, asset_cfg.joint_ids] - a.data.default_joint_pos[:, asset_cfg.joint_ids]) ** 2, dim=1)
    return err * still.float()


def wheel_air_low_speed(
    env: "ManagerBasedRlEnv", sensor_name: str, command_name: str, speed_gate: float = 3.0
) -> torch.Tensor:
    """Number of airborne wheels while the command is within rolling range.

    MUJICA's wheel-ground estimate exists to "suppress unnecessary leg lifting on
    flat ground"; above ``speed_gate`` (near the 3.44 m/s rolling ceiling) leg
    strides are the only way to go faster, so the penalty switches off there.
    """
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, -1)
    cmd = env.command_manager.get_command(command_name)
    slow = (torch.norm(cmd[:, :2], dim=1) < speed_gate).float()
    return (found <= 0).float().sum(dim=1) * slow


def stride_air_time_high_speed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    speed_gate: float = 3.2,
    target_air_time: float = 0.12,
) -> torch.Tensor:
    """Bonus for short, clean wheel strides when commanded past the rolling limit."""
    data = env.scene[sensor_name].data
    first = env.scene[sensor_name].compute_first_contact(env.step_dt)
    air = data.last_air_time
    r = torch.sum((air.clamp(max=2 * target_air_time) - target_air_time) * first.float(), dim=1)
    fast = (env.command_manager.get_command(command_name)[:, 0] > speed_gate).float()
    return r * fast


def mechanical_power(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum |tau * qdot| over all actuated joints, W (cost of transport proxy)."""
    a: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(a.data.qfrc_actuator * a.data.joint_vel), dim=1)


def orientation_l2(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    return torch.sum(g[:, :2] ** 2, dim=1)


def is_terminated_not_timeout(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return env.termination_manager.terminated.float()


# --------------------------------------------------------------------------- #
# Constraint costs (metrics terms) - Table I + challenge rules
# --------------------------------------------------------------------------- #
def cost_dc_motor(
    env: "ManagerBasedRlEnv",
    joint_name_regex: str = r".*_(hip|thigh|calf)_joint",
    tolerance: float = 0.02,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """C_DC-motor: fraction of selected joints whose commanded PD torque leaves the
    velocity-dependent DC-motor envelope (the simulator then saturates it).

    Envelope (mjlab ``dc_motor_clip``): tau_max = min(S(1 - qd/v0), F),
    tau_min = max(S(-1 - qd/v0), -F). ``tolerance`` is relative to F.
    Wheels are excluded by default: saturating a wheel at top speed is full
    throttle, not an unsafe current.
    """
    import re

    a: Entity = env.scene[asset_cfg.name]
    d = a.data
    pat = re.compile(joint_name_regex)
    viol_sum = torch.zeros(env.num_envs, device=env.device)
    count = 0
    for act in a.actuators:
        if not all(hasattr(act, k) for k in ("stiffness", "damping", "force_limit", "saturation_effort", "velocity_limit_motor")):
            continue
        names = list(getattr(act, "target_names", getattr(act, "_target_names", [])))
        sel = [i for i, n in enumerate(names) if pat.fullmatch(n)]
        if not sel:
            continue
        ids = act.target_ids
        idx = torch.as_tensor(sel, device=env.device)
        tid = ids[idx] if torch.is_tensor(ids) else torch.as_tensor([ids[i] for i in sel], device=env.device)
        q = d.joint_pos[:, tid]
        qd = d.joint_vel[:, tid]
        tau = act.stiffness[:, idx] * (d.joint_pos_target[:, tid] - q) + act.damping[:, idx] * (
            d.joint_vel_target[:, tid] - qd
        )
        s = act.saturation_effort[:, idx]
        v0 = act.velocity_limit_motor[:, idx]
        f = act.force_limit[:, idx]
        top = torch.minimum(s * (1.0 - qd / v0), f)
        bot = torch.maximum(s * (-1.0 - qd / v0), -f)
        tol = tolerance * f
        viol = (tau > top + tol) | (tau < bot - tol)
        viol_sum += viol.float().sum(dim=1)
        count += len(sel)
    return viol_sum / max(count, 1)


def cost_body_contact(env: "ManagerBasedRlEnv", sensor_name: str, body_regex: str = r".*_(hip|thigh|calf).*") -> torch.Tensor:
    """C_collision: 1 if any thigh/calf (and hip) touches the terrain."""
    import re

    sensor = env.scene[sensor_name]
    cols = getattr(sensor, "_mujica_cols", None)
    if cols is None:
        names = list(sensor.primary_names)
        cols = torch.as_tensor([i for i, n in enumerate(names) if re.fullmatch(body_regex, n)], device=env.device)
        sensor._mujica_cols = cols
    found = sensor.data.found.reshape(env.num_envs, -1)
    if cols.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device)
    return (found.index_select(1, cols) > 0).any(dim=1).float()


def cost_self_collision(env: "ManagerBasedRlEnv", sensor_name: str, force_threshold: float = 0.0) -> torch.Tensor:
    """1 if any robot-robot contact this step (the leaderboard's disqualifier)."""
    data = env.scene[sensor_name].data
    if force_threshold > 0.0 and data.force_history is not None:
        hit = (torch.norm(data.force_history, dim=-1) > force_threshold).reshape(env.num_envs, -1).any(dim=1)
    elif data.force_history is not None:
        hit = (torch.norm(data.force_history, dim=-1) > 0.0).reshape(env.num_envs, -1).any(dim=1)
    else:
        hit = (data.found.reshape(env.num_envs, -1) > 0).any(dim=1)
    return hit.float()


def cost_tilt(env: "ManagerBasedRlEnv", max_tilt_deg: float = 40.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """1 while the base tilts past ``max_tilt_deg`` - a safety margin below the 70 deg fall."""
    return (_tilt(env, asset_cfg) > math.radians(max_tilt_deg)).float()


def cost_joint_limits(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))) -> torch.Tensor:
    """1 if any leg joint is outside its soft position limits."""
    a: Entity = env.scene[asset_cfg.name]
    q = a.data.joint_pos[:, asset_cfg.joint_ids]
    lim = a.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    return ((q < lim[..., 0]) | (q > lim[..., 1])).any(dim=1).float()


# --------------------------------------------------------------------------- #
# Terminations
# --------------------------------------------------------------------------- #
def skill_time_out(env: "ManagerBasedRlEnv", recovery_fraction: float, recovery_duration_s: float = 6.0) -> torch.Tensor:
    """Recovery episodes last 6 s (2 s fall + 4 s recovery); others use the env limit."""
    rec = get_skill(env, recovery_fraction) == RECOVERY
    limit = int(round(recovery_duration_s / env.step_dt))
    return rec & (env.episode_length_buf >= limit)


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
def reset_recovery_state(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    recovery_fraction: float,
    height_range: tuple[float, float] = (0.35, 0.9),
    max_tilt: float = math.pi,
    joint_offset: tuple[float, float] = (-0.6, 0.6),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Recovery skill start state: in the air, random attitude and joint posture."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sk = get_skill(env, recovery_fraction)
    ids = env_ids[sk[env_ids] == RECOVERY]
    if ids.numel() == 0:
        return
    z0 = 0.45  # INIT_STATE base height, added to by reset_root_state_uniform
    reset_root_state_uniform(
        env,
        ids,
        pose_range={
            "x": (-0.3, 0.3),
            "y": (-0.3, 0.3),
            "z": (height_range[0] - z0, height_range[1] - z0),
            "roll": (-max_tilt, max_tilt),
            "pitch": (-max_tilt, max_tilt),
            "yaw": (-math.pi, math.pi),
        },
        velocity_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                        "roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-1.0, 1.0)},
        asset_cfg=asset_cfg,
    )
    reset_joints_by_offset(
        env,
        ids,
        position_range=joint_offset,
        velocity_range=(0.0, 0.0),
        asset_cfg=SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")),
    )


def randomize_motor_gains(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    kp_range: tuple[float, float] = (0.8, 1.2),
    kd_range: tuple[float, float] = (0.8, 1.2),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Table II "Motor Gain Multiplier": scale every PD actuator's kp/kd per env.

    Writes in place into the actuator parameter tensors (which are views into
    mjlab's fused actuator group, so the change reaches the control law).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    a: Entity = env.scene[asset_cfg.name]
    n = env_ids.numel()
    kp_s = torch.empty(n, device=env.device).uniform_(*kp_range)
    kd_s = torch.empty(n, device=env.device).uniform_(*kd_range)
    for act in a.actuators:
        if not (hasattr(act, "stiffness") and hasattr(act, "default_stiffness")):
            continue
        if act.default_stiffness is None:
            continue
        act.stiffness[env_ids] = act.default_stiffness[env_ids] * kp_s.unsqueeze(1)
        act.damping[env_ids] = act.default_damping[env_ids] * kd_s.unsqueeze(1)
    s = motor_gain_scale(env)
    s[env_ids, 0] = kp_s
    s[env_ids, 1] = kd_s


# --------------------------------------------------------------------------- #
# Curriculum - MUJICA Sec. V-A: progress once tracking holds, regress otherwise
# --------------------------------------------------------------------------- #
def speed_cap_from_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_start: float = 1.5,
    x_max: float = 7.0,
    step: float = 0.2,
    promote_rel_err: float = 0.20,
    demote_rel_err: float = 0.45,
    min_band_steps: float = 20000.0,
    reverse_max: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Fleet forward-speed ceiling driven by tracking quality in the at-cap band.

    Pools ``sum|err| / sum|cmd|`` over episodes that just ended (the command
    term's high-band accumulators, read before they are zeroed) until
    ``min_band_steps`` band samples are in, then raises the cap by ``step`` if
    the relative error is below ``promote_rel_err`` and lowers it above
    ``demote_rel_err``. State lives in ``env._xt_speed_*`` so checkpoints carry it.
    """
    term = env.command_manager.get_term(command_name)
    if not hasattr(env, "_xt_speed_cap"):
        env._xt_speed_cap = torch.tensor(float(x_start))
        env._xt_speed_acc = torch.zeros(3)  # err, mag, cnt
        env._xt_speed_rel_err = torch.tensor(float("nan"))
    m = term.metrics
    if env_ids is not None and len(env_ids) > 0 and "band_x_err" in m:
        acc = torch.stack([m["band_x_err"][env_ids].sum(), m["band_x_mag"][env_ids].sum(), m["band_x_cnt"][env_ids].sum()]).cpu()
        env._xt_speed_acc = env._xt_speed_acc + acc
    err, mag, cnt = (float(x) for x in env._xt_speed_acc)
    cap = float(env._xt_speed_cap)
    if cnt >= min_band_steps and mag > 0:
        rel = err / mag
        env._xt_speed_rel_err = torch.tensor(rel)
        if rel < promote_rel_err:
            cap = min(cap + step, x_max)
        elif rel > demote_rel_err:
            cap = max(cap - step, x_start)
        env._xt_speed_cap = torch.tensor(cap)
        env._xt_speed_acc = torch.zeros(3)
    term.cfg.ranges.lin_vel_x = (-min(cap, reverse_max), cap)
    return {"speed_cap_x": torch.tensor(cap), "speed_rel_err": env._xt_speed_rel_err.clone()}


# --------------------------------------------------------------------------- #
# Command: lateral-acceleration-feasible yaw at speed, zero for recovery envs
# --------------------------------------------------------------------------- #
class MujicaVelocityCommand(XTerraVelocityCommand):
    cfg: "MujicaVelocityCommandCfg"

    def _limit(self, env_ids: torch.Tensor) -> None:
        cmd = self.vel_command_b
        vx = cmd[env_ids, 0].abs()
        wz_lim = (self.cfg.max_lateral_accel / vx.clamp_min(1e-3)).clamp(max=float(self.cfg.ranges.ang_vel_z[1]))
        cmd[env_ids, 2] = torch.maximum(torch.minimum(cmd[env_ids, 2], wz_lim), -wz_lim)
        rec = get_skill(self._env, self.cfg.recovery_fraction)[env_ids] == RECOVERY
        cmd[env_ids[rec]] = 0.0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._limit(env_ids)

    def _update_command(self) -> None:
        super()._update_command()
        rec = get_skill(self._env, self.cfg.recovery_fraction) == RECOVERY
        self.vel_command_b[rec] = 0.0


@dataclass(kw_only=True)
class MujicaVelocityCommandCfg(XTerraVelocityCommandCfg):
    max_lateral_accel: float = 4.0
    """|w_z| <= a_lat / |v_x|: a 6 m/s dash is asked for curvature it can hold."""
    recovery_fraction: float = 0.0

    def build(self, env: "ManagerBasedRlEnv") -> MujicaVelocityCommand:
        return MujicaVelocityCommand(self, env)


def upright_gated(env: "ManagerBasedRlEnv", func: Callable, std: float = 0.5, **kwargs) -> torch.Tensor:
    """S2 unified reward: a tracking term counts only as much as the robot is upright,
    so 'zero velocity while lying down' is worth nothing."""
    return func(env, **kwargs) * torch.exp(-_tilt(env) ** 2 / std**2)
