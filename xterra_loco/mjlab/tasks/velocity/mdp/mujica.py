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


LEG_JOINT_REGEX = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")


def _leg_ids(env: "ManagerBasedRlEnv", asset_name: str = "robot") -> torch.Tensor:
    """Indices of the 12 leg joints, resolved by NAME (never a default slice).

    mjlab resolves ``SceneEntityCfg`` objects only when they are passed in a
    term's ``params``; a SceneEntityCfg used as a Python default argument stays
    unresolved and its ``joint_ids`` is ``slice(None)`` = ALL 16 joints. Wheel
    joint positions are accumulated rotation (tens to hundreds of rad), so any
    posture term that silently includes them dominates the whole reward. Every
    leg-only term in this module goes through this resolver instead.
    """
    cache = getattr(env, "_mujica_leg_ids", None)
    if cache is None:
        import re

        names = list(env.scene[asset_name].joint_names)
        pats = [re.compile(p) for p in LEG_JOINT_REGEX]
        ids = [i for i, n in enumerate(names) if any(p.fullmatch(n) for p in pats)]
        if len(ids) != 12 or any("wheel" in names[i] for i in ids):
            raise RuntimeError(f"leg joint resolution failed: {[names[i] for i in ids]}")
        cache = torch.tensor(ids, dtype=torch.long, device=env.device)
        env._mujica_leg_ids = cache
    return cache


# --------------------------------------------------------------------------- #
# Observations: estimator targets & privileged info
# --------------------------------------------------------------------------- #
def base_lin_vel_b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """True base linear velocity in the base frame, m/s (estimator target v_t)."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b


def finite_obs(env: "ManagerBasedRlEnv", func, term_name: str = "", **params) -> torch.Tensor:
    """Run an observation term and replace non-finite values with 0.

    Privileged ray/contact terms can very rarely return NaN (a ray grazing a box
    stair edge); rsl_rl aborts the whole run on one NaN. Each time one is replaced,
    the term name and env count are printed so the source stays visible.
    """
    x = func(env, **params)
    bad = ~torch.isfinite(x)
    if bad.any():
        n = int(bad.reshape(x.shape[0], -1).any(dim=1).sum())
        print(f"[finite_obs] step {int(env.common_step_counter)}: term '{term_name}' non-finite in {n} envs -> 0")
        x = torch.where(bad, torch.zeros_like(x), x)
    return x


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


def ang_vel_z_error_l1(
    env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """|cmd_w - w_z|: a non-saturating yaw-rate signal.

    The exp kernel (and the clamped heading term) are flat at the error a
    non-turning policy starts from (1 rad/s -> exp(-4) at sigma 0.5), so on their
    own they never teach turning; an L1 error has the same gradient at any error.
    """
    cmd = env.command_manager.get_command(command_name)[:, 2]
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    return torch.abs(cmd - w)


def lin_vel_y_error_l1(
    env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """|cmd_vy - v_y|: non-saturating side-slip signal (the fixed-width exp kernel
    pays exp(-0.8) = 0.45 at a 0.27 m/s slide - almost no gradient to remove it)."""
    cmd = env.command_manager.get_command(command_name)[:, 1]
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 1]
    return torch.abs(cmd - v)


def gravity_alignment_exp(env: "ManagerBasedRlEnv", std: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """R_gravity = exp(-angle(g_b, g_world)^2 / sigma^2)."""
    return torch.exp(-_tilt(env, asset_cfg) ** 2 / std**2)


def stand_pose_exp(
    env: "ManagerBasedRlEnv",
    std: float = 0.5,
    upright_angle: float = 0.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """R_poserr = exp(-||q_leg - q_stand||^2 / sigma^2) once |angle(g_b, g_world)| < eps (legs only)."""
    a: Entity = env.scene[asset_cfg.name]
    ids = _leg_ids(env, asset_cfg.name)
    q = a.data.joint_pos[:, ids]
    q0 = a.data.default_joint_pos[:, ids]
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
    max_error: float = 1.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Squared heading error against the integral of the OPERATOR yaw-rate command.

    The error is the one the heading-hold PID steers on (command term state), so
    after a push turns the robot the penalty stays until it has turned back - the
    reference never snaps to the new heading. Clamped so a tumble cannot dominate.
    """
    term = env.command_manager.get_term(command_name)
    err = getattr(term, "heading_err", None)
    if err is None:
        return torch.zeros(env.num_envs, device=env.device)
    return err.clamp(-max_error, max_error) ** 2


def cross_track_l1(env: "ManagerBasedRlEnv", command_name: str, max_error: float = 2.0) -> torch.Tensor:
    """|lateral offset| from the commanded straight line (PID state), metres."""
    term = env.command_manager.get_term(command_name)
    y = getattr(term, "cross_track", None)
    if y is None:
        return torch.zeros(env.num_envs, device=env.device)
    return y.abs().clamp(max=max_error)


def stepping_needed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    smooth_sensor: str | None = None,
    step_threshold: float = 0.04,
    lateral_threshold: float = 0.1,
    stall_ratio: float = 0.4,
    settle_s: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """1 where rolling cannot do the job, so the legs must step:

    * a lateral command (the wheels cannot roll sideways),
    * stalled: commanded forward but moving at < ``stall_ratio`` of it (blocked by
      a step / curb - what a blind robot can feel),
    * a step edge in the terrain scan (privileged; reward only).
    """
    cmd = env.command_manager.get_command(command_name)
    v = env.scene[asset_cfg.name].data.root_link_lin_vel_b
    lateral = cmd[:, 1].abs() > lateral_threshold
    along = v[:, 0] * torch.sign(cmd[:, 0])
    stalled = (cmd[:, 0].abs() > 0.3) & (along < stall_ratio * cmd[:, 0].abs())
    # not while still accelerating onto a fresh command (that is not a stall)
    term = env.command_manager.get_term(command_name)
    held = float(term.cfg.resampling_time_range[0]) - term.time_left
    stalled = stalled & (held > settle_s)
    need = lateral | stalled
    if smooth_sensor is not None:
        need = need | (terrain_smooth_mask(env, smooth_sensor, step_threshold) < 0.5)
    return need.float()


def low_speed_step(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    speed_gate: float = 3.0,
    target_air_time: float = 0.15,
    smooth_sensor: str | None = None,
    step_threshold: float = 0.04,
) -> torch.Tensor:
    """Step bonus below the rolling limit, ONLY where stepping is needed.

    Pays min(air_time, target) at each wheel touchdown (never negative), gated by
    :func:`stepping_needed` - flat-ground rolling stays lift-free.
    """
    data = env.scene[sensor_name].data
    first = env.scene[sensor_name].compute_first_contact(env.step_dt)
    r = torch.sum(data.last_air_time.clamp(min=0.0, max=target_air_time) * first.float(), dim=1) / target_air_time
    cmd = env.command_manager.get_command(command_name)
    slow = (torch.norm(cmd[:, :2], dim=1) < speed_gate).float()
    return r * slow * stepping_needed(env, command_name, smooth_sensor, step_threshold)


def zero_command_stance_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """At (near-)zero command, sit in the calibrated INIT_STATE stance (README section 5).

    LEG joints only: wheel positions are accumulated rotation and must never
    enter a posture error.
    """
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < command_threshold
    a: Entity = env.scene[asset_cfg.name]
    ids = _leg_ids(env, asset_cfg.name)
    err = torch.sum((a.data.joint_pos[:, ids] - a.data.default_joint_pos[:, ids]) ** 2, dim=1)
    return err * still.float()


def rolling_stance_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    speed_gate: float = 3.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
    step_free: bool = False,
    smooth_sensor: str | None = None,
) -> torch.Tensor:
    """Below the rolling limit, roll in the calibrated stance (legs only).

    Where wheels alone suffice the legs have no job, and any posture drift loads
    the wheels unevenly: measured under a 10 kg payload at 1 m/s, a stroke-trained
    policy rolled crouched with 3.5x the left/right ground-force asymmetry and 5x
    the wheel slip of the pre-stroke policy, and yawed at +0.15 rad/s.
    """
    cmd = env.command_manager.get_command(command_name)
    slow = (torch.norm(cmd[:, :2], dim=1) < speed_gate).float()
    a: Entity = env.scene[asset_cfg.name]
    ids = _leg_ids(env, asset_cfg.name)
    err = torch.sum((a.data.joint_pos[:, ids] - a.data.default_joint_pos[:, ids]) ** 2, dim=1)
    if step_free:
        slow = slow * (1.0 - stepping_needed(env, command_name, smooth_sensor))
    return err * slow


def left_right_symmetry_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    vy_gate: float = 0.2,
    wz_gate: float = 0.2,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """On straight-line commands, mirrored legs hold mirrored angles.

    Pairs FL/FR and RL/RR: (q_hip_L + q_hip_R)^2 + (q_thigh_L - q_thigh_R)^2 +
    (q_calf_L - q_calf_R)^2 (hip abduction flips sign under the sagittal mirror).
    A left/right-symmetric body produces no net yaw torque or side force, so the
    straight-line run cannot drift whatever the stroke does (at speed this makes
    the stroke a bound: front pair together, rear pair together). Measured
    without it: trot-like stroke drifted vy -0.21 m/s, w_z +0.1 rad/s at 4-7 m/s,
    and a 10 kg payload at 1 m/s yawed +0.12 rad/s from an uneven rolling posture.
    Off whenever lateral or yaw motion is commanded, so turning is unaffected.
    """
    cache = getattr(env, "_mujica_lr_pairs", None)
    a: Entity = env.scene[asset_cfg.name]
    if cache is None:
        names = list(a.joint_names)
        idx = lambda n: names.index(n)  # noqa: E731
        L, R, sgn = [], [], []
        for fl, fr in (("FL", "FR"), ("RL", "RR")):
            for j, sign in (("hip", 1.0), ("thigh", -1.0), ("calf", -1.0)):
                L.append(idx(f"{fl}_{j}_joint")); R.append(idx(f"{fr}_{j}_joint")); sgn.append(sign)
        cache = (
            torch.tensor(L, device=env.device),
            torch.tensor(R, device=env.device),
            torch.tensor(sgn, device=env.device),
        )
        env._mujica_lr_pairs = cache
    li, ri, sgn = cache
    q = a.data.joint_pos - a.data.default_joint_pos
    diff = q[:, li] + sgn * q[:, ri]  # hip: L + R ; thigh/calf: L - R
    cmd = env.command_manager.get_command(command_name)
    straight = ((cmd[:, 1].abs() < vy_gate) & (cmd[:, 2].abs() < wz_gate)).float()
    return torch.sum(diff**2, dim=1) * straight


def terrain_smooth_mask(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "terrain_scan",
    step_threshold: float = 0.04,
    grid_shape: tuple[int, int] = (11, 17),
) -> torch.Tensor:
    """1 where the ground around the robot has no step: the largest height jump
    between neighbouring scan points (0.1 m apart) is below ``step_threshold``.

    Flat ground and 15 deg slopes (<= 2.7 cm per 10 cm) are smooth; stair risers
    and large bumps are not. Privileged (reward-side only). Cached per step.
    """
    step = int(env.common_step_counter)
    cache = getattr(env, "_mujica_smooth_cache", None)
    if cache is not None and cache[0] == step and cache[1].shape[0] == env.num_envs:
        return cache[1]
    data = env.scene[sensor_name].data
    z = data.hit_pos_w[..., 2]
    miss = (data.distances < 0) | ~torch.isfinite(data.distances) | ~torch.isfinite(z)
    med = torch.nanmedian(torch.where(miss, torch.nan, z), dim=1, keepdim=True).values
    med = torch.nan_to_num(med, nan=0.0)
    z = torch.where(miss, med.expand_as(z), z).reshape(env.num_envs, *grid_shape)
    jump = torch.maximum(
        (z[..., :, 1:] - z[..., :, :-1]).abs().amax(dim=(-1, -2)),
        (z[..., 1:, :] - z[..., :-1, :]).abs().amax(dim=(-1, -2)),
    )
    smooth = (jump < step_threshold).float()
    env._mujica_smooth_cache = (step, smooth)
    return smooth


def wheel_air_low_speed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    speed_gate: float = 3.0,
    smooth_sensor: str | None = None,
    step_threshold: float = 0.04,
) -> torch.Tensor:
    """Number of airborne wheels while the command is within rolling range.

    MUJICA's wheel-ground estimate exists to "suppress unnecessary leg lifting on
    flat ground"; above ``speed_gate`` (near the 3.44 m/s rolling ceiling) leg
    strides are the only way to go faster, so the penalty switches off there.
    """
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, -1)
    cmd = env.command_manager.get_command(command_name)
    slow = (torch.norm(cmd[:, :2], dim=1) < speed_gate).float()
    out = (found <= 0).float().sum(dim=1) * slow
    if smooth_sensor is not None:
        # Only where rolling suffices: steps, a stall and lateral commands NEED a lifted wheel.
        out = out * (1.0 - stepping_needed(env, command_name, smooth_sensor, step_threshold))
    return out


def stride_air_time_high_speed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    speed_gate: float = 3.2,
    target_air_time: float = 0.12,
) -> torch.Tensor:
    """Bonus for wheel strides when commanded past the rolling limit.

    Pays min(air_time, target) at each touchdown - never negative. A
    (air - target) form PENALIZES the brief lifts that start a stroke and
    measurably drove exploration away from stepping (validation run: -0.02/s).
    """
    data = env.scene[sensor_name].data
    first = env.scene[sensor_name].compute_first_contact(env.step_dt)
    air = data.last_air_time
    r = torch.sum(air.clamp(min=0.0, max=target_air_time) * first.float(), dim=1) / target_air_time
    fast = (env.command_manager.get_command(command_name)[:, 0] > speed_gate).float()
    return r * fast


ROLLING_LIMIT_MPS = 3.44  # 40 rad/s x 0.086 m: wheels alone cannot go faster


def excess_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_roll: float = 3.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """m/s of forward speed above ``v_roll``, capped at the command's excess.

    Unnormalized on purpose: above the rolling limit every extra m/s is worth the
    same, whatever the command (``forward_progress`` divides by the command, so
    at 6 m/s it pays only 1/6 per m/s).
    """
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    room = (cmd_x - v_roll).clamp_min(0.0)
    return torch.minimum((v_x - v_roll).clamp_min(0.0), room)


def stance_sweep_propulsion(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    speed_gate: float = 3.2,
    min_speed: float = 2.0,
    max_rel_speed: float = 4.0,
    swing_weight: float = 0.0,
) -> torch.Tensor:
    """Leg-assisted propulsion past the wheel limit ("skating" stroke).

    With ``swing_weight > 0`` this is the FULL-CYCLE stroke reward: wheels in the
    air are also paid ``swing_weight * (+v_axle_rel_x)`` for swinging FORWARD
    (and charged for moving back). Stance-only credit never pays the swing half
    of the cycle, so lifting a wheel earns nothing until a whole coordinated
    stroke already exists - the policy never starts one (validated: 500
    iterations plateaued at the wheel limit). Moving a leg back and forth with
    the wheel always down nets zero either way.


    A wheel in contact rolls at most 40 rad/s x r = 3.44 m/s relative to its
    AXLE; the body goes faster only if stance axles move BACKWARD relative to
    the body (v_body = v_rim - v_axle_rel). Per wheel in contact this pays
    ``-v_axle_rel_x`` (body frame): positive for a backward stroke, NEGATIVE for
    a forward stroke on the ground (drag). The sum is therefore positive only for
    a gait that returns its legs IN THE AIR - exactly the propulsive pattern -
    and cannot be farmed by wiggling legs in contact.

    ``asset_cfg`` must carry the 4 axle sites (FL, FR, RL, RR) and be passed in
    ``params`` so mjlab resolves it. Active only when commanded past
    ``speed_gate`` and already moving faster than ``min_speed``.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    a: Entity = env.scene[asset_cfg.name]
    d = a.data
    rel_w = d.site_pos_w[:, asset_cfg.site_ids] - d.root_link_pos_w.unsqueeze(1)  # (B, 4, 3)
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
    p_b = quat_apply_inverse(q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)
    prev = getattr(env, "_mujica_axle_prev_b", None)
    fresh = (env.episode_length_buf <= 1).view(-1, 1, 1)
    if prev is None or prev.shape != p_b.shape:
        prev = p_b.clone()
    prev = torch.where(fresh, p_b, prev)
    v_rel_x = (p_b[..., 0] - prev[..., 0]) / env.step_dt  # (B, 4)
    env._mujica_axle_prev_b = p_b.clone()
    contact = (env.scene[sensor_name].data.found.reshape(env.num_envs, -1) > 0).float()
    v = v_rel_x.clamp(-max_rel_speed, max_rel_speed)
    stroke = -v * contact + swing_weight * v * (1.0 - contact)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = d.root_link_lin_vel_b[:, 0]
    gate = ((cmd_x > speed_gate) & (v_x > min_speed)).float()
    # Only while still below the command (fading over the last 0.5 m/s): the
    # stroke is for reaching the commanded speed, not for overshooting it
    # (uncapped: 4.0 m/s commanded -> 4.7 m/s).
    need = ((cmd_x - v_x) / 0.5).clamp(0.0, 1.0)
    return stroke.sum(dim=1) * 0.5 * gate * need  # ~ per stance pair


def relax_at_speed(
    env: "ManagerBasedRlEnv",
    inner: Callable,
    command_name: str,
    speed_gate: float = 3.2,
    factor: float = 0.25,
    **kwargs,
) -> torch.Tensor:
    """Scale a posture-regularizer by ``factor`` when commanded past ``speed_gate``.

    A stroke gait needs some vertical bounce and pitch/roll rate; full-strength
    penalties for them would veto the gait. Hard safety (tilt constraint, 60 deg
    termination, self-collision) is NOT routed through this.
    """
    out = inner(env, **kwargs)
    fast = env.command_manager.get_command(command_name)[:, 0] > speed_gate
    return out * torch.where(fast, torch.full_like(out, factor), torch.ones_like(out))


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


def cost_joint_limits(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """1 if any LEG joint is outside its soft position limits."""
    a: Entity = env.scene[asset_cfg.name]
    ids = _leg_ids(env, asset_cfg.name)
    q = a.data.joint_pos[:, ids]
    lim = a.data.soft_joint_pos_limits[:, ids]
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
        asset_cfg=_resolved_legs_cfg(env),
    )


def _resolved_legs_cfg(env: "ManagerBasedRlEnv") -> SceneEntityCfg:
    cfg = getattr(env, "_mujica_legs_cfg", None)
    if cfg is None:
        cfg = SceneEntityCfg("robot", joint_names=LEG_JOINT_REGEX)
        cfg.resolve(env.scene)
        env._mujica_legs_cfg = cfg
    return cfg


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
    cooldown_steps: int = 1200,
) -> dict[str, torch.Tensor]:
    """Fleet forward-speed ceiling driven by tracking quality in the at-cap band.

    Pools ``sum|err| / sum|cmd|`` over episodes that just ended (the command
    term's high-band accumulators, read before they are zeroed) until
    ``min_band_steps`` band samples are in, then raises the cap by ``step`` if
    the relative error is below ``promote_rel_err`` and lowers it above
    ``demote_rel_err``. At most one change per ``cooldown_steps`` env steps
    (1200 = 50 PPO iterations of 24 steps): the band statistic must come from a
    policy that has had time to adapt to the CURRENT cap, otherwise the cap
    ratchets up on stale, slower-command episodes (seen: 2.3 -> 3.5 m/s in 20
    iterations, then falls). State lives in ``env._xt_speed_*`` so checkpoints
    carry it.
    """
    term = env.command_manager.get_term(command_name)
    if not hasattr(env, "_xt_speed_cap"):
        import os

        x_start = float(os.environ.get("XTERRA_SPEED_CAP_START", x_start))
        env._xt_speed_cap = torch.tensor(float(x_start))
        env._xt_speed_acc = torch.zeros(3)  # err, mag, cnt
        env._xt_speed_rel_err = torch.tensor(float("nan"))
    m = term.metrics
    if env_ids is not None and len(env_ids) > 0 and "band_x_err" in m:
        acc = torch.stack([m["band_x_err"][env_ids].sum(), m["band_x_mag"][env_ids].sum(), m["band_x_cnt"][env_ids].sum()]).cpu()
        env._xt_speed_acc = env._xt_speed_acc + acc
    err, mag, cnt = (float(x) for x in env._xt_speed_acc)
    cap = float(env._xt_speed_cap)
    last = int(getattr(env, "_xt_speed_last_change", torch.tensor(-10**9)))
    cooled = int(env.common_step_counter) - last >= cooldown_steps
    if cnt >= min_band_steps and mag > 0 and not cooled:
        env._xt_speed_acc = torch.zeros(3)  # discard samples taken right after a change
    elif cnt >= min_band_steps and mag > 0:
        rel = err / mag
        env._xt_speed_rel_err = torch.tensor(rel)
        new = cap
        if rel < promote_rel_err:
            new = min(cap + step, x_max)
        elif rel > demote_rel_err:
            new = max(cap - step, x_start)
        if new != cap:
            env._xt_speed_last_change = torch.tensor(int(env.common_step_counter))
        cap = new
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
        # Dash lane (at-cap envs): straight-ish runs, the 100 m dash it trains for.
        dash = env_ids[self.is_atcap_env[env_ids]]
        if dash.numel():
            cmd[dash, 1] = 0.0
            cmd[dash, 2] *= self.cfg.dash_yaw_scale
        # Transition lane: straight runs through the rolling -> stroke band, which
        # uniform sampling under a 6 m/s cap visits rarely (it drifted most there).
        tf = float(self.cfg.rel_transition_envs)
        if tf > 0.0:
            pick = env_ids[(torch.rand(env_ids.numel(), device=self.device) < tf) & ~self.is_atcap_env[env_ids]
                           & ~self.is_standing_env[env_ids]]
            if pick.numel():
                lo, hi = self.cfg.transition_range
                cap = float(self.cfg.ranges.lin_vel_x[1])
                hi = min(hi, cap)
                if hi > lo:
                    cmd[pick, 0] = lo + torch.rand(pick.numel(), device=self.device) * (hi - lo)
                    cmd[pick, 1] = 0.0
                    cmd[pick, 2] = 0.0
        # Stair tiles: no dash commands into risers (stairs are a <= 2 m/s skill).
        cols = tuple(self.cfg.slow_terrain_columns)
        terrain = getattr(self._env.scene, "terrain", None)
        if cols and terrain is not None and getattr(terrain, "terrain_types", None) is not None:
            on_slow = torch.isin(terrain.terrain_types[env_ids], torch.tensor(cols, device=self.device))
            lim = float(self.cfg.slow_terrain_max_vx)
            cmd[env_ids, 0] = torch.where(on_slow, cmd[env_ids, 0].clamp(-lim, lim), cmd[env_ids, 0])
        # Lateral command shrinks with forward speed (no 1 m/s side-steps at 6 m/s).
        vx = cmd[env_ids, 0].abs()
        vy_lim = (1.0 - self.cfg.vy_shrink_per_mps * vx).clamp(min=self.cfg.vy_min_at_speed, max=float(self.cfg.ranges.lin_vel_y[1]))
        cmd[env_ids, 1] = torch.maximum(torch.minimum(cmd[env_ids, 1], vy_lim), -vy_lim)
        wz_lim = (self.cfg.max_lateral_accel / vx.clamp_min(1e-3)).clamp(max=float(self.cfg.ranges.ang_vel_z[1]))
        cmd[env_ids, 2] = torch.maximum(torch.minimum(cmd[env_ids, 2], wz_lim), -wz_lim)
        rec = get_skill(self._env, self.cfg.recovery_fraction)[env_ids] == RECOVERY
        cmd[env_ids[rec]] = 0.0

    def _hh_state(self) -> None:
        if not hasattr(self, "wz_raw"):
            n, d = self.num_envs, self.device
            self.wz_raw = torch.zeros(n, device=d)       # operator yaw-rate command
            self.heading_ref = torch.zeros(n, device=d)  # integral of wz_raw
            self.heading_err = torch.zeros(n, device=d)  # e, as the deploy wrapper integrates it
            self.cross_track = torch.zeros(n, device=d)  # y off the commanded line
            self.gyro_bias = torch.zeros(n, device=d)    # integrated gyro != true heading
            self.hh_fresh = torch.ones(n, dtype=torch.bool, device=d)

    def reset(self, env_ids=None):
        self._hh_state()
        self.hh_fresh[env_ids] = True
        return super().reset(env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._limit(env_ids)
            self._hh_state()
            self.wz_raw[env_ids] = self.vel_command_b[env_ids, 2]

    def _update_command(self) -> None:
        self._hh_state()
        # the base class must see the operator command, not last step's correction
        self.vel_command_b[:, 2] = self.wz_raw
        super()._update_command()
        rec = get_skill(self._env, self.cfg.recovery_fraction) == RECOVERY
        self.vel_command_b[rec] = 0.0
        self._heading_hold(rec)

    def _heading_hold(self, rec: torch.Tensor) -> None:
        """Training twin of ``HeadingHoldPolicy`` (rl/mujica/networks.py): the policy
        is trained on the PID-corrected yaw-rate command it will be deployed with."""
        cfg = self.cfg
        cmd = self.vel_command_b
        dt = self._env.step_dt
        yaw = self.robot.data.heading_w
        wz_cmd = cmd[:, 2].clone()
        fresh = self.hh_fresh | rec
        if fresh.any():
            ids = fresh.nonzero().flatten()
            self.heading_ref[ids] = yaw[ids]
            self.cross_track[ids] = 0.0
            b = float(cfg.hh_gyro_bias)
            self.gyro_bias[ids] = (torch.rand(ids.numel(), device=self.device) * 2 - 1) * b
            self.hh_fresh[ids] = False
        # reference follows the operator command; a gyro bias drifts it like the real integrator
        self.heading_ref = _wrap(self.heading_ref + (wz_cmd - self.gyro_bias) * dt)
        e = _wrap(yaw - self.heading_ref)
        v = self.robot.data.root_link_lin_vel_b
        straight = (wz_cmd.abs() < cfg.hh_turn_deadband).float()
        y = (self.cross_track + (v[:, 0] * torch.sin(e) + v[:, 1] * torch.cos(e) - cmd[:, 1]) * dt) * straight
        self.cross_track = y.clamp(-5.0, 5.0)
        self.heading_err = e
        if cfg.hh_kp <= 0.0:
            return
        moving = (cmd[:, 0].abs() > 0.3).float() * torch.sign(cmd[:, 0])
        e_line = (-cfg.hh_ky * self.cross_track).clamp(-cfg.hh_line_angle_max, cfg.hh_line_angle_max) * moving
        wz = wz_cmd - cfg.hh_kp * (e - e_line)
        lim = (cfg.max_lateral_accel / cmd[:, 0].abs().clamp_min(1e-3)).clamp(max=float(cfg.ranges.ang_vel_z[1]))
        wz = torch.maximum(torch.minimum(wz, lim), -lim)
        cmd[:, 2] = torch.where(rec, torch.zeros_like(wz), wz)


@dataclass(kw_only=True)
class MujicaVelocityCommandCfg(XTerraVelocityCommandCfg):
    max_lateral_accel: float = 4.0
    """|w_z| <= a_lat / |v_x|: a 6 m/s dash is asked for curvature it can hold."""
    dash_yaw_scale: float = 0.3
    """At-cap (dash) envs: v_y = 0 and yaw command scaled by this (steering, not spinning)."""
    vy_shrink_per_mps: float = 0.15
    vy_min_at_speed: float = 0.3
    slow_terrain_columns: tuple[int, ...] = ()
    """Terrain-generator columns (sub-terrain order) whose envs get |v_x| <= slow_terrain_max_vx."""
    slow_terrain_max_vx: float = 2.0
    rel_transition_envs: float = 0.0
    """Straight 2.5-4.5 m/s lane. Tried at 0.10 (with yaw_rate_error -2): lost top
    speed (5.77 -> 5.58) and high-speed straightness for no mid-band gain; off."""
    transition_range: tuple[float, float] = (2.5, 4.5)
    recovery_fraction: float = 0.0
    # PID heading / line hold (same law and gains as the exported HeadingHoldPolicy)
    hh_kp: float = 2.0
    hh_ky: float = 0.3
    hh_line_angle_max: float = 0.35
    hh_turn_deadband: float = 0.05
    hh_gyro_bias: float = 0.01
    """rad/s, per-episode: the deployed integrator runs on a biased gyro."""

    def build(self, env: "ManagerBasedRlEnv") -> MujicaVelocityCommand:
        return MujicaVelocityCommand(self, env)


def upright_gated(env: "ManagerBasedRlEnv", func: Callable, std: float = 0.5, **kwargs) -> torch.Tensor:
    """S2 unified reward: a tracking term counts only as much as the robot is upright,
    so 'zero velocity while lying down' is worth nothing."""
    return func(env, **kwargs) * torch.exp(-_tilt(env) ** 2 / std**2)
