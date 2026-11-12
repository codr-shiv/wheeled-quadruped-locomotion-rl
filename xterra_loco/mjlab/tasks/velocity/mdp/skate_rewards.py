"""Reward terms for the gait task (``RewardCfg`` / ``DriftCfg`` in ``config/dhav1w/gait_cfg.py``).

Two papers, adapted to RL with the fixed 360-d / 16-d policy contract:

**Bjelonic et al., arXiv 2010.06322: kinematic leg utility.** Each leg has a utility
``u_i = 1 - sqrt((e_par/lam_par)^2 + (e_perp/lam_perp)^2)``, an ellipse around
the wheel's reference position. A leg stays on the ground while ``u_i >= u_bar``
and swings to recover once it falls below. A leg may not swing while a
neighbour (front/rear pair or left/right pair) is swinging. Here the reference is
the axle position in the base frame at the default stance (FK of the MJCF), so
the term needs no touchdown memory. The axes are the base x (the rolling
direction of the non-steerable wheels) and y.

* :func:`leg_utility_swing`: lift-off as a reward. An airborne leg earns
  ``(u_bar - u)/u_bar``: positive when it is out of reach, negative when it did
  not need to step (cost of transport). A grounded leg past its reach (``u < 0``)
  is penalised.
* :func:`neighbor_swing`: number of adjacent pairs airborne at once.

**Chamorro et al., arXiv 2402.06143: position-based task.** The robot may slow
down at an obstacle and catch up later, because the main reward checks *where*
it is near the end of a window, not its speed every step. The policy still sees
a velocity command (its input is fixed), so the goal is the commanded velocity
integrated over the current command segment in the world frame:

* :func:`segment_position_goal`: ``(1/T_r) / (1 + (|e|/sigma)^2)`` in the last
  ``T_r`` seconds of each segment, where ``e`` is the position error.
* :func:`position_stall`: 1 while the robot is nearly stopped but still more than
  ``stall_dist`` behind its goal.

**Ours, not from the papers.** Past the 3.44 m/s rolling ceiling a wheel's hub
cannot go faster, but the body can if the stance leg sweeps the hub backwards
relative to the body. :func:`stance_leg_push` rewards that sweep only for
commands above the ceiling. The swing that resets the leg is what
:func:`leg_utility_swing` pays for, so together they form a stroke / recover
cycle: a roller-skating trot.

:func:`joint_deviation_speed_gated` relaxes the hip-abduction posture penalty at
speed, so the policy may swizzle (the README stance still holds at low speed).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from . import go2_parity_rewards as gpr
from .common_fix_rewards import _segment_changed, speed_gate_scale

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# Leg order matches the wheel contact sensor and AXLE_SITES (FL, FR, RL, RR).
# Neighbours per Bjelonic: front pair, rear pair, left pair, right pair.
NEIGHBOR_PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3))


@lru_cache(maxsize=None)
def nominal_axle_offsets_b(site_names: tuple[str, ...]) -> tuple[tuple[float, float, float], ...]:
    """Axle positions in the base frame at the default stance, from FK of the MJCF.

    Read-only: loads ``dhav1w.xml`` and ``INIT_STATE``, changes nothing.
    """
    import mujoco
    import numpy as np

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_XML, INIT_STATE

    m = mujoco.MjModel.from_xml_path(str(DHAV1W_XML))
    d = mujoco.MjData(m)
    for name, val in INIT_STATE.joint_pos.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:  # skips regex keys such as ".*_wheel_joint"
            d.qpos[m.jnt_qposadr[jid]] = val
    mujoco.mj_kinematics(m, d)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    rot = d.xmat[base].reshape(3, 3)
    out = []
    for s in site_names:
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s)
        if sid < 0:
            raise KeyError(f"site {s!r} not in {DHAV1W_XML}")
        out.append(tuple(float(x) for x in rot.T @ (d.site_xpos[sid] - d.xpos[base])))
    return tuple(out)


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #
def _axle_pos_b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle positions relative to the base, in the base frame. [B, 4, 3]"""
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    rel_w = d.site_pos_w[:, asset_cfg.site_ids] - d.root_link_pos_w.unsqueeze(1)
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
    return quat_apply_inverse(q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)


def _axle_vel_rel_b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle velocity relative to the base (rigid-body part removed), base frame. [B, 4, 3]"""
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    r_w = d.site_pos_w[:, asset_cfg.site_ids] - d.root_link_pos_w.unsqueeze(1)
    w = d.root_link_ang_vel_w.unsqueeze(1).expand_as(r_w)
    v_rel_w = d.site_lin_vel_w[:, asset_cfg.site_ids] - d.root_link_lin_vel_w.unsqueeze(1) - torch.cross(w, r_w, dim=-1)
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, r_w.shape[1], -1)
    return quat_apply_inverse(q.reshape(-1, 4), v_rel_w.reshape(-1, 3)).reshape(r_w.shape)


def leg_utility(
    axle_pos_b: torch.Tensor,
    nominal_b: torch.Tensor,
    lam_par: float,
    lam_perp: float,
) -> torch.Tensor:
    """Bjelonic's ellipse utility per leg, clamped to [-1, 1]. [B, 4]"""
    e = axle_pos_b[..., :2] - nominal_b[..., :2]
    r = torch.sqrt((e[..., 0] / lam_par) ** 2 + (e[..., 1] / lam_perp) ** 2)
    return torch.clamp(1.0 - r, min=-1.0, max=1.0)


def _nominal(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    cache = getattr(env, "_xt_skate_nominal", None)
    if cache is None:
        names = tuple(asset_cfg.site_names) if not isinstance(asset_cfg.site_names, str) else (asset_cfg.site_names,)
        cache = torch.tensor(nominal_axle_offsets_b(names), device=env.device)
        env._xt_skate_nominal = cache
    return cache


def _airborne(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    return air > 0.0


# --------------------------------------------------------------------------- #
# Bjelonic: kinematic leg utility                                             #
# --------------------------------------------------------------------------- #
def leg_utility_swing(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    lam_par: float = 0.20,
    lam_perp: float = 0.10,
    u_bar: float = 0.25,
    command_name: str | None = None,
    agility_relax: float = 0.0,
    vy_ref: float = 0.4,
    wz_ref: float = 2.0,
) -> torch.Tensor:
    """Mean over legs: airborne -> ``clamp((u_bar - u)/u_bar, -1, 1)``;
    grounded -> ``-clamp(-u, 0, 1)`` (dragged past reach).

    With ``agility_relax`` (run 6) the NEGATIVE values (a "needless" step, or a
    dragged leg) are scaled by ``agility_scale``: a sidestep starts with the leg
    still in reach, which this term otherwise punishes as needless.
    """
    u = leg_utility(_axle_pos_b(env, asset_cfg), _nominal(env, asset_cfg), lam_par, lam_perp)
    air = _airborne(env, sensor_name)
    swing_val = torch.clamp((u_bar - u) / u_bar, min=-1.0, max=1.0)
    stance_val = -torch.clamp(-u, min=0.0, max=1.0)
    v = torch.where(air, swing_val, stance_val)
    if command_name is not None and agility_relax > 0.0:
        k = agility_scale(env, command_name, agility_relax, vy_ref, wz_ref).unsqueeze(1)
        v = torch.where(v < 0.0, v * k, v)
    return v.mean(dim=1)


def diagonal_stroke(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    gate_lo: float = 3.0,
    gate_hi: float = 3.6,
    max_air_s: float | None = None,
) -> torch.Tensor:
    """1 when exactly one diagonal pair (FL+RR or FR+RL) is airborne, at speed.

    The counterpart of :func:`neighbor_swing`: that term forbids the unstable
    pairs, this one pays the trotting pair Bjelonic's rule allows, so the
    stroke/recover cycle is found sooner. Scaled by a ramp on the forward
    command (0 below gate_lo), so it never asks for steps at rolling speeds.

    ``max_air_s`` (gait_v2): the pair is paid only while the gait ALTERNATES. A flight
    of one diagonal pays only if the previous diagonal flight was the other pair (or
    there was none yet this episode), and for at most ``max_air_s`` seconds. Holding
    one pair in the air, or hopping on the same pair again and again, pays nothing.
    """
    a = _airborne(env, sensor_name)
    fl, fr, rl, rr = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    da, db = fl & rr & ~fr & ~rl, fr & rl & ~fl & ~rr
    on = 1.0 - speed_gate_scale(env, command_name, gate_lo, gate_hi, relax=1.0)
    if max_air_s is None:
        return (da | db).float() * on
    cur = da.long() - db.long()  # +1: FL+RR flying, -1: FR+RL flying, 0: neither
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_diag", None)
    if st is None or st["cur"].shape[0] != env.num_envs:
        z = torch.zeros(env.num_envs, dtype=torch.long, device=cur.device)
        st = {"step": -1, "cur": z, "prev": z.clone(), "t": torch.zeros(env.num_envs, device=cur.device)}
    if st["step"] != step:
        fresh = env.episode_length_buf <= 1
        last = torch.where(fresh, torch.zeros_like(cur), st["cur"])
        prev = torch.where(fresh, torch.zeros_like(cur), st["prev"])
        changed = cur != last
        prev = torch.where(changed & (last != 0), last, prev)
        t = torch.where(changed | fresh, torch.zeros_like(st["t"]), st["t"] + env.step_dt)
        st = {"step": step, "cur": cur, "prev": prev, "t": t}
        env._xt_diag = st
    pay = (cur != 0) & (cur != st["prev"]) & (st["t"] <= max_air_s)
    return pay.float() * on


def neighbor_swing(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Number of neighbouring leg pairs airborne at the same time (0..4)."""
    air = _airborne(env, sensor_name).float()
    return sum(air[:, a] * air[:, b] for a, b in NEIGHBOR_PAIRS)


# --------------------------------------------------------------------------- #
# Ours: stance stroke past the rolling ceiling                                #
# --------------------------------------------------------------------------- #
def stance_leg_push(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    w_lo: float = 34.0,
    w_hi: float = 40.0,
    v_max: float = 2.0,
    min_cmd: float = 1.0,
) -> torch.Tensor:
    """Mean over legs of rearward axle speed relative to the base (clipped to
    ``v_max``, normalised to 0..1), on grounded wheels spinning near their limit.

    Per wheel the gate is ``clamp((|w| - w_lo)/(w_hi - w_lo), 0, 1)``: a wheel
    at 40 rad/s cannot push any harder, so from there only the leg adds speed.
    Above 45 rad/s the motor can only brake, so sweeping the hub back is also
    what keeps a grounded wheel below that while the body goes faster.
    """
    v_rel = _axle_vel_rel_b(env, asset_cfg)[..., 0]
    grounded = (~_airborne(env, sensor_name)).float()
    push = torch.clamp(-v_rel, min=0.0, max=v_max) / v_max
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    gate = torch.clamp((w - w_lo) / max(w_hi - w_lo, 1e-6), min=0.0, max=1.0)
    cmd_fwd = (env.command_manager.get_command(command_name)[:, 0] > min_cmd).float()
    return (push * grounded * gate).mean(dim=1) * cmd_fwd


# --------------------------------------------------------------------------- #
# Chamorro: position-based task                                               #
# --------------------------------------------------------------------------- #
def _position_error(env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg, e_max: float) -> torch.Tensor:
    """World-frame xy position error to the segment's goal, updated once per step. [B, 2]

    ``e += (R(yaw) cmd_xy - v_xy_w) * dt``, reset on every command resample and
    at episode start. Positive along the command means "behind the goal".
    """
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_skate_pos", None)
    if st is not None and st["step"] == step and st["e"].shape[0] == env.num_envs:
        return st["e"]
    e = st["e"] if st is not None and st["e"].shape[0] == env.num_envs else torch.zeros(env.num_envs, 2, device=env.device)
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    # Run 12: along the reference heading, not the current one. With the current
    # heading the goal turned with the robot, so slow heading drift cost nothing.
    yaw = _heading_ref(env, command_name, asset_cfg)
    c, s = torch.cos(yaw), torch.sin(yaw)
    cmd_w = torch.stack((c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]), dim=1)
    v_w = asset.data.root_link_lin_vel_w[:, :2]
    reset = _segment_changed(env, command_name, "_xt_skate_pos_counter") | (env.episode_length_buf <= 1)
    e = torch.where(reset.unsqueeze(1), torch.zeros_like(e), e)
    prev_norm = torch.norm(e, dim=1)
    e = e + (cmd_w - v_w) * env.step_dt
    norm = torch.norm(e, dim=1, keepdim=True)
    e = e * torch.clamp(e_max / norm.clamp(min=1e-6), max=1.0)
    env._xt_skate_pos = {"step": step, "e": e, "prev_norm": prev_norm}
    return e


def segment_position_goal(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    t_r: float = 2.0,
    sigma: float = 1.0,
    e_max: float = 5.0,
) -> torch.Tensor:
    """``(1/T_r) / (1 + (|e|/sigma)^2)`` while the segment has < T_r s left, else 0."""
    e = _position_error(env, command_name, asset_cfg, e_max)
    term = env.command_manager.get_term(command_name)
    window = (term.time_left <= t_r).float()
    return window / (t_r * (1.0 + (torch.norm(e, dim=1) / sigma) ** 2))


def position_progress(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    clip: float = 2.0,
    e_max: float = 5.0,
) -> torch.Tensor:
    """Potential-based shaping on the position error: ``(|e|_prev - |e|) / dt``.

    Positive while catching up to the segment goal, negative while falling
    behind, zero while tracking. Being a potential difference it does not change
    which policy is optimal (Ng et al. 1999); it only pays the position goal
    every step instead of in the last T_r seconds.
    """
    _position_error(env, command_name, asset_cfg, e_max)
    st = env._xt_skate_pos
    rate = (st["prev_norm"] - torch.norm(st["e"], dim=1)) / env.step_dt
    return torch.clamp(rate, min=-clip, max=clip)


def position_stall(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    speed_thr: float = 0.1,
    dist_thr: float = 0.5,
    cmd_thr: float = 0.3,
    e_max: float = 5.0,
) -> torch.Tensor:
    """1 while moving is commanded, the robot is nearly stopped and is > dist_thr behind its goal."""
    e = _position_error(env, command_name, asset_cfg, e_max)
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    slow = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) < speed_thr
    moving_cmd = torch.norm(cmd[:, :2], dim=1) > cmd_thr
    far = torch.norm(e, dim=1) > dist_thr
    return (slow & moving_cmd & far).float()


# --------------------------------------------------------------------------- #
# Posture: allow swizzle at speed                                             #
# --------------------------------------------------------------------------- #
def agility_scale(
    env: "ManagerBasedRlEnv",
    command_name: str,
    relax: float,
    vy_ref: float = 0.4,
    wz_ref: float = 2.0,
) -> torch.Tensor:
    """``1 - relax * clamp(|cmd_vy|/vy_ref + |cmd_wz|/wz_ref, 0, 1)``, per env.

    Run 5: sideways stayed at 0 m/s because the leg-motion penalties were
    relaxed only by FORWARD speed. Wheels that cannot steer move sideways only
    by stepping, so under lateral (and, less, yaw) commands these penalties are
    relaxed by this factor too. 1 when going straight or standing.
    """
    if relax <= 0.0:
        return torch.ones(env.num_envs, device=env.device)
    cmd = env.command_manager.get_command(command_name)
    a = torch.clamp(cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0)
    return 1.0 - relax * a


def joint_deviation_speed_gated(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    agility_relax: float = 0.0,
    vy_ref: float = 0.4,
    wz_ref: float = 2.0,
) -> torch.Tensor:
    base = gpr.joint_deviation_l1(env, asset_cfg=asset_cfg)
    return (base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)
            * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref))


def joint_pos_penalty_agility(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    agility_relax: float = 0.0,
    vy_ref: float = 0.4,
    wz_ref: float = 2.0,
    **kwargs,
) -> torch.Tensor:
    """``joint_pos_penalty_speed_gated`` x ``agility_scale`` (run 6)."""
    from .common_fix_rewards import joint_pos_penalty_speed_gated

    base = joint_pos_penalty_speed_gated(env, command_name=command_name, asset_cfg=asset_cfg,
                                         gate_lo=gate_lo, gate_hi=gate_hi, relax=relax, **kwargs)
    return base * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref)


def joint_pos_penalty_moving_scaled(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    moving_scale: float = 0.25,
    **kwargs,
) -> torch.Tensor:
    """:func:`joint_pos_penalty_agility` with the MOVING branch scaled by ``moving_scale`` (gait_v2).

    Below 2.5 m/s the moving branch charged the full ``|q - q_default|``, which resists the
    leg motion needed to step, steer or level a side payload. The standing branch
    (``stand_still_scale``, the README stance at a zero command) is unchanged.
    """
    base = joint_pos_penalty_agility(
        env, command_name=command_name, asset_cfg=asset_cfg, stand_still_scale=stand_still_scale,
        velocity_threshold=velocity_threshold, command_threshold=command_threshold, **kwargs)
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    moving = (cmd > command_threshold) | (vel > velocity_threshold)
    return torch.where(moving, base * moving_scale, base)


def wheel_touchdown_rate_agility(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    agility_relax: float = 0.0,
    vy_ref: float = 0.4,
    wz_ref: float = 2.0,
) -> torch.Tensor:
    """``wheel_touchdown_rate_speed_gated`` x ``agility_scale`` (run 6)."""
    from .common_fix_rewards import wheel_touchdown_rate_speed_gated

    base = wheel_touchdown_rate_speed_gated(env, sensor_name=sensor_name, command_name=command_name,
                                            gate_lo=gate_lo, gate_hi=gate_hi, relax=relax)
    return base * agility_scale(env, command_name, agility_relax, vy_ref, wz_ref)


# --------------------------------------------------------------------------- #
# Cost of transport, landing slip, stability at speed                         #
# --------------------------------------------------------------------------- #
def cot_phase_scale(cap_x: float, caps: tuple[float, float, float], dip: float) -> float:
    """1 up to caps[0], linear to ``dip`` at caps[1], linear back to 1 at caps[2]."""
    a, b, c = caps
    if cap_x <= a:
        return 1.0
    if cap_x <= b:
        return 1.0 + (dip - 1.0) * (cap_x - a) / max(b - a, 1e-6)
    if cap_x <= c:
        return dip + (1.0 - dip) * (cap_x - b) / max(c - b, 1e-6)
    return 1.0


def cost_of_transport_phased(
    env: "ManagerBasedRlEnv",
    mass_kg: float,
    v_floor: float = 0.5,
    clip: float = 3.0,
    caps: tuple[float, float, float] = (3.0, 3.4, 5.0),
    dip: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str | None = None,
    cmd_ramp: tuple[float, float] | None = None,
) -> torch.Tensor:
    """``common_fix_rewards.cost_of_transport`` x ``cot_phase_scale(cap_x)``.

    cap_x is the two-fold curriculum's forward cap (1 if there is none).
    Skate-practice envs (``is_skate_env`` on the twist command) always use the
    dip scale, so their leg strokes stay cheap from iteration 0.
    """
    from .common_fix_rewards import cost_of_transport

    cot = cost_of_transport(env, mass_kg=mass_kg, v_floor=v_floor, clip=clip, asset_cfg=asset_cfg)
    if command_name is not None and cmd_ramp is not None:
        # Run 6: per robot, by its own forward command. Full price up to
        # cmd_ramp[0]; down to ``dip`` at cmd_ramp[1] and above. Once the cap
        # reached 6 m/s the cap-based phase returned to full price on every
        # high-speed command, taxing the leg strokes that go past 5 m/s.
        cmd = env.command_manager.get_command(command_name)[:, 0].abs()
        lo, hi = cmd_ramp
        t = torch.clamp((cmd - lo) / max(hi - lo, 1e-6), min=0.0, max=1.0)
        return cot * (1.0 - (1.0 - dip) * t)
    st = getattr(env, "_xt_speed_twofold", None)
    scale = cot_phase_scale(float(st["cap_x"]), caps, dip) if st else 1.0
    skate = getattr(env.command_manager.get_term("twist"), "is_skate_env", None) if hasattr(env, "command_manager") else None
    if skate is not None:
        # Skate-practice envs: strokes stay cheap whatever the main cap is.
        return cot * torch.where(skate, torch.full_like(cot, min(dip, scale)), torch.full_like(cot, scale))
    return cot * scale


def touchdown_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    radius: float = 0.086,
    clip: float = 3.0,
    min_air_s: float = 0.0,
    command_name: str | None = None,
    gate_lo: float = 0.0,
    gate_hi: float = 0.0,
) -> torch.Tensor:
    """``sum_i first_contact_i * min(|v_axle,x - w_i r|, clip) / dt``.

    ``v_axle,x``: axle velocity along the base x axis (the wheels' rolling
    direction). Positive wheel speed rolls the robot forward, so a wheel that
    lands rolling has ``w r = v_axle,x``. Dividing by dt makes the episode sum
    the total slip at landings, independent of the control rate.

    ``min_air_s``: only landings after at least this much air time count, so
    terrain bounces (a few ms airborne) are not punished, only real strides.
    ``command_name`` + gate: scaled by a ramp on the forward command, so it
    only acts where landings happen at speed.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    if min_air_s > 0.0 and sensor.data.last_air_time is not None:
        first = first & (sensor.data.last_air_time >= min_air_s)
    first = first.float()
    d = env.scene[asset_cfg.name].data
    v_w = d.site_lin_vel_w[:, asset_cfg.site_ids]
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, v_w.shape[1], -1)
    v_b = quat_apply_inverse(q.reshape(-1, 4), v_w.reshape(-1, 3)).reshape(v_w.shape)
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids]
    slip = torch.clamp((v_b[..., 0] - w * radius).abs(), max=clip)
    out = (first * slip).sum(dim=1) / env.step_dt
    if command_name is not None and gate_hi > gate_lo:
        out = out * (1.0 - speed_gate_scale(env, command_name, gate_lo, gate_hi, relax=1.0))
    return out


def stride_air_time(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    threshold_s: float = 0.10,
    max_s: float = 0.30,
    gate_lo: float = 3.0,
    gate_hi: float = 3.6,
) -> torch.Tensor:
    """Feet air-time reward (legged_gym, Rudin et al. 2022; Rapid Locomotion,
    Margolis et al. 2022), for the skating regime only.

    At each wheel's touchdown pays ``clamp(t_air - threshold_s, 0, max_s)``,
    summed over wheels and divided by dt (so the episode sum is seconds of
    useful flight). Rewards real recovery strides over micro-hops; ``max_s``
    stops it paying for hanging in the air. Ramped in on the forward command
    (0 below gate_lo), so rolling speeds keep all wheels down.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    air = sensor.data.last_air_time
    assert air is not None
    pay = torch.clamp(air - threshold_s, min=0.0, max=max_s)
    on = 1.0 - speed_gate_scale(env, command_name, gate_lo, gate_hi, relax=1.0)
    return (first * pay).sum(dim=1) / env.step_dt * on


def ang_vel_xy_speed_scaled(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 3.0,
    lo: float = 2.0,
    hi: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Roll/pitch-rate penalty, scaled from 1 to ``k`` as |cmd_vx| goes lo -> hi."""
    base = gpr.ang_vel_xy_l2(env, asset_cfg=asset_cfg)
    ramp = 1.0 - speed_gate_scale(env, command_name, lo, hi, relax=1.0)
    return base * (1.0 + (k - 1.0) * ramp)


def track_lin_vel_x_filtered(
    env: "ManagerBasedRlEnv",
    command_name: str,
    alpha: float = 0.1,
    k: float = 0.4,
    std_min: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Forward tracking on a low-pass filtered speed (roller-skating AMP-PPO,
    Cheng et al., arXiv 2607.10815: ``v_f = 0.9 v_f + 0.1 v``).

    Push-glide speed oscillates within each stroke; instantaneous tracking
    punishes that oscillation, the filtered speed does not. ``exp(-(e/s)^2)``
    with ``s = max(k |cmd|, std_min)``. The filter resets at episode start.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_skate_vf", None)
    if st is None or st["v"].shape[0] != env.num_envs:
        st = {"step": -1, "v": vx.clone()}
    if st["step"] != step:
        v = torch.where(env.episode_length_buf <= 1, vx, (1.0 - alpha) * st["v"] + alpha * vx)
        st = {"step": step, "v": v}
        env._xt_skate_vf = st
    cmd = env.command_manager.get_command(command_name)[:, 0]
    s = torch.clamp(k * cmd.abs(), min=std_min)
    return torch.exp(-(((cmd - st["v"]) / s) ** 2))


def stance_width(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    near_m: float = 0.30,
    far_m: float = 0.55,
    band_m: float = 0.10,
) -> torch.Tensor:
    """Feet-too-near / feet-too-far (SKATER, arXiv 2601.04948; AMP roller
    skating, arXiv 2607.10815), for the front and the rear wheel pair.

    Width = left minus right axle y in the base frame (default stance 0.395 m).
    Per pair: ``clamp((near - w)/band, 0, 1) + clamp((w - far)/band, 0, 1)``,
    summed over the two pairs (0..4). Run 3: at speed the hip penalty was 90 %
    relaxed and the left/right legs closed in until the robot rolled over.
    """
    p = _axle_pos_b(env, asset_cfg)
    w = torch.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 2, 1] - p[:, 3, 1]), dim=1)
    near = torch.clamp((near_m - w) / band_m, min=0.0, max=1.0)
    far = torch.clamp((w - far_m) / band_m, min=0.0, max=1.0)
    return (near + far).sum(dim=1)


def stopping_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_thr: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Body speed in m/s while the command is zero (run 20). Use with a negative weight.

    The exp tracking kernels are flat this far from a zero command and the linear
    tracking term is off at zero, so stopping from top speed earned nothing, and
    iteration 10,100 fell when the stick was released at 5.9 m/s.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    off = (torch.norm(cmd, dim=1) < cmd_thr).float()
    return torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1) * off


def speed_beyond_rolling(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_roll: float = 3.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense credit for every m/s gained above rolling speed, up to the command.

    For commands above ``v_roll``: ``clamp((v_x - v_roll)/(cmd - v_roll), 0, 1)``.
    The exp tracking kernel is nearly flat this far from the target (std grows
    with the command), so going from 4.8 to 5.0 m/s at a 5.6 m/s command earned
    almost nothing; this pays linearly for each step and nothing past the
    command (no overspeed incentive). Gait-agnostic: rolling, striding or
    skating all earn it equally.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    span = (cmd - v_roll).clamp(min=1e-3)
    r = torch.clamp((vx - v_roll) / span, min=0.0, max=1.0)
    return torch.where(cmd > v_roll + 0.2, r, torch.zeros_like(r))


def low_speed_precision(
    env: "ManagerBasedRlEnv",
    command_name: str,
    sigma: float = 0.15,
    min_cmd: float = 0.1,
    max_cmd: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-(|e_xy|/sigma)^2)`` for command speeds in (min_cmd, max_cmd], else 0.

    The main tracking kernels widen with the command (std = 0.4 |cmd|), so a
    0.14 m/s shortfall at 1 m/s still earned ~0.9 of the reward; run 4's best
    was 14 % slow at 1-3 m/s. A fixed narrow kernel pays for exact slow tracking.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    e = torch.norm(cmd - asset.data.root_link_lin_vel_b[:, :2], dim=1)
    c = torch.norm(cmd, dim=1)
    on = ((c > min_cmd) & (c <= max_cmd)).float()
    return torch.exp(-((e / sigma) ** 2)) * on


# ---- run 8: low-speed linear tracking, joint-stop and joint-speed penalties ------


def low_speed_linear(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale: float = 1.0,
    min_cmd: float = 0.1,
    max_cmd: float = 4.0,
    scale_k: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``clamp(1 - |e_xy| / width, 0, 1)`` for command speeds in (min_cmd, max_cmd],
    ``width = max(scale, scale_k * |cmd|)``.

    Run 9 uses it at every speed (max_cmd = the speed limit) with width growing
    past 1 m/s so a high command far off target still has a slope.

    Linear, so every 0.1 m/s of shortfall costs the same amount whether the robot
    is 0.05 or 0.6 m/s off. The exp kernels are flat near the target (std = 0.4
    |cmd|) or dead far from it (low_speed_precision, sigma 0.15), and run 7
    settled ~13 % slow at every command between 1 and 5 m/s.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    e = torch.norm(cmd - asset.data.root_link_lin_vel_b[:, :2], dim=1)
    c = torch.norm(cmd, dim=1)
    on = ((c > min_cmd) & (c <= max_cmd)).float()
    width = torch.clamp(scale_k * c, min=scale)
    return torch.clamp(1.0 - e / width, min=0.0, max=1.0) * on


def joint_stop_proximity(
    env: "ManagerBasedRlEnv",
    margin: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum over joints of ``relu(margin - distance to the nearer HARD stop)`` (rad).

    Run 7 at a 6 m/s command: every calf sat within 0.1 rad of its straight-leg
    stop (-0.86 rad) 12-20 % of the time and pressed up to 75 mrad into it. The
    joint limits themselves are untouched; this only charges for using the last
    ``margin`` of the range, so the stroke has to come from elsewhere (the thigh).
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    d = torch.minimum(q - lim[..., 0], lim[..., 1] - q)
    return torch.sum(torch.clamp(margin - d, min=0.0), dim=1)


def joint_range_soft(
    env: "ManagerBasedRlEnv",
    soft: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum over joints of ``relu(|q - q_default| - soft)`` (rad). Use with a negative weight.

    Stage 2, on the hip abduction joints. The policy turned and sidestepped by swinging
    the front hips out to about 0.6 rad, where the thigh rests against the trunk's corner
    pad (self-collision in 45 of 84 MuJoCo turning runs at iteration 1200). The joint
    limit (0.84) is untouched; this charges the part of the range that leads to the trunk.
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.clamp(q.abs() - soft, min=0.0), dim=1)


def joint_speed_over_no_load(
    env: "ManagerBasedRlEnv",
    no_load_speed: float,
    frac: float = 0.9,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum over joints of ``relu(|dq| / no_load_speed - frac)``.

    A DC motor delivers no drive torque at its no-load speed; past it the joint
    is being dragged by the ground. Run 7's calves peaked at 102-127 % of their
    9.52 rad/s no-load speed while the thighs (19.03 rad/s) stayed at 39-70 %.
    The motor model and its limits are untouched; this only charges for asking
    the slowest joint for more speed than it has.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dq = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    return torch.sum(torch.clamp(dq / no_load_speed - frac, min=0.0), dim=1)




def driver_command(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    """The driver's command without the heading-hold correction (N, 3).

    Equal to ``get_command`` when the command term has no heading hold.
    """
    term = env.command_manager.get_term(command_name)
    cmd = getattr(term, "driver_command", None)
    return cmd if cmd is not None else env.command_manager.get_command(command_name)


def _heading_ref(env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Heading each robot should have: segment-start heading + integrated DRIVER yaw rate.

    Integrates the driver's command, not the heading-hold correction: a correction is
    the robot getting back on its line, not a commanded turn. The reference is kept
    across consecutive straight segments (run 20), so a slow bias keeps adding up
    instead of being forgiven every 7 s. Updated once per step and shared by the
    world-frame tracking terms and the position goal.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = driver_command(env, command_name)
    yaw = asset.data.heading_w
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_heading_ref", None)
    if st is None or st["ref"].shape[0] != env.num_envs:
        st = {"ref": yaw.clone(), "step": -1}
    if st["step"] != step:
        straight = (cmd[:, 1].abs() < 0.1) & (cmd[:, 2].abs() < 0.1)
        changed = _segment_changed(env, command_name, "_xt_heading_ref_counter")
        keep = st.get("straight", straight) & straight
        reset = (changed & ~keep) | (env.episode_length_buf <= 1)
        ref = torch.where(reset, yaw, st["ref"] + cmd[:, 2] * env.step_dt)
        # One line for every term: while the command term holds a line (no turn commanded,
        # a move commanded) the reference IS that line, including its heading-offset practice.
        term = env.command_manager.get_term(command_name)
        y0, on = getattr(term, "hh_yaw0", None), getattr(term, "hh_active", None)
        if y0 is not None and on is not None:
            ref = torch.where(on, y0, ref)
        st = {"ref": ref, "step": step, "straight": straight}
        env._xt_heading_ref = st
    return st["ref"]


def straight_yaw_rate(
    env: "ManagerBasedRlEnv",
    command_name: str,
    sigma: float = 0.05,
    tau_s: float = 1.0,
    speed_ratio: float = 0.85,
    ramp: tuple[float, float] = (0.3, 0.6),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    restore_kp: float = 0.0,
    restore_limit: float = 0.35,
) -> torch.Tensor:
    """``exp(-(e_f / sigma)^2)``, ``e_f`` = yaw-rate error filtered over ``tau_s`` (PB 6.5 item 3).

    ``restore_kp`` (gait_v2, heading hold off): the target yaw rate is the shown command
    plus ``clamp(-restore_kp * heading error, +-restore_limit)``, with the heading error
    the command term tracks against the line being held (``hh_true``). Turning back onto
    the line is then what the term pays; with a zero target it punished exactly that.

    The error is the measured yaw rate minus the yaw rate the policy was SHOWN (the
    heading-hold correction, 0 without one), low-pass filtered so the stride-by-stride
    wobble averages out and only the steady bias is left: 0.04 rad/s is 46 deg after
    18 s. Active only while the driver commands no turn and a forward speed past
    ``ramp`` (every speed, rule 6), and paid in full only at ``speed_ratio`` of the
    commanded speed or more, so slowing down cannot earn it (rule 5). Not gated by the
    world-frame yaw gate. sigma 0.05 rad/s: the wide yaw kernel (0.3-0.8 rad/s) charged
    a 0.04 rad/s bias about 2 % of its reward, so training never removed it (PB 6.1).
    """
    asset: Entity = env.scene[asset_cfg.name]
    shown = env.command_manager.get_command(command_name)
    drv = driver_command(env, command_name)
    target = shown[:, 2]
    if restore_kp > 0.0:
        term = env.command_manager.get_term(command_name)
        h = getattr(term, "hh_true", None)
        if h is not None:
            on = getattr(term, "hh_active", torch.ones_like(h, dtype=torch.bool))
            target = target + torch.where(on, (-restore_kp * h).clamp(-restore_limit, restore_limit), torch.zeros_like(h))
    err = asset.data.root_link_ang_vel_b[:, 2] - target
    st = getattr(env, "_xt_straight_yaw", None)
    if st is None or st.shape[0] != env.num_envs:
        st = err.clone()
    reset = _segment_changed(env, command_name, "_xt_straight_yaw_counter") | (env.episode_length_buf <= 1)
    a = min(env.step_dt / max(tau_s, 1e-6), 1.0)
    st = torch.where(reset, err, st + a * (err - st))
    env._xt_straight_yaw = st
    straight = ((drv[:, 1].abs() < 0.1) & (drv[:, 2].abs() < 0.1)).float()
    gate = torch.clamp((drv[:, 0] - ramp[0]) / max(ramp[1] - ramp[0], 1e-6), min=0.0, max=1.0)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    gate = gate * torch.clamp(vx / (speed_ratio * drv[:, 0].clamp(min=0.1)), min=0.0, max=1.0)
    return torch.exp(-torch.square(st / sigma)) * straight * gate


THIGH_LEN = 0.25  # m, hip pitch axis -> knee (dhav1w.xml calf body pos)
CALF_LEN = 0.22088353  # m, knee -> wheel axle (dhav1w.xml FL_axle site, x-z plane)


def _stroke_per_leg(env, sensor_name: str, asset_cfg: SceneEntityCfg, v_max: float, sigma_z: float) -> torch.Tensor:
    """Flat rearward hub sweep of each grounded leg, 0..1. [B, 4]"""
    v = _axle_vel_rel_b(env, asset_cfg)
    push = torch.clamp(-v[..., 0], min=0.0, max=v_max) / v_max
    flat = torch.exp(-((v[..., 2] / sigma_z) ** 2))
    return push * flat * (~_airborne(env, sensor_name)).float()


def gait_ema(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    tau_s: float = 0.8,
    v_max: float = 3.5,
    sigma_z: float = 0.8,
) -> dict:
    """Per-leg stride-window averages (EMA over ``tau_s``), updated once per step (gait_v2).

    ``push`` [B, 4]: the flat rearward sweep of :func:`coordinated_stroke` per leg.
    ``stance`` [B, 4]: ground-contact duty. Order FL, FR, RL, RR. Reset at episode start
    (push 0, all wheels down). One stride of the trot is about 0.3-0.4 s, so 0.8 s
    averages over the alternation: a trot is balanced here, one-leg pumping is not.
    """
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_gait_ema", None)
    if st is not None and st["step"] == step and st["push"].shape[0] == env.num_envs:
        return st
    push_now = _stroke_per_leg(env, sensor_name, asset_cfg, v_max, sigma_z)
    stance_now = (~_airborne(env, sensor_name)).float()
    force = getattr(env.scene[sensor_name].data, "force", None)
    load_now = torch.linalg.vector_norm(force, dim=-1) if force is not None else torch.zeros_like(push_now)
    if st is None or st["push"].shape[0] != env.num_envs:
        st = {"push": torch.zeros_like(push_now), "stance": torch.ones_like(stance_now), "load": load_now.clone()}
    a = min(env.step_dt / max(tau_s, 1e-6), 1.0)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    push = torch.where(fresh, torch.zeros_like(push_now), st["push"] + a * (push_now - st["push"]))
    stance = torch.where(fresh, torch.ones_like(stance_now), st["stance"] + a * (stance_now - st["stance"]))
    load = torch.where(fresh, load_now, st["load"] + a * (load_now - st["load"]))
    st = {"step": step, "push": push, "stance": stance, "load": load}
    env._xt_gait_ema = st
    return st


def lr_balance_factor(push: torch.Tensor) -> torch.Tensor:
    """``4 L R / (L + R)^2`` of the windowed push, L = FL + RL, R = FR + RR: 1 balanced, 0 one-sided. [B]"""
    left, right = push[:, 0] + push[:, 2], push[:, 1] + push[:, 3]
    return 4.0 * left * right / ((left + right) ** 2 + 1e-4)


def gait_imbalance(push: torch.Tensor, stance: torch.Tensor) -> torch.Tensor:
    """Left-right imbalance of the windowed gait, about 0..2.5. [B]

    ``(|pFL-pFR| + |pRL-pRR|) / (sum p + 0.05)`` (who pushes), plus
    ``(|dFL-dFR| + |dRL-dRR|) / 2`` (who carries), plus half the duty mismatch between
    the two diagonals. The 0.05 floor keeps a robot that barely pushes at all near 0.
    """
    p, d = push, stance
    imb_push = ((p[:, 0] - p[:, 1]).abs() + (p[:, 2] - p[:, 3]).abs()) / (p.sum(dim=1) + 0.05)
    imb_duty = 0.5 * ((d[:, 0] - d[:, 1]).abs() + (d[:, 2] - d[:, 3]).abs())
    imb_diag = 0.5 * ((d[:, 0] + d[:, 3]) - (d[:, 1] + d[:, 2])).abs()
    return imb_push + imb_duty + 0.5 * imb_diag


def straight_factor(env: "ManagerBasedRlEnv", command_name: str, min_cmd: float = 0.2,
                    vy_ref: float = 0.25, wz_ref: float = 0.35) -> torch.Tensor:
    """1 on a straight moving DRIVER command, fading to 0 with sideways / yaw commands. [B]"""
    cmd = driver_command(env, command_name)
    turn = torch.clamp(cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0)
    return (1.0 - turn) * (torch.linalg.vector_norm(cmd[:, :2], dim=1) > min_cmd).float()


def load_imbalance(load: torch.Tensor) -> torch.Tensor:
    """``|L - R| / (L + R)`` of the windowed wheel loads, L = FL + RL, R = FR + RR: 0 even, 1 one side. [B]"""
    left, right = load[:, 0] + load[:, 2], load[:, 1] + load[:, 3]
    return (left - right).abs() / (left + right + 1.0)


def load_lr_balance_penalty(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    tau_s: float = 0.8,
    v_max: float = 3.5,
    sigma_z: float = 0.8,
    min_cmd: float = 0.2,
    dead: float = 0.02,
) -> torch.Tensor:
    """Left-right imbalance of the ground load over the stride window, straight commands (stage 2).

    A payload 7 cm to one side puts about 10 % more load on that side's wheels. The heavier
    side then has more rolling drag and more grip, a steady yaw torque: the largest single
    cause of drift measured (6.6 deg/s, PB 6.1). The robot cannot move the payload, but it
    can move itself under it: leaning or shifting the trunk with the hip joints re-centres
    the load. ``(|L - R| / (L + R) - dead)`` on the windowed wheel forces pays for that;
    the actor feels the shift through its joint-position errors and the roll of gravity.
    Turning and sidestepping are not charged (they load one side by design).
    """
    st = gait_ema(env, sensor_name, asset_cfg, tau_s, v_max, sigma_z)
    return torch.clamp(load_imbalance(st["load"]) - dead, min=0.0) * straight_factor(env, command_name, min_cmd)


def gait_lr_balance_penalty(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    tau_s: float = 0.8,
    v_max: float = 3.5,
    sigma_z: float = 0.8,
    min_cmd: float = 0.2,
) -> torch.Tensor:
    """:func:`gait_imbalance` on straight moving commands (gait_v2). Use with a negative weight.

    gait_v1 ended with one wheel doing the work (stance 0 / 7998 / 0 / 0 ms): the stroke
    rewards are means over legs, so one pumping leg earned a quarter of the reward with
    no cost for the idle three, and the uneven push is a steady yaw torque. Run 10's
    step-by-step L == R term forbade the trot itself (the diagonals alternate); this one
    compares stride-window averages. Turning and sidestepping are not charged.
    """
    st = gait_ema(env, sensor_name, asset_cfg, tau_s, v_max, sigma_z)
    return gait_imbalance(st["push"], st["stance"]) * straight_factor(env, command_name, min_cmd)


def coordinated_stroke(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    v_max: float = 3.5,
    sigma_z: float = 0.8,
    cmd_ramp: tuple[float, float] = (3.4, 4.0),
    body_ramp: tuple[float, float] = (3.2, 3.8),
    balance_tau_s: float | None = None,
) -> torch.Tensor:
    """Mean over the four legs of a flat rearward hub sweep on grounded wheels, past rolling speed.

    Per grounded leg: ``clamp(-v_x, 0, v_max)/v_max * exp(-(v_z/sigma_z)^2)``,
    where ``v`` is the axle velocity relative to the body produced by the joints
    alone (the body's own rotation removed). Only the hub's REAL motion counts,
    so the thigh and knee have to work together.

    Run 12 rework. A rolling wheel only passes on the torque its motor makes, and
    that torque is ``14 (1 - w/45)`` minus losses: about 0 N.m net at 40 rad/s,
    1.7 at 35, 3.5 at 30. Sweeping the hub back lets the body outrun the wheel, so
    a bigger sweep means a slower wheel and MORE thrust. The earlier 34-40 rad/s
    wheel gate paid 17 % at 35 rad/s and nothing below 34 -- it punished exactly
    that, and with sigma_z 0.3 (measured 0.5 m/s RMS) the term was ~0. The gate is
    now on the body: above rolling speed the sweep cannot be the wheel braking.
    Averaged over all four legs, so both the quality and the length of each contact pay.

    ``balance_tau_s`` (gait_v2): the mean is multiplied by :func:`lr_balance_factor` of
    the push averaged over that window, so the term pays in full only when the left and
    the right legs do equal work over a stride, and about nothing for one pumping leg.
    """
    # Run 14: mean over ALL four legs, so wheel-down time pays too. At a 7 m/s
    # command no wheel touched the ground for 53 % of the time, and a wheel in
    # the air makes no thrust.
    per_contact = _stroke_per_leg(env, sensor_name, asset_cfg, v_max, sigma_z).mean(dim=1)
    if balance_tau_s is not None:
        per_contact = per_contact * lr_balance_factor(gait_ema(env, sensor_name, asset_cfg, balance_tau_s, v_max, sigma_z)["push"])
    asset: Entity = env.scene[asset_cfg.name]
    c = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    def ramp(x, r):
        return torch.clamp((x - r[0]) / max(r[1] - r[0], 1e-6), min=0.0, max=1.0)
    return per_contact * ramp(c, cmd_ramp) * ramp(vx, body_ramp)


def _action_relax(env: "ManagerBasedRlEnv", command_name: str, relax: float, ramp: tuple[float, float]) -> torch.Tensor:
    c = env.command_manager.get_command(command_name)[:, 0]
    r = torch.clamp((c - ramp[0]) / max(ramp[1] - ramp[0], 1e-6), min=0.0, max=1.0)
    return 1.0 - relax * r


def action_rate_speed_relaxed(env, action_term_names, command_name: str, relax: float, ramp: tuple[float, float]) -> torch.Tensor:
    """``action_rate_l2_term`` eased at high forward commands (run 13).

    A faster stroke needs faster leg targets; at full price the smoothness terms
    charge for exactly that. Commands below ``ramp[0]`` keep the full penalty, so
    ordinary driving stays as smooth as before.
    """
    from . import rewards as _xr

    return _xr.action_rate_l2_term(env, action_term_names) * _action_relax(env, command_name, relax, ramp)


def smoothness_speed_relaxed(env, action_term_names, command_name: str, relax: float, ramp: tuple[float, float]) -> torch.Tensor:
    """``smoothness_term`` eased at high forward commands (run 13)."""
    from . import rewards as _xr

    return _xr.smoothness_term(env, action_term_names) * _action_relax(env, command_name, relax, ramp)





# ---- Yang et al., arXiv 2601.10723: nominal wheel velocity and body contacts ----------


def wheel_nominal_velocity(
    env: "ManagerBasedRlEnv",
    command_name: str,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    action_term_names: tuple[str, ...],
    action_scale: float,
    radius: float = 0.086,
    wheel_limit: float = 40.0,
    sigma: float = 5.0,
    fade: tuple[float, float] = (3.0, 3.6),
    vy_ref: float = 0.4,
) -> torch.Tensor:
    """``exp(-(mean |w_target - w_nom| / sigma)^2)`` over grounded wheels.

    Yang et al. (eq. 3) treat the wheeled quadruped as an individually driven
    vehicle: wheel ``i`` at lateral offset ``y_i`` should spin at
    ``w_nom = (v_x - y_i * w_z) / R`` for a commanded forward speed ``v_x`` and yaw
    rate ``w_z`` (sign for this MJCF: every wheel axis is +y, so forward rolling is
    positive). Their residual policy adds to that nominal; here the action space is
    fixed, so the nominal is a reward prior on the policy's own wheel targets. It
    teaches yaw by wheel-speed difference (the ablation without it tracked yaw and
    forward speed worse) and equal left / right wheel speeds on straight commands.

    ``y_i`` is the measured axle offset in the base frame, ``w_nom`` is clipped to the
    40 rad/s rolling limit, the term fades out over ``fade`` m/s of forward command
    (past rolling the wheels sit on their cap and the legs add speed), and scales
    down with the lateral command (non-steerable wheels: sideways needs steps).
    """
    from . import rewards as _xr

    cmd = env.command_manager.get_command(command_name)
    y = _axle_pos_b(env, asset_cfg)[:, :, 1]
    nominal = ((cmd[:, 0:1] - y * cmd[:, 2:3]) / radius).clamp(-wheel_limit, wheel_limit)
    cols = _xr._action_term_cols(env, tuple(action_term_names))
    target = env.action_manager.action[:, cols] * action_scale
    grounded = (~_airborne(env, sensor_name)).float()
    n = grounded.sum(dim=1)
    err = ((target - nominal).abs() * grounded).sum(dim=1) / n.clamp(min=1.0)
    lo, hi = fade
    gate = 1.0 - torch.clamp((cmd[:, 0].abs() - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    gate = gate * torch.clamp(1.0 - cmd[:, 1].abs() / vy_ref, 0.0, 1.0)
    return torch.exp(-torch.square(err / sigma)) * gate * (n > 0).float()


def body_contact_count(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Number of non-wheel robot geoms touching the terrain (Yang et al.: collision, -2)."""
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    return (found > 0).float().reshape(found.shape[0], -1).sum(dim=1)
