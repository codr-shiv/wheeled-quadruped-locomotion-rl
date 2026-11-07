"""Reward terms for the shared environment fixes (see ``twofold_curriculum_cfg.CommonFixesCfg``).

Three groups:

1. **Speed-gated wrappers** around xTerra's anti-lift terms. Rolling tops out
   at 3.44 m/s (40 rad/s x 0.086 m); beyond it only leg strokes add speed, and a
   stroke needs a short wheel air phase. ``wheel_air_dwell`` documents that
   "forward speed does not relax it", so the stride gait is a net loss until it
   is perfect. The wrappers scale those terms down by the COMMANDED forward
   speed, so they stay at full strength while standing and at low speed.

2. **Segment-aware versions** of two terms that detect a "new command leg" by
   the command value changing. With ramped commands the value changes every
   step, which would (a) reset ``directional_progress``'s ledger every step and
   pay ZERO progress, and (b) turn the 1 s averaged-velocity term into a copy of
   the instantaneous one. These versions start a new leg on a command RESAMPLE
   (the command term's ``command_counter``), on a near-zero command, or on a
   direction swing, and otherwise reuse xTerra's logic and state names.

3. **Mini-task fixes**: progress paid only up to the commanded speed, a linear
   yaw term, a per-command linear forward term, a cost-of-transport penalty
   and a self-collision count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from . import go2_parity_rewards as gpr
from . import rewards as xr

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_G = 9.81


# --------------------------------------------------------------------------- #
# 1. Speed gate                                                               #
# --------------------------------------------------------------------------- #
def speed_gate_scale(
    env: "ManagerBasedRlEnv",
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
) -> torch.Tensor:
    """``1 - relax * clamp((|cmd_vx| - lo) / (hi - lo), 0, 1)``, per env."""
    cmd_vx = env.command_manager.get_command(command_name)[:, 0].abs()
    ramp = torch.clamp((cmd_vx - gate_lo) / max(gate_hi - gate_lo, 1e-6), 0.0, 1.0)
    return 1.0 - relax * ramp


def wheel_air_dwell_speed_gated(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    **kwargs,
) -> torch.Tensor:
    base = xr.wheel_air_dwell(env, sensor_name=sensor_name, command_name=command_name, **kwargs)
    return base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)


def wheel_touchdown_rate_speed_gated(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
) -> torch.Tensor:
    base = xr.wheel_touchdown_rate(env, sensor_name=sensor_name)
    return base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)


def grf_when_moving_speed_gated(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    **kwargs,
) -> torch.Tensor:
    base = xr.ground_reaction_force_when_moving(
        env, sensor_name=sensor_name, command_name=command_name, **kwargs
    )
    return base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)


def joint_pos_penalty_speed_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    gate_lo: float,
    gate_hi: float,
    relax: float,
    **kwargs,
) -> torch.Tensor:
    """xTerra's ``joint_pos_penalty`` with its MOVING branch relaxed at speed.

    The gate needs ``|cmd_vx| > gate_lo`` (2.5 m/s), far above the term's 0.1
    standing threshold, so the standing branch (the README's "hold INIT_STATE at
    zero command") is never scaled.
    """
    base = xr.joint_pos_penalty(env, command_name=command_name, asset_cfg=asset_cfg, **kwargs)
    return base * speed_gate_scale(env, command_name, gate_lo, gate_hi, relax)


# --------------------------------------------------------------------------- #
# 2. Segment-aware legs                                                       #
# --------------------------------------------------------------------------- #
def _segment_changed(env: "ManagerBasedRlEnv", command_name: str, key: str) -> torch.Tensor:
    """True where the command term resampled since this term last looked."""
    term = env.command_manager.get_term(command_name)
    counter = term.command_counter
    prev = getattr(env, key, None)
    if prev is None or prev.shape != counter.shape:
        changed = torch.ones_like(counter, dtype=torch.bool)
    else:
        changed = counter != prev
    setattr(env, key, counter.clone())
    return changed


def directional_progress_segmented(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float = 0.1,
    max_progress_rate: float = 1.5,
    cap_to_command: bool = True,
    swing_cos: float = 0.7,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """xTerra's high-water-mark ``directional_progress`` with segment-based legs.

    Same ledger and state names (``env._xt_dirprog_*``), so ``off_direction``
    keeps reading the direction it expects. A new leg starts on a resample, at
    episode start, while the command is below ``command_threshold`` (a ramp
    through zero on a reversal), or when the command direction has swung by more
    than acos(``swing_cos``) from the leg's start. ``cap_to_command`` pays at
    most ``|cmd_xy|`` (mini-task bug: driving 2 m/s at a 0.5 m/s command paid
    more than tracking it).
    """
    asset: Entity = env.scene[asset_cfg.name]
    root_xy = asset.data.root_link_pos_w[:, :2]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    seg_changed = _segment_changed(env, command_name, "_xt_dirprog_seg")
    prev = getattr(env, "_xt_dirprog_prev", None)
    if prev is None or prev.shape[0] != root_xy.shape[0]:
        env._xt_dirprog_prev = root_xy.clone()
        env._xt_dirprog_cum = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_hwm = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_cmd = cmd_xy.clone()
        env._xt_dirprog_psides = asset.data.heading_w.clone()
        env._xt_dirprog_dirw = gpr._dirw_from(env._xt_dirprog_psides, cmd_xy)
        return torch.zeros(env.num_envs, device=env.device)
    delta_w = root_xy - prev
    env._xt_dirprog_prev = root_xy.clone()

    leg_cmd = env._xt_dirprog_cmd
    leg_norm = torch.norm(leg_cmd, dim=1)
    cos = torch.sum(cmd_xy * leg_cmd, dim=1) / (cmd_norm * leg_norm).clamp(min=1e-6)
    swung = (cmd_norm > command_threshold) & (leg_norm > 1e-6) & (cos < swing_cos)
    new_leg = (
        seg_changed
        | (env.episode_length_buf <= 1)
        | (cmd_norm <= command_threshold)
        | swung
    )
    if torch.any(new_leg):
        keep = ~new_leg
        env._xt_dirprog_psides = torch.where(keep, env._xt_dirprog_psides, asset.data.heading_w)
        env._xt_dirprog_cmd = torch.where(keep.unsqueeze(1), env._xt_dirprog_cmd, cmd_xy)
        env._xt_dirprog_cum = env._xt_dirprog_cum * keep.float()
        env._xt_dirprog_hwm = env._xt_dirprog_hwm * keep.float()

    env._xt_dirprog_dirw = gpr._dirw_from(env._xt_dirprog_psides, cmd_xy)
    proj = torch.sum(delta_w * env._xt_dirprog_dirw, dim=1)
    proj = torch.where(new_leg, torch.zeros_like(proj), proj)
    env._xt_dirprog_cum = env._xt_dirprog_cum + proj
    new_ground = torch.clamp(env._xt_dirprog_cum - env._xt_dirprog_hwm, min=0.0)
    env._xt_dirprog_new_ground = new_ground
    env._xt_dirprog_hwm = torch.maximum(env._xt_dirprog_hwm, env._xt_dirprog_cum)

    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    env._xt_dirprog_psides = env._xt_dirprog_psides + wz_cmd * env.step_dt

    rate = torch.clamp(new_ground / env.step_dt, min=0.0, max=max_progress_rate)
    if cap_to_command:
        rate = torch.minimum(rate, cmd_norm)
    moving = (cmd_norm > command_threshold).float()
    return rate * moving


def track_avg_lin_vel_xy_percmd_exp_segmented(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    window_s: float = 1.0,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """xTerra's 1 s-EMA velocity tracking, with the EMA reset on a resample only.

    The average matters for stride gaits: their forward speed oscillates within a
    stride, and the averaged term pays the mean speed. Under ramped commands the
    original resets the EMA every step, which removes the averaging.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    seg_changed = _segment_changed(env, command_name, "_xt_avgvel_seg")
    ema = getattr(env, "_xt_avgvel_ema", None)
    if ema is None or ema.shape != v.shape:
        ema = v.clone()
    else:
        new_leg = seg_changed | (env.episode_length_buf <= 1)
        ema = torch.where(new_leg.unsqueeze(1), v, (1.0 - alpha) * ema + alpha * v)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    return torch.exp(-xr._percmd_err2(env, cmd, ema, k, std_min, std_max, anisotropic, std_min_y))


# --------------------------------------------------------------------------- #
# 3. Mini-task fixes                                                          #
# --------------------------------------------------------------------------- #
def track_ang_vel_z_lin(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``clamp(1 - |cmd_wz - w_z| / scale, 0, 1)``: constant gradient at any yaw error.

    The only yaw reward was an exp kernel with std <= 0.25 rad/s, flat beyond
    ~0.5 rad/s of error. In the mini-task this term took turning from 0 to
    +-0.98 rad/s at a +-1 rad/s command.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = torch.abs(cmd - asset.data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_lin_vel_x_lin_percmd(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale_min: float = 1.0,
    scale_offset: float = 1.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Linear forward kernel whose support grows with the command.

    ``clamp(1 - |e| / s, 0, 1)``, ``s = max(scale_min, |cmd_x| + scale_offset)``.
    A fixed scale has to cover the top of the range (6 m/s), which leaves only
    1/6 per m/s of pull at a slow command; the mini-task's runs then drove
    1.9 m/s at a 0.5 m/s command (8.1). Here a 0.5 m/s command has s = 1.5.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    err = torch.abs(cmd - asset.data.root_link_lin_vel_b[:, 0])
    s = torch.clamp(cmd.abs() + scale_offset, min=scale_min)
    return torch.clamp(1.0 - err / s, min=0.0, max=1.0)


def cost_of_transport(
    env: "ManagerBasedRlEnv",
    mass_kg: float,
    v_floor: float = 0.5,
    clip: float = 3.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``sum_j |tau_j * qdot_j| / (m g max(|v_xy|, v_floor))``, clipped.

    The judged quantity is CoT = P / (m g v). A per-second power penalty grows
    with speed and works against the main objective once legs propel; per metre
    it does not. ``v_floor`` keeps standing finite, ``clip`` bounds spikes.
    """
    asset: Entity = env.scene[asset_cfg.name]
    power = torch.sum(torch.abs(asset.data.qfrc_actuator * asset.data.joint_vel), dim=1)
    speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1).clamp(min=v_floor)
    return torch.clamp(power / (mass_kg * _G * speed), max=clip)


def self_collision_count(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Number of leg bodies touching another robot body this step."""
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    return (found > 0).float().sum(dim=1)
