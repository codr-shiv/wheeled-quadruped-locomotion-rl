"""World-frame velocity tracking with a vector error, and a yaw reward gated by it.

Why: the body-frame kernels (``track_lin_vel_x`` / ``_y``) compare the command
with the velocity in the robot's OWN frame. A robot that slowly turns away from
its line still matches ``cmd_x`` in its body frame, so drift costs almost
nothing (10,100: 46-56 deg off course at 10 kg, 150 deg with a side COM).

Here the command is placed in the WORLD frame at the heading the robot SHOULD
have (``skate_rewards._heading_ref``: heading at the start of the command
segment plus the integrated commanded yaw rate, so commanded turns are free):

    cmd_w = R(psi_ref) @ (cmd_x, cmd_y)
    e     = v_w[:2] - cmd_w            (a 2-D vector, both axes together)

and the reward shrinks |e|. A heading error theta at speed v adds about
``v * theta`` to |e| (0.37 m/s for 3 deg at 7 m/s), so drift now costs reward
in proportion to speed.

Yaw gate (world-frame command, eq. 7a-7c / Fig. 4 of the paper the user cited):
the yaw-rate reward is multiplied by ``k``, 1 while |e| is small and falling
linearly to 0 past a threshold. The robot may then turn its body as it needs to
get back onto the world-frame velocity, instead of being held to the commanded
yaw rate while it is off course. The thresholds grow with the commanded speed:
at top speed the along-track shortfall alone is about 1 m/s (7 m/s command,
5.9 m/s cruise), and that must not switch the yaw reward off on a straight run.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import rewards as xr
from .common_fix_rewards import track_ang_vel_z_lin
from .skate_rewards import _heading_ref

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def world_velocity_error(
    env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(e, cmd_w)``: world-frame velocity error vector (N, 2) and command (N, 2).

    Computed once per environment step and shared by every term that uses it.
    """
    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_xt_world_err", None)
    if st is not None and st["step"] == step and st["e"].shape[0] == env.num_envs:
        return st["e"], st["cmd_w"]
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    psi = _heading_ref(env, command_name, asset_cfg)
    c, s = torch.cos(psi), torch.sin(psi)
    cmd_w = torch.stack((c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]), dim=-1)
    e = asset.data.root_link_lin_vel_w[:, :2] - cmd_w
    env._xt_world_err = {"step": step, "e": e, "cmd_w": cmd_w}
    return e, cmd_w


def track_lin_vel_world_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.25,
    std_min: float = 0.3,
    std_max: float = 1.875,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``exp(-|e|^2 / std^2)``, ``std = clip(k |cmd_xy|, std_min, std_max)``.

    Same per-command width as the body-frame ``track_lin_vel_x`` kernel it
    replaces (tolerance grows with the commanded speed), but on the 2-D
    world-frame error, so along-track and sideways errors are one vector.
    """
    e, cmd_w = world_velocity_error(env, command_name, asset_cfg)
    std = torch.clamp(k * torch.linalg.vector_norm(cmd_w, dim=-1), std_min, std_max)
    return torch.exp(-torch.sum(torch.square(e), dim=-1) / torch.square(std))


def track_lin_vel_world_lin(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_floor: float = 1.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``clamp(1 - |e| / max(|cmd_xy|, v_floor), 0, 1)``: a constant pull on |e|.

    The exp kernel is flat once |e| is several widths off; this one keeps a
    gradient for any error up to the commanded speed.
    """
    e, cmd_w = world_velocity_error(env, command_name, asset_cfg)
    scale = torch.clamp(torch.linalg.vector_norm(cmd_w, dim=-1), min=v_floor)
    return torch.clamp(1.0 - torch.linalg.vector_norm(e, dim=-1) / scale, min=0.0, max=1.0)


def yaw_gate(
    env: "ManagerBasedRlEnv",
    command_name: str,
    lo_abs: float = 0.3,
    lo_rel: float = 0.25,
    hi_abs: float = 0.6,
    hi_rel: float = 0.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``k`` in [0, 1]: 1 while ``|e| <= lo``, linear to 0 at ``hi``.

    ``lo = lo_abs + lo_rel |cmd_xy|`` and ``hi = hi_abs + hi_rel |cmd_xy|``
    (m/s). At 7 m/s: lo 2.05, hi 4.1, so the normal 1 m/s top-speed shortfall
    keeps k = 1, and only a robot knocked well off its line (push, slip,
    start-up) loses the yaw reward.
    """
    e, cmd_w = world_velocity_error(env, command_name, asset_cfg)
    v = torch.linalg.vector_norm(cmd_w, dim=-1)
    lo = lo_abs + lo_rel * v
    hi = torch.maximum(hi_abs + hi_rel * v, lo + 1e-3)
    return torch.clamp((hi - torch.linalg.vector_norm(e, dim=-1)) / (hi - lo), min=0.0, max=1.0)


def track_ang_vel_z_exp_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    gate: dict | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``yaw_gate * track_ang_vel_z_percmd_exp`` (the yaw exp kernel, gated)."""
    r = xr.track_ang_vel_z_percmd_exp(env, command_name, k=k, std_min=std_min, std_max=std_max, asset_cfg=asset_cfg)
    return yaw_gate(env, command_name, asset_cfg=asset_cfg, **(gate or {})) * r


def track_ang_vel_z_lin_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale: float,
    gate: dict | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``yaw_gate * track_ang_vel_z_lin`` (the linear yaw kernel, gated)."""
    r = track_ang_vel_z_lin(env, command_name, scale=scale, asset_cfg=asset_cfg)
    return yaw_gate(env, command_name, asset_cfg=asset_cfg, **(gate or {})) * r


# ---- gait_v2: explicit drift penalties, each 0..1, independent of the forward shortfall ----


def huber01(x: torch.Tensor, dead: float, knee: float, max_err: float) -> torch.Tensor:
    """Dead-zoned Huber of ``|x|``, scaled to 0..1 at ``max_err``: quadratic to ``knee``, then linear."""
    a = torch.clamp(x.abs() - dead, min=0.0, max=max_err)
    h = torch.where(a < knee, 0.5 * a * a / knee, a - 0.5 * knee)
    return h / (max_err - 0.5 * knee)


def world_cross_track_vel_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str,
    dead: float = 0.03,
    knee: float = 0.25,
    max_err: float = 1.5,
    min_cmd: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """World velocity ACROSS the commanded direction, 0..1. Use with a negative weight.

    The vector kernels above use ``|e|`` with both axes together. While the robot is far
    short along the track (2.7 m/s at a 7 m/s command) a 0.3 m/s sideways drift moves
    ``|e|`` from 4.30 to 4.31, so it cost nothing (gait_v1: world_err 0.74, 8-24 deg of
    drift). Here only the component of the measured velocity perpendicular to
    ``R(psi_ref) cmd_xy`` counts, whatever the forward speed is.
    """
    e, cmd_w = world_velocity_error(env, command_name, asset_cfg)
    n = torch.linalg.vector_norm(cmd_w, dim=-1)
    v = e + cmd_w
    cross = (cmd_w[:, 0] * v[:, 1] - cmd_w[:, 1] * v[:, 0]) / n.clamp(min=1e-6)
    return huber01(cross, dead, knee, max_err) * (n > min_cmd).float()


def _hold(env: "ManagerBasedRlEnv", command_name: str, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    term = env.command_manager.get_term(command_name)
    x = getattr(term, name, None)
    if x is None:
        z = torch.zeros(env.num_envs, device=env.device)
        return z, z
    return x, getattr(term, "hh_active", torch.ones_like(x, dtype=torch.bool)).float()


def world_heading_error_penalty(
    env: "ManagerBasedRlEnv", command_name: str, knee: float = 0.08, max_err: float = 0.8
) -> torch.Tensor:
    """Heading off the line being held, 0..1 (Huber, knee 4.6 deg). Use with a negative weight.

    The line is the one the command term's heading estimate engaged on (no turn commanded,
    a move commanded): the simulator's counterpart of the IMU heading error the actor is
    shown, so what is charged is what the policy can see. Off during commanded turns.
    """
    h, on = _hold(env, command_name, "hh_true")
    return huber01(h, 0.0, knee, max_err) * on


def world_cross_track_pos_penalty(env: "ManagerBasedRlEnv", command_name: str, sat_m: float = 2.0) -> torch.Tensor:
    """Metres off the line being held, ``clamp(|y| / sat_m, 0, 1)``. Use with a negative weight.

    Sideways world velocity integrated since the hold engaged, so it keeps adding up over
    consecutive straight segments (the 100 m dash allows 5 m). Unlike ``position_progress``
    it does not charge being behind along the track.
    """
    y, on = _hold(env, command_name, "hh_cross")
    return torch.clamp(y.abs() / sat_m, max=1.0) * on
