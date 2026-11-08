"""Stride-roll reward terms and the rolling/stride gate (Stride-Roll Implementation Plan).

Per-leg quantities are computed once per control step (cached on the env) from TRUE simulator
state, in leg order FL, FR, RL, RR:

* ``c``      stance flag from xTerra's wheel contact sensor;
* ``u``      wheel-centre velocity, world frame (the wheel body origin is the axle);
* ``u_rel``  wheel-centre velocity relative to the base, base frame (``x < 0``: sweeping back);
* ``p``      contact-point velocity ``u + omega_wheel_w x (-r z)``; ~0 for a rolling wheel
             that does not slip, so plain rolling is never penalised by ``stance_slip``;
* ``spin``   wheel joint speed (rad/s). All four wheel joints use axis +y with no body rotation,
             so a positive spin rolls the robot forward and ``spin * r`` is the wheel ground speed;
* first contact and the air time that just ended, from the sensor's air-time tracking.

Gate: ``g = clip((|vx_cmd| - v_lo) / (v_hi - v_lo), 0, 1)``. The band is read from
``env._xt_speed_stride`` (moved by the wheel-cap ladder), else the defaults below.

``blended(func, w_roll, w_stride)`` wraps any existing term so its effective weight is
``(1-g) w_roll + g w_stride``; register the wrapped term with ``weight=1.0``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

R_WHEEL = 0.086
LEGS = ("FL", "FR", "RL", "RR")
_DEFAULT_BAND = (2.8, 3.3)
_STATE = "_xt_speed_stride"


# --------------------------------------------------------------------------- #
# Gate                                                                        #
# --------------------------------------------------------------------------- #
def gate(env: "ManagerBasedRlEnv", command_name: str = "twist") -> torch.Tensor:
    st = getattr(env, _STATE, None) or {}
    v_lo = float(st.get("v_lo", _DEFAULT_BAND[0]))
    v_hi = float(st.get("v_hi", _DEFAULT_BAND[1]))
    cmd = env.command_manager.get_command(command_name)[:, 0].abs()
    return torch.clamp((cmd - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)


def blended(func: Callable, w_roll: float, w_stride: float, name: str = "") -> Callable:
    def gated_term(env, **params):
        g = gate(env)
        return func(env, **params) * ((1.0 - g) * w_roll + g * w_stride)

    gated_term.__name__ = f"blended_{name or getattr(func, '__name__', 'term')}"
    gated_term.__wrapped__ = func
    return gated_term


# --------------------------------------------------------------------------- #
# Per-leg state (cached per control step)                                     #
# --------------------------------------------------------------------------- #
def _ids(env):
    ids = getattr(env, "_xt_stride_ids", None)
    if ids is None:
        robot = env.scene["robot"]
        body_ids, _ = robot.find_bodies(tuple(f"{l}_wheel" for l in LEGS), preserve_order=True)
        joint_ids, _ = robot.find_joints(tuple(f"{l}_wheel_joint" for l in LEGS), preserve_order=True)
        sensor = env.scene["wheels_ground_contact"]
        order = [next(i for i, n in enumerate(sensor.primary_names) if n.startswith(l + "_")) for l in LEGS]
        ids = env._xt_stride_ids = (body_ids, joint_ids, order)
    return ids


def leg_state(env: "ManagerBasedRlEnv") -> dict:
    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_stride_cache", None)
    if cache is not None and cache["step"] == step:
        return cache
    robot = env.scene["robot"]
    sensor = env.scene["wheels_ground_contact"]
    body_ids, joint_ids, order = _ids(env)
    d = robot.data
    found = sensor.data.found
    c = (found.reshape(found.shape[0], -1)[:, order] > 0).float()  # [B, 4]
    first = sensor.compute_first_contact(env.step_dt)[:, order].float()
    air = sensor.data.last_air_time[:, order]
    u = d.body_link_lin_vel_w[:, body_ids]  # [B, 4, 3]
    w_wheel = d.body_link_ang_vel_w[:, body_ids]
    down = torch.zeros_like(u)
    down[..., 2] = -R_WHEEL
    p = u + torch.cross(w_wheel, down, dim=-1)
    quat = d.root_link_quat_w.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4)
    rel_w = (u - d.root_link_lin_vel_w.unsqueeze(1)).reshape(-1, 3)
    u_rel = quat_apply_inverse(quat, rel_w).reshape(-1, 4, 3)
    u_b = quat_apply_inverse(quat, u.reshape(-1, 3)).reshape(-1, 4, 3)
    spin = d.joint_vel[:, joint_ids]
    vx = d.root_link_lin_vel_b[:, 0]
    n_st = c.sum(dim=1)
    ground = (spin * R_WHEEL * c).sum(dim=1) / n_st.clamp(min=1.0)
    contrib = torch.where(n_st > 0, vx - ground, torch.zeros_like(vx))
    st_fl, st_fr, st_rl, st_rr = c[:, 0] > 0, c[:, 1] > 0, c[:, 2] > 0, c[:, 3] > 0
    pair_a = st_fl & st_rr & ~st_fr & ~st_rl
    pair_b = st_fr & st_rl & ~st_fl & ~st_rr
    all_air = ~(st_fl | st_fr | st_rl | st_rr)
    alternation = (pair_a | pair_b).float() - all_air.float()
    sync = 0.5 * ((st_fl == st_rr).float() + (st_fr == st_rl).float())
    cache = {
        "step": step, "c": c, "first": first, "air": air, "u_rel_x": u_rel[..., 0],
        "u_x_b": u_b[..., 0], "p_xy2": (p[..., :2] ** 2).sum(dim=-1), "spin": spin,
        "vx": vx, "contrib": contrib, "alternation": alternation, "sync": sync,
    }
    env._xt_stride_cache = cache
    from .stride_curriculum import accumulate  # once per control step, here

    accumulate(env, cache)
    return cache


# --------------------------------------------------------------------------- #
# Stride terms (raw values; weights come from ``blended``)                    #
# --------------------------------------------------------------------------- #
def speed_linear(env: "ManagerBasedRlEnv", command_name: str = "twist") -> torch.Tensor:
    """``min(vx, vx_cmd) / vx_cmd`` for forward commands (0 otherwise)."""
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = leg_state(env)["vx"]
    out = torch.minimum(vx, cmd) / cmd.clamp(min=1e-3)
    return torch.where(cmd > 0.1, out.clamp(min=-1.0, max=1.0), torch.zeros_like(out))


def leg_speed_contribution(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """``clip(vx - mean_stance(spin * r), 0, 3) / 3``: speed the legs add over the wheels.
    0 for pure rolling (vx == spin * r); ``stance_slip`` keeps skidding from faking it."""
    return leg_state(env)["contrib"].clamp(0.0, 3.0) / 3.0


def stance_slip(env: "ManagerBasedRlEnv", clip: float = 4.0) -> torch.Tensor:
    s = leg_state(env)
    return (s["c"] * s["p_xy2"]).sum(dim=1).clamp(max=clip)


def stance_sweep(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Mean backward sweep of the stance wheels relative to the body, normalised to [0, 1]."""
    s = leg_state(env)
    back = (-s["u_rel_x"]).clamp(0.0, 3.5)
    return (s["c"] * back).sum(dim=1) / (3.5 * s["c"].sum(dim=1).clamp(min=1.0))


def diagonal_sync(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return leg_state(env)["sync"]


def diagonal_alternation(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """+1 exactly one diagonal pair in stance; -1 all four airborne; 0 otherwise."""
    return leg_state(env)["alternation"]


def swing_time_band(env: "ManagerBasedRlEnv", lo: float = 0.06, hi: float = 0.14) -> torch.Tensor:
    s = leg_state(env)
    ok = ((s["air"] >= lo) & (s["air"] <= hi)).float()
    return (s["first"] * ok).sum(dim=1)


def touchdown_speed_match(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """``sum_touchdown |spin * r - u_x|``: wheel spun to the ground speed it lands on."""
    s = leg_state(env)
    return (s["first"] * (s["spin"] * R_WHEEL - s["u_x_b"]).abs()).sum(dim=1)
