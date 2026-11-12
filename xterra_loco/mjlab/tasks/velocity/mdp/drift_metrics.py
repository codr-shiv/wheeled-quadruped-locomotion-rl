"""Logging-only curriculum term for the drift measures (``Curriculum/drift/*``).

PB 6.5 item 1: log the mean yaw gate k and |e| so the world-frame kernels can be
judged in TensorBoard, plus the heading-hold correction, the filtered straight-line
yaw-rate error and the drift angle between the measured and the desired velocity
direction. Changes nothing in the environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _mean(x: torch.Tensor, m: torch.Tensor) -> float:
    return float(x[m].mean()) if bool(m.any()) else float("nan")


def drift_metrics(env: "ManagerBasedRlEnv", env_ids, command_name: str) -> dict[str, torch.Tensor]:
    del env_ids
    term = env.command_manager.get_term(command_name)
    drv = getattr(term, "driver_command", None)
    if drv is None:
        return {}
    moving = torch.linalg.vector_norm(drv[:, :2], dim=1) > 0.3
    straight = moving & (drv[:, 2].abs() < 0.1) & (drv[:, 1].abs() < 0.1)
    out: dict[str, float] = {}
    corr = getattr(term, "hh_corr", None)
    if corr is not None:
        out["hh_corr_abs"] = _mean(corr.abs(), straight)
        out["hh_heading_deg"] = _mean(torch.rad2deg(term.hh_psi.abs()), straight)
        if getattr(term.cfg, "drift", None) is not None:
            out["hh_saturated"] = _mean((corr.abs() >= 0.999 * term.cfg.drift.hh_limit).float(), straight)
    st = getattr(env, "_xt_world_err", None)
    dc = getattr(term.cfg, "drift", None)
    if st is not None and st["e"].shape[0] == env.num_envs and dc is not None:
        e = torch.linalg.vector_norm(st["e"], dim=1)
        v = torch.linalg.vector_norm(st["cmd_w"], dim=1)
        out["world_err"] = _mean(e, moving)
        lo = dc.gate_lo_abs + dc.gate_lo_rel * v
        hi = torch.maximum(dc.gate_hi_abs + dc.gate_hi_rel * v, lo + 1e-3)
        out["yaw_gate_k"] = _mean(torch.clamp((hi - e) / (hi - lo), 0.0, 1.0), moving)
        # Angle between the measured world velocity and the desired one (the driver's
        # command rotated by psi_ref), on straight commands: the drift angle in degrees.
        # Signed: + = the robot travels to the left of the desired direction.
        vw, cw = st["e"] + st["cmd_w"], st["cmd_w"]
        ang = torch.rad2deg(torch.atan2(cw[:, 0] * vw[:, 1] - cw[:, 1] * vw[:, 0], (cw * vw).sum(dim=1)))
        rolling = straight & (torch.linalg.vector_norm(vw, dim=1) > 0.3)
        out["vel_angle_deg"] = _mean(ang.abs(), rolling)
        out["vel_angle_signed_deg"] = _mean(ang, rolling)
    h = getattr(term, "hh_true", None)
    if h is not None:
        on = term.hh_active
        out["heading_err_deg"] = _mean(torch.rad2deg(h.abs()), on)
        out["heading_err_signed_deg"] = _mean(torch.rad2deg(h), on)
        out["cross_track_m"] = _mean(term.hh_cross.abs(), on)
        out["cross_track_vel"] = _mean(term.hh_cross_vel.abs(), on)
        # How far the IMU estimate the actor is shown is from the true heading error.
        out["heading_est_err_deg"] = _mean(torch.rad2deg((term.hh_psi - h).abs()), on)
    sy = getattr(env, "_xt_straight_yaw", None)
    if sy is not None and sy.shape[0] == env.num_envs:
        out["straight_yaw_err"] = _mean(sy.abs(), straight)
    return {k: torch.tensor(v) for k, v in out.items()}


def gait_metrics(env: "ManagerBasedRlEnv", env_ids, command_name: str) -> dict[str, torch.Tensor]:
    """``Curriculum/gait/*``: who pushes and who carries, over the stride window (logging only).

    Read from ``skate_rewards.gait_ema`` (the state the balance rewards use), on straight
    commands above 1 m/s: per-leg push and stance duty, the left-right balance factor
    (1 = equal work), the imbalance the penalty charges, and the share of robots whose
    last diagonal flight alternated with the one before.
    """
    del env_ids
    from .skate_rewards import driver_command, gait_imbalance, lr_balance_factor

    st = getattr(env, "_xt_gait_ema", None)
    if st is None or st["push"].shape[0] != env.num_envs:
        return {}
    drv = driver_command(env, command_name)
    sel = (drv[:, 0] > 1.0) & (drv[:, 1].abs() < 0.1) & (drv[:, 2].abs() < 0.1)
    fast = sel & (drv[:, 0] > 3.6)
    out: dict[str, float] = {}
    for i, leg in enumerate(("FL", "FR", "RL", "RR")):
        out[f"push_{leg}"] = _mean(st["push"][:, i], sel)
        out[f"stance_{leg}"] = _mean(st["stance"][:, i], sel)
    if "load" in st:
        from .skate_rewards import load_imbalance

        ld = st["load"]
        out["load_imbalance"] = _mean(load_imbalance(ld), sel)
        out["load_left_minus_right_N"] = _mean((ld[:, 0] + ld[:, 2]) - (ld[:, 1] + ld[:, 3]), sel)
        out["load_front_share"] = _mean((ld[:, 0] + ld[:, 1]) / (ld.sum(dim=1) + 1.0), sel)
    out["lr_balance"] = _mean(lr_balance_factor(st["push"]), sel)
    out["imbalance"] = _mean(gait_imbalance(st["push"], st["stance"]), sel)
    out["push_mean_fast"] = _mean(st["push"].mean(dim=1), fast)
    out["stance_mean_fast"] = _mean(st["stance"].mean(dim=1), fast)
    out["speed_fast"] = _mean(env.scene["robot"].data.root_link_lin_vel_b[:, 0], fast)
    dg = getattr(env, "_xt_diag", None)
    if dg is not None and dg["cur"].shape[0] == env.num_envs:
        out["diag_alternating"] = _mean(((dg["cur"] != 0) & (dg["cur"] != dg["prev"])).float(), fast)
    return {k: torch.tensor(v) for k, v in out.items()}
