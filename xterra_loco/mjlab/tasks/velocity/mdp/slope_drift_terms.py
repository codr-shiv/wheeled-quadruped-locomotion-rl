"""Curriculum-v2 terms: slopes in every stage and the heading-drift correction (CURRICULUM_V2_PLAN.md 4.7, 4.8, 6).

Slope tiles are the ramp columns ``slope_ramp_*`` of the E2E terrain generator (any column whose name starts with
``slope_``; ramp_terrain.py). In curriculum
mode mjlab assigns every robot a fixed column by its index (``terrain_types``, proportional to the sub-terrain
``proportion``), so a fixed share of the fleet is on a slope column in every PPO batch.

Rewards (all return a non-negative "badness"; the weight in configs/pipeline.yaml is negative):

* ``slope_hold_drift``   |v_body_xy| while the whole command is ~0 on a slope tile (25 deg standstill crept back).
* ``slope_slip_lateral`` downhill speed (velocity component down the fall line, >= 0) while vy is commanded on a
  slope tile (25 deg vy +1 slid back 0.66 m/s). The fall line comes from a plane fitted to the terrain ray scan.
* ``heading_drift``      |wrap(psi - psi_ref)| while |wz_cmd| < 0.05; psi_ref = heading latched when the yaw command
  last went to ~0, re-latched at every command resample and reset.
* ``lateral_drift``      |v_world . n_ref| (m/s, sideways creep off the latched straight line) while |vy_cmd| < 0.05
  and |wz_cmd| < 0.05; n_ref = left normal of psi_ref.

Curriculum ``drift_unlock`` sets ``env._xt_speed_drift_unlock`` (the iteration, -1 = locked) once the yaw range is at
``max_yaw`` and the mean yaw-tracking reward is >= ``threshold`` x its weight for ``hold_iters`` consecutive
iterations. The runner's reward schedule keeps the drift terms at weight 0 until then (xterra_loco/mjlab/rl/
reward_schedule.py). Everything here uses the robot's own pose (privileged in training); the actor input is unchanged.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

SLOPE_PREFIX = "slope_"   # ramp columns: slope_ramp_a, slope_ramp_b, ... (ramp_terrain.RAMP_PREFIX)
UNLOCK_ATTR = "_xt_speed_drift_unlock"
STATE_ATTR = "_xt_speed_drift_state"
MIN_GRADE = math.tan(math.radians(2.0))   # below this the ground counts as flat (no fall line)


# --------------------------------------------------------------------------- slope tiles
def slope_column_ids(env: "ManagerBasedRlEnv") -> list[int]:
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    names = list(gen.sub_terrains.keys()) if gen is not None else []
    return [i for i, n in enumerate(names) if n.startswith(SLOPE_PREFIX)]


def slope_env_mask(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """[N] bool: robots whose terrain column is a slope column (fixed per robot index; cached)."""
    m = getattr(env, "_xt_slope_mask", None)
    if m is not None and m.shape[0] == env.num_envs:
        return m
    ids = slope_column_ids(env)
    t = getattr(env.scene, "terrain", None)
    types = getattr(t, "terrain_types", None)
    if not ids or types is None:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        m = torch.isin(types, torch.tensor(ids, device=types.device, dtype=types.dtype)).to(env.device)
    env._xt_slope_mask = m
    return m


def plane_gradient(points: torch.Tensor) -> torch.Tensor:
    """Least-squares plane z = a + gx x + gy y through [N, R, 3] world points (NaN rows ignored) -> [N, 2] (gx, gy)."""
    valid = torch.isfinite(points).all(dim=-1)
    w = valid.to(points.dtype)
    p = torch.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0)
    n = w.sum(-1).clamp_min(1.0)
    mean = (p * w.unsqueeze(-1)).sum(-2) / n.unsqueeze(-1)
    d = (p - mean.unsqueeze(-2)) * w.unsqueeze(-1)
    sxx, syy, sxy = (d[..., 0] ** 2).sum(-1), (d[..., 1] ** 2).sum(-1), (d[..., 0] * d[..., 1]).sum(-1)
    sxz, syz = (d[..., 0] * d[..., 2]).sum(-1), (d[..., 1] * d[..., 2]).sum(-1)
    det = sxx * syy - sxy ** 2
    ok = (det.abs() > 1e-9) & (w.sum(-1) >= 3)
    safe = torch.where(ok, det, torch.ones_like(det))
    gx = torch.where(ok, (sxz * syy - syz * sxy) / safe, torch.zeros_like(det))
    gy = torch.where(ok, (syz * sxx - sxz * sxy) / safe, torch.zeros_like(det))
    return torch.stack([gx, gy], dim=-1)


def downhill_speed_value(v_world_xy: torch.Tensor, grad: torch.Tensor, min_grade: float = MIN_GRADE) -> torch.Tensor:
    """Velocity component down the fall line (>= 0); 0 where the ground is flatter than ``min_grade``."""
    g = grad.norm(dim=-1)
    down = -grad / g.clamp_min(1e-6).unsqueeze(-1)
    v = (v_world_xy * down).sum(-1).clamp_min(0.0)
    return torch.where(g > min_grade, v, torch.zeros_like(v))


def _cmd(env, command_name):
    return env.command_manager.get_command(command_name)


def slope_hold_drift(env: "ManagerBasedRlEnv", command_name: str = "twist", cmd_threshold: float = 0.1,
                     asset_name: str = "robot") -> torch.Tensor:
    """|v_body_xy| (m/s) while |cmd| < cmd_threshold (all three axes) on a slope tile."""
    c = _cmd(env, command_name)
    hold = (c.abs() < cmd_threshold).all(dim=-1) & slope_env_mask(env)
    v = env.scene[asset_name].data.root_link_lin_vel_b[:, :2].norm(dim=-1)
    return v * hold.float()


def slope_slip_lateral(env: "ManagerBasedRlEnv", command_name: str = "twist", vy_min: float = 0.1,
                       sensor_name: str = "terrain_scan", asset_name: str = "robot") -> torch.Tensor:
    """Downhill speed (m/s) while |vy_cmd| >= vy_min on a slope tile."""
    c = _cmd(env, command_name)
    on = (c[:, 1].abs() >= vy_min) & slope_env_mask(env)
    grad = plane_gradient(env.scene[sensor_name].data.hit_pos_w)
    v = downhill_speed_value(env.scene[asset_name].data.root_link_lin_vel_w[:, :2], grad)
    return v * on.float()


# --------------------------------------------------------------------------- heading / lateral drift
def wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def latch_update(psi_ref: torch.Tensor, latched: torch.Tensor, yaw: torch.Tensor, yaw_quiet: torch.Tensor,
                 relatch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the heading latch. psi_ref follows the heading while yaw is commanded (so it holds the heading at
    the moment the yaw command goes to ~0), and is re-set on ``relatch`` (reset / command resample) or when never set.
    Returns (psi_ref, latched)."""
    take = relatch | ~latched | ~yaw_quiet
    return torch.where(take, yaw, psi_ref), torch.ones_like(latched)


class DriftLatch:
    """Per-env psi_ref shared by heading_drift and lateral_drift; updated once per env step."""

    def __init__(self, env: "ManagerBasedRlEnv"):
        n, dev = env.num_envs, env.device
        self.psi_ref = torch.zeros(n, device=dev)
        self.latched = torch.zeros(n, dtype=torch.bool, device=dev)
        self.resamples = None
        self.step = -1

    def update(self, env: "ManagerBasedRlEnv", command_name: str, yaw_quiet_thr: float) -> None:
        if self.step == env.common_step_counter:
            return
        self.step = env.common_step_counter
        term = env.command_manager.get_term(command_name)
        cnt = getattr(term, "resample_count", None)
        relatch = env.episode_length_buf <= 1
        if cnt is not None:
            if self.resamples is not None and self.resamples.shape == cnt.shape:
                relatch = relatch | (cnt != self.resamples)
            self.resamples = cnt.clone()
        yaw = env.scene["robot"].data.heading_w
        quiet = _cmd(env, command_name)[:, 2].abs() < yaw_quiet_thr
        self.psi_ref, self.latched = latch_update(self.psi_ref, self.latched, yaw, quiet, relatch)


def _latch(env) -> DriftLatch:
    lt = getattr(env, "_xt_drift_latch", None)
    if lt is None or lt.psi_ref.shape[0] != env.num_envs:
        lt = DriftLatch(env)
        env._xt_drift_latch = lt
    return lt


def heading_drift(env: "ManagerBasedRlEnv", command_name: str = "twist", yaw_quiet: float = 0.05) -> torch.Tensor:
    """|wrap(psi - psi_ref)| (rad) while |wz_cmd| < yaw_quiet."""
    lt = _latch(env)
    lt.update(env, command_name, yaw_quiet)
    quiet = _cmd(env, command_name)[:, 2].abs() < yaw_quiet
    err = wrap_pi(env.scene["robot"].data.heading_w - lt.psi_ref).abs()
    return err * quiet.float()


def lateral_drift_value(v_world_xy: torch.Tensor, psi_ref: torch.Tensor) -> torch.Tensor:
    n = torch.stack([-torch.sin(psi_ref), torch.cos(psi_ref)], dim=-1)
    return (v_world_xy * n).sum(-1).abs()


def lateral_drift(env: "ManagerBasedRlEnv", command_name: str = "twist", quiet: float = 0.05) -> torch.Tensor:
    """Sideways speed off the latched straight line (m/s) while |vy_cmd| < quiet and |wz_cmd| < quiet."""
    lt = _latch(env)
    lt.update(env, command_name, quiet)
    c = _cmd(env, command_name)
    on = (c[:, 1].abs() < quiet) & (c[:, 2].abs() < quiet)
    v = lateral_drift_value(env.scene["robot"].data.root_link_lin_vel_w[:, :2], lt.psi_ref)
    return v * on.float()


# --------------------------------------------------------------------------- unlock rule
def unlock_step(st: dict, it: int, ok: bool, hold_iters: int) -> bool:
    """Streak bookkeeping, once per iteration: returns True when ``ok`` has held for ``hold_iters`` iterations."""
    if not ok:
        st["ok_since"] = -1
        return False
    if st.get("ok_since", -1) < 0 or st["ok_since"] > it:
        st["ok_since"] = it
    return it - st["ok_since"] + 1 >= hold_iters   # iterations ok_since .. it inclusive = hold_iters


def drift_unlock(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist",
                 ang_term: str = "track_ang_vel_z_exp", max_yaw: float = 1.5, threshold: float = 0.8,
                 hold_iters: int = 500, steps_per_iter: int = 64, terms: tuple[str, ...] = ()) -> dict:
    """Curriculum term (plan 4.8): unlock the drift terms once yaw is learned. Evaluated once per iteration on the
    episode sums of every robot reset during that iteration. ``terms`` is read by the runner (which terms are gated)."""
    if not hasattr(env, UNLOCK_ATTR):
        setattr(env, UNLOCK_ATTR, -1)
    st = getattr(env, STATE_ATTR, None)
    if st is None:
        st = {"ok_since": -1, "it": -1, "acc": [0.0, 0.0], "last_ok": 0.0}
        setattr(env, STATE_ATTR, st)
    it = int(env.common_step_counter) // max(1, int(steps_per_iter))
    rm = env.reward_manager
    if len(env_ids) > 0 and ang_term in rm.active_terms:
        st["acc"][0] += float(rm._episode_sums[ang_term][env_ids].sum()) / env.max_episode_length_s
        st["acc"][1] += float(len(env_ids))
    if int(getattr(env, UNLOCK_ATTR)) < 0 and it != st["it"] and st["acc"][1] > 0:
        st["it"] = it
        mean = st["acc"][0] / st["acc"][1]
        st["acc"] = [0.0, 0.0]
        w = float(rm.get_term_cfg(ang_term).weight)
        yaw_max = float(env.command_manager.get_term(command_name).cfg.ranges.ang_vel_z[1])
        ok = yaw_max >= max_yaw - 1e-6 and mean >= threshold * w
        st["last_ok"] = float(ok)
        st["last_mean"] = mean
        if unlock_step(st, it, ok, int(hold_iters)):
            setattr(env, UNLOCK_ATTR, it)
            print(f"[INFO] drift terms unlocked at iteration {it} (yaw max {yaw_max}, yaw tracking {mean:.3f} "
                  f">= {threshold} x {w} for {hold_iters} iterations)")
    ok_since = st.get("ok_since", -1)
    return {"drift_unlocked": torch.tensor(float(int(getattr(env, UNLOCK_ATTR)) >= 0)),
            "drift_ok_iters": torch.tensor(float(max(0, it - ok_since) if ok_since >= 0 else 0)),
            "yaw_track_mean": torch.tensor(float(st.get("last_mean", float("nan"))))}


__all__ = [
    "SLOPE_PREFIX", "slope_env_mask", "plane_gradient", "downhill_speed_value", "slope_hold_drift",
    "slope_slip_lateral", "wrap_pi", "latch_update", "heading_drift", "lateral_drift", "lateral_drift_value",
    "unlock_step", "drift_unlock",
]
