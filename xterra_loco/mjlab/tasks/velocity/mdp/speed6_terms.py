"""Speed-6 curriculum terms (rebuilt from the s4v_high_speed.md specification, user 2026-12-02 "Rebuild from doc").

Everything here is NEW and only used when a config carries `speed6: {enabled: true}` (configs/branches/speed6_*.yaml).
S0-S4V and every existing test / eval script are unchanged. Spec sections referenced as "doc 2.A.n" / "doc 2.B".

  dash_reset              doc 2.A.1  flat-strip 100 m dash episodes (event, reset)
  Speed6VelocityCommand   doc 2.A.1-2 dash commands, all-terrain speed lane, per-env ACS floors
  terrain_levels_box_mix  doc 2.A.5  a share of box-column resets on rows row_lo..9 (curriculum level kept apart)
  payload_privileged      doc 2.A.4  critic-only payload obs [d_mass / 10, (com - com0) * 10] (4 dims)
  stumble_reflex6         doc 2.B    stumble_reflex with frames=1 and rear anticipation
  impact_speed_relax      doc 2.B    sprint terms x impact_scale for hold_s after an edge strike at |vx_cmd| > WHEEL_ROLL_LIMIT (3.01)
  sustained_torque_rms    doc 2.B    5 s EMA RMS of motor-side leg torque above frac x plateau
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import DeployRampVelocityCommand, DeployRampVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

LEGS = ("FL", "FR", "RL", "RR")


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested on CPU in tests/test_speed6.py).
# --------------------------------------------------------------------------- #
def acs_ceiling(vx: torch.Tensor, floor: torch.Tensor, delta: float) -> torch.Tensor:
    """ACS ceiling per env: max(vx, floor) + delta (floor per env: lane / dash / base)."""
    return torch.maximum(vx, floor) + delta


def ema_rms_penalty(ema_sq: torch.Tensor, frac: float, plateau: float) -> torch.Tensor:
    """sum_j relu(sqrt(ema_sq_j) - frac * plateau) / plateau."""
    return torch.clamp(torch.sqrt(ema_sq.clamp_min(0.0)) - frac * plateau, min=0.0).sum(dim=-1) / plateau


def impact_timer_step(timer: torch.Tensor, strike: torch.Tensor, fresh: torch.Tensor, hold_s: float,
                      dt_: float) -> torch.Tensor:
    t = torch.where(strike, torch.full_like(timer, hold_s), (timer - dt_).clamp_min(0.0))
    return torch.where(fresh, torch.zeros_like(t), t)


def mix_box_rows(levels: torch.Tensor, types: torch.Tensor, cols, frac: float, row_lo: int, rows: int,
                 gen=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Robots on `cols`: with probability frac a uniform row in row_lo..rows-1 instead of the curriculum row."""
    on = torch.zeros_like(types, dtype=torch.bool)
    for c in cols:
        on |= types == int(c)
    pick = on & (torch.rand(types.shape, device=types.device, generator=gen) < frac)
    rnd = torch.randint(int(row_lo), int(rows), types.shape, device=types.device, generator=gen).to(levels.dtype)
    return torch.where(pick, rnd, levels), pick


def rear_of_front(trig: torch.Tensor) -> torch.Tensor:
    """[B, 4] trigger mask (FL, FR, RL, RR) -> [B, 4] mask of the same-side rear legs of triggered front legs."""
    out = torch.zeros_like(trig)
    out[:, 2] = trig[:, 0]
    out[:, 3] = trig[:, 1]
    return out


def wheel_damping_for_wmax(
    w_max: float | torch.Tensor,
    sat: float = _C.WHEEL_SATURATION_EFFORT,
    v_nl: float = _C.WHEEL_NO_LOAD_SPEED,
    frictionloss: float = _C.WHEEL_JOINT_FRICTIONLOSS,
):
    """Wheel joint viscous damping putting free-spin equilibrium at ``w_max`` (rad/s)."""
    return (sat * (1.0 - w_max / v_nl) - frictionloss) / w_max


def wheel_vnl_for_wmax(
    w_max: float | torch.Tensor,
    sat: float = _C.WHEEL_SATURATION_EFFORT,
    b_nom: float = _C.WHEEL_JOINT_DAMPING,
    frictionloss: float = _C.WHEEL_JOINT_FRICTIONLOSS,
):
    """DC motor ``velocity_limit`` putting free-spin equilibrium at ``w_max`` under nominal damping ``b_nom``."""
    drag = frictionloss + b_nom * w_max
    return w_max / (1.0 - drag / sat)


def wheel_band_at_step(
    step: int,
    steps_per_iter: int = 24,
    anneal_iters: int = 350,
    w_start: float = _C.WHEEL_MAX_SPEED,
    w_lo_end: float = 33.0,
    w_hi_end: float = _C.WHEEL_MAX_SPEED,
) -> tuple[float, float, float]:
    """Return ``(w_lo, w_hi, frac)`` linearly annealed over ``anneal_iters`` PPO iterations, capped at WHEEL_MAX_SPEED."""
    w_cap = float(_C.WHEEL_MAX_SPEED)
    total_steps = int(anneal_iters) * int(steps_per_iter)
    frac = 1.0 if total_steps <= 0 else min(max(float(step) / float(total_steps), 0.0), 1.0)
    ws = min(float(w_start), w_cap)
    wlo_e = min(float(w_lo_end), w_cap)
    whi_e = min(float(w_hi_end), w_cap)
    w_lo = ws + frac * (wlo_e - ws)
    w_hi = ws + frac * (whi_e - ws)
    return w_lo, w_hi, frac


# --------------------------------------------------------------------------- #
# Doc 2.A.1: flat dash episodes.
# --------------------------------------------------------------------------- #
class dash_reset:
    """Reset event, AFTER reset_base / tilt_gravity: robots whose terrain column is `column` ("flat", the 100 x 10 m
    strip) start, with probability p, at the strip's start (`back` m in), yaw ~ U(-yaw, yaw), level 0, untilted.
    env._xt_dash marks them for the episode (Speed6VelocityCommand gives them dash commands, heading 0)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        t = env.scene.terrain
        gen = t.cfg.terrain_generator
        self._col = list(gen.sub_terrains).index(cfg.params.get("column", "flat"))
        self._size_x = float(gen.size[0])
        self._g0 = float(torch.linalg.norm(torch.tensor(env.sim.mj_model.opt.gravity)))
        env._xt_dash = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, p: float = 0.8, back: float = 3.0, yaw: float = 0.1,
                 column: str = "flat"):
        from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        env._xt_dash[env_ids] = False
        t = env.scene.terrain
        on = (t.terrain_types[env_ids] == self._col) & (torch.rand(env_ids.numel(), device=env.device) < p)
        ids = env_ids[on]
        if ids.numel() == 0:
            return
        env._xt_dash[ids] = True
        t.terrain_levels[ids] = 0
        o = t.terrain_origins[0, self._col]
        t.env_origins[ids] = o
        a = env.scene["robot"]
        st = a.data.default_root_state[ids].clone()
        st[:, 0] = o[0] - 0.5 * self._size_x + back
        st[:, 1] = o[1] + st[:, 1]
        st[:, 2] = o[2] + st[:, 2]
        z = torch.zeros(ids.numel(), device=env.device)
        q = quat_from_euler_xyz(z, z, (torch.rand(ids.numel(), device=env.device) * 2 - 1) * yaw)
        st[:, 3:7] = quat_mul(st[:, 3:7], q)
        st[:, 7:] = 0.0
        a.write_root_state_to_sim(st, env_ids=ids)
        if getattr(env, "_xt_tilt", None) is not None:   # undo tilt_gravity for dash robots (doc: skip tilt)
            import warp as wp
            g = wp.to_torch(env.sim.wp_model.opt.gravity)
            if g.shape[0] == env.num_envs:
                g[ids] = torch.tensor([0.0, 0.0, -self._g0], device=g.device)
            a.data.gravity_vec_w[ids] = torch.tensor([0.0, 0.0, -1.0], device=env.device)
            env._xt_tilt[ids] = 0.0


class edge_reset:
    """Reset event, AFTER dash_reset (stage 4B E75, REPRODUCE_SX_TO_C75.md 4B.1): robots on a box column
    with probability box_yaw_p and robots on a slope column with probability slope_yaw_p start at their tile origin
    with a uniform yaw in [-180, 180] deg, zero velocity. env._xt_edge_box marks the box robots turned this episode."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        env._xt_edge_box = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, box_cols: tuple = (), slope_cols: tuple = (),
                 box_yaw_p: float = 0.15, slope_yaw_p: float = 0.70):
        from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        n = env_ids.numel()
        env._xt_edge_box[env_ids] = False
        if n == 0:
            return
        tt = env.scene.terrain.terrain_types[env_ids]
        on_box = torch.zeros(n, dtype=torch.bool, device=env.device)
        on_slope = torch.zeros(n, dtype=torch.bool, device=env.device)
        for c in box_cols:
            on_box |= tt == int(c)
        for c in slope_cols:
            on_slope |= tt == int(c)
        sel_box = on_box & (torch.rand(n, device=env.device) < box_yaw_p)
        sel_slope = on_slope & (torch.rand(n, device=env.device) < slope_yaw_p)
        dash = getattr(env, "_xt_dash", None)
        sel = (sel_box | sel_slope) & ~(dash[env_ids] if dash is not None else torch.zeros_like(sel_box))
        env._xt_edge_box[env_ids] = sel_box & sel
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        a = env.scene["robot"]
        st = a.data.default_root_state[ids].clone()
        st[:, :3] = env.scene.terrain.env_origins[ids] + st[:, :3]
        z = torch.zeros(ids.numel(), device=env.device)
        q = quat_from_euler_xyz(z, z, (torch.rand(ids.numel(), device=env.device) * 2 - 1) * math.pi)
        st[:, 3:7] = quat_mul(st[:, 3:7], q)
        st[:, 7:] = 0.0
        a.write_root_state_to_sim(st, env_ids=ids)


def gap_command(vx: torch.Tensor, u: torch.Tensor, cap: float, lo: float, hi: float) -> torch.Tensor:
    """r75 gap lane: min(cap, max(vx, 0) + lo + u * (hi - lo)), u ~ U(0, 1). From rest: U(lo, min(hi, cap))."""
    return torch.clamp(vx.clamp_min(0.0) + lo + u * (hi - lo), max=cap)


def downhill_brake_mask(g_x: torch.Tensor, vx: torch.Tensor, u: torch.Tensor, p: float, min_deg: float,
                        min_v: float) -> torch.Tensor:
    """r75 braking lane selection: facing downhill (body-frame projected gravity x >= sin(min_deg): gravity pulls
    the robot forward), moving forward at >= min_v, and u < p."""
    return (g_x >= math.sin(math.radians(min_deg))) & (vx >= min_v) & (u < p)


# --------------------------------------------------------------------------- #
# Doc 2.A.1-2: commands (dash, speed lane, per-env ACS floor).
# --------------------------------------------------------------------------- #
class Speed6VelocityCommand(DeployRampVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.is_lane_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_launch_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_brake_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _speed_lanes(self, env_ids: torch.Tensor) -> None:
        cap = float(self.cfg.ranges.lin_vel_x[1])
        n = env_ids.numel()
        dash = getattr(self._env, "_xt_dash", None)
        dash = dash[env_ids] if dash is not None else torch.zeros(n, dtype=torch.bool, device=self.device)
        self.is_dash_env[env_ids] = dash
        self.is_lane_env[env_ids] = False
        self.is_launch_env[env_ids] = False
        ids = env_ids[dash]
        if ids.numel():
            lo = min(float(self.cfg.dash_lo), cap)
            self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=self.device) * (cap - lo)
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = 0.0
            self.is_standing_env[ids] = False
            self.is_heading_env[ids] = True
            self.heading_target[ids] = 0.0
            self.is_atcap_env[ids] = False
            self.is_probe_env[ids] = False
            self.is_world_env[ids] = False
            self.vel_command_w[ids] = self.vel_command_b[ids]
        share = float(self.cfg.lane_share)
        eb_share = float(getattr(self.cfg, "edge_box_share", 0.0))
        es_share = float(getattr(self.cfg, "edge_slope_share", 0.0))
        la_share = float(getattr(self.cfg, "launch_share", 0.0))
        gp_share = float(getattr(self.cfg, "gap_share", 0.0))
        if share <= 0.0 and eb_share <= 0.0 and es_share <= 0.0 and la_share <= 0.0 and gp_share <= 0.0:
            return
        c = self.vel_command_b[env_ids]
        turn = (c[:, 0].abs() < 1e-6) & (c[:, 1].abs() < 1e-6) & (c[:, 2].abs() > 0)
        free = ~dash & ~self.is_standing_env[env_ids] & ~self.is_world_env[env_ids] & ~turn
        dev = self.device
        eb_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        es_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        types = getattr(getattr(self._env.scene, "terrain", None), "terrain_types", None)
        tt = types[env_ids] if types is not None else None
        # Stage 4B (E75, REPRODUCE_SX_TO_C75.md 4B.1): three DISJOINT slices -- fast multi-directional box
        # sprints, fast slope driving, the nominal lane.
        if eb_share > 0.0 and tt is not None and self.cfg.edge_box_cols:
            on_box = torch.zeros(n, dtype=torch.bool, device=dev)
            for col in self.cfg.edge_box_cols:
                on_box |= tt == int(col)
            eb_sel = free & on_box & (torch.rand(n, device=dev) < eb_share)
            v_min = float(getattr(self.cfg, "edge_box_min_v", 0.0))
            if v_min > 0.0:   # r75: only robots already moving get fast box / turn commands (no "at rest + big gap on boxes")
                eb_sel &= self.robot.data.root_link_lin_vel_b[env_ids, 0] >= v_min
            ids = env_ids[eb_sel]
            k = ids.numel()
            if k:
                lat_max = float(getattr(self.cfg, "lat_acc_max", 2.943) or 2.943)
                mode = torch.randint(0, 4, (k,), device=dev)
                sy = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
                sz = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
                u = lambda: torch.rand(k, device=dev)   # noqa: E731
                vx = torch.zeros(k, device=dev); vy = torch.zeros(k, device=dev); wz = torch.zeros(k, device=dev)
                m0, m1, m2, m3 = mode == 0, mode == 1, mode == 2, mode == 3
                lo0 = min(4.5, cap)                                       # 0: diagonal sprint
                vx = torch.where(m0, lo0 + u() * (cap - lo0), vx)
                vy = torch.where(m0, sy * (0.4 + u() * 0.5), vy)
                lo1, hi1 = min(4.0, cap), min(6.5, cap)                   # 1: high-speed turn
                vx1 = lo1 + u() * (hi1 - lo1)
                wz1_hi = torch.clamp(lat_max / vx1.clamp_min(1e-3), 0.35, 1.5)
                vx = torch.where(m1, vx1, vx)
                wz = torch.where(m1, sz * (0.35 + u() * (wz1_hi - 0.35)), wz)
                lo2 = min(3.5, cap)                                       # 2: compound vx + vy + wz
                vx2 = lo2 + u() * (cap - lo2)
                wz2_hi = torch.clamp(lat_max / vx2.clamp_min(1e-3), 0.30, 1.0)
                vx = torch.where(m2, vx2, vx)
                vy = torch.where(m2, sy * (0.3 + u() * 0.4), vy)
                wz = torch.where(m2, sz * (0.3 + u() * (wz2_hi - 0.3)), wz)
                lo3 = min(float(self.cfg.dash_lo), cap)                   # 3: straight sprint
                vx = torch.where(m3, lo3 + u() * (cap - lo3), vx)
                self.vel_command_b[ids, 0] = vx
                self.vel_command_b[ids, 1] = vy
                self.vel_command_b[ids, 2] = wz
                self.is_heading_env[ids] = False   # the sampled yaw rate is the command (no heading controller)
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lane_env[ids] = True
        if es_share > 0.0:
            tilt = getattr(self._env, "_xt_tilt", None)
            on_sl = (tilt[env_ids] > 0.07) if tilt is not None else torch.zeros(n, dtype=torch.bool, device=dev)
            if tt is not None:
                for col in self.cfg.edge_slope_cols:
                    on_sl |= tt == int(col)
            es_sel = free & ~eb_sel & on_sl & (torch.rand(n, device=dev) < es_share)
            ids = env_ids[es_sel]
            if ids.numel():
                lo = min(float(self.cfg.lane_lo), cap)
                self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=dev) * (cap - lo)
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lane_env[ids] = True
        # Optional launch lane (launch lane, user 2026-12-05): robots AT REST get an instant step command lo..cap, exempt from the
        # ACS ceiling and from the command ramp (_acs_clip / _resample_command below). Training otherwise never shows a
        # command far above the robot's own speed outside an impact, and the policy creeps in that state (10 kg step
        # command from standstill: the policy creeps at ~1.3 m/s for seconds). Off in every config of this submission.
        la_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        if la_share > 0.0:
            rest = self.robot.data.root_link_lin_vel_b[env_ids, 0].abs() < float(getattr(self.cfg, "launch_rest_v", 0.5))
            la_sel = free & ~eb_sel & ~es_sel & rest & (torch.rand(n, device=dev) < la_share)
            ids = env_ids[la_sel]
            if ids.numel():
                lo = min(float(getattr(self.cfg, "launch_lo", 3.0)), cap)
                self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=dev) * (cap - lo)
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_launch_env[ids] = True
                self.is_lane_env[ids] = True
        # r75 gap lane (ROBUST_NO_SPEED_LOSS_PLAN.md 1, M1b): on the listed columns only (flat / random_rough, never
        # boxes), robots at ANY speed get an instant command gap_command(vx) = min(cap, max(vx, 0) + U(lo, hi)),
        # exempt from ACS and the ramp, so "command far above my speed" occurs while the speed rewards are on.
        gp_sel = torch.zeros(n, dtype=torch.bool, device=dev)
        if gp_share > 0.0 and tt is not None and self.cfg.gap_cols:
            on_gc = torch.zeros(n, dtype=torch.bool, device=dev)
            for col in self.cfg.gap_cols:
                on_gc |= tt == int(col)
            gp_sel = free & ~eb_sel & ~es_sel & ~la_sel & on_gc & (torch.rand(n, device=dev) < gp_share)
            ids = env_ids[gp_sel]
            if ids.numel():
                vx = self.robot.data.root_link_lin_vel_b[ids, 0]
                self.vel_command_b[ids, 0] = gap_command(vx, torch.rand(ids.numel(), device=dev), cap,
                                                         float(self.cfg.gap_lo), float(self.cfg.gap_hi))
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = 0.0
                self.is_heading_env[ids] = False
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_launch_env[ids] = True
                self.is_lane_env[ids] = True
        la_sel = la_sel | gp_sel
        if share <= 0.0:
            return
        sel = free & ~eb_sel & ~es_sel & ~la_sel & (torch.rand(n, device=dev) < share)
        ids = env_ids[sel]
        if ids.numel():
            lo = min(float(self.cfg.lane_lo), cap)
            self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=dev) * (cap - lo)
            if eb_share > 0.0 or es_share > 0.0:   # E75 (REPRODUCE_SX_TO_C75.md 4B.1): nominal lane straight (vy = wz = 0);
                self.vel_command_b[ids, 1] = 0.0   # every earlier stage keeps the sampled vy / wz (unchanged behaviour)
                self.vel_command_b[ids, 2] = 0.0
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_lane_env[ids] = True

    def _acs_clip(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._speed_lanes(env_ids)
        self._downhill_brake(env_ids)   # last: overrides any lane; a lower command is never raised by ACS below
        d = float(getattr(self.cfg, "acs_delta", 0.0))
        if d <= 0.0:
            return
        base_floor = float(self.cfg.acs_floor)
        if getattr(self.cfg, "acs_floor_end", None) is not None:
            frac = float(getattr(self._env, "_xt_wheel_frac", 0.0))
            base_floor = base_floor + frac * (float(self.cfg.acs_floor_end) - base_floor)
        floor = torch.full((env_ids.numel(),), base_floor, device=self.device)
        floor = torch.where(self.is_lane_env[env_ids], torch.full_like(floor, float(self.cfg.lane_lo)), floor)
        floor = torch.where(self.is_dash_env[env_ids], torch.full_like(floor, float(self.cfg.dash_lo)), floor)
        vx = self.robot.data.root_link_lin_vel_b[env_ids, 0]
        clipped = torch.minimum(self.vel_command_b[env_ids, 0], acs_ceiling(vx, floor, d))
        launch = self.is_launch_env[env_ids]          # launch lane: exempt from the ACS ceiling
        self.vel_command_b[env_ids, 0] = torch.where(launch, self.vel_command_b[env_ids, 0], clipped)
        self.vel_command_w[env_ids, 0] = self.vel_command_b[env_ids, 0]

    def _downhill_brake(self, env_ids: torch.Tensor) -> None:
        """r75 downhill braking lane (ROBUST_NO_SPEED_LOSS_PLAN.md 2, M2b): a robot facing downhill (projected
        gravity along body +x >= sin(brake_min_deg); tilted-gravity inclines and pyramid faces alike) that moves
        forward at >= brake_min_v gets, with probability mid_brake_p per resample, an instant step to
        vx ~ U(0, brake_hi), vy = wz = 0 (no ramp; ACS never raises a lower command). The hw failures it targets:
        CMB_07 (25 deg ramp + sudden braking), ACT_13 / TRQ_19 (25 deg downhill braking with 10 kg)."""
        p = float(getattr(self.cfg, "mid_brake_p", 0.0))
        self.is_brake_env[env_ids] = False
        if p <= 0.0 or env_ids.numel() == 0:
            return
        d = self.robot.data
        sel = downhill_brake_mask(d.projected_gravity_b[env_ids, 0], d.root_link_lin_vel_b[env_ids, 0],
                                  torch.rand(env_ids.numel(), device=self.device), p,
                                  float(self.cfg.brake_min_deg), float(self.cfg.brake_min_v))
        sel &= ~self.is_standing_env[env_ids]
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        self.vel_command_b[ids, 0] = torch.rand(ids.numel(), device=self.device) * float(self.cfg.brake_hi)
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_b[ids, 2] = 0.0
        self.is_heading_env[ids] = False
        self.is_launch_env[ids] = False
        self.is_lane_env[ids] = False
        self.is_brake_env[ids] = True
        self.vel_command_w[ids] = self.vel_command_b[ids]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        instant = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        if float(getattr(self.cfg, "launch_share", 0.0)) > 0.0 or float(getattr(self.cfg, "gap_share", 0.0)) > 0.0:
            instant |= self.is_launch_env[env_ids]
        if float(getattr(self.cfg, "mid_brake_p", 0.0)) > 0.0:
            instant |= self.is_brake_env[env_ids]
        ids = env_ids[instant]
        if ids.numel():   # launch / gap / brake lanes: an instant step, no command ramp
            self._ramp_on[ids] = False
            self.vel_command_b[ids, :2] = self._ramp_target[ids]
            self._apply_lat_acc(ids)


@dataclasses.dataclass(kw_only=True)
class Speed6VelocityCommandCfg(DeployRampVelocityCommandCfg):
    lane_share: float = 0.0
    lane_lo: float = 5.0
    dash_lo: float = 5.0
    acs_floor_end: float | None = None
    edge_box_share: float = 0.0            # stage 4B: fast multi-directional box commands (edge_box slice)
    edge_box_cols: tuple[int, ...] = ()
    edge_slope_share: float = 0.0          # stage 4B: fast slope driving (edge_slope slice)
    edge_slope_cols: tuple[int, ...] = ()
    mid_brake_p: float = 0.0               # r75 downhill braking lane: probability per resample (0 = off, E75 / earlier)
    brake_min_deg: float = 5.0             # ... "facing downhill" = nose-down incline >= this [deg]
    brake_min_v: float = 2.0               # ... moving forward at >= this [m/s]
    brake_hi: float = 1.0                  # ... new command vx ~ U(0, brake_hi), instant step
    launch_share: float = 0.0              # optional launch lane: share of eligible robots at rest given an instant step command
    launch_lo: float = 3.0                 # ... vx ~ U(launch_lo, cap), exempt from ACS and the command ramp
    launch_rest_v: float = 0.5             # ... "at rest" = |body vx| below this [m/s]
    edge_box_min_v: float = 0.0            # r75: edge-box lane only for robots moving forward at >= this (0 = E75)
    gap_share: float = 0.0                 # r75 gap lane: share of eligible robots on gap_cols (0 = off)
    gap_cols: tuple[int, ...] = ()
    gap_lo: float = 1.5                    # ... command = min(cap, max(vx, 0) + U(gap_lo, gap_hi)), instant, no ACS
    gap_hi: float = 7.5

    def build(self, env):
        return Speed6VelocityCommand(self, env)


def upgrade_to_speed6_command_cfg(env_cfg, lane_share: float, lane_lo: float, dash_lo: float,
                                  acs_floor_end: float | None = None, edge_box_share: float = 0.0,
                                  edge_box_cols: tuple = (), edge_slope_share: float = 0.0,
                                  edge_slope_cols: tuple = (), mid_brake_p: float = 0.0, launch_share: float = 0.0,
                                  launch_lo: float = 3.0, launch_rest_v: float = 0.5, brake: dict | None = None,
                                  edge_box_min_v: float = 0.0, gap: dict | None = None) -> None:
    brake, gap = dict(brake or {}), dict(gap or {})
    old = env_cfg.commands["twist"]
    assert isinstance(old, DeployRampVelocityCommandCfg), type(old)
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    env_cfg.commands["twist"] = Speed6VelocityCommandCfg(**fields, lane_share=float(lane_share),
                                                         lane_lo=float(lane_lo), dash_lo=float(dash_lo),
                                                         acs_floor_end=acs_floor_end,
                                                         edge_box_share=float(edge_box_share),
                                                         edge_box_cols=tuple(int(c) for c in edge_box_cols),
                                                         edge_slope_share=float(edge_slope_share),
                                                         edge_slope_cols=tuple(int(c) for c in edge_slope_cols),
                                                         mid_brake_p=float(mid_brake_p),
                                                         launch_share=float(launch_share), launch_lo=float(launch_lo),
                                                         launch_rest_v=float(launch_rest_v),
                                                         brake_min_deg=float(brake.get("min_deg", 5.0)),
                                                         brake_min_v=float(brake.get("min_v", 2.0)),
                                                         brake_hi=float(brake.get("hi", 1.0)),
                                                         edge_box_min_v=float(edge_box_min_v),
                                                         gap_share=float(gap.get("share", 0.0)),
                                                         gap_cols=tuple(int(c) for c in gap.get("cols", ())),
                                                         gap_lo=float(gap.get("lo", 1.5)),
                                                         gap_hi=float(gap.get("hi", 7.5)))


# --------------------------------------------------------------------------- #
# Doc 2.A.5: tall-box exposure.
# --------------------------------------------------------------------------- #
def terrain_levels_box_mix(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                           frac: float = 0.5, row_lo: int = 7, cols: tuple = (), slope_cols: tuple = (),
                           slope_frac: float = 0.0, slope_row_lo: int = 6) -> dict:
    """mjlab terrain_levels_vel on each robot's TRUE curriculum level (env._xt_box_curr_level), then a share `frac`
    of the box-column robots is placed on a uniform row in row_lo..num_rows-1 for this episode."""
    from mjlab.tasks.velocity.mdp.curriculums import terrain_levels_vel
    t = env.scene.terrain
    cur = getattr(env, "_xt_box_curr_level", None)
    if cur is None or cur.shape != t.terrain_levels.shape:
        cur = t.terrain_levels.clone()
    t.terrain_levels[env_ids] = cur[env_ids]
    out = terrain_levels_vel(env, env_ids, command_name)
    cur[env_ids] = t.terrain_levels[env_ids]
    env._xt_box_curr_level = cur
    rows = int(t.cfg.terrain_generator.num_rows)
    lv, _ = mix_box_rows(t.terrain_levels[env_ids], t.terrain_types[env_ids], cols, frac, row_lo, rows)
    if slope_cols and slope_frac > 0.0:   # stage 4B: a share of slope-column robots on the steep rows (~16-25 deg)
        lv, _ = mix_box_rows(lv, t.terrain_types[env_ids], slope_cols, slope_frac, slope_row_lo, rows)
    t.terrain_levels[env_ids] = lv
    t.env_origins[env_ids] = t.terrain_origins[t.terrain_levels[env_ids], t.terrain_types[env_ids]]
    return out


# --------------------------------------------------------------------------- #
# Doc 2.A.4: critic-only payload.
# --------------------------------------------------------------------------- #
class payload_privileged:
    """[d_mass / 10, (com - com0) * 10] of the trunk (the body the payload DR changes), 4 dims, critic only."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        local = a.find_bodies("base")[0][0]
        self._bid = int(a.indexing.body_ids[local])
        m = env.sim.mj_model
        self._m0 = float(m.body_mass[self._bid])
        self._c0 = torch.tensor(m.body_ipos[self._bid], dtype=torch.float32, device=env.device)

    def __call__(self, env) -> torch.Tensor:
        mass = env.sim.model.body_mass[:, self._bid]
        ipos = env.sim.model.body_ipos[:, self._bid]
        if mass.dim() == 0 or mass.shape[0] != env.num_envs:   # field not expanded per world: nominal
            mass = mass.expand(env.num_envs) if mass.dim() else torch.full((env.num_envs,), float(mass), device=env.device)
            ipos = ipos.expand(env.num_envs, 3)
        return torch.cat([((mass - self._m0) / 10.0)[:, None], (ipos - self._c0) * 10.0], dim=-1).float()


# --------------------------------------------------------------------------- #
# Doc 2.B: rewards.
# --------------------------------------------------------------------------- #
class stumble_reflex6(dt.stumble_reflex):
    """stumble_reflex (same detector, window, lift reward) with `frames` (doc: 1 = the first 20 ms tick) and
    rear_anticipation: a front-wheel trigger also opens the same-side rear leg's window (lift measured from its own
    axle height at that moment)."""

    def __call__(self, env, sensor_name, force_min=30.0, ratio=2.0, frames=1, window_s=0.3, h_target=0.12,
                 rear_anticipation=True):
        data = env.scene[sensor_name].data
        f = data.force_history.mean(dim=2) if data.force_history is not None else data.force
        f = f[:, self._wheel_order]
        fresh = (env.episode_length_buf <= 1)[:, None]
        self._count = torch.where(fresh, 0.0, self._count)
        self._timer = torch.where(fresh, 0.0, self._timer)
        stumble = dt.stumble_detect_value(f, force_min, ratio)
        self._count = torch.where(stumble, self._count + 1.0, torch.zeros_like(self._count))
        z = self._asset.data.site_pos_w[:, self._site_ids, 2]
        trig = (self._count >= frames) & (self._timer <= 0.0)
        if rear_anticipation:
            trig = trig | (rear_of_front(trig) & (self._timer <= 0.0))
        self._zref = torch.where(trig, z, self._zref)
        self._timer = torch.where(trig, torch.full_like(self._timer, window_s), (self._timer - self._dt).clamp_min(0.0))
        active = self._timer > 0.0
        env._xt_stumble_active = active
        lift = ((z - self._zref) / h_target).clamp(0.0, 1.0)
        return (lift * active.float()).sum(dim=1)


RELAX_KEYS = ("relax_sensor", "relax_hold_s", "relax_scale", "relax_force_min", "relax_tilt_deg", "relax_v_gate",
              "relax_v_gate_end", "relax_command")


class wheel_gate_shift:
    """Wraps a reward term and shifts specified scalar parameters linearly with ``env._xt_wheel_frac``."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = dict(cfg.params)
        inner = p.pop("shift_inner")
        self._shifts = dict(p.pop("wheel_shifts"))
        self._kw = p
        self._inner = inner(dataclasses.replace(cfg, func=inner, params=p), env) if isinstance(inner, type) else inner

    def __call__(self, env, shift_inner=None, wheel_shifts=None, **kw):
        frac = float(getattr(env, "_xt_wheel_frac", 0.0))
        params = dict(self._kw)
        for name, (start, end) in self._shifts.items():
            params[name] = float(start) + frac * (float(end) - float(start))
        return self._inner(env, **params)


class impact_speed_relax:
    """Wraps a reward term: x impact_scale while an edge strike (dt.edge_strike: fn > force_min N, normal tilted
    > tilt_deg) happened within hold_s AND the forward command is above v_gate. One shared per-env timer per step."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = dict(cfg.params)
        inner = p.pop("inner")
        for k in RELAX_KEYS:
            p.pop(k, None)
        self._kw = p
        self._inner = inner(dataclasses.replace(cfg, func=inner, params=p), env) if isinstance(inner, type) else inner
        if getattr(env, "_xt_impact_timer", None) is None:
            env._xt_impact_timer = torch.zeros(env.num_envs, device=env.device)
            env._xt_impact_step = -1

    def __call__(self, env, inner=None, relax_sensor="wheels_edge_contact", relax_hold_s=1.2, relax_scale=0.2,
                 relax_force_min=30.0, relax_tilt_deg=45.0, relax_v_gate=_C.WHEEL_ROLL_LIMIT,
                 relax_v_gate_end: float | None = None, relax_command="twist", **kw):
        v = self._inner(env, **self._kw)
        step = int(env.common_step_counter)
        if env._xt_impact_step != step:
            strike = dt.edge_strike(env, relax_sensor, relax_force_min, relax_tilt_deg).reshape(env.num_envs, -1).any(dim=1)
            env._xt_impact_timer = impact_timer_step(env._xt_impact_timer, strike, env.episode_length_buf <= 1,
                                                     float(relax_hold_s), env.step_dt)
            env._xt_impact_step = step
        gate = float(relax_v_gate)
        if relax_v_gate_end is not None:
            frac = float(getattr(env, "_xt_wheel_frac", 0.0))
            gate = gate + frac * (float(relax_v_gate_end) - gate)
        cmd = env.command_manager.get_command(relax_command)[:, 0]
        relax = (env._xt_impact_timer > 0) & (cmd > gate)
        return v * torch.where(relax, torch.full_like(v, float(relax_scale)), torch.ones_like(v))


class wheel_max_speed_reset:
    """Reset event AFTER xt_adr_sample: anneals target max wheel speed band and applies per-env wheel
    ``dof_damping`` (preserving ADR ``joint_damping_scale``) and optionally ``velocity_limit_motor``."""

    from mjlab.managers.event_manager import RecomputeLevel as _RL

    model_fields = ("dof_damping",)
    recompute = _RL.set_const

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        robot = env.scene["robot"]
        local_j, _ = robot.find_joints((".*_wheel_joint",), preserve_order=True)
        self._wheel_dofs = robot.indexing.joint_v_adr[local_j].to(env.device)
        self._def_damp = env.sim.get_default_field("dof_damping")[self._wheel_dofs].clamp_min(1e-9)
        self._wheel_act = next(
            (a for a in robot._actuators if any("wheel" in e for e in a.cfg.target_names_expr)),
            None,
        )
        self._gen = torch.Generator(device=env.device)
        self._gen.manual_seed(42)
        self._last_written_damp = torch.full((env.num_envs,), float("nan"), device=env.device)
        self._last_adr_scale = torch.ones(env.num_envs, device=env.device)
        env._xt_wheel_frac = 0.0
        env._xt_wheel_wmax = torch.full((env.num_envs,), float(_C.WHEEL_MAX_SPEED), device=env.device)

    def __call__(self, env, env_ids: torch.Tensor | None, mode: str = "damping", steps_per_iter: int = 24,
                 anneal_iters: int = 350, w_start: float = _C.WHEEL_MAX_SPEED, w_lo_end: float = 33.0,
                 w_hi_end: float = _C.WHEEL_MAX_SPEED, w_bias: float = 1.0):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        else:
            env_ids = env_ids.to(env.device).long()
        if env_ids.numel() == 0:
            return
        w_cap = float(_C.WHEEL_MAX_SPEED)
        w_lo, w_hi, frac = wheel_band_at_step(
            int(env.common_step_counter), steps_per_iter, anneal_iters, w_start, w_lo_end, w_hi_end
        )
        env._xt_wheel_frac = frac
        n = env_ids.numel()
        u = torch.rand(n, device=env.device, generator=self._gen)
        if float(w_bias) != 1.0:
            u = 1.0 - (1.0 - u).pow(float(w_bias))
        w_max = (w_lo + (w_hi - w_lo) * u).clamp(max=w_cap)
        env._xt_wheel_wmax[env_ids] = w_max

        m = env.sim.model
        ei = env_ids.reshape(-1, 1)
        wd = self._wheel_dofs.reshape(1, -1)
        # Prefer explicit ADR scale recorded by adr._apply_joint_damping so repeated resets never compound;
        # fall back to tracking our own last written damping when ADR is mocked or absent.
        adr_t = getattr(env, "_xt_adr_joint_damping_scale", None)
        if adr_t is not None:
            adr_scale = adr_t[env_ids].to(env.device).clamp(0.5, 2.0).unsqueeze(1)
        else:
            cur_d = m.dof_damping[ei, wd[:, :1]].squeeze(1)
            prev_w = self._last_written_damp[env_ids]
            unchanged = torch.isfinite(prev_w) & ((cur_d - prev_w).abs() <= 1e-6)
            fresh = (cur_d / self._def_damp[:1]).clamp(0.5, 2.0)
            scale = torch.where(unchanged, self._last_adr_scale[env_ids], fresh)
            self._last_adr_scale[env_ids] = scale
            adr_scale = scale.unsqueeze(1)

        if mode == "mixed" and self._wheel_act is not None and self._wheel_act.velocity_limit_motor is not None:
            use_vnl = torch.rand(n, device=env.device, generator=self._gen) < 0.5
            bw_target = torch.where(use_vnl, torch.full_like(w_max, float(_C.WHEEL_JOINT_DAMPING)),
                                    wheel_damping_for_wmax(w_max))
            vnl_target = torch.where(use_vnl, wheel_vnl_for_wmax(w_max),
                                     torch.full_like(w_max, float(_C.WHEEL_NO_LOAD_SPEED)))
            self._wheel_act.velocity_limit_motor[env_ids] = vnl_target[:, None]
        else:
            bw_target = wheel_damping_for_wmax(w_max)
            if self._wheel_act is not None and self._wheel_act.velocity_limit_motor is not None:
                self._wheel_act.velocity_limit_motor[env_ids] = float(_C.WHEEL_NO_LOAD_SPEED)

        written = bw_target[:, None] * adr_scale
        m.dof_damping[ei, wd] = written
        self._last_written_damp[env_ids] = written[:, 0]


class sustained_torque_rms:
    """EMA (time constant window_s) of the squared motor-side leg torque (calves / KNEE_REDUCTION); penalty
    sum_j relu(sqrt(ema) - frac * XT_PLATEAU) / XT_PLATEAU. Brief bursts barely move a 5 s average."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        a = env.scene["robot"]
        self._asset = a
        jid, names = a.find_joints((".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"), preserve_order=True)
        self._jid = list(jid)
        self._div = torch.tensor([_C.KNEE_REDUCTION if "calf" in n else 1.0 for n in names], device=env.device)
        self._ema = torch.zeros(env.num_envs, len(self._jid), device=env.device)
        env._xt_torque_rms = torch.zeros(env.num_envs, len(self._jid), device=env.device)

    def __call__(self, env, frac: float = 0.5, window_s: float = 5.0):
        tau = self._asset.data.qfrc_actuator[:, self._jid] / self._div
        al = min(env.step_dt / float(window_s), 1.0)
        fresh = (env.episode_length_buf <= 1)[:, None]
        ema = (1 - al) * self._ema + al * tau.square()
        self._ema = torch.where(fresh, tau.square(), ema)
        env._xt_torque_rms = torch.sqrt(self._ema)
        return ema_rms_penalty(self._ema, float(frac), _C.XT_PLATEAU)


def launch_log(env, env_ids) -> dict[str, torch.Tensor]:
    """Curriculum-slot LOGGER (optional launch lane): share of the fleet currently on a launch-lane command."""
    c = env.command_manager.get_term("twist")
    m = getattr(c, "is_launch_env", None)
    if m is None:
        return {}
    out = {"share": m.float().mean()}
    b = getattr(c, "is_brake_env", None)
    if b is not None and float(getattr(c.cfg, "mid_brake_p", 0.0)) > 0.0:   # r75 downhill braking lane
        out["brake_share"] = b.float().mean()
    return out
