"""The twist command: lanes, shaping, deploy wrapper in the loop, jitter (CURRICULUM_PLAN 7.1, 7.2, 6.1, 12.4).

Every new target (each 7 s segment, CP A.1) each robot draws **one** lane from its stage's table (CP 7.1, numbers
in ``curriculum_cfg.LANE_SHARES`` / ``STANDING_SHARE``); the dash and full-stick lanes replace the first target
of an episode (shares of episode starts); 30 % of dash and skate targets get a turn (fast-turn). The command the
robot is told then moves toward the target (CP 7.2): ramp (rates per segment), leash (per-lane share, 1 m/s
ahead of the actual speed while speeding up), 15 % jumps, delayed turns, the friction turn limit
``clip(a_lat/|vx|, 0.3, 2.0)``, the sideways fade and the obstacle-tile limit ``c_obs``. From S2, 40 % of the
straight at-cap / skate / transition / dash targets, and every full-stick start, go through
``deploy/wrapper.py``'s :class:`CommandShaper` itself (the code exported in ``final.pt``).

Three commands per robot and step:

* ``cmd_clean`` -- the shaped command before jitter: what rewards read (RR 0.5), published as ``cmd_clean``;
* the observed command (``self.command`` / ``vel_command_b`` / ``mdp.generated_commands``) -- ``cmd_clean`` plus
  the smoothed radio jitter (+-0.05 and +-2 %) with the +-0.05 dead band (exact zero), CP 6.1. On wrapper
  segments the jittered *stick* goes through the wrapper, as on the robot;
* ``target`` -- the segment's target (pre-jitter), which the gates judge against (CP 4.1).

Caps (``cap_x``, ``cap_y``, ``cap_obs``, ``yaw_range``), the stage and rho are read from ``xt_state.curr(env)`` at
every resample; ``mu_min`` (friction turn limit) from the blackboard each step (default 10, i.e. 3 m/s^2).

Per step the term publishes on the blackboard (``xt_state.put``): ``lane`` (effective lane: index into
``LANES``, ``len(LANES)`` dash, ``len(LANES)+1`` full-stick, -1 standing), ``lane_drawn`` (the table draw),
``target``, ``cmd_clean``, ``cmd_obs``, ``v_ref_xy`` (RR 0.2 stop profile, D16), ``stopping``, ``stop_profile``,
``settled`` (CP 4.1 filter 1), ``standing``, ``wrapper``, ``wz_target`` (RR 2.5 w*, D14), ``heading_err`` and
``heading_ref_valid`` (true heading against the latched psi_ref, for ``heading_hold``), ``dash``, ``full_stick``,
``fast_turn``, ``jump``, ``slippery``. The same tensors are attributes of the term.

Obstacle-lane placement: a robot's FIRST lane of its next episode is drawn in advance, so the environment's reset
(which runs before the command reset) can read ``place_obstacle`` / ``place_fast_obstacle`` (bool[B], see
:func:`obstacle_placement`) and put it on an obstacle tile (a fast-obstacle run half the time).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from xterra_loco.deploy.wrapper import CommandShaper, shaper_kwargs, wrap_to_pi

from . import xt_state
from .commands import (
    LANE_STANDING,
    LATCH_YAW_RATE,
    TURN_CMD_EPS,
    XTerraVelocityCommandCfg,
    apply_jitter,
    corrective_yaw_target,
    draw_lanes,
    episode_start_kind,
    jitter_step,
    lane_dash_id,
    lane_full_stick_id,
    lane_names,
    lat_acc_budget,
    sideways_fade,
    stop_profile_step,
    turn_rate_limit,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def _u(lo, hi, n: int, device) -> torch.Tensor:
    lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
    hi = torch.as_tensor(hi, device=device, dtype=torch.float32)
    return lo + (hi - lo) * torch.rand(n, device=device)


def _sign(n: int, device) -> torch.Tensor:
    return torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)


class LaneTwistCommand(UniformVelocityCommand):
    cfg: "LaneTwistCommandCfg"

    def __init__(self, cfg: "LaneTwistCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        C = _C()
        n, d = self.num_envs, self.device
        z = lambda: torch.zeros(n, device=d)  # noqa: E731
        b = lambda: torch.zeros(n, dtype=torch.bool, device=d)  # noqa: E731
        L = lambda v=0: torch.full((n,), v, dtype=torch.long, device=d)  # noqa: E731
        self.lanes = lane_names()
        self.LANE_ID = {k: i for i, k in enumerate(self.lanes)}
        self.target = torch.zeros(n, 3, device=d)
        self.cmd_clean = torch.zeros(n, 3, device=d)
        self.lane = L(LANE_STANDING)
        self.lane_drawn = L(LANE_STANDING)
        self.seg_idx = L(0)
        self.acc_x, self.acc_yaw, self.yaw_delay, self.settle_left = z(), z(), z(), z()
        self.leashed, self.jump, self.wrapper, self.dash, self.full_stick, self.fast_turn = b(), b(), b(), b(), b(), b()
        self.slippery = b()
        self.tr_phase1, self.tr_v2, self.tr_acc = b(), z(), z()
        self.vy_bound = z()
        # deploy wrapper state, clean and observed stick (CommandShaper.step state)
        self.shaper = CommandShaper(**shaper_kwargs(C.CAP_X_START, governor=C.GOVERNOR))
        self.w_clean = list(self.shaper.init_state(n, torch.device(d), torch.float32))
        self.w_obs = list(self.shaper.init_state(n, torch.device(d), torch.float32))
        # jitter offsets
        self.j_abs, self.j_rel = torch.zeros(n, 3, device=d), torch.zeros(n, 3, device=d)
        # stop profile
        self.stop_below, self.stop_v0, self.stop_elapsed = torch.ones(n, dtype=torch.bool, device=d), z(), z()
        self.stop_u = torch.zeros(n, 2, device=d)
        self.v_ref_xy, self.stopping, self.stop_profile = torch.zeros(n, 2, device=d), b(), z()
        # heading reference (true heading, RR 2.5)
        self.psi_ref, self.psi_valid, self.wz_target, self.heading_err = z(), b(), z(), z()
        # episode bookkeeping and the pre-drawn first lane of the next episode
        self._episode_start = b()
        self.next_lane = draw_lanes(self._stage(), None, d, n=n)
        self.place_obstacle, self.place_fast_obstacle = b(), b()
        self._set_placement(torch.arange(n, device=d))
        # compatibility with v2 readers
        self.is_fullstick_env, self.is_skate_env, self.is_dash = b(), b(), b()
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()

    # ------------------------------------------------------------------ state
    def _stage(self) -> str:
        return str(xt_state.curr(self._env)["stage"])

    def _caps(self) -> tuple[float, float, float, float]:
        """(cap_x, cap_y, cap_obs, yaw_range) from the curriculum state; c_obs <= c_x (CP 5)."""
        st = xt_state.curr(self._env)
        cx, cy = float(st["cap_x"]), float(st["cap_y"])
        return cx, cy, min(float(st["cap_obs"]), cx), float(st["yaw_range"])

    def _mu_min(self) -> torch.Tensor:
        """Each robot's lowest wheel friction (events). The events write it after the commands in the step, so
        this step's blackboard may not have it yet: then the previous step's (``_xt_step_info_prev``, kept by
        ``cg_state.snapshot_prev``), else the documented default 10 (a_lat = 3 m/s^2)."""
        env = self._env
        mu = xt_state.get(env, "mu_min", None)
        if mu is None:
            prev = getattr(env, "_xt_step_info_prev", None)
            if prev is not None and prev.get("_step") == int(env.common_step_counter) - 1:
                mu = prev.get("mu_min")
        if mu is None:
            return torch.full((self.num_envs,), 10.0, device=self.device)
        return torch.as_tensor(mu, device=self.device, dtype=torch.float32).expand(self.num_envs)

    def _set_placement(self, ids: torch.Tensor) -> None:
        C = _C()
        obst = self.next_lane[ids] == C.LANES.index("obstacle")
        self.place_obstacle[ids] = obst
        self.place_fast_obstacle[ids] = obst & (torch.rand(ids.numel(), device=self.device) < C.OBSTACLE_FAST_RUN_FRAC)

    def _sync_ranges(self, cx: float, cy: float, yaw: float) -> None:
        C = _C()
        r = self.cfg.ranges
        r.lin_vel_x = (-min(cx, C.REVERSE_MAX), cx)
        r.lin_vel_y = (-cy, cy)
        r.ang_vel_z = (-yaw, yaw)

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self._episode_start[env_ids] = True
        self.cmd_clean[env_ids] = 0.0
        self.vel_command_b[env_ids] = 0.0
        for st in (self.w_clean, self.w_obs):
            st[0][env_ids] = 0.0
            st[1][env_ids] = 0.0
            st[2][env_ids] = self.shaper.big
        self.stop_below[env_ids] = True
        self.stop_v0[env_ids] = 0.0
        self.stop_elapsed[env_ids] = 0.0
        self.psi_valid[env_ids] = False
        extras = super().reset(env_ids)  # zeroes metrics, then resamples
        self._episode_start[env_ids] = False
        return extras

    # -------------------------------------------------------------- resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        C, dev, env = _C(), self.device, self._env
        stage = self._stage()
        cx, cy, cobs, yaw_r = self._caps()
        self._sync_ranges(cx, cy, yaw_r)
        n = env_ids.numel()
        LI = C.LANES.index
        first = self._episode_start[env_ids]

        # ---- one lane per robot (CP 7.1) ----
        lane = torch.empty(n, dtype=torch.long, device=dev)
        if bool(first.any()):
            ids_f = env_ids[first]
            pre = self.next_lane[ids_f]
            table = torch.tensor([float(C.LANE_SHARES[stage].get(k, 0.0)) for k in C.LANES], device=dev)
            stale = (pre >= 0) & (table[pre.clamp(min=0)] <= 0.0)   # stage changed since it was drawn
            if bool(stale.any()):
                pre[stale] = draw_lanes(stage, None, dev, n=int(stale.sum()))
            lane[first] = pre
            self.next_lane[ids_f] = draw_lanes(stage, None, dev, n=ids_f.numel())
            self._set_placement(ids_f)
        if bool((~first).any()):
            lane[~first] = draw_lanes(stage, self.lane_drawn[env_ids[~first]], dev)
        self.lane_drawn[env_ids] = lane
        self.seg_idx[env_ids] = torch.where(first, torch.zeros_like(lane), self.seg_idx[env_ids] + 1)
        cont = ~first  # a continuation target (sticky lanes)

        # ---- targets per lane ----
        tgt = torch.zeros(n, 3, device=dev)
        is_l = lambda name: lane == LI(name)  # noqa: E731

        def put(mask, vx=None, vy=None, wz=None):
            k = int(mask.sum())
            if k == 0:
                return
            if vx is not None:
                tgt[mask, 0] = vx(k) if callable(vx) else vx
            if vy is not None:
                tgt[mask, 1] = vy(k) if callable(vy) else vy
            if wz is not None:
                tgt[mask, 2] = wz(k) if callable(wz) else wz

        rev = min(cx, C.REVERSE_MAX)
        # uniform: inside the current caps
        put(is_l("uniform"), vx=lambda k: _u(-rev, cx, k, dev), vy=lambda k: _u(-cy, cy, k, dev),
            wz=lambda k: _u(-yaw_r, yaw_r, k, dev))
        # at-cap: within 10 % below the cap, straight
        put(is_l("at_cap"), vx=lambda k: _u((1.0 - C.AT_CAP_BAND) * cx, cx, k, dev))
        # low-speed: 0.15-0.5 m/s in a direction drawn inside the caps
        m = is_l("low_speed")
        if bool(m.any()):
            k = int(m.sum())
            d = torch.stack([_u(-rev, cx, k, dev), _u(-cy, cy, k, dev)], 1)
            nrm = d.norm(dim=1, keepdim=True)
            d = torch.where(nrm > 1e-3, d / nrm.clamp(min=1e-3), torch.tensor([1.0, 0.0], device=dev))
            tgt[m, :2] = d * _u(*C.LOW_SPEED_RANGE, k, dev).unsqueeze(1)
        # probe: slightly above one cap (x or y; yaw has no growing cap), at most min(1.2 cap, cap + 0.5)
        m = is_l("probe")
        if bool(m.any()):
            k = int(m.sum())
            on_x = torch.rand(k, device=dev) < 0.5
            px = _u(cx, min(C.PROBE_GAIN * cx, cx + C.PROBE_ABS), k, dev)
            py = _u(cy, max(cy, min(C.PROBE_GAIN * cy, cy + C.PROBE_ABS, C.DEPLOY_VY_MAX)), k, dev) * _sign(k, dev)
            tgt[m, 0] = torch.where(on_x, px, torch.zeros_like(px))
            tgt[m, 1] = torch.where(on_x, torch.zeros_like(py), py)
        # skate: above the cap, straight
        lo, hi = C.SKATE_MARGIN.get(stage, C.SKATE_MARGIN["S4"])
        put(is_l("skate"), vx=lambda k: cx + _u(lo, hi, k, dev))
        # transition: first up to [2.0, v_roll - 0.3], then a 1-3 m/s^2 ramp to [v_roll + 0.3, min(c_x, v_roll + 1)]
        m = is_l("transition")
        self.tr_phase1[env_ids] = False
        if bool(m.any()):
            k = int(m.sum())
            v1_hi = C.V_ROLL - C.TRANSITION_BELOW
            v1 = _u(min(C.TRANSITION_START, v1_hi), v1_hi, k, dev)
            v2_lo = C.V_ROLL + C.TRANSITION_ABOVE[0]
            v2 = _u(v2_lo, max(v2_lo, min(cx, C.V_ROLL + C.TRANSITION_ABOVE[1])), k, dev)
            ids = env_ids[m]
            self.tr_v2[ids] = v2
            self.tr_acc[ids] = _u(*C.TRANSITION_RAMP, k, dev)
            ph1 = self.cmd_clean[ids, 0] < v1
            self.tr_phase1[ids] = ph1
            tgt[m, 0] = torch.where(ph1, v1, v2)
        # turn: half sidesteps; half turns, split evenly small / large
        m = is_l("turn")
        if bool(m.any()):
            k = int(m.sum())
            side = torch.rand(k, device=dev) < 0.5
            small = torch.rand(k, device=dev) < 0.5
            svx = _u(C.TURN_SIDESTEP_VX[0], min(C.TURN_SIDESTEP_VX[1], cx), k, dev)
            svy = _u(*C.TURN_SIDESTEP_VY_FRAC, k, dev) * cy * _sign(k, dev)
            tvx = _u(C.TURN_SPOT_VX[0], min(C.TURN_SPOT_VX[1], cx), k, dev)
            w_small = _u(*C.SMALL_TURN, k, dev)
            w_large = _u(C.LARGE_TURN_MIN, max(C.LARGE_TURN_MIN, yaw_r), k, dev)
            twz = torch.where(small, w_small, w_large) * _sign(k, dev)
            zero = torch.zeros(k, device=dev)
            tgt[m, 0] = torch.where(side, svx, tvx)
            tgt[m, 1] = torch.where(side, svy, zero)
            tgt[m, 2] = torch.where(side, zero, twz)
        # speed-turn: v_x from min(3, c_x) to c_x, turning 0.3-0.8 rad/s
        put(is_l("speed_turn"), vx=lambda k: _u(min(C.SPEED_TURN_VX_MIN, cx), cx, k, dev),
            wz=lambda k: _u(*C.SPEED_TURN_WZ, k, dev) * _sign(k, dev))
        # obstacle: straight, 75-100 % of c_obs, turning <= 0.3 rad/s
        put(is_l("obstacle"), vx=lambda k: _u(C.OBSTACLE_CMD_FRAC[0] * cobs, C.OBSTACLE_CMD_FRAC[1] * cobs, k, dev),
            wz=lambda k: _u(-C.OBSTACLE_MAX_WZ, C.OBSTACLE_MAX_WZ, k, dev))
        # slippery: speed up to min(c_x, 3)
        put(is_l("slippery"), vx=lambda k: _u(0.0, min(cx, C.SLIPPERY_MAX_SPEED), k, dev))
        # stop: first target fast, the next one snaps the stick to zero
        put(is_l("stop") & first, vx=lambda k: _u(C.STOP_FIRST_FRAC[0] * cx, C.STOP_FIRST_FRAC[1] * cx, k, dev))
        snap = is_l("stop") & cont
        tgt[snap] = 0.0

        # ---- episode starts: dash / full-stick replace the first target (CP 7.1) ----
        dash = torch.zeros(n, dtype=torch.bool, device=dev)
        full = torch.zeros(n, dtype=torch.bool, device=dev)
        if bool(first.any()):
            d_, f_ = episode_start_kind(stage, int(first.sum()), dev)
            dash[first], full[first] = d_, f_
        put(dash, vx=lambda k: _u(C.DASH_FRAC[0] * cx, C.DASH_FRAC[1] * cx, k, dev), vy=0.0, wz=0.0)
        put(full, vx=cx, vy=0.0, wz=0.0)
        eff = torch.where(dash, torch.full_like(lane, lane_dash_id()),
                          torch.where(full, torch.full_like(lane, lane_full_stick_id()), lane))
        standing = eff == LANE_STANDING
        tgt[standing] = 0.0
        self.tr_phase1[env_ids] &= eff == LI("transition")
        # fast-turn: a turn on 30 % of dash and skate targets
        ft = ((eff == lane_dash_id()) | (eff == LI("skate"))) & (torch.rand(n, device=dev) < C.FAST_TURN_FRAC)
        put(ft, wz=lambda k: _u(*C.SPEED_TURN_WZ, k, dev) * _sign(k, dev))

        # ---- limits on the target: obstacle tiles, rule 14, yaw range, friction turn limit ----
        on_obs = xt_state.tile_mask(env, C.OBSTACLE_TILES)[env_ids]
        tgt[:, 0] = torch.where(on_obs, torch.clamp(tgt[:, 0], min=-cobs, max=cobs), tgt[:, 0])
        tgt[:, 1] = torch.clamp(tgt[:, 1], min=-C.DEPLOY_VY_MAX, max=C.DEPLOY_VY_MAX)
        lim = torch.minimum(turn_rate_limit(tgt[:, 0], self._mu_min()[env_ids]), torch.full_like(tgt[:, 2], yaw_r))
        tgt[:, 2] = torch.maximum(torch.minimum(tgt[:, 2], lim), -lim)

        # ---- shaping parameters of this segment (CP 7.2) ----
        self.acc_x[env_ids] = _u(*C.RAMP_X_ACC, n, dev)
        self.acc_yaw[env_ids] = _u(*C.RAMP_YAW_ACC, n, dev)
        tr_go = (eff == LI("transition")) & ~self.tr_phase1[env_ids]
        self.acc_x[env_ids] = torch.where(tr_go, self.tr_acc[env_ids], self.acc_x[env_ids])
        straight = (tgt[:, 1] == 0.0) & (tgt[:, 2] == 0.0)
        wl = torch.zeros(n, dtype=torch.bool, device=dev)
        for name in C.WRAPPER_LANES:
            wl |= eff == LI(name)
        wl |= eff == lane_dash_id()
        in_loop = xt_state.stage_at_least(env, "S2")
        wrap = full | (in_loop & wl & straight & (torch.rand(n, device=dev) < C.WRAPPER_IN_LOOP_FRAC))
        jump = ~standing & ~wrap & ~full & (torch.rand(n, device=dev) < C.JUMP_FRAC)
        instant = jump | dash | snap
        leash_p = torch.tensor([float(C.LANE_LEASH.get(k, 0.0)) for k in C.LANES] + [0.0, 0.0], device=dev)
        leashed = (torch.rand(n, device=dev) < leash_p[eff.clamp(min=0)]) & ~standing & ~instant & ~wrap
        delayed = (tgt[:, 2] != 0.0) & ~wrap & (torch.rand(n, device=dev) < C.DELAYED_TURN_FRAC)
        self.yaw_delay[env_ids] = torch.where(delayed, _u(*C.DELAYED_TURN_S, n, dev), torch.zeros(n, device=dev))
        self.vy_bound[env_ids] = torch.clamp(torch.maximum(tgt[:, 1].abs(), torch.full_like(tgt[:, 1], cy)),
                                             max=C.DEPLOY_VY_MAX)

        # ---- wrapper state at the start of a wrapper segment: continue from the current command ----
        if bool(wrap.any()):
            ids = env_ids[wrap]
            self.w_clean[0][ids] = self.cmd_clean[ids, 0]
            self.w_obs[0][ids] = self.vel_command_b[ids, 0]
            for st in (self.w_clean, self.w_obs):
                st[1][ids] = 0.0
                st[2][ids] = self.shaper.big

        settle = (tgt[:, :2] - self.cmd_clean[env_ids, :2]).norm(dim=1) / C.SETTLE_ACC + C.SETTLE_EXTRA_S
        self.settle_left[env_ids] = settle
        self.target[env_ids] = tgt
        self.lane[env_ids] = eff
        self.leashed[env_ids] = leashed
        self.jump[env_ids] = instant
        self.wrapper[env_ids] = wrap
        self.dash[env_ids] = dash
        self.full_stick[env_ids] = full
        self.fast_turn[env_ids] = ft
        self.slippery[env_ids] = eff == LI("slippery")
        self.is_standing_env[env_ids] = standing
        self.is_dash[env_ids] = dash
        self.is_fullstick_env[env_ids] = full
        self.is_skate_env[env_ids] = eff == LI("skate")

    # ---------------------------------------------------------------- update
    def _update_command(self) -> None:
        C, env = _C(), self._env
        dt = float(env.step_dt)
        cx, cy, cobs, yaw_r = self._caps()
        mu = self._mu_min()
        robot = self.robot.data
        v_b = robot.root_link_lin_vel_b
        w_b = robot.root_link_ang_vel_b

        # transition lane: switch to the second ramp once the first speed is reached
        sw = self.tr_phase1 & (self.cmd_clean[:, 0] >= self.target[:, 0] - 1e-6)
        if bool(sw.any()):
            self.target[sw, 0] = self.tr_v2[sw]
            self.acc_x[sw] = self.tr_acc[sw]
            self.tr_phase1[sw] = False
            self.settle_left[sw] = 0.0

        tgt = self.target.clone()
        tgt[:, 2] = torch.where(self.yaw_delay > 0.0, torch.zeros_like(tgt[:, 2]), tgt[:, 2])
        self.yaw_delay = torch.clamp(self.yaw_delay - dt, min=0.0)

        # own shaping: ramp, leash, fade, turn limit
        cmd = self.cmd_clean.clone()
        sx = self.acc_x * dt
        cmd[:, 0] += torch.maximum(torch.minimum(tgt[:, 0] - cmd[:, 0], sx), -sx)
        sy = C.RAMP_Y_ACC * dt
        cmd[:, 1] += torch.clamp(tgt[:, 1] - cmd[:, 1], min=-sy, max=sy)
        sw_ = self.acc_yaw * dt
        cmd[:, 2] += torch.maximum(torch.minimum(tgt[:, 2] - cmd[:, 2], sw_), -sw_)
        cmd = torch.where(self.jump.unsqueeze(1), tgt, cmd)
        vx = v_b[:, 0]
        fwd = self.leashed & (tgt[:, 0] > cmd[:, 0]) & (cmd[:, 0] > 0.0)
        rev = self.leashed & (tgt[:, 0] < cmd[:, 0]) & (cmd[:, 0] < 0.0)
        lead_f = torch.clamp(torch.minimum(cmd[:, 0], vx + C.LEASH_AHEAD), min=0.0)
        lead_r = torch.clamp(torch.maximum(cmd[:, 0], vx - C.LEASH_AHEAD), max=0.0)
        cmd[:, 0] = torch.where(fwd, lead_f, torch.where(rev, lead_r, cmd[:, 0]))
        vyb = self.vy_bound * sideways_fade(cmd[:, 0])
        cmd[:, 1] = torch.maximum(torch.minimum(cmd[:, 1], vyb), -vyb)

        # jitter offsets (every robot, every step)
        self.j_abs, self.j_rel = jitter_step(self.j_abs, self.j_rel)
        obs = apply_jitter(cmd, self.j_abs, self.j_rel)

        # deploy wrapper lanes: the stick (clean / jittered) through the exported CommandShaper
        if bool(self.wrapper.any()):
            sh = self.shaper
            sh.vx_max, sh.vx_min = float(cx), -min(float(cx), C.REVERSE_MAX)
            a_lat = lat_acc_budget(mu)
            rate = torch.maximum(w_b[:, 0].abs(), w_b[:, 1].abs())
            out_c, *st_c = sh.step(tgt, *self.w_clean, rate, a_lat)
            raw_obs = apply_jitter(tgt, self.j_abs, self.j_rel)
            out_o, *st_o = sh.step(raw_obs, *self.w_obs, rate, a_lat)
            w = self.wrapper
            for i in range(3):
                self.w_clean[i] = torch.where(w, st_c[i], self.w_clean[i])
                self.w_obs[i] = torch.where(w, st_o[i], self.w_obs[i])
            cmd = torch.where(w.unsqueeze(1), out_c, cmd)
            obs = torch.where(w.unsqueeze(1), out_o, obs)

        # turn limit (friction, CP 7.2) and the stage's yaw range on what the robot is told
        lim = torch.minimum(turn_rate_limit(cmd[:, 0], mu), torch.full_like(mu, yaw_r))
        cmd[:, 2] = torch.maximum(torch.minimum(cmd[:, 2], lim), -lim)
        lim_o = torch.minimum(turn_rate_limit(obs[:, 0], mu), torch.full_like(mu, yaw_r))
        obs[:, 2] = torch.maximum(torch.minimum(obs[:, 2], lim_o), -lim_o)

        self.cmd_clean = cmd
        self.vel_command_b[:] = obs
        self.vel_command_w[:] = obs
        self.settle_left = torch.clamp(self.settle_left - dt, min=0.0)

        # RR 0.2 (D16): the tracking target, with the 3 m/s^2 stop profile
        v_ref, stopping, below, v0, el, u, prof = stop_profile_step(
            cmd[:, :2], v_b[:, :2], self.stop_below, self.stop_v0, self.stop_elapsed, self.stop_u, dt)
        self.stop_below, self.stop_v0, self.stop_elapsed, self.stop_u = below, v0, el, u
        if not C.STOP_TRACKS_PROFILE:
            v_ref, stopping = cmd[:, :2].clone(), torch.zeros_like(stopping)
        self.v_ref_xy, self.stopping, self.stop_profile = v_ref, stopping, prof

        # RR 2.5 (D14): psi_ref latched at episode start and once |w_c| < 0.1 and |w_z| < 0.1; w* on straights
        psi = robot.heading_w
        turning = cmd[:, 2].abs() >= TURN_CMD_EPS
        start = env.episode_length_buf == 0
        latch = start | (~turning & ~self.psi_valid & (w_b[:, 2].abs() < LATCH_YAW_RATE))
        self.psi_ref = torch.where(latch, psi, self.psi_ref)
        self.psi_valid = (self.psi_valid | latch) & (~turning | start)
        w_star = corrective_yaw_target(psi, self.psi_ref, self.psi_valid)
        self.heading_err = torch.where(self.psi_valid, wrap_to_pi(psi - self.psi_ref), torch.zeros_like(psi))
        use_star = ~turning & bool(C.YAW_TARGET_CORRECTS_HEADING)
        self.wz_target = torch.where(use_star, w_star, cmd[:, 2])
        self._publish()

    def _publish(self) -> None:
        env = self._env
        put = xt_state.put
        put(env, "lane", self.lane)
        put(env, "lane_drawn", self.lane_drawn)
        put(env, "target", self.target)
        put(env, "cmd_clean", self.cmd_clean)
        put(env, "cmd_obs", self.vel_command_b)
        put(env, "v_ref_xy", self.v_ref_xy)
        put(env, "stopping", self.stopping)
        put(env, "stop_profile", self.stop_profile)
        put(env, "settled", self.settle_left <= 0.0)
        put(env, "standing", self.lane == LANE_STANDING)
        put(env, "wrapper", self.wrapper)
        put(env, "wz_target", self.wz_target)
        put(env, "heading_err", self.heading_err)
        put(env, "heading_ref_valid", self.psi_valid)
        put(env, "dash", self.dash)
        put(env, "full_stick", self.full_stick)
        put(env, "fast_turn", self.fast_turn)
        put(env, "jump", self.jump)
        put(env, "slippery", self.slippery)

    # --------------------------------------------------------------- metrics
    def _update_metrics(self) -> None:
        super()._update_metrics()
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self.cmd_clean[:, 0], self.cmd_clean[:, 1]
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * vx - s * vy) * dt
        self.metrics["expected_net_dy"] += (s * vx + c * vy) * dt


def obstacle_placement(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None = None,
                       command_name: str = "twist") -> tuple[torch.Tensor, torch.Tensor]:
    """(place_on_obstacle_tile, fast_obstacle_run) bool for ``env_ids`` (all when None): the first lane of each
    robot's coming episode is the obstacle lane (CP 7.1). Read it in the environment's reset event, which runs
    before the command reset."""
    term = env.command_manager.get_term(command_name)
    if env_ids is None:
        return term.place_obstacle.clone(), term.place_fast_obstacle.clone()
    return term.place_obstacle[env_ids], term.place_fast_obstacle[env_ids]


def command_clean(env: "ManagerBasedRlEnv", command_name: str = "twist") -> torch.Tensor:
    """[B,3] observation term: the shaped command before jitter (for the critic; the actor's ``command`` term is
    ``mdp.generated_commands``, which returns the jittered command)."""
    return env.command_manager.get_term(command_name).cmd_clean


@dataclass(kw_only=True)
class LaneTwistCommandCfg(XTerraVelocityCommandCfg):
    """Config of :class:`LaneTwistCommand`. Inherits the XTerra fields only so older env cfgs that set them keep
    constructing; the lane term ignores them (its shares, caps and ranges come from ``curriculum_cfg`` and the
    curriculum state)."""

    twofold: Any = None  # ignored (v2 compatibility)

    def build(self, env: "ManagerBasedRlEnv") -> LaneTwistCommand:
        return LaneTwistCommand(self, env)


def build_twist_command_cfg(entity_name: str = "robot") -> LaneTwistCommandCfg:
    """The ``twist`` command term for ``env_cfg`` (CP 7): a new target every segment (7 s), yaw RATE commands
    (no heading control, no world-frame envs), every episode from rest."""
    C = _C()
    cfg = LaneTwistCommandCfg(
        entity_name=entity_name,
        resampling_time_range=(C.SEGMENT_S, C.SEGMENT_S),
        heading_command=False,
        rel_heading_envs=0.0,
        rel_standing_envs=0.0,
        rel_world_envs=0.0,
        rel_forward_envs=0.0,
        init_velocity_prob=0.0,
        ranges=LaneTwistCommandCfg.Ranges(
            lin_vel_x=(-min(C.CAP_X_START, C.REVERSE_MAX), C.CAP_X_START),
            lin_vel_y=(-C.CAP_Y_START, C.CAP_Y_START),
            ang_vel_z=(-C.YAW_RANGE_S1, C.YAW_RANGE_S1),
        ),
        debug_vis=False,
    )
    return cfg


# v2 names (env_cfg / twofold_curriculum of the previous attempt import these). The v2 per-env gate accumulators
# (``term.gate``) are gone: the gates now read ``lane`` / ``target`` / ``settled`` from the blackboard.
GATE_KEYS = (
    "hi_err", "hi_tgt", "hi_cnt", "lo_err", "lo_cnt", "st_speed", "st_cnt", "y_err", "y_tgt", "y_cnt",
    "yaw_err", "yaw_tgt", "yaw_cnt", "ylo_err", "ylo_tgt", "ylo_cnt", "fyaw_err", "fyaw_tgt", "fyaw_cnt",
)
TwoFoldVelocityCommand = LaneTwistCommand
TwoFoldVelocityCommandCfg = LaneTwistCommandCfg
