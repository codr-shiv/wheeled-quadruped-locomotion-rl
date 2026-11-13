"""Two-fold sprint curriculum (after S-Cheetah, arXiv:2605.27909, Sec. III-B).

Fold 1 -- ``sprint_two_fold`` (curriculum term): adaptive command ENVELOPE.
    The forward cap and the yaw cap grow independently, each by a fixed step,
    when the fleet's pooled RELATIVE tracking error in that axis's high band is
    under its bar AND the true-termination (fall) rate is under its bar. A
    cooldown between promotions stops one lucky batch of resets from
    double-stepping. The tracking-kernel widths and the progress cap are kept
    tied to the forward cap (see phase1_highspeed_env_cfg: if they don't move
    with the cap, the kernel saturates and standing still wins).

Fold 2 -- ``RampedVelocityCommand`` (command term): ACCELERATION-LIMITED
    commands. Sampled commands are TARGETS; what the policy sees (and what
    every reward and metric scores against) is a ramp toward the target,
    limited by a per-env, per-resample acceleration drawn from a range. Every
    episode starts at 0 m/s (the dash starts from standing), and yaw is held
    at 0 for a random delay after each resample so the robot settles its
    forward speed before turning. Lateral/yaw targets shrink with forward
    speed: a 7 m/s dash wants heading correction, not tight turns.

Everything is vectorised over envs; no Python loops over envs, no syncs in the
per-step path.

DEPLOYMENT NOTE: the actor is trained on RAMPED commands. The joystick/dash
script must apply the same ramp (accel <= ``accel_range[1]``) or the policy
sees a step it has never seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm

from .commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# --------------------------------------------------------------------------
# Fold 2: acceleration-limited command
# --------------------------------------------------------------------------
class RampedVelocityCommand(XTerraVelocityCommand):
    cfg: "RampedVelocityCommandCfg"

    def __init__(self, cfg: "RampedVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        if cfg.init_velocity_prob:
            raise ValueError("RampedVelocityCommand: init_velocity_prob must be 0 "
                             "(episodes start from standing).")
        super().__init__(cfg, env)
        n, d = self.num_envs, self.device
        self.target_b = torch.zeros(n, 3, device=d)
        self.ramp_b = torch.zeros(n, 3, device=d)
        self.acc = torch.full((n,), cfg.accel_range[0], device=d)
        self.dec = torch.full((n,), cfg.decel_range[0], device=d)
        self.yaw_acc = torch.full((n,), cfg.yaw_accel_range[0], device=d)
        self.yaw_hold = torch.zeros(n, device=d)
        self.metrics["ramp_lag_x"] = torch.zeros(n, device=d)

    @staticmethod
    def _u(lo_hi: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
        lo, hi = lo_hi
        return lo + (hi - lo) * torch.rand_like(like)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)  # writes targets into vel_command_b
        if env_ids.numel() == 0:
            return
        cfg = self.cfg
        tgt = self.vel_command_b[env_ids]

        # Lateral / yaw targets shrink linearly with forward speed:
        # full at |vx| <= turn_full_speed, `turn_scale_at_top` at >= turn_min_speed.
        vx = tgt[:, 0].abs()
        a = ((vx - cfg.turn_full_speed) / (cfg.turn_min_speed - cfg.turn_full_speed)).clamp(0, 1)
        s = 1.0 - a * (1.0 - cfg.turn_scale_at_top)
        tgt[:, 1:] *= s.unsqueeze(1)
        self.target_b[env_ids] = tgt
        self.vel_command_w[env_ids] = tgt  # world-frame envs ramp toward this too

        # Heading-HOLD lane: of the heading-controlled envs, a share keep the
        # heading they have now (the dash case: drive straight, and turn back
        # whatever disturbance/bias rotated you). The parent samples a random
        # target heading, which only ever trains "turn to X".
        if self.cfg.hold_heading_frac > 0.0 and self.cfg.heading_command:
            hold = self.is_heading_env[env_ids] & (
                torch.rand(env_ids.numel(), device=self.device) < self.cfg.hold_heading_frac)
            hid = env_ids[hold]
            self.heading_target[hid] = self.robot.data.heading_w[hid]

        # Fresh episodes launch from standing; mid-episode resamples ramp from
        # wherever the command currently is. (command_counter is zeroed on
        # episode reset before this runs; episode_length_buf is zeroed AFTER.)
        fresh = self.command_counter[env_ids] == 0
        self.ramp_b[env_ids[fresh]] = 0.0

        f = tgt[:, 0]
        self.acc[env_ids] = self._u(cfg.accel_range, f)
        self.dec[env_ids] = self._u(cfg.decel_range, f)
        self.yaw_acc[env_ids] = self._u(cfg.yaw_accel_range, f)
        self.yaw_hold[env_ids] = self._u(cfg.yaw_delay_range, f)

        self.vel_command_b[env_ids] = self.ramp_b[env_ids]

    def _update_command(self) -> None:
        dt = self._env.step_dt
        # Let the parent apply heading / world-frame / standing logic to the
        # TARGET, then rate-limit toward it.
        self.vel_command_b.copy_(self.target_b)
        super()._update_command()
        desired = self.vel_command_b  # alias; overwritten at the end

        self.yaw_hold.sub_(dt)
        hold = self.yaw_hold > 0.0
        des_yaw = torch.where(hold, torch.zeros_like(desired[:, 2]), desired[:, 2])

        # xy: vector rate limit; accelerating uses `acc`, slowing uses `dec`.
        cur_xy = self.ramp_b[:, :2]
        d_xy = desired[:, :2] - cur_xy
        speeding = desired[:, :2].norm(dim=1) > cur_xy.norm(dim=1)
        lim = torch.where(speeding, self.acc, self.dec) * dt
        dist = d_xy.norm(dim=1).clamp_min(1e-6)
        cur_xy += d_xy * (lim / dist).clamp(max=1.0).unsqueeze(1)

        # yaw: scalar rate limit.
        ylim = self.yaw_acc * dt
        self.ramp_b[:, 2] += (des_yaw - self.ramp_b[:, 2]).clamp(-ylim, ylim)

        self.vel_command_b.copy_(self.ramp_b)

    def create_gui(self, *args, **kwargs) -> None:
        # The viser joystick's "Max" sliders have a 0.1 floor; play mode pins
        # y/yaw ranges to 0. Build the GUI with a >= 0.1 cap, then restore.
        r = self.cfg.ranges
        saved = (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z)
        fix = lambda lo_hi, m: (min(lo_hi[0], -m), max(lo_hi[1], m))  # noqa: E731
        r.lin_vel_x = fix(r.lin_vel_x, 0.1)
        r.lin_vel_y = fix(r.lin_vel_y, 0.5)
        r.ang_vel_z = fix(r.ang_vel_z, 1.0)
        try:
            super().create_gui(*args, **kwargs)
        finally:
            r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = saved

    def compute(self, dt: float) -> None:
        # Viewer joystick sets the TARGET, so play goes through the same ramp
        # the policy trained on (the parent would overwrite the ramped command).
        js = getattr(self, "_joystick_enabled", None)
        if js is not None and js.value:
            idx = self._joystick_get_env_idx()
            for i, s in enumerate(self._joystick_sliders):
                self.target_b[idx, i] = s.value
            self.is_standing_env[idx] = False
            self.yaw_hold[idx] = 0.0
        CommandTerm.compute(self, dt)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.metrics["ramp_lag_x"] += (self.target_b[:, 0] - self.ramp_b[:, 0]).abs() * (
            self._env.step_dt / self.cfg.resampling_time_range[1]
        )


@dataclass(kw_only=True)
class RampedVelocityCommandCfg(XTerraVelocityCommandCfg):
    accel_range: tuple[float, float] = (1.5, 4.0)
    """Forward/lateral acceleration limit [m/s^2], sampled per resample. Keep
    the top end physically reachable: ~33 kg loaded on 14 N.m wheels is
    ~1-2 m/s^2 near 3 m/s; legs add more."""
    decel_range: tuple[float, float] = (2.0, 5.0)
    """Braking limit [m/s^2]."""
    yaw_accel_range: tuple[float, float] = (2.0, 6.0)
    """Yaw-rate rate limit [rad/s^2]."""
    yaw_delay_range: tuple[float, float] = (0.5, 2.0)
    """Yaw command held at 0 for this long after each resample [s]."""
    hold_heading_frac: float = 0.0
    """Share of heading-controlled envs whose target heading is their CURRENT
    heading at resample (straight-line heading hold) instead of a random one."""
    turn_full_speed: float = 3.0
    turn_min_speed: float = 6.0
    turn_scale_at_top: float = 0.3
    """Lateral and yaw targets scale from 1 (|vx| <= turn_full_speed) down to
    this (|vx| >= turn_min_speed)."""

    def build(self, env: "ManagerBasedRlEnv") -> RampedVelocityCommand:
        return RampedVelocityCommand(self, env)


# --------------------------------------------------------------------------
# Fold 1: adaptive envelope
# --------------------------------------------------------------------------
_KERNEL_TERMS = {"track_lin_vel_x": 0.4, "track_avg_lin_vel_xy": 0.27}
"""reward term -> std_max per 1 m/s of forward cap (phase1-highspeed's ratio)."""


def _rel_err(m: dict[str, torch.Tensor], axis: str, ids: torch.Tensor):
    mag = m[f"band_{axis}_mag"][ids].sum()
    return m[f"band_{axis}_err"][ids].sum(), mag, m[f"band_{axis}_cnt"][ids].sum()


def sprint_two_fold(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    x_start: float = 1.0,
    x_max: float = 8.0,
    x_step: float = 0.25,
    yaw_start: float = 0.5,
    yaw_max: float = 1.5,
    yaw_step: float = 0.1,
    x_err_bar: float = 0.20,
    yaw_err_bar: float = 0.40,
    fall_bar: float = 0.05,
    ema: float = 0.02,
    min_band_steps: float = 2000.0,
    cooldown_steps: int = 2400,
    progress_term: str | None = "directional_progress",
    gate_terrain_max_level: int | None = None,
    gate_flat_type: int | None = None,
) -> dict[str, torch.Tensor]:
    """S-Cheetah's adaptive range curriculum, gated on falls as well.

    ``x_err_bar=0.20`` = "tracking >= 80%" and ``yaw_err_bar=0.40`` = ">= 60%",
    the paper's thresholds, expressed as pooled relative error
    sum|cmd-v| / sum|cmd| over the high band (top 25% of each cap). Reads the
    command's per-episode accumulators before the command manager zeroes them
    (curriculum runs first in ``_reset_idx``).

    FALL GATE vs TERRAIN: with ``gate_terrain_max_level`` set, the fall rate
    that gates SPEED is measured only on envs at terrain level <= that value or
    on the flat column (``gate_flat_type``). Otherwise the terrain curriculum
    raising roughness keeps the fleet fall rate up and the speed cap never
    moves (run sprint_resume_20261112: cap frozen at 1.75 m/s for ~1500 its
    while terrain level climbed 0.8 -> 5.0).
    """
    term = env.command_manager.get_term(command_name)
    st = getattr(term, "_sprint_state", None)
    # RESUME: XTerraOnPolicyRunner saves every env attribute named _xt_speed*
    # into the checkpoint and puts it back on a true resume. The live state
    # dict is published under that prefix; after a resume the env holds the
    # checkpoint's copy instead (a different object) -> adopt it and re-apply
    # the caps. Without this a resumed run restarts at x_start / yaw_start.
    saved = getattr(env, "_xt_speed_sprint", None)
    if st is None or saved is not st:
        if st is None:
            st = term._sprint_state = {
                "x": x_start, "yaw": yaw_start,
                "ex": 1.0, "ey": 1.0, "fall": 1.0,
                "last_x": -cooldown_steps, "last_yaw": -cooldown_steps,
            }
        if isinstance(saved, dict):
            st.update(saved)
        env._xt_speed_sprint = st
        _apply_caps(env, term, st, x_start, progress_term)
    _persist_terrain_levels(env)

    if env_ids is not None and len(env_ids) > 0:
        m = term.metrics
        ex, mx, cx = _rel_err(m, "x", env_ids)
        ey, my, cy = _rel_err(m, "yaw", env_ids)
        term_ids = env_ids
        if gate_terrain_max_level is not None and env.scene.terrain is not None:
            tr = env.scene.terrain
            sel = tr.terrain_levels[env_ids] <= gate_terrain_max_level
            if gate_flat_type is not None:
                sel |= tr.terrain_types[env_ids] == gate_flat_type
            term_ids = env_ids[sel]
        probe = getattr(term, "is_probe_env", None)
        if probe is not None and len(term_ids):
            term_ids = term_ids[~probe[term_ids]]  # practice lanes never gate
        has_gate = torch.tensor(float(len(term_ids) > 0), device=env_ids.device)
        fall = (env.termination_manager.terminated[term_ids].float().mean()
                if len(term_ids) else torch.zeros((), device=env_ids.device))
        # one host sync per reset batch (not per step)
        ex, mx, cx, ey, my, cy, fall, has_gate = torch.stack(
            [ex, mx, cx, ey, my, cy, fall, has_gate]).tolist()
        if cx > 0 and mx > 0:
            st["ex"] += ema * (ex / mx - st["ex"])
            st["cnt_x"] = st.get("cnt_x", 0.0) + cx
        if cy > 0 and my > 0:
            st["ey"] += ema * (ey / my - st["ey"])
            st["cnt_y"] = st.get("cnt_y", 0.0) + cy
        if has_gate:
            st["fall"] += ema * (fall - st["fall"])

        step = env.common_step_counter
        ok_fall = st["fall"] < fall_bar
        # One ramp at a time: hold the speed cap for a cooldown after a
        # robustness step (sprint_v3.payload_disturbance_ramp stamps this).
        robust_quiet = step - getattr(term, "_ramp_last_step", -10**9) >= cooldown_steps
        if (ok_fall and robust_quiet and st["ex"] < x_err_bar and st["x"] < x_max
                and st.get("cnt_x", 0.0) > min_band_steps
                and step - st["last_x"] >= cooldown_steps):
            st["x"] = min(st["x"] + x_step, x_max)
            st["last_x"], st["cnt_x"], st["ex"] = step, 0.0, 1.0  # re-certify at new cap
            _apply_caps(env, term, st, x_start, progress_term)
        if (ok_fall and st["ey"] < yaw_err_bar and st["yaw"] < yaw_max
                and st.get("cnt_y", 0.0) > min_band_steps
                and step - st["last_yaw"] >= cooldown_steps):
            st["yaw"] = min(st["yaw"] + yaw_step, yaw_max)
            st["last_yaw"], st["cnt_y"], st["ey"] = step, 0.0, 1.0
            _apply_caps(env, term, st, x_start, progress_term)

    f = lambda v: torch.tensor(float(v))  # noqa: E731
    return {
        "sprint_cap_x": f(st["x"]),
        "sprint_cap_yaw": f(st["yaw"]),
        "sprint_rel_err_x": f(st["ex"]),
        "sprint_rel_err_yaw": f(st["ey"]),
        "sprint_fall_rate": f(st["fall"]),
    }


def _persist_terrain_levels(env) -> None:
    """Publish the per-env terrain levels under the runner's persisted prefix
    and, after a resume, adopt the checkpoint's levels (otherwise every env
    restarts on level 0 and the terrain curriculum climbs again from scratch)."""
    tr = env.scene.terrain
    live = getattr(tr, "terrain_levels", None) if tr is not None else None
    if live is None or getattr(tr, "terrain_origins", None) is None:
        return
    saved = getattr(env, "_xt_speed_terrain_levels", None)
    if saved is not None and saved is not live and saved.shape == live.shape:
        live[:] = saved.to(live.device, live.dtype).clamp(0, tr.terrain_origins.shape[0] - 1)
        tr.env_origins[:] = tr.terrain_origins[live, tr.terrain_types]
    env._xt_speed_terrain_levels = live


def _apply_caps(env, term, st, x_start, progress_term) -> None:
    cap, yaw = st["x"], st["yaw"]
    rng = term.cfg.ranges
    rng.lin_vel_x = (-min(1.0, cap), cap)  # reverse stays slow; forward ramps
    rng.ang_vel_z = (-yaw, yaw)
    rm = env.reward_manager
    names = set(rm.active_terms)
    for name, per in _KERNEL_TERMS.items():
        if name in names:
            c = rm.get_term_cfg(name)
            c.params = {**c.params, "std_max": per * max(cap, 1.0)}
    if progress_term and progress_term in names:
        c = rm.get_term_cfg(progress_term)
        c.params = {**c.params, "max_progress_rate": cap}
