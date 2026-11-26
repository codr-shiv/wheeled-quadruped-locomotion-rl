"""Fold 2 of the two-fold curriculum: the velocity command generator.

Built on :class:`.commands.XTerraVelocityCommand` (so xTerra's lanes and band
metrics keep working). Each resample draws a TARGET; the command the policy sees
then moves toward it:

* **Ramp** (S-Cheetah / Paper 4): at most ``a * dt`` per step, with ``a`` sampled
  per segment, so the policy meets many acceleration profiles.
* **Leash** (Paper 1's ACS): in ``leash_frac`` of segments the forward command
  may lead the robot's actual speed by at most ``leash_dv``. Paper 1's ablation
  showed open-loop ramps collapsing training near the speed limit; the leash
  keeps the command reachable, so the acceleration profile follows what the
  robot can actually do.
* **Dash lane**: at episode start, ``dash_frac`` of envs get a straight step to
  70-100% of the forward cap, unleashed. That is the hardware run: the robot
  starts standing and the driver pushes the stick forward.
* **Delayed yaw** (Paper 4): in ``delayed_yaw_frac`` of segments the yaw target
  starts 1-3 s late, so turning is practised once forward speed is established
  ("yaw comfortably at high speed" is judged).
* **Speed-dependent caps**: ``|w| <= max(floor, a_lat / |vx|)`` (rollover with a
  +14 cm payload binds before friction) and lateral commands fade with speed
  (lateral is judged at low speed; at speed it needs stepping).
* Heading-controlled envs are disabled: the radio commands a yaw RATE.

The class also accumulates the Fold-1 gate statistics per env, against the
TARGET and only on SETTLED steps (after the time a 1.5 m/s^2 ramp would need,
plus a margin), so the acceleration transient does not count as tracking error
while an inability to reach the target still does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

# Per-env gate accumulators, zeroed at every reset (after the curriculum term,
# which runs first in ``_reset_idx``, has read them).
GATE_KEYS = (
    "hi_err", "hi_tgt", "hi_cnt",          # forward top band
    "lo_err", "lo_cnt",                    # slow band 0.15-0.5 m/s
    "st_speed", "st_cnt",                  # standing
    "y_err", "y_tgt", "y_cnt",             # lateral top band
    "yaw_err", "yaw_tgt", "yaw_cnt",       # yaw top band
    "ylo_err", "ylo_tgt", "ylo_cnt",       # small turns 0.15-0.6 rad/s (2026-11-25)
    "fyaw_err", "fyaw_tgt", "fyaw_cnt",    # turns above 3.5 m/s (chart only, 2026-11-25)
)


class TwoFoldVelocityCommand(XTerraVelocityCommand):
    cfg: "TwoFoldVelocityCommandCfg"

    def __init__(self, cfg: "TwoFoldVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, d = self.num_envs, self.device
        z = lambda: torch.zeros(n, device=d)  # noqa: E731
        b = lambda: torch.zeros(n, dtype=torch.bool, device=d)  # noqa: E731
        self.target = torch.zeros(n, 3, device=d)
        self.cmd = torch.zeros(n, 3, device=d)
        self.accel_x = z()
        self.accel_yaw = z()
        self.yaw_delay = z()
        self.settle_left = z()
        self.is_leashed = b()
        self.is_dash = b()
        self.is_skate_env = b()
        self.is_fullstick_env = b()
        self._episode_start = b()
        self.gate = {k: z() for k in GATE_KEYS}
        self._pose_term = None

    # ------------------------------------------------------------------ caps
    @property
    def tf(self):
        return self.cfg.twofold

    def _caps(self) -> tuple[float, float, float]:
        r = self.cfg.ranges
        return float(r.lin_vel_x[1]), float(r.lin_vel_y[1]), float(r.ang_vel_z[1])

    def _yaw_cap(self, vx: torch.Tensor) -> torch.Tensor:
        _, _, cap_yaw = self._caps()
        speed_cap = self.tf.yaw_lat_accel / vx.abs().clamp(min=1e-3)
        return torch.clamp(speed_cap, min=self.tf.yaw_cap_floor, max=cap_yaw)

    def _vy_scale(self, vx: torch.Tensor) -> torch.Tensor:
        t = (vx.abs() - self.tf.vy_full_below) / self.tf.vy_fade_width
        return torch.clamp(1.0 - t, min=self.tf.vy_min_scale, max=1.0)

    # ----------------------------------------------------------------- reset
    def reset(self, env_ids):
        self._episode_start[env_ids] = True
        extras = super().reset(env_ids)  # zeroes metrics, then resamples
        self._episode_start[env_ids] = False
        for v in self.gate.values():
            v[env_ids] = 0.0
        return extras

    # -------------------------------------------------------------- resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)  # xTerra lanes write vel_command_b
        if env_ids.numel() == 0:
            return
        tf, dev = self.tf, self.device
        n = env_ids.numel()
        cap_x, _, _ = self._caps()

        tgt = self.vel_command_b[env_ids].clone()
        standing = self.is_standing_env[env_ids]
        tgt[standing] = 0.0

        start = self._episode_start[env_ids]
        dash = start & ~standing & (torch.rand(n, device=dev) < tf.dash_frac)
        if dash.any():
            k = int(dash.sum())
            lo, hi = tf.dash_target_frac
            tgt[dash, 0] = cap_x * (lo + (hi - lo) * torch.rand(k, device=dev))
            tgt[dash, 1:] = 0.0
            # These envs are now straight-line runs: not probe/low-speed/at-cap.
            ids = env_ids[dash]
            self.is_probe_env[ids] = False
            self.is_lowspeed_env[ids] = False
            self.is_atcap_env[ids] = False
        # Full-stick lane (Skate10): the stick at its stop from standing, a
        # straight step to fullstick_vx (default x_limit) whatever the cap is,
        # unleashed and never certified. Trains "the command is beyond me: go
        # as fast as I safely can", which is what an evaluator commanding a
        # very high speed from rest asks for.
        fullstick = torch.zeros(n, dtype=torch.bool, device=dev)
        if getattr(tf, "fullstick_frac", 0.0) > 0.0:
            fullstick = start & ~standing & ~dash & (torch.rand(n, device=dev) < tf.fullstick_frac)
        self.is_fullstick_env[env_ids] = fullstick
        if fullstick.any():
            vfs = tf.fullstick_vx if getattr(tf, "fullstick_vx", None) else tf.x_limit
            if getattr(tf, "fullstick_margin", None) is not None:
                vfs = min(tf.x_limit, cap_x + tf.fullstick_margin)
            tgt[fullstick, 0] = float(vfs)
            tgt[fullstick, 1:] = 0.0
            ids = env_ids[fullstick]
            self.is_probe_env[ids] = True
            self.probe_axis[ids] = 0
            self.is_lowspeed_env[ids] = False
            self.is_atcap_env[ids] = False
        dash = dash | fullstick  # a step command from rest, unleashed, no other lane
        # Skate-practice lane: straight line above the rolling limit, leashed,
        # never certified (marked as probe so every gate skips it).
        skate = ~standing & ~dash & (torch.rand(n, device=dev) < tf.skate_frac)
        self.is_skate_env[env_ids] = skate
        if skate.any():
            k = int(skate.sum())
            lo, hi = tf.skate_vx_range
            tgt[skate, 0] = lo + (hi - lo) * torch.rand(k, device=dev)
            tgt[skate, 1:] = 0.0
            ids = env_ids[skate]
            self.is_probe_env[ids] = True
            self.probe_axis[ids] = 0
            self.is_lowspeed_env[ids] = False
            self.is_atcap_env[ids] = False
        # Turn lane: pure lateral (slow forward, +-y) or pure yaw (0-2 m/s
        # forward, +-wz) targets at 30-100 % of the current y / yaw cap. These
        # are certified (they feed the y / yaw gates), unlike skate envs.
        turn = ~standing & ~dash & ~skate & (torch.rand(n, device=dev) < tf.turn_frac)
        if turn.any():
            k = int(turn.sum())
            _, cap_y, cap_yaw = self._caps()
            lateral = torch.rand(k, device=dev) < 0.5
            sign = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
            mag = 0.1 + 0.9 * torch.rand(k, device=dev)  # 0.3 -> 0.1: keep small turns in the lane
            t = torch.zeros(k, 3, device=dev)
            t[:, 0] = torch.where(lateral, 0.5 * torch.rand(k, device=dev), 2.0 * torch.rand(k, device=dev))
            t[:, 1] = torch.where(lateral, sign * mag * cap_y, torch.zeros(k, device=dev))
            t[:, 2] = torch.where(lateral, torch.zeros(k, device=dev), sign * mag * cap_yaw)
            tgt[turn] = t
            ids = env_ids[turn]
            self.is_probe_env[ids] = False
            self.is_lowspeed_env[ids] = False
            self.is_atcap_env[ids] = False
        # Turn-at-speed lane (user 2026-11-26): MuJoCo 5 m/s + 0.5 rad/s turned at 0.44-0.58 of the command in every
        # check since 3,600, and the dash / skate turns above scaled with cap_yaw, held at 0.3 rad/s. Mid-episode too.
        speed_turn = torch.zeros(n, dtype=torch.bool, device=dev)
        st_frac = float(getattr(tf, "speed_turn_frac", 0.0))
        if st_frac > 0.0 and cap_x > 1.0:
            speed_turn = ~standing & ~dash & ~skate & ~turn & (torch.rand(n, device=dev) < st_frac)
            if speed_turn.any():
                k = int(speed_turn.sum())
                v_lo = min(3.0, cap_x)
                wlo, whi = tf.speed_turn_wz
                sgn = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
                t = torch.zeros(k, 3, device=dev)
                t[:, 0] = v_lo + (cap_x - v_lo) * torch.rand(k, device=dev)
                t[:, 2] = sgn * (wlo + (whi - wlo) * torch.rand(k, device=dev))
                tgt[speed_turn] = t
                ids = env_ids[speed_turn]
                self.is_probe_env[ids] = True
                self.probe_axis[ids] = 0
                self.is_lowspeed_env[ids] = False
                self.is_atcap_env[ids] = False
        # Turns at speed (2026-11-25): the dash, full-stick and skate lanes were straight-only, so above 3.4 m/s the
        # policy only ever saw yaw 0 and stopped answering turns there (MuJoCo 5 m/s + 0.5 rad/s: 0.95 -> 0.27).
        # A share of them now carries a yaw target of 30-100 % of the yaw cap; the speed-dependent yaw cap
        # (3 m/s^2 / vx) still limits what is shown, and the delayed-yaw rule makes some turns start mid-run.
        fast_lane = dash | skate
        ft = fast_lane & (torch.rand(n, device=dev) < float(getattr(tf, "fast_turn_frac", 0.4)))
        if ft.any():
            k = int(ft.sum())
            _, _, cap_yaw_now = self._caps()
            sgn = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
            tgt[ft, 2] = sgn * (0.3 + 0.7 * torch.rand(k, device=dev)) * cap_yaw_now
        # Kerb tiles (user 2026-11-25, 7,600): forward targets capped at kerb_vx_max. Fast runs into 10 cm kerbs fail
        # and demote the row, so the kerb level sat at ~7.8 cm for 3,000 its; the deploy check is 2 m/s over 10 cm.
        kv = getattr(tf, "kerb_vx_max", None)
        terr = getattr(self._env.scene, "terrain", None)
        if kv is not None and terr is not None and getattr(terr, "terrain_types", None) is not None:
            names = list(terr.cfg.terrain_generator.sub_terrains.keys())
            if "kerbs" in names:
                on_k = terr.terrain_types[env_ids] == names.index("kerbs")
                tgt[:, 0] = torch.where(on_k, tgt[:, 0].clamp(max=float(kv)), tgt[:, 0])
        self.target[env_ids] = tgt
        self.is_dash[env_ids] = dash

        lo, hi = tf.accel_x_range
        self.accel_x[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        lo, hi = tf.accel_yaw_range
        self.accel_yaw[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        self.is_leashed[env_ids] = ((torch.rand(n, device=dev) < tf.leash_frac) & ~dash) | skate | speed_turn

        lo, hi = tf.yaw_delay_s
        delayed = (torch.rand(n, device=dev) < tf.delayed_yaw_frac) & (tgt[:, 2] != 0.0)
        self.yaw_delay[env_ids] = torch.where(
            delayed, lo + (hi - lo) * torch.rand(n, device=dev), torch.zeros(n, device=dev)
        )

        # The command starts where it was (continuity), or at rest on a new episode.
        cur = self.cmd[env_ids]
        cur[start] = 0.0
        self.cmd[env_ids] = cur
        if dash.any():
            self.cmd[env_ids[dash]] = tgt[dash]  # a step: the stick pushed fully

        dvx = (tgt[:, 0] - cur[:, 0]).abs()
        self.settle_left[env_ids] = dvx / tf.settle_accel + tf.settle_margin_s

        self.vel_command_b[env_ids] = self.cmd[env_ids]
        self.vel_command_w[env_ids] = self.cmd[env_ids]

    # ---------------------------------------------------------------- update
    def _update_command(self) -> None:
        # Parent: heading envs (disabled), world envs (disabled), standing zero.
        super()._update_command()
        tf, dt = self.tf, self._env.step_dt

        tgt = self.target.clone()
        tgt[:, 2] = torch.where(self.yaw_delay > 0.0, torch.zeros_like(tgt[:, 2]), tgt[:, 2])
        self.yaw_delay = (self.yaw_delay - dt).clamp(min=0.0)

        cmd = self.cmd
        step_x = self.accel_x * dt
        cmd[:, 0] += torch.clamp(tgt[:, 0] - cmd[:, 0], min=-step_x, max=step_x)
        step_y = tf.accel_y * dt
        cmd[:, 1] += torch.clamp(tgt[:, 1] - cmd[:, 1], min=-step_y, max=step_y)
        step_w = self.accel_yaw * dt
        cmd[:, 2] += torch.clamp(tgt[:, 2] - cmd[:, 2], min=-step_w, max=step_w)

        # Leash (ACS): while ACCELERATING away from zero (forward or reverse),
        # the command may lead the actual speed by at most leash_dv. Braking is
        # a plain ramp: braking has more torque (Paper 2's regen region), and a
        # stop command should be obeyed promptly. The ramp above already keeps
        # the command from passing its target; the leash only holds it back,
        # and never flips its sign.
        vx = self.robot.data.root_link_lin_vel_b[:, 0]
        fwd = self.is_leashed & (tgt[:, 0] > cmd[:, 0]) & (cmd[:, 0] > 0.0)
        rev = self.is_leashed & (tgt[:, 0] < cmd[:, 0]) & (cmd[:, 0] < 0.0)
        lead_fwd = torch.clamp(torch.minimum(cmd[:, 0], vx + tf.leash_dv), min=0.0)
        lead_rev = torch.clamp(torch.maximum(cmd[:, 0], vx - tf.leash_dv), max=0.0)
        cmd[:, 0] = torch.where(fwd, lead_fwd, torch.where(rev, lead_rev, cmd[:, 0]))

        # Speed-dependent caps on the command the policy sees.
        yaw_cap = self._yaw_cap(cmd[:, 0])
        cmd[:, 2] = torch.maximum(torch.minimum(cmd[:, 2], yaw_cap), -yaw_cap)
        vy_cap = self._caps()[1] * self._vy_scale(cmd[:, 0])
        cmd[:, 1] = torch.maximum(torch.minimum(cmd[:, 1], vy_cap), -vy_cap)

        self.cmd = cmd
        self.vel_command_b[:] = cmd
        self.vel_command_w[:] = cmd
        self.settle_left = (self.settle_left - dt).clamp(min=0.0)
        self._pin_pose_at_speed()

    def _pin_pose_at_speed(self) -> None:
        thr = self.tf.pin_pose_above_vx
        if thr is None:
            return
        if self._pose_term is None:
            try:
                self._pose_term = self._env.command_manager.get_term("base_pose")
            except Exception:  # noqa: BLE001
                self._pose_term = False
        if not self._pose_term:
            return
        fast = (self.cmd[:, 0].abs() > thr) | (self.target[:, 0].abs() > thr)
        if fast.any():
            self._pose_term.pose_command_b[fast] = 0.0

    # --------------------------------------------------------------- metrics
    def _update_metrics(self) -> None:
        super()._update_metrics()
        tf = self.tf
        cap_x, cap_y, cap_yaw = self._caps()
        v = self.robot.data.root_link_lin_vel_b
        w = self.robot.data.root_link_ang_vel_b[:, 2]
        settled = (self.settle_left <= 0.0) & ~self.is_probe_env
        moving = ~self.is_standing_env
        g = self.gate
        zero = torch.zeros(self.num_envs, device=self.device)

        def acc(key, sel, val):
            g[key] += torch.where(sel, torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0), zero)

        # Forward top band, judged against the target (unreachable targets fail).
        tx = self.target[:, 0]
        thr_x = min(max(0.75 * cap_x, 0.5), 0.9 * cap_x)
        hi = settled & moving & (tx > thr_x)
        acc("hi_err", hi, (tx - v[:, 0]).abs())
        acc("hi_tgt", hi, tx)
        acc("hi_cnt", hi, torch.ones_like(tx))

        # Slow band: overspeed watch (mini-task 8.1).
        txy = torch.norm(self.target[:, :2], dim=1)
        lo_band = settled & moving & (txy >= tf.lo_band[0]) & (txy <= tf.lo_band[1])
        acc("lo_err", lo_band, torch.norm(self.target[:, :2] - v[:, :2], dim=1))
        acc("lo_cnt", lo_band, torch.ones_like(tx))

        # Standing (mini-task 8.2), once the command has ramped to zero.
        st = self.is_standing_env & (self.cmd.abs().sum(dim=1) < 1e-3)
        acc("st_speed", st, torch.norm(v[:, :2], dim=1))
        acc("st_cnt", st, torch.ones_like(tx))

        # Lateral top band, against the command actually shown (it is capped).
        ty = self.cmd[:, 1].abs()
        # threshold never above 0.9 x the cap (2026-11-25: the fixed 0.2 floor equalled the 0.2 start cap, so no
        # sample ever counted and cap_y never grew)
        thr_y = min(max(0.75 * cap_y, 0.2), 0.9 * cap_y)
        y_band = settled & moving & (ty > thr_y) & ((self.cmd[:, 1] - self.target[:, 1]).abs() < 1e-3)
        # 2026-11-25: judged on a 0.5 s average of v_y (as the yaw gate): the stepping swings v_y, which alone kept
        # the error at ~0.15 m/s and cap_y at 0.3 for the whole run.
        dt_y = float(getattr(self._env, "step_dt", 0.02))
        vy_ema = getattr(self, "_vy_ema", None)
        if vy_ema is None or vy_ema.shape != v[:, 1].shape:
            vy_ema = v[:, 1].clone()
        ky = min(dt_y / 0.5, 1.0)
        self._vy_ema = torch.where(self._env.episode_length_buf <= 1, v[:, 1], (1 - ky) * vy_ema + ky * v[:, 1])
        acc("y_err", y_band, (self.cmd[:, 1] - self._vy_ema).abs())
        acc("y_tgt", y_band, ty)
        acc("y_cnt", y_band, torch.ones_like(tx))

        # Yaw top band: delay over, command at its (capped) target.
        tw = self.cmd[:, 2].abs()
        yaw_settled = (self.yaw_delay <= 0.0) & ((self.cmd[:, 2] - self._capped_yaw_target()).abs() < 1e-3)
        thr_yaw = min(max(0.75 * cap_yaw, 0.3), 0.9 * cap_yaw)  # same fix: the 0.3 floor equalled the 0.3 start cap
        yaw_band = settled & moving & yaw_settled & (tw > thr_yaw)
        # 2026-11-25: judge the turn on a 0.5 s average of the yaw rate. The stepping gait at speed wobbles the yaw
        # rate by +-0.15 rad/s, which alone kept the error above the gate, so the yaw cap stayed at 0.3 for 3,000 its.
        dt = float(getattr(self._env, "step_dt", 0.02))
        ema = getattr(self, "_w_ema", None)
        fresh = self._env.episode_length_buf <= 1
        if ema is None or ema.shape != w.shape:
            ema = w.clone()
        k = min(dt / 0.5, 1.0)
        self._w_ema = torch.where(fresh, w, (1 - k) * ema + k * w)
        acc("yaw_err", yaw_band, (self.cmd[:, 2] - self._w_ema).abs())
        # Small turns (2026-11-25): after the cap ran 0.3 -> 1.3 rad/s in 400 its the policy stopped answering
        # 0.5 rad/s (MuJoCo spot ratio 1.0 -> 0.03). The gate now also needs these tracked.
        # below 2 m/s only (6,500): fast turns have their own fyaw band and are still being learned
        ylo = settled & moving & (self.yaw_delay <= 0.0) & (tw >= 0.15) & (tw <= 0.6) & (self.cmd[:, 0].abs() <= 2.0)
        acc("ylo_err", ylo, (self.cmd[:, 2] - self._w_ema).abs())
        acc("ylo_tgt", ylo, tw)
        acc("ylo_cnt", ylo, torch.ones_like(tx))
        # Turns at speed (chart only): above 3.5 m/s, |yaw command| >= 0.15 rad/s, delay over.
        fyaw = moving & ~self.is_standing_env & (v[:, 0] > 3.5) & (self.yaw_delay <= 0.0) & (tw >= 0.15)
        acc("fyaw_err", fyaw, (self.cmd[:, 2] - self._w_ema).abs())
        acc("fyaw_tgt", fyaw, tw)
        acc("fyaw_cnt", fyaw, torch.ones_like(tx))
        acc("yaw_tgt", yaw_band, tw)
        acc("yaw_cnt", yaw_band, torch.ones_like(tx))

    def _capped_yaw_target(self) -> torch.Tensor:
        cap = self._yaw_cap(self.cmd[:, 0])
        return torch.maximum(torch.minimum(self.target[:, 2], cap), -cap)


@dataclass(kw_only=True)
class TwoFoldVelocityCommandCfg(XTerraVelocityCommandCfg):
    twofold: Any = None
    """The ``TwoFoldCurriculumCfg`` (``config/dhav1w/twofold_curriculum_cfg.py``)."""

    def build(self, env: "ManagerBasedRlEnv") -> TwoFoldVelocityCommand:
        return TwoFoldVelocityCommand(self, env)
