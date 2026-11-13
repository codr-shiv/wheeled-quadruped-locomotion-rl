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
* **Stairs column** (run 15): commands there stay low (forward -1 to 1.5 m/s,
  sideways and yaw +-0.5) and the column never feeds a gate.
* **Skate lane** only once the speed lock has opened (one ramp at a time).
* **Heading hold in the loop** (``DriftCfg``): while the driver commands no turn
  and a move, the yaw-rate command the policy sees gets the same PI correction the
  deployed wrapper (``rl/heading_hold.py``) adds, from an IMU-only heading
  estimate. ``self.cmd`` stays the DRIVER's command (rewards that integrate a
  reference heading read it through ``driver_command``); ``vel_command_b`` is what
  the policy sees.

The class also accumulates the Fold-1 gate statistics per env, against the
TARGET and only on SETTLED steps (after the time a 1.5 m/s^2 ramp would need,
plus a margin), so the acceleration transient does not count as tracking error
while an inability to reach the target still does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from xterra_loco.mjlab.rl.heading_hold import euler_yaw_rate, pi_step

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
        self._episode_start = b()
        self.gate = {k: z() for k in GATE_KEYS}
        self._pose_term = None
        # Heading hold state (psi: heading change since the hold engaged, rad).
        self.hh_psi = z()
        self.hh_integ = z()
        self.hh_corr = z()
        # True (simulator) counterpart of hh_psi, for rewards and logs only: the yaw at which the
        # hold last engaged, the heading error against it, and metres off that line.
        self.hh_active = b()
        self.hh_yaw0 = z()
        self.hh_true = z()
        self.hh_cross = z()
        self.hh_cross_vel = z()
        self._hh_fresh = torch.ones(n, dtype=torch.bool, device=d)
        self._stairs_col = self._terrain_column("stairs")

    def _terrain_column(self, name: str) -> int | None:
        terrain = getattr(self._env.scene, "terrain", None)
        gen = None if terrain is None else terrain.cfg.terrain_generator
        if gen is None or not getattr(gen, "curriculum", False) or name not in gen.sub_terrains:
            return None
        return list(gen.sub_terrains.keys()).index(name)

    def on_stairs(self, env_ids: torch.Tensor) -> torch.Tensor:
        terrain = getattr(self._env.scene, "terrain", None)
        if self._stairs_col is None or terrain is None or terrain.terrain_types is None:
            return torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        return terrain.terrain_types[env_ids] == self._stairs_col

    @property
    def driver_command(self) -> torch.Tensor:
        """The driver's command (no heading-hold correction). (N, 3)"""
        return self.cmd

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
        self.hh_psi[env_ids] = 0.0
        self.hh_integ[env_ids] = 0.0
        self.hh_corr[env_ids] = 0.0
        self.hh_true[env_ids] = 0.0
        self.hh_cross[env_ids] = 0.0
        self.hh_cross_vel[env_ids] = 0.0
        self._hh_fresh[env_ids] = True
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
        # Skate-practice lane: straight line above the rolling limit, leashed,
        # never certified (marked as probe so every gate skips it).
        unlocked = bool((getattr(self._env, "_xt_speed_twofold", None) or {}).get("speed_unlocked", False))
        skate_frac = tf.skate_frac if unlocked else 0.0
        skate = ~standing & ~dash & (torch.rand(n, device=dev) < skate_frac)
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
            mag = 0.3 + 0.7 * torch.rand(k, device=dev)
            t = torch.zeros(k, 3, device=dev)
            t[:, 0] = torch.where(lateral, 0.5 * torch.rand(k, device=dev), 2.0 * torch.rand(k, device=dev))
            # Stage 2: a share of the yaw targets turn on the spot (the official sweep does).
            spot = ~lateral & (torch.rand(k, device=dev) < float(getattr(tf, "turn_in_place_frac", 0.0)))
            t[:, 0] = torch.where(spot, torch.zeros(k, device=dev), t[:, 0])
            t[:, 1] = torch.where(lateral, sign * mag * cap_y, torch.zeros(k, device=dev))
            t[:, 2] = torch.where(lateral, torch.zeros(k, device=dev), sign * mag * cap_yaw)
            tgt[turn] = t
            ids = env_ids[turn]
            self.is_probe_env[ids] = False
            self.is_lowspeed_env[ids] = False
            self.is_atcap_env[ids] = False
        # Run 20: a human on a radio can move the stick instantly at any time. A share of
        # segments jump to their target with no ramp or leash, and a share of fast robots
        # get the stick released to zero.
        stepped = torch.zeros(n, dtype=torch.bool, device=dev)
        if tf.step_frac > 0.0 or tf.stop_frac > 0.0:
            moving = ~standing & ~dash & ~skate & ~start
            vx = self.robot.data.root_link_lin_vel_b[env_ids, 0]
            stop = moving & (vx > tf.stop_min_vx) & (torch.rand(n, device=dev) < tf.stop_frac)
            tgt[stop] = 0.0
            step = moving & ~stop & (torch.rand(n, device=dev) < tf.step_frac)
            stepped = stop | step
        # Stairs (run 15): low commands only; marked as probe so no gate counts them.
        stairs = self.on_stairs(env_ids)
        if stairs.any():
            lo, hi = tf.stairs_cmd_vx
            tgt[stairs, 0] = tgt[stairs, 0].clamp(min=lo, max=hi)
            tgt[stairs, 1] = tgt[stairs, 1].clamp(min=-tf.stairs_cmd_vy, max=tf.stairs_cmd_vy)
            tgt[stairs, 2] = tgt[stairs, 2].clamp(min=-tf.stairs_cmd_yaw, max=tf.stairs_cmd_yaw)
            ids = env_ids[stairs]
            self.is_probe_env[ids] = True
            self.is_atcap_env[ids] = False
            self.is_skate_env[ids] = False
        self.target[env_ids] = tgt
        self.is_dash[env_ids] = dash

        lo, hi = tf.accel_x_range
        self.accel_x[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        lo, hi = tf.accel_yaw_range
        self.accel_yaw[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        self.is_leashed[env_ids] = ((torch.rand(n, device=dev) < tf.leash_frac) & ~dash & ~stepped) | skate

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
        if stepped.any():
            self.cmd[env_ids[stepped]] = tgt[stepped]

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
        shown = cmd.clone()
        shown[:, 2] = cmd[:, 2] + self._heading_hold(cmd, dt)
        self.vel_command_b[:] = shown
        self.vel_command_w[:] = shown
        self.settle_left = (self.settle_left - dt).clamp(min=0.0)
        self._pin_pose_at_speed()

    def _heading_hold(self, cmd: torch.Tensor, dt: float) -> torch.Tensor:
        """IMU-only heading estimate, and the PI yaw-rate correction (0 unless ``heading_hold``).

        ``hh_psi`` (what the robot can know) is integrated when either the PI hold or the
        heading observation is on. ``hh_true`` / ``hh_cross`` are the simulator's heading
        error and sideways offset against the line the hold engaged on; rewards and logs
        read them, the actor never does.
        """
        dc = getattr(self.cfg, "drift", None)
        if dc is None or not (dc.heading_hold or getattr(dc, "heading_obs", False)):
            return self.hh_corr
        d = self.robot.data
        w = d.root_link_ang_vel_b
        noise = float(getattr(self.cfg, "gyro_noise", 0.0))
        if noise > 0.0:
            w = w + (2.0 * torch.rand_like(w) - 1.0) * noise
        rate = euler_yaw_rate(w, d.projected_gravity_b)
        active = (cmd[:, 2].abs() < dc.hh_deadband) & (torch.linalg.vector_norm(cmd[:, :2], dim=1) > dc.hh_min_speed)
        self.hh_psi, self.hh_integ, corr = pi_step(
            self.hh_psi, self.hh_integ, rate, active, dc.hh_kp, dc.hh_ki, dc.hh_limit, dt
        )
        self.hh_corr = corr if dc.heading_hold else torch.zeros_like(corr)

        yaw = d.heading_w
        engaged = active & ~self._hh_fresh
        self.hh_yaw0 = torch.where(engaged, self.hh_yaw0, yaw)
        # Heading-offset practice (gait_v2 stage 2): when the hold engages, a share of robots
        # is told it is already off its line by up to +-heading_offset_max. The estimate the
        # actor sees and the true line get the same offset, so the task is to turn back onto
        # the line. Without it the policy only ever saw errors of a few degrees (3 deg mean)
        # and spun round once a side payload pushed it past them at speed.
        frac = float(getattr(dc, "heading_offset_frac", 0.0))
        if frac > 0.0:
            rise = active & (~self.hh_active | self._hh_fresh)
            pick = rise & (torch.rand_like(self.hh_psi) < frac)
            off = (2.0 * torch.rand_like(self.hh_psi) - 1.0) * float(dc.heading_offset_max)
            off = torch.where(pick, off, torch.zeros_like(off))
            self.hh_psi = self.hh_psi + off
            self.hh_yaw0 = self.hh_yaw0 - off
        err = yaw - self.hh_yaw0
        self.hh_true = torch.atan2(torch.sin(err), torch.cos(err))
        # Sideways world velocity against the commanded direction on the held line.
        c, s = torch.cos(self.hh_yaw0), torch.sin(self.hh_yaw0)
        dx, dy = c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]
        nrm = torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)
        v = d.root_link_lin_vel_w
        self.hh_cross_vel = torch.where(active, (dx * v[:, 1] - dy * v[:, 0]) / nrm, torch.zeros_like(nrm))
        self.hh_cross = torch.where(engaged, self.hh_cross + self.hh_cross_vel * dt, torch.zeros_like(nrm))
        self.hh_active = active
        self._hh_fresh[:] = False
        return self.hh_corr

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
        y_band = settled & moving & (ty > max(0.75 * cap_y, 0.2)) & ((self.cmd[:, 1] - self.target[:, 1]).abs() < 1e-3)
        acc("y_err", y_band, (self.cmd[:, 1] - v[:, 1]).abs())
        acc("y_tgt", y_band, ty)
        acc("y_cnt", y_band, torch.ones_like(tx))

        # Yaw top band: delay over, command at its (capped) target.
        tw = self.cmd[:, 2].abs()
        yaw_settled = (self.yaw_delay <= 0.0) & ((self.cmd[:, 2] - self._capped_yaw_target()).abs() < 1e-3)
        yaw_band = settled & moving & yaw_settled & (tw > max(0.75 * cap_yaw, 0.3))
        # Stage 7: spot turns stay out of the gate (they are still trained). The gait_v2 policy turns
        # on the spot at 5-80 % of the command, so with them in the band the yaw cap never left 0.5.
        yaw_band = yaw_band & (self.cmd[:, 0].abs() >= float(getattr(tf, "yaw_gate_min_vx", 0.0)))
        acc("yaw_err", yaw_band, (self.cmd[:, 2] - w).abs())
        acc("yaw_tgt", yaw_band, tw)
        acc("yaw_cnt", yaw_band, torch.ones_like(tx))

    def _capped_yaw_target(self) -> torch.Tensor:
        cap = self._yaw_cap(self.cmd[:, 0])
        return torch.maximum(torch.minimum(self.target[:, 2], cap), -cap)


@dataclass(kw_only=True)
class TwoFoldVelocityCommandCfg(XTerraVelocityCommandCfg):
    twofold: Any = None
    """The ``CurriculumCfg`` (``config/dhav1w/gait_cfg.py``)."""
    drift: Any = None
    """The ``DriftCfg``; ``None`` disables the heading hold."""
    gyro_noise: float = 0.0
    """rad/s, uniform; matches the actor's gyro noise for the heading estimate."""

    def build(self, env: "ManagerBasedRlEnv") -> TwoFoldVelocityCommand:
        return TwoFoldVelocityCommand(self, env)
