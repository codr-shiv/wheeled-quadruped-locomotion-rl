"""Heading hold around a trained actor, for straight running without a heading sensor.

The actor sees only 6 frames (0.12 s) of gyro, gravity and joint data, so it can
hold its yaw RATE near the command but cannot see its HEADING. A small yaw-rate
bias (about 0.04 rad/s with a 10 kg payload at 7 m/s) then adds up to 45-55 deg
off course after 18 s. The trained reward tolerates such a bias (yaw kernel
0.3-0.8 rad/s), so training alone did not remove it.

``HeadingHold`` keeps the trained network unchanged and closes a heading loop
around it, the way legged_gym turns a heading target into a yaw-rate command
(Rudin et al., arXiv 2109.11978):

1. Heading rate from the actor's own newest gyro and gravity frame, with the
   exact ZYX Euler relation  psi_dot = (q sin(phi) + r cos(phi)) / cos(theta).
   The plain body-z gyro, or gyro . up, is biased by 10+ deg over a 100 m run
   while the body pitches during bounding.
2. While the operator commands no turn (|wz| < ``wz_deadband``) and the robot is
   commanded to move (|v_xy| > ``min_speed``), integrate psi and add a PI
   correction, clipped to +-``limit`` rad/s, to the yaw-rate command the actor
   sees (all 6 command frames, as a rolling history).
3. Any commanded turn, or a stop, resets the reference: the driver keeps full
   control and the robot holds whatever heading it is left on.
4. A freshly back-filled history (all 6 frames identical, as at every episode
   start) resets the state, so each rollout starts clean. ``reset()`` does too.

Input and output are unchanged: (B, 360) term-major, oldest first -> (B, 16).
Only IMU data the actor already receives is used.
"""

from __future__ import annotations

import torch
from torch import nn


def euler_yaw_rate(w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Heading rate psi_dot = (q sin(phi) + r cos(phi)) / cos(theta), from IMU data only.

    ``w``: body angular velocity in rad/s (B, 3). ``g``: projected gravity in the body
    frame (B, 3), any scale. With ZYX Euler angles, g_b = (sin th, -sin ph cos th,
    -cos ph cos th), so -g_y / cos th = sin ph and -g_z / cos th = cos ph.
    """
    g = g / torch.linalg.vector_norm(g, dim=1, keepdim=True).clamp_min(1e-6)
    sth = g[:, 0].clamp(-0.99, 0.99)
    cth = torch.sqrt(1.0 - sth * sth)
    return (w[:, 1] * (-g[:, 1] / cth) + w[:, 2] * (-g[:, 2] / cth)) / cth


def pi_step(
    psi: torch.Tensor,
    integ: torch.Tensor,
    rate: torch.Tensor,
    active: torch.Tensor,
    kp: float,
    ki: float,
    limit: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One heading-hold step: ``(psi, integ, correction)``. Inactive envs reset to 0.

    Shared by the deployed wrapper and the training command (``twofold_commands``), so
    the policy trains on exactly the correction it gets at deploy time.
    """
    zero = torch.zeros_like(psi)
    psi = torch.where(active, psi + rate * dt, zero)
    integ = torch.where(active, (integ + psi * dt).clamp(-1.0, 1.0), zero)
    corr = torch.where(active, (-kp * psi - ki * integ).clamp(-limit, limit), zero)
    return psi, integ, corr


class HeadingHold(nn.Module):
    def __init__(
        self,
        actor: nn.Module,
        kp: float = 2.0,
        ki: float = 0.5,
        limit: float = 0.3,
        dt: float = 0.02,
        wz_deadband: float = 0.1,
        min_speed: float = 0.3,
        ang_vel_scale: float = 0.25,
        frames: int = 6,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.kp, self.ki, self.limit, self.dt = float(kp), float(ki), float(limit), float(dt)
        self.wz_deadband, self.min_speed = float(wz_deadband), float(min_speed)
        self.ang_vel_scale = float(ang_vel_scale)
        self.frames = int(frames)
        self.psi = torch.zeros(0)
        self.integ = torch.zeros(0)
        self.wz_hist = torch.zeros(0, self.frames)

    @torch.jit.export
    def reset(self) -> None:
        self.psi = torch.zeros(0)
        self.integ = torch.zeros(0)
        self.wz_hist = torch.zeros(0, self.frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f = x.shape[0], self.frames
        cmd = x[:, 0:3 * f].reshape(b, f, 3)
        gyro = x[:, 3 * f:6 * f].reshape(b, f, 3)
        grav = x[:, 6 * f:9 * f].reshape(b, f, 3)
        wz = cmd[:, -1, 2]

        fresh = ((cmd == cmd[:, -1:]).all(dim=2).all(dim=1)
                 & (gyro == gyro[:, -1:]).all(dim=2).all(dim=1)
                 & (grav == grav[:, -1:]).all(dim=2).all(dim=1))
        if self.psi.shape[0] != b or self.psi.device != x.device:
            self.psi = torch.zeros(b, device=x.device, dtype=x.dtype)
            self.integ = torch.zeros(b, device=x.device, dtype=x.dtype)
            self.wz_hist = wz.unsqueeze(1).repeat(1, f)
            fresh = torch.ones(b, dtype=torch.bool, device=x.device)
        zero = torch.zeros_like(self.psi)
        self.psi = torch.where(fresh, zero, self.psi)
        self.integ = torch.where(fresh, zero, self.integ)
        self.wz_hist = torch.where(fresh.unsqueeze(1), wz.unsqueeze(1).repeat(1, f), self.wz_hist)

        rate = euler_yaw_rate(gyro[:, -1] / self.ang_vel_scale, grav[:, -1])
        active = (wz.abs() < self.wz_deadband) & (torch.linalg.vector_norm(cmd[:, -1, :2], dim=1) > self.min_speed)
        self.psi, self.integ, corr = pi_step(
            self.psi, self.integ, rate, active, self.kp, self.ki, self.limit, self.dt
        )

        self.wz_hist = torch.cat((self.wz_hist[:, 1:], (wz + corr).unsqueeze(1)), dim=1)
        y = x.clone()
        y[:, 2:3 * f:3] = self.wz_hist
        return self.actor(y)


class HeadingObs(nn.Module):
    """Deploy-side counterpart of the heading observation the gait_v2 actor trains with.

    The actor is the stock 360 -> 16 MLP. In training the four wheel-angle slots of its
    joint-position term (literal zeros in the deploy contract) carry the IMU-only heading
    error ``scale * clamp(psi, +-max_rad)``, ``+`` on the left wheels (FL, RL) and ``-`` on
    the right (FR, RR); see ``mdp/observations.joint_pos_rel_heading_in_wheel_slots``. This
    wrapper takes the unchanged (B, 360) observation, keeps the same heading estimate as the
    training command term (``euler_yaw_rate`` + ``pi_step`` on the newest gyro and gravity
    frame; reset on a commanded turn, a stop, or a back-filled history) and writes its last
    6 values into those slots before calling the actor. Nothing else is changed.

    Unlike ``HeadingHold`` the command is not touched: the network steers by itself from
    the heading error it sees.
    """

    def __init__(
        self,
        actor: nn.Module,
        scale: float = 5.0,
        max_rad: float = 0.6,
        dt: float = 0.02,
        wz_deadband: float = 0.1,
        min_speed: float = 0.3,
        ang_vel_scale: float = 0.25,
        frames: int = 6,
        joints: int = 16,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.scale, self.max_rad, self.dt = float(scale), float(max_rad), float(dt)
        self.wz_deadband, self.min_speed = float(wz_deadband), float(min_speed)
        self.ang_vel_scale = float(ang_vel_scale)
        self.frames, self.joints = int(frames), int(joints)
        self.psi = torch.zeros(0)
        self.hist = torch.zeros(0, self.frames)

    @torch.jit.export
    def reset(self) -> None:
        self.psi = torch.zeros(0)
        self.hist = torch.zeros(0, self.frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f = x.shape[0], self.frames
        cmd = x[:, 0:3 * f].reshape(b, f, 3)
        gyro = x[:, 3 * f:6 * f].reshape(b, f, 3)
        grav = x[:, 6 * f:9 * f].reshape(b, f, 3)

        fresh = ((cmd == cmd[:, -1:]).all(dim=2).all(dim=1)
                 & (gyro == gyro[:, -1:]).all(dim=2).all(dim=1)
                 & (grav == grav[:, -1:]).all(dim=2).all(dim=1))
        if self.psi.shape[0] != b or self.psi.device != x.device:
            self.psi = torch.zeros(b, device=x.device, dtype=x.dtype)
            self.hist = torch.zeros(b, f, device=x.device, dtype=x.dtype)
            fresh = torch.ones(b, dtype=torch.bool, device=x.device)
        zero = torch.zeros_like(self.psi)
        self.psi = torch.where(fresh, zero, self.psi)

        rate = euler_yaw_rate(gyro[:, -1] / self.ang_vel_scale, grav[:, -1])
        active = (cmd[:, -1, 2].abs() < self.wz_deadband) & (torch.linalg.vector_norm(cmd[:, -1, :2], dim=1) > self.min_speed)
        self.psi, _, _ = pi_step(self.psi, zero, rate, active, 0.0, 0.0, 1.0, self.dt)
        val = self.scale * self.psi.clamp(-self.max_rad, self.max_rad)
        rolled = torch.cat((self.hist[:, 1:], val.unsqueeze(1)), dim=1)
        self.hist = torch.where(fresh.unsqueeze(1), val.unsqueeze(1).repeat(1, f), rolled)

        y = x.clone()
        j0 = 9 * f  # the joint-position term starts after command, gyro and gravity
        for leg in range(4):
            sign = 1.0 if leg % 2 == 0 else -1.0  # FL, RL: +psi; FR, RR: -psi
            y[:, j0 + 4 * leg + 3:j0 + self.joints * f:self.joints] = sign * self.hist
        return self.actor(y)


class DriftHold(nn.Module):
    """Local drift controller around an unchanged actor: heading PID, line following, gyro bias.

    One wrapper for everything that keeps a blind policy on its line at deploy time, from the
    IMU and wheel encoders the actor already receives (input and output widths unchanged:
    (B, 60 * frames) term-major, oldest first -> (B, 16)):

    1. **Gyro bias** (``bias_tau`` > 0): while the robot is commanded to stand still and turns
       slower than ``bias_gate``, the heading rate is averaged with time constant ``bias_tau``
       and subtracted from then on (clamped to +-``bias_max``). Only while the leg joints are
       still (``still_jvel``); the robot's own slow turn while standing is measured from the
       left-right wheel-speed difference (``track``) and taken out first, so it is not learned
       as offset. The dash starts from standing,
       so a real gyro's offset is removed before it can add up over the run.
    2. **Heading estimate** ``psi``: exact Euler rate from gyro and gravity, integrated while
       a move is commanded with no turn; reset on a turn, a stop, or a back-filled history.
    3. **Line following** (``los_lookahead`` > 0): the sideways offset ``y`` is integrated from
       the wheel speed and ``psi`` (wheel speed under-reads above rolling, so ``y`` is
       under-estimated, never over-estimated), and the heading target becomes the line-of-sight
       angle back to the line, ``psi_ref = -clamp(atan(y / lookahead), +-los_max)``.
       Sideslip is not estimated.
    4. **Heading error** ``e = psi - psi_ref`` goes (a) into the four wheel-angle slots when
       ``obs`` is on (the gait_v2 actor trained with it; identical to ``HeadingObs`` when the
       other features are off) and (b) through a PID on the yaw-rate command the actor sees:
       ``corr = -(kp e + ki int(e) + kd psi_dot)``, the D term on the measured rate (no kick
       when ``psi_ref`` moves), clipped to ``min(limit, lat_accel / v)`` so the correction never
       asks for more than ``lat_accel`` m/s^2 of sideways acceleration at speed.
    5. **Forward-command saturation** (``vx_max`` > 0): forward commands above ``vx_max`` (the
       top speed the policy trained at) reach the actor as ``vx_max``. Above its trained range
       the gait_v2 policy falls back to rolling at about 3 m/s and drifts (13 Nov checks).
    6. **Forward-command ramp** (``ax_max`` > 0, m/s^2): a rise in forward command reaches the
       actor as a ramp at ``ax_max``, starting from the wheel speed when the history is fresh;
       a fall passes at once (stopping stays prompt). Training ramps 85 % of its commands at
       1-4 m/s^2; a standing start straight to 7 m/s folded the front knees onto their stop and
       the lower calf onto the hip (stage 6, 13 Nov).
    7. **Yaw-command saturation** (``wz_max`` > 0, rad/s): yaw commands reach the actor clamped to
       +-``wz_max``. Training never asks for more than 0.5 rad/s; at 2 rad/s on the spot with a
       payload a stage-6 checkpoint flipped over (13 Nov).
    """

    def __init__(
        self,
        actor: nn.Module,
        obs: bool = True,
        scale: float = 5.0,
        max_rad: float = 0.6,
        kp: float = 0.0,
        ki: float = 0.0,
        kd: float = 0.0,
        limit: float = 0.3,
        lat_accel: float = 1.0,
        los_lookahead: float = 0.0,
        los_max: float = 0.035,
        bias_tau: float = 0.0,
        bias_gate: float = 0.05,
        bias_max: float = 0.02,
        still_jvel: float = 0.1,
        track: float = 0.40,
        vx_max: float = 0.0,
        ax_max: float = 0.0,
        wz_max: float = 0.0,
        wheel_radius: float = 0.086,
        dt: float = 0.02,
        wz_deadband: float = 0.1,
        min_speed: float = 0.3,
        ang_vel_scale: float = 0.25,
        joint_vel_scale: float = 0.05,
        frames: int = 6,
        joints: int = 16,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.obs = bool(obs)
        self.scale, self.max_rad = float(scale), float(max_rad)
        self.kp, self.ki, self.kd, self.limit, self.lat_accel = float(kp), float(ki), float(kd), float(limit), float(lat_accel)
        self.los_lookahead, self.los_max = float(los_lookahead), float(los_max)
        self.bias_tau, self.bias_gate, self.bias_max = float(bias_tau), float(bias_gate), float(bias_max)
        self.still_jvel, self.track = float(still_jvel), float(track)
        self.vx_max, self.ax_max, self.wz_max = float(vx_max), float(ax_max), float(wz_max)
        self.wheel_radius, self.dt = float(wheel_radius), float(dt)
        self.wz_deadband, self.min_speed = float(wz_deadband), float(min_speed)
        self.ang_vel_scale, self.joint_vel_scale = float(ang_vel_scale), float(joint_vel_scale)
        self.frames, self.joints = int(frames), int(joints)
        self.use_cmd = (self.kp != 0.0) or (self.ki != 0.0) or (self.kd != 0.0)
        self.psi = torch.zeros(0)
        self.integ = torch.zeros(0)
        self.side = torch.zeros(0)
        self.bias = torch.zeros(0)
        self.err = torch.zeros(0)
        self.corr = torch.zeros(0)
        self.hist = torch.zeros(0, self.frames)
        self.wz_hist = torch.zeros(0, self.frames)
        self.vx = torch.zeros(0)
        self.vx_hist = torch.zeros(0, self.frames)

    @torch.jit.export
    def reset(self) -> None:
        """New run: clears everything, the gyro bias included."""
        self.psi = torch.zeros(0)
        self.integ = torch.zeros(0)
        self.side = torch.zeros(0)
        self.bias = torch.zeros(0)
        self.err = torch.zeros(0)
        self.corr = torch.zeros(0)
        self.hist = torch.zeros(0, self.frames)
        self.wz_hist = torch.zeros(0, self.frames)
        self.vx = torch.zeros(0)
        self.vx_hist = torch.zeros(0, self.frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f, nj = x.shape[0], self.frames, self.joints
        cmd = x[:, 0:3 * f].reshape(b, f, 3)
        gyro = x[:, 3 * f:6 * f].reshape(b, f, 3)
        grav = x[:, 6 * f:9 * f].reshape(b, f, 3)
        jv0 = (9 + nj) * f  # joint-velocity term: after command, gyro, gravity, joint position
        jvel = x[:, jv0 + (f - 1) * nj:jv0 + f * nj]  # newest frame
        wz = cmd[:, -1, 2]

        fresh = ((cmd == cmd[:, -1:]).all(dim=2).all(dim=1)
                 & (gyro == gyro[:, -1:]).all(dim=2).all(dim=1)
                 & (grav == grav[:, -1:]).all(dim=2).all(dim=1))
        if self.psi.shape[0] != b or self.psi.device != x.device:
            z = torch.zeros(b, device=x.device, dtype=x.dtype)
            self.psi, self.integ, self.side, self.bias = z, z.clone(), z.clone(), z.clone()
            self.err, self.corr = z.clone(), z.clone()
            self.hist = torch.zeros(b, f, device=x.device, dtype=x.dtype)
            self.wz_hist = wz.unsqueeze(1).repeat(1, f)
            fresh = torch.ones(b, dtype=torch.bool, device=x.device)
        zero = torch.zeros_like(self.psi)
        self.psi = torch.where(fresh, zero, self.psi)
        self.integ = torch.where(fresh, zero, self.integ)
        self.side = torch.where(fresh, zero, self.side)
        self.wz_hist = torch.where(fresh.unsqueeze(1), wz.unsqueeze(1).repeat(1, f), self.wz_hist)

        raw = euler_yaw_rate(gyro[:, -1] / self.ang_vel_scale, grav[:, -1])
        speed_cmd = torch.linalg.vector_norm(cmd[:, -1, :2], dim=1)
        no_turn = wz.abs() < self.wz_deadband
        if self.bias_tau > 0.0:
            # A "standing" policy still rolls on its wheels (0.1-0.15 m/s measured) and, with a side
            # payload, turns slowly (0.5 deg/s). That turn is real, not gyro offset, so it is taken
            # out using the left-right wheel-speed difference, which tracks it to 85-90 % while the
            # legs are still and the wheels roll cleanly. Legs must be still (no stepping).
            w = jvel / self.joint_vel_scale
            legs_still = w[:, [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]].abs().amax(dim=1) < self.still_jvel
            wheel_yaw = self.wheel_radius * ((w[:, 7] + w[:, 15]) - (w[:, 3] + w[:, 11])) * 0.5 / self.track
            sample = raw - wheel_yaw
            standing = no_turn & (speed_cmd <= self.min_speed) & legs_still & ((sample - self.bias).abs() < self.bias_gate)
            step = (sample - self.bias) * min(self.dt / self.bias_tau, 1.0)
            self.bias = torch.where(standing, (self.bias + step).clamp(-self.bias_max, self.bias_max), self.bias)
        rate = raw - self.bias

        active = no_turn & (speed_cmd > self.min_speed)
        wheels = jvel[:, 3::4] / self.joint_vel_scale  # rad/s of FL, FR, RL, RR wheels
        v = wheels.abs().mean(dim=1) * self.wheel_radius
        self.psi = torch.where(active, self.psi + rate * self.dt, zero)
        self.side = torch.where(active, self.side + v * torch.sin(self.psi) * self.dt, zero)
        psi_ref = zero
        if self.los_lookahead > 0.0:
            psi_ref = -torch.atan(self.side / self.los_lookahead).clamp(-self.los_max, self.los_max)
        e = torch.where(active, self.psi - psi_ref, zero)
        self.err = e

        y = x.clone()
        if self.vx_max > 0.0:  # forward command saturated at the top speed the policy trained at
            y[:, 0:3 * f:3] = y[:, 0:3 * f:3].clamp(max=self.vx_max)
        if self.wz_max > 0.0:  # yaw command kept inside the trained range
            y[:, 2:3 * f:3] = y[:, 2:3 * f:3].clamp(-self.wz_max, self.wz_max)
        if self.ax_max > 0.0:  # rises in forward command arrive as a ramp
            tgt = y[:, 3 * f - 3]
            if self.vx.shape[0] != b or self.vx.device != x.device:
                self.vx = torch.zeros(b, device=x.device, dtype=x.dtype)
                self.vx_hist = torch.zeros(b, f, device=x.device, dtype=x.dtype)
            start = torch.minimum(v, tgt.abs()) * torch.sign(tgt)  # from the wheel speed
            self.vx = torch.where(fresh, start, self.vx)
            up = self.vx + torch.sign(tgt) * self.ax_max * self.dt
            rising = (tgt.abs() > self.vx.abs()) & (tgt * self.vx >= 0.0)
            new = torch.where(rising, torch.where(tgt >= 0.0, torch.minimum(up, tgt), torch.maximum(up, tgt)), tgt)
            self.vx = new
            rolled_vx = torch.cat((self.vx_hist[:, 1:], new.unsqueeze(1)), dim=1)
            self.vx_hist = torch.where(fresh.unsqueeze(1), new.unsqueeze(1).repeat(1, f), rolled_vx)
            y[:, 0:3 * f:3] = self.vx_hist
        if self.obs:
            val = self.scale * e.clamp(-self.max_rad, self.max_rad)
            rolled = torch.cat((self.hist[:, 1:], val.unsqueeze(1)), dim=1)
            self.hist = torch.where(fresh.unsqueeze(1), val.unsqueeze(1).repeat(1, f), rolled)
            j0 = 9 * f  # joint-position term
            for leg in range(4):
                sign = 1.0 if leg % 2 == 0 else -1.0  # FL, RL: +e; FR, RR: -e
                y[:, j0 + 4 * leg + 3:j0 + nj * f:nj] = sign * self.hist
        if self.use_cmd:
            self.integ = torch.where(active, (self.integ + e * self.dt).clamp(-1.0, 1.0), zero)
            lim = torch.full_like(v, self.limit)
            if self.lat_accel > 0.0:
                lim = torch.minimum(lim, self.lat_accel / v.clamp_min(0.5))
            corr = -(self.kp * e + self.ki * self.integ + self.kd * rate)
            corr = torch.where(active, torch.maximum(torch.minimum(corr, lim), -lim), zero)
            self.corr = corr
            self.wz_hist = torch.cat((self.wz_hist[:, 1:], (wz + corr).unsqueeze(1)), dim=1)
            y[:, 2:3 * f:3] = self.wz_hist
        return self.actor(y)


class GyroBias(nn.Module):
    """Test aid only (never exported for submission): adds a constant yaw-gyro offset in rad/s
    to every frame of the observation, the way a real gyro's zero-rate offset would arrive."""

    def __init__(self, policy: nn.Module, bias: float, ang_vel_scale: float = 0.25, frames: int = 6) -> None:
        super().__init__()
        self.policy = policy
        self.bias, self.ang_vel_scale, self.frames = float(bias), float(ang_vel_scale), int(frames)

    @torch.jit.export
    def reset(self) -> None:
        self.policy.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.frames
        y = x.clone()
        y[:, 3 * f + 2:6 * f:3] += self.bias * self.ang_vel_scale
        return self.policy(y)
