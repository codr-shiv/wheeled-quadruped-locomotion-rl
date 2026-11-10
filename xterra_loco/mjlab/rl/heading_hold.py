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
