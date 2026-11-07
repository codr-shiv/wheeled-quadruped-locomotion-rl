"""Hand-coded stride-roll controller ("Phase 0" of the Stride-Roll plan).

No learning. A phase clock drives the legs in a trot pattern (FL+RR together, FR+RL
half a cycle later) while every wheel keeps spinning, so the body can move at
v_body = omega * r + v_sweep:

* stance (first ``duty`` of each leg's cycle): wheel on the ground, thigh sweeps
  the wheel BACKWARD at constant rate, theta0 - A -> theta0 + A (FK check: +thigh
  moves the hub -x, ~0.35 m per rad); calf held at its stand angle; wheel at
  ``omega_stance``.
* swing: thigh returns forward on a half-cosine (+A -> -A) while the calf flexes
  by ``knee_lift * sin(pi s)`` to lift the wheel (FK check: -calf lifts the hub);
  wheel pre-spun to ``omega_stance`` so it lands at ground speed.

It first rolls up to ``v_roll`` with legs at the stand pose for ``t_roll`` s,
then fades the stride amplitude in over ``t_fade`` s. Two stabilisers only: yaw
rate (gyro) -> differential wheel speed, and roll (gravity) -> hip abduction.
Signs checked on the MJCF: a body rolled right-side-down has projected gravity
g_y < 0, and +hip moves every wheel toward +y, so ``hip += k_roll * g_y`` moves
all wheels toward the side that is dropping (under the falling COM).

Matches the Stride-Roll plan's Phase 0 controller. With a constant-rate sweep the
plan's stance wheel target (v_cmd - v_sweep)/r is a constant, i.e. ``omega_stance``,
and the swing pre-spin to the touchdown speed is the same value. The plan writes
the stance thigh as theta0 + A(1 - 2s) "forward to back"; on DHAV +thigh moves the
hub BACKWARD (FK), so forward-to-back is theta0 - A -> theta0 + A, as coded here.

It is an ``nn.Module`` taking the evaluator's 360-wide term-major observation and
returning the 16 standard actions, so ``eval_policy_dhav1w.rollout`` runs it
unchanged (``rt.kind = "jit"``). Call ``reset()`` before every rollout: the
repo's evaluator does not.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# term-major 360 = 6 frames x (3 cmd, 3 ang_vel, 3 gravity, 16 q, 16 qd, 16 act, 3 pose), oldest first
_H = 6
_ANGVEL_NEWEST = 3 * _H + 3 * (_H - 1)      # start of the newest base_ang_vel frame
_GRAV_NEWEST = 6 * _H + 3 * (_H - 1)        # start of the newest projected_gravity frame
_ANGVEL_SCALE = 0.25                        # deploy.yaml base_ang_vel scale
_R = 0.086
_DT = 0.02
_LEFT = (0, 2)                              # FL, RL (+y side)
_DIAG_B = (1, 2)                            # FR, RL: half a cycle behind FL, RR


class StrideCPG(nn.Module):
    def __init__(self, default_q, scale, freq=3.0, amp=0.4, omega_stance=32.0, duty=0.5,
                 knee_lift=0.5, v_roll=3.0, t_roll=2.0, t_fade=1.0, k_yaw=4.0, k_roll=0.5):
        super().__init__()
        self.q0 = torch.tensor(default_q, dtype=torch.float32)    # 16, deploy order
        self.scale = torch.tensor(scale, dtype=torch.float32)     # 16 action scales
        self.freq, self.amp, self.w_st, self.duty = freq, amp, omega_stance, duty
        self.knee_lift, self.v_roll, self.t_roll, self.t_fade = knee_lift, v_roll, t_roll, t_fade
        self.k_yaw, self.k_roll = k_yaw, k_roll
        self.n = 0

    def reset(self) -> None:
        self.n = 0

    def targets(self, t: float, yaw_rate: float = 0.0, g_y: float = 0.0) -> torch.Tensor:
        """Joint targets (positions for legs, rad/s for wheels) at time t."""
        q = self.q0.clone()
        w_roll = self.v_roll / _R
        if t < self.t_roll:                                   # roll up, legs at stand
            w = w_roll * t / self.t_roll
            for leg in range(4):
                q[4 * leg + 3] = w
        else:
            ts = t - self.t_roll
            fade = min(ts / max(self.t_fade, 1e-6), 1.0)
            a = self.amp * fade
            for leg in range(4):
                u = (self.freq * ts + (0.5 if leg in _DIAG_B else 0.0)) % 1.0
                th0, c0 = self.q0[4 * leg + 1], self.q0[4 * leg + 2]
                if u < self.duty:                             # stance: sweep back
                    s = u / self.duty
                    q[4 * leg + 1] = th0 + a * (2.0 * s - 1.0)
                    q[4 * leg + 2] = c0
                else:                                         # swing: return in air
                    s = (u - self.duty) / (1.0 - self.duty)
                    q[4 * leg + 1] = th0 + a * math.cos(math.pi * s)
                    q[4 * leg + 2] = c0 - self.knee_lift * fade * math.sin(math.pi * s)
                q[4 * leg + 3] = w_roll + (self.w_st - w_roll) * fade
        # stabilisers: yaw -> differential wheel speed; roll -> hip abduction
        dw = self.k_yaw * yaw_rate
        for leg in range(4):
            q[4 * leg + 3] = q[4 * leg + 3] + (dw if leg in _LEFT else -dw)
            q[4 * leg + 0] = q[4 * leg + 0] + self.k_roll * g_y
        return q

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        o = obs.reshape(-1)
        yaw_rate = float(o[_ANGVEL_NEWEST + 2]) / _ANGVEL_SCALE
        g_y = float(o[_GRAV_NEWEST + 1])
        q = self.targets(self.n * _DT, yaw_rate, g_y)
        self.n += 1
        act = torch.empty(16)
        for j in range(16):
            if j % 4 == 3:
                act[j] = q[j] / self.scale[j]                 # wheel: velocity target / scale
            else:
                act[j] = (q[j] - self.q0[j]) / self.scale[j]  # leg: offset from default / scale
        return act.unsqueeze(0)
