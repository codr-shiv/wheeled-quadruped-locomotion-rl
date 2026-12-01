"""Measured torque-speed curve of the DHAV leg actuator (xTerra dyno data, shared 2026-11-24).

xTerra measured all 12 o40 leg actuators (gear 10) with a joint-side torque sensor and fitted the
p50 points of the motoring side::

    tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),   0 <= w <= 24.3 rad/s   (hip, thigh)

flat 38.71 N.m up to the 9.9 rad/s corner, zero torque at 24.3 rad/s. The knee sits behind a 2:1
reduction: twice the torque at half the speed (77.42 N.m, zero at 12.15 rad/s). xTerra has no
braking data yet and said to flip the motoring curve for now, so the limit is symmetric:
``|tau| <= tau(|w|)`` whether the joint drives or brakes. The dashed "physics model" envelope in
their plot is to be ignored.

The curve is written in normalised form so one function serves both joints: with ``sat`` the
plateau torque and ``v_nl`` the zero-torque speed of a joint,
``tau_max(w) = (sat / 38.71) * f(|w| * 24.3 / v_nl)``. ``measured_torque_limit`` is the single
copy of that formula: the simulator's actuator, the CG actor's physics wrapper, the
motor-saturation reward and the sim2sim tools all call it (the last one through numpy).

Replaces mjlab's linear ``DcMotorActuator`` law (stall 40 / 80 N.m falling linearly to zero at
19.03 / 9.52 rad/s), which under-stated the real motor by 2-3x at speed and allowed full braking
torque at any speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque

if TYPE_CHECKING:
    from mjlab.entity import Entity

# Fit of the hip / thigh motoring side (joint side), xTerra 2026-11-24.
CURVE_PLATEAU = 38.71
CURVE_C0 = 53.34
CURVE_C1 = 0.9759
CURVE_C2 = 0.04997
CURVE_ZERO_SPEED = 24.3


def measured_torque_limit_t(speed: torch.Tensor, sat: torch.Tensor, v_nl: torch.Tensor) -> torch.Tensor:
    """Torque available (>= 0) at joint speed ``speed`` for a joint with plateau ``sat`` and
    zero-torque speed ``v_nl`` (torch, TorchScript-compatible: it runs inside ``final.pt``)."""
    # literals, not the module constants: TorchScript cannot read Python globals (same values as above)
    plateau, c0, c1, c2, w0 = 38.71, 53.34, 0.9759, 0.04997, 24.3
    w = speed.abs() * (w0 / v_nl)
    f = torch.clamp(torch.clamp(c0 - c1 * w - c2 * w * w, max=plateau), min=0.0)
    f = torch.where(w >= w0, torch.zeros_like(f), f)
    return f * (sat / plateau)


def measured_torque_limit_np(speed, sat, v_nl):
    """numpy version of ``measured_torque_limit_t`` (sim2sim tools)."""
    import numpy as np

    w = np.abs(speed) * (CURVE_ZERO_SPEED / np.asarray(v_nl))
    f = np.clip(np.minimum(CURVE_C0 - CURVE_C1 * w - CURVE_C2 * w * w, CURVE_PLATEAU), 0.0, None)
    f = np.where(w >= CURVE_ZERO_SPEED, 0.0, f)
    return f * (np.asarray(sat) / CURVE_PLATEAU)


def measured_torque_limit(speed, sat, v_nl):
    """Torque available at ``speed``: torch tensors (any of sat / v_nl may be floats) or numpy arrays."""
    if isinstance(speed, torch.Tensor):
        as_t = lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(float(x), device=speed.device)  # noqa: E731
        return measured_torque_limit_t(speed, as_t(sat), as_t(v_nl))
    return measured_torque_limit_np(speed, sat, v_nl)


def measured_motor_clip(effort: torch.Tensor, saturation_effort: torch.Tensor, velocity_limit: torch.Tensor,
                        force_limit: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """Clip ``effort`` to ``+-min(measured_torque_limit(|vel|), force_limit)`` (driving and braking alike)."""
    lim = torch.minimum(measured_torque_limit_t(vel, saturation_effort, velocity_limit), force_limit)
    return torch.clamp(effort, min=-lim, max=lim)


@dataclass(kw_only=True)
class MeasuredDcMotorActuatorCfg(DcMotorActuatorCfg):
    """``DcMotorActuatorCfg`` whose torque-speed law is the measured curve. ``saturation_effort`` is
    the plateau torque and ``velocity_limit`` the zero-torque speed (both joint side)."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> "MeasuredDcMotorActuator":
        return MeasuredDcMotorActuator(self, entity, target_ids, target_names)


class MeasuredDcMotorActuator(DcMotorActuator[MeasuredDcMotorActuatorCfg]):
    """PD control law clipped by the measured torque-speed curve. Keeps the inherited stateless
    compute, so mjlab still fuses it (one group per actuator type)."""

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return measured_motor_clip(torque, params["saturation_effort"], params["velocity_limit_motor"],
                                   params["force_limit"], cmd.vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        return measured_motor_clip(effort, self.saturation_effort, self.velocity_limit_motor, self.force_limit,
                                   self._joint_vel_clipped)
