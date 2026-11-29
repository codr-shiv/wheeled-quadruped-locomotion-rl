"""Training actuator for the official XTerra leg curve (``xterra_loco/actuator_curves.py``).

``XtCurveDcMotorActuator`` is mjlab's ``DcMotorActuator`` with the MOTORING-side torque limit blended between the
DC law and the official curve by a per-robot, per-joint factor ``xt_alpha`` in [0, 1]:

    vel > 0:  hi = (1 - a) dc_hi + a xt,   lo = dc_lo          (motoring forward, braking backward)
    vel < 0:  lo = (1 - a) dc_lo - a xt,   hi = dc_hi
    vel = 0:  both sides blend (both directions are motoring at standstill)

with ``xt = official(|vel|, ratio) * force_limit / nominal`` (so an effort-limit change scales the curve too).
The braking side keeps the DC law's full-effort limit because the organisers have not measured it yet. At a = 0
the result is bit-identical to ``dc_motor_clip``; at a = 1 it is ``scripts/_actuator.py``'s ``xterra2026`` model.

The class keeps the inherited stateless ``compute``, so mjlab still FUSES it (all leg joints share one group when
their delay configs match). ``xt_alpha`` / ``xt_ratio`` / ``xt_nominal`` are in ``param_names``: after fusion each
actuator's tensors are slice VIEWS of the group's, so they must be written in place (``t[ids] = v``), never rebound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque

from xterra_loco import actuator_curves as xtc

if TYPE_CHECKING:
    from mjlab.entity import Entity


def dc_motor_limits(saturation_effort, velocity_limit, force_limit, vel):
    """(min_effort, max_effort) of mjlab's ``dc_motor_clip``, written out with the same operations."""
    vel_at_effort_lim = velocity_limit * (1 + force_limit / saturation_effort)
    vel_clipped = torch.clamp(vel, min=-vel_at_effort_lim, max=vel_at_effort_lim)
    torque_speed_top = saturation_effort * (1.0 - vel_clipped / velocity_limit)
    torque_speed_bottom = saturation_effort * (-1.0 - vel_clipped / velocity_limit)
    max_effort = torch.clamp(torque_speed_top, max=force_limit)
    min_effort = torch.clamp(torque_speed_bottom, min=-force_limit)
    return min_effort, max_effort


def blended_limits(params: dict[str, torch.Tensor], vel: torch.Tensor):
    """(lo, hi) torque limits of the blended law. Shared by the control law and the soft-torque-limit reward."""
    lo, hi = dc_motor_limits(params["saturation_effort"], params["velocity_limit_motor"], params["force_limit"], vel)
    a = params["xt_alpha"]
    xt = xtc.motoring_torch(vel, params["xt_ratio"]) * (params["force_limit"] / params["xt_nominal"])
    hi = torch.where(vel >= 0, hi + a * (xt - hi), hi)
    lo = torch.where(vel <= 0, lo + a * (-xt - lo), lo)
    return lo, hi


@dataclass(kw_only=True)
class XtCurveDcMotorActuatorCfg(DcMotorActuatorCfg):
    """DC motor cfg whose motoring side can be blended onto the official XTerra leg curve (leg joints only)."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> XtCurveDcMotorActuator:
        return XtCurveDcMotorActuator(self, entity, target_ids, target_names)


class XtCurveDcMotorActuator(DcMotorActuator[XtCurveDcMotorActuatorCfg]):
    param_names = (*DcMotorActuator.param_names, "xt_alpha", "xt_ratio", "xt_nominal", "xt_noise")

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        lo, hi = blended_limits(params, cmd.vel)
        out = torch.clamp(torque, min=lo, max=hi)
        # Motor torque noise (section 12, stage 2 DR): multiplicative, per physics step, sigma per robot/joint,
        # re-clamped to the curve. sigma = 0 (stages 1, and the nominal of stage 2) leaves ``out`` bit-identical.
        noisy = out * (1.0 + params["xt_noise"] * torch.randn_like(out))
        return torch.clamp(noisy, min=lo, max=hi)

    def __init__(self, cfg, entity, target_ids, target_names) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.xt_alpha: torch.Tensor | None = None
        self.xt_ratio: torch.Tensor | None = None
        self.xt_nominal: torch.Tensor | None = None
        self.xt_noise: torch.Tensor | None = None

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        n_env, names = data.nworld, list(self._target_names)
        ratio, nominal = [], []
        for jn in names:
            key = next((k for k in xtc.NOMINAL if k in jn), None)
            if key is None:
                raise ValueError(f"XtCurveDcMotorActuator: joint {jn!r} is not a hip / thigh / calf joint")
            r, nom = xtc.NOMINAL[key]
            ratio.append(r)
            nominal.append(nom)
        row = lambda v: torch.tensor(v, dtype=torch.float, device=device).unsqueeze(0).repeat(n_env, 1)  # noqa: E731
        self.xt_alpha = torch.zeros(n_env, len(names), dtype=torch.float, device=device)
        self.xt_ratio = row(ratio)
        self.xt_nominal = row(nominal)
        self.xt_noise = torch.zeros(n_env, len(names), dtype=torch.float, device=device)

    def set_alpha(self, env_ids: torch.Tensor | slice, alpha: torch.Tensor | float) -> None:
        """Write alpha in place for ``env_ids`` (all joints of each robot), so the fused group sees it."""
        assert self.xt_alpha is not None
        a = alpha if isinstance(alpha, (int, float)) else alpha.to(self.xt_alpha.dtype).reshape(-1, 1)
        self.xt_alpha[env_ids] = a
