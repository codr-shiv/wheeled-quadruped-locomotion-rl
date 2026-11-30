"""Training actuator for the official XTerra leg curve (``xterra_loco/actuator_curves.py``).

``XtCurveActuator`` is mjlab's ``DcMotorActuator`` with its torque limit REPLACED by the official curve:

    torque = clamp(PD, -tau_xt(|vel|) * s, +tau_xt(|vel|) * s),   s = force_limit / nominal effort

in all four quadrants (motoring = organisers' P50 fit, braking = the same curve flipped, Review Meet 1). There is no
DC law and no blend: every robot is on the hardware curve from iteration 0. ``s`` follows an effort change, so the
effort-scale domain randomisation scales the curve too.

Motor torque noise (domain randomisation): applied torque x (1 + sigma N(0, 1)) per physics step, sigma per robot
and joint in ``xt_noise`` (0 = off, bit-identical), re-clamped to the curve.

The class keeps the inherited stateless ``compute`` (only ``control_law`` changes), so mjlab still FUSES the hip /
thigh and knee groups and the delay buffers keep working. ``xt_ratio`` / ``xt_nominal`` / ``xt_noise`` are in
``param_names``: after fusion each actuator's tensors are slice VIEWS of the group's, so write them in place
(``t[ids] = v``), never rebind them.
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


def curve_limits(params: dict[str, torch.Tensor], vel: torch.Tensor):
    """(lo, hi) of the training law. Shared by the control law and the soft-torque-limit reward."""
    return xtc.limits_torch(vel, params["xt_ratio"], params["force_limit"] / params["xt_nominal"])


@dataclass(kw_only=True)
class XtCurveActuatorCfg(DcMotorActuatorCfg):
    """Leg actuator on the official XTerra curve. DC fields (saturation_effort, velocity_limit) stay only as the
    descriptive ``deploy.yaml`` contract; they do not limit torque here."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> XtCurveActuator:
        return XtCurveActuator(self, entity, target_ids, target_names)


class XtCurveActuator(DcMotorActuator[XtCurveActuatorCfg]):
    param_names = (*DcMotorActuator.param_names, "xt_ratio", "xt_nominal", "xt_noise")

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        lo, hi = curve_limits(params, cmd.vel)
        out = torch.clamp(torque, min=lo, max=hi)
        noisy = out * (1.0 + params["xt_noise"] * torch.randn_like(out))
        return torch.clamp(noisy, min=lo, max=hi)

    def __init__(self, cfg, entity, target_ids, target_names) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.xt_ratio: torch.Tensor | None = None
        self.xt_nominal: torch.Tensor | None = None
        self.xt_noise: torch.Tensor | None = None

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        n_env, names = data.nworld, list(self._target_names)
        ratio, nominal = zip(*(xtc.joint_ratio_nominal(jn) for jn in names))
        row = lambda v: torch.tensor(v, dtype=torch.float, device=device).unsqueeze(0).repeat(n_env, 1)  # noqa: E731
        self.xt_ratio = row(list(ratio))
        self.xt_nominal = row(list(nominal))
        self.xt_noise = torch.zeros(n_env, len(names), dtype=torch.float, device=device)
