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
``tau_max(w) = (sat / 38.71) * f(|w| * 24.3 / v_nl)``.

This module is the single copy of the formula and depends on numpy only (torch is optional), so the
sim2sim tools (``scripts/_actuator.py``, run without mjlab) load it by file path while the training
side imports it through ``measured_actuator.py``. Identical to cg_implementation's
``measured_actuator.py`` curve.
"""

from __future__ import annotations

import numpy as np

# Fit of the hip / thigh motoring side (joint side), xTerra 2026-11-24.
CURVE_PLATEAU = 38.71
CURVE_C0 = 53.34
CURVE_C1 = 0.9759
CURVE_C2 = 0.04997
CURVE_ZERO_SPEED = 24.3

KNEE_REDUCTION = 2.0
# Joint-side (plateau, zero-torque speed) per leg joint.
HIP_SAT, HIP_V_NL = CURVE_PLATEAU, CURVE_ZERO_SPEED                                    # 38.71, 24.3
KNEE_SAT, KNEE_V_NL = CURVE_PLATEAU * KNEE_REDUCTION, CURVE_ZERO_SPEED / KNEE_REDUCTION  # 77.42, 12.15


def measured_torque_limit_np(speed, sat, v_nl):
    """Torque available (>= 0) at joint speed ``speed`` for a joint with plateau ``sat`` and
    zero-torque speed ``v_nl`` (numpy)."""
    w = np.abs(speed) * (CURVE_ZERO_SPEED / np.asarray(v_nl))
    f = np.clip(np.minimum(CURVE_C0 - CURVE_C1 * w - CURVE_C2 * w * w, CURVE_PLATEAU), 0.0, None)
    f = np.where(w >= CURVE_ZERO_SPEED, 0.0, f)
    return f * (np.asarray(sat) / CURVE_PLATEAU)


try:
    import torch
except ImportError:  # numpy-only consumers
    torch = None

if torch is not None:

    def measured_torque_limit_t(speed: torch.Tensor, sat: torch.Tensor, v_nl: torch.Tensor) -> torch.Tensor:
        """torch version (TorchScript-compatible: it may run inside ``final.pt``)."""
        # literals, not the module constants: TorchScript cannot read Python globals (same values as above)
        plateau, c0, c1, c2, w0 = 38.71, 53.34, 0.9759, 0.04997, 24.3
        w = speed.abs() * (w0 / v_nl)
        f = torch.clamp(torch.clamp(c0 - c1 * w - c2 * w * w, max=plateau), min=0.0)
        f = torch.where(w >= w0, torch.zeros_like(f), f)
        return f * (sat / plateau)


def measured_torque_limit(speed, sat, v_nl):
    """Torque available at ``speed``: torch tensors (any of sat / v_nl may be floats) or numpy arrays."""
    if torch is not None and isinstance(speed, torch.Tensor):
        as_t = lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(float(x), device=speed.device)  # noqa: E731
        return measured_torque_limit_t(speed, as_t(sat), as_t(v_nl))
    return measured_torque_limit_np(speed, sat, v_nl)
