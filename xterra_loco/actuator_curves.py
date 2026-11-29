"""Official XTerra leg-actuator torque-speed curve: the ONE table shared by training and testing.

Source: the organisers' post of 2026-11-27 (``handover/image.png``): o40 actuator, G = 10, torque-sensor sweep
of all 12 units, P50 fit, joint side:

    tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),   0 <= w <= 24.3 rad/s   (motoring side, hip / thigh)

The knee (2:1 after the actuator) has 2x the torque at half the speed: tau_k(w) = 2 tau(2 w). Negative speed is
mirrored (backward motoring). The braking side is not measured yet, so it keeps the DC law's limit (full effort),
and "ignore the physics model" means the dashed outline in their plot is not used.

``scripts/_actuator.py`` (test tools: audit, speed probe, headless Terrain.py) and
``xterra_loco/mjlab/assets/dhav1w/xt_curve_actuator.py`` (training) both import from here, so the two models
cannot drift apart.
"""

from __future__ import annotations

PLATEAU = 38.71     # N.m, joint side, hip / thigh
C0 = 53.34
C1 = 0.9759
C2 = 0.04997
ZERO_SPEED = 24.3   # rad/s, hip / thigh (the quadratic crosses zero here)

# Per joint kind: (gear ratio after the 40 N.m unit, nominal joint effort limit in N.m).
NOMINAL = {"_hip_joint": (1.0, 40.0), "_thigh_joint": (1.0, 40.0), "_calf_joint": (2.0, 80.0)}


def motoring_np(w, ratio):
    """Joint-side motoring torque limit (numpy, float64) at joint speed w for gear ratio 1 (hip/thigh) or 2 (knee)."""
    import numpy as np

    m = np.abs(np.asarray(w, dtype=np.float64)) * ratio          # speed of the 40 N.m unit
    t = np.minimum(PLATEAU, C0 - C1 * m - C2 * m * m)
    return np.clip(t, 0.0, None) * ratio


def motoring_torch(w, ratio):
    """Same curve for torch tensors (training). ``ratio`` broadcasts against ``w``."""
    import torch

    m = torch.abs(w) * ratio
    t = torch.clamp(C0 - C1 * m - C2 * m * m, max=PLATEAU)
    return torch.clamp(t, min=0.0) * ratio
