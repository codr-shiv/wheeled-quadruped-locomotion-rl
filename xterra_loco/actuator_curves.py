"""Official XTerra leg-actuator torque-speed curve: the ONE implementation shared by training and testing.

Source: the organisers' post of 2026-11-27 (``docs/handover/image.png``): o40 actuator, G = 10, torque-sensor sweep
of all 12 units, P50 fit, joint side, hip / thigh MOTORING side:

    tau(w) = min(XT_PLATEAU, XT_C0 - XT_C1 w - XT_C2 w^2),   0 <= w <= XT_ZERO_SPEED

The knee (KNEE_REDUCTION after the actuator) has KNEE_REDUCTION x the torque at 1 / KNEE_REDUCTION the speed:
tau_k(w) = 2 tau(2 w). Negative speed is mirrored (the plot's "P50 mirrored to negative speed").

BRAKING (torque opposing the motion) is not measured. Review Meet 1: "For braking, flip the existing curve for
now", so the braking limit is the same curve: |tau| <= tau(|w|) in all four quadrants. "Ignore the physics model":
the dashed outline in the organisers' plot is not used.

Every coefficient and effort comes from ``dhav1w_constants.py`` (the single source of truth). The file is read by
PATH, next to this module, and its plain top-level assignments are evaluated without importing it: test tools run
inside the organisers' Terrain.py worker, whose working directory holds ANOTHER ``xterra_loco`` package (their copy,
without the curve), so an import by package name can resolve to the wrong file. Reading by path cannot.

Users: ``xterra_loco/mjlab/assets/dhav1w/xt_curve_actuator.py`` (training), ``scripts/_actuator.py`` (audit,
speed probe, headless Terrain.py) and ``deploy_terms.soft_torque_limit`` (the 75 % derating reward).
"""

from __future__ import annotations

import ast
import functools
import operator
from pathlib import Path
from types import SimpleNamespace

CONSTANTS_FILE = Path(__file__).resolve().parent / "mjlab" / "assets" / "dhav1w" / "dhav1w_constants.py"
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand, env))
    if isinstance(node, ast.Tuple):
        return tuple(_eval(e, env) for e in node.elts)
    raise ValueError("not a plain constant")


@functools.lru_cache(maxsize=1)
def constants() -> SimpleNamespace:
    """Every plain top-level constant of dhav1w_constants.py (numbers, strings, tuples, arithmetic on them)."""
    env: dict = {}
    for node in ast.parse(CONSTANTS_FILE.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = _eval(node.value, env)
            except (ValueError, KeyError, TypeError):
                pass
    return SimpleNamespace(**env)


_k = constants


def coeffs() -> tuple[float, float, float, float, float]:
    """(plateau, c0, c1, c2, zero_speed) of the hip / thigh curve, joint side."""
    C = _k()
    return C.XT_PLATEAU, C.XT_C0, C.XT_C1, C.XT_C2, C.XT_ZERO_SPEED


def nominal() -> dict[str, tuple[float, float]]:
    """Per joint kind: (ratio after the 40 N.m unit, nominal joint effort limit). From the constants."""
    C = _k()
    return {
        "_hip_joint": (1.0, C.EFFORT_HIP),
        "_thigh_joint": (1.0, C.EFFORT_HIP),
        "_calf_joint": (C.KNEE_REDUCTION, C.EFFORT_KNEE),
    }


def joint_ratio_nominal(joint_name: str) -> tuple[float, float]:
    for key, val in nominal().items():
        if key in joint_name:
            return val
    raise ValueError(f"{joint_name!r} is not a hip / thigh / calf joint")


def braking_mode() -> str:
    return _k().XT_BRAKING


def motoring_np(w, ratio):
    """Joint-side torque limit (numpy, float64) at joint speed w, ratio 1 (hip/thigh) or KNEE_REDUCTION (knee)."""
    import numpy as np

    plateau, c0, c1, c2, _ = coeffs()
    m = np.abs(np.asarray(w, dtype=np.float64)) * ratio          # speed of the 40 N.m unit
    t = np.minimum(plateau, c0 - c1 * m - c2 * m * m)
    return np.clip(t, 0.0, None) * ratio


def motoring_torch(w, ratio):
    """Same curve for torch tensors (training). ``ratio`` broadcasts against ``w``."""
    import torch

    plateau, c0, c1, c2, _ = coeffs()
    m = torch.abs(w) * ratio
    t = torch.clamp(c0 - c1 * m - c2 * m * m, max=plateau)
    return torch.clamp(t, min=0.0) * ratio


def limits_np(w, ratio, scale=1.0, braking: str | None = None, dc_brake=None):
    """(lo, hi) joint torque limits at speed w.

    braking "flipped" (default, = XT_BRAKING): |tau| <= scale * tau(|w|) in every quadrant.
    braking "dc": motoring side on the curve, braking side = ``dc_brake`` (lo, hi) arrays (best_s2's old law),
    kept only so the test tools can compare against the law best_s2 was trained on.
    """
    import numpy as np

    braking = braking or braking_mode()
    t = motoring_np(w, ratio) * scale
    if braking == "flipped":
        return -t, t
    if braking == "dc":
        assert dc_brake is not None
        dlo, dhi = dc_brake
        w = np.asarray(w, dtype=np.float64)
        hi = np.where(w >= 0.0, t, dhi)
        lo = np.where(w <= 0.0, -t, dlo)
        return lo, hi
    raise ValueError(f"unknown braking mode {braking!r}")


def limits_torch(w, ratio, scale=1.0):
    """(lo, hi) torch limits under the training law (flipped braking): (-scale tau(|w|), +scale tau(|w|))."""
    if braking_mode() != "flipped":
        raise ValueError("training supports only the flipped braking law (dhav1w_constants.XT_BRAKING)")
    t = motoring_torch(w, ratio) * scale
    return -t, t
