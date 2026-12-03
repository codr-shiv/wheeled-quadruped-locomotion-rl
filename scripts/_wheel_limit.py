"""Wheel top-speed hardware change (organisers 2026-12-03: "vary your max wheel speed (actual, not no load) between
33 rad/s and 35 rad/s") for the MuJoCo evaluation tools.

The wheel's actual top speed is where the wheel motor's available torque (stall 14 N*m, no-load 45 rad/s, linear)
equals its passive losses (frictionloss 0.2 N*m + viscous damping b * w); dhav1w_constants.py derives b for 40 rad/s
(0.0339). For a top speed W the damping is b(W) = (14 (1 - W/45) - 0.2) / W (0.1071 / 0.0948 / 0.0832 at 33 / 34 /
35 rad/s). Same law as the training event `speed6_terms.wheel_limit_damping`.

Opt-in with XT_WHEEL_W: "34" (every wheel 34 rad/s) or "33,35" (each wheel drawn uniformly in [33, 35] from the
run's seed, fixed for the run). Unset = the original model (40 rad/s), so every earlier evaluation is unchanged.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "_xt_actuator_curves_wl", str(Path(__file__).resolve().parents[1] / "xterra_loco" / "actuator_curves.py"))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
_C = _m.constants()   # loaded by path: works with cwd = the vendored evaluator (its own xterra_loco)
SAT, VNL, FRIC = float(_C.WHEEL_SATURATION_EFFORT), float(_C.WHEEL_NO_LOAD_SPEED), float(_C.WHEEL_JOINT_FRICTIONLOSS)


def damping_for(w):
    """Viscous wheel damping that puts the free-spin balance at top speed w [rad/s]."""
    w = np.asarray(w, dtype=float)
    return (SAT * (1.0 - w / VNL) - FRIC) / w


def band() -> tuple[float, float] | None:
    s = os.environ.get("XT_WHEEL_W", "").strip()
    if not s:
        return None
    v = [float(x) for x in s.split(",")]
    return (v[0], v[-1])


def wheel_dofs(model) -> list[int]:
    import mujoco

    out = []
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if name.endswith("wheel_joint"):
            out.append(int(model.jnt_dofadr[j]))
    return out


def sample(n: int, seed: int) -> np.ndarray | None:
    b = band()
    if b is None:
        return None
    lo, hi = b
    return np.full(n, lo) if hi <= lo else np.random.default_rng(int(seed) + 77_003).uniform(lo, hi, n)


def apply(model, seed: int = 0, scale: float = 1.0, w: np.ndarray | None = None) -> np.ndarray | None:
    """Set every wheel's damping for its top speed (x `scale`, a damping DR factor already applied by the caller)."""
    dofs = wheel_dofs(model)
    w = sample(len(dofs), seed) if w is None else w
    if w is None:
        return None
    for d, wi in zip(dofs, w):
        model.dof_damping[d] = float(damping_for(wi)) * scale
    return w


def patch_terrain(TR, seed: int) -> None:
    """Terrain.py resets dof damping to nominal x joint_damping_scale in apply_dr_to_model at every episode: re-apply
    the wheel top speeds right after it (wheels fixed for the run, drawn from the run's seed)."""
    if band() is None:
        return
    orig = getattr(TR.pdr, "_wl_orig", None) or TR.pdr.apply_dr_to_model   # pool workers: never nest wrappers
    TR.pdr._wl_orig = orig
    state = {}

    def apply_dr(model, data, handles, dr):
        out = orig(model, data, handles, dr)
        state["w"] = apply(model, seed, float(getattr(dr, "joint_damping_scale", 1.0)), state.get("w"))
        return out

    TR.pdr.apply_dr_to_model = apply_dr
    print(f"[wheel_limit] XT_WHEEL_W={os.environ.get('XT_WHEEL_W')} (seed {seed})")
