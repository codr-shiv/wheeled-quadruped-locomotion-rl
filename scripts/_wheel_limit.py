"""Evaluation-side wheel top speed (xTerra hardware notice 2026-12-03: actual max wheel speed 33-35 rad/s).

Opt-in with XT_WHEEL_W=<rad/s> (unset = the MJCF / deploy.yaml plant, 40 rad/s, exactly as before) and
XT_WHEEL_MODE = damping (default) | vnl:
  damping  every compiled MuJoCo model gets wheel dof_damping b(W) = (sat (1 - W/v_nl) - frictionloss) / W
           (MjModel.from_xml_path / from_xml_string and MjSpec.compile are wrapped: the 10 kg payload scenes are
           built through MjSpec); Terrain.py's own damping DR then scales this nominal as it did the old one.
  vnl      ActuatorModel's wheel no-load speed v_nl(W) = W / (1 - (0.2 + b W) / 14) with the MJCF damping b.
Installed by scripts/_actuator.py on import, so every eval path (deploy_audit, speed_probe, Terrain.py wrappers,
viewers) gets it. Same laws as the training event speed6_terms.wheel_limit_reset.
"""
from __future__ import annotations

import importlib.util as _ilu
import os
from pathlib import Path as _Path

# constants by path (inside a Terrain.py worker a package import of xterra_loco resolves to the organisers' copy)
_spec = _ilu.spec_from_file_location("_xt_actuator_curves_wl",
                                     str(_Path(__file__).resolve().parents[1] / "xterra_loco" / "actuator_curves.py"))
_xtc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_xtc)
_C = _xtc.constants()
SAT, VNL = float(_C.WHEEL_SATURATION_EFFORT), float(_C.WHEEL_NO_LOAD_SPEED)
FLOSS, B_MJCF = float(_C.WHEEL_JOINT_FRICTIONLOSS), float(_C.WHEEL_JOINT_DAMPING)


def target():
    w = os.environ.get("XT_WHEEL_W", "").strip()
    if not w:
        return None
    mode = os.environ.get("XT_WHEEL_MODE", "damping").strip() or "damping"
    if mode not in ("damping", "vnl"):
        raise SystemExit(f"XT_WHEEL_MODE={mode!r}: damping | vnl")
    return float(w), mode


def damping_for(w: float) -> float:
    return (SAT * (1.0 - w / VNL) - FLOSS) / w


def vnl_for(w: float, b: float = B_MJCF) -> float:
    return w / (1.0 - (FLOSS + b * w) / SAT)


def patch_model(m, w: float) -> None:
    import mujoco
    b = damping_for(w)
    for j in range(m.njnt):
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").endswith("_wheel_joint"):
            m.dof_damping[m.jnt_dofadr[j]] = b


_installed = False


def install() -> None:
    global _installed
    t = target()
    if _installed or t is None:
        return
    _installed = True
    w, mode = t
    if mode != "damping":
        return   # vnl: applied by ActuatorModel (scripts/_actuator.py)
    import mujoco
    fp, fs, comp = mujoco.MjModel.from_xml_path, mujoco.MjModel.from_xml_string, mujoco.MjSpec.compile

    def _fp(*a, **k):
        m = fp(*a, **k); patch_model(m, w); return m

    def _fs(*a, **k):
        m = fs(*a, **k); patch_model(m, w); return m

    def _comp(self, *a, **k):
        m = comp(self, *a, **k); patch_model(m, w); return m

    mujoco.MjModel.from_xml_path = staticmethod(_fp)
    mujoco.MjModel.from_xml_string = staticmethod(_fs)
    mujoco.MjSpec.compile = _comp
    print(f"[wheel_limit] eval wheels: W = {w:g} rad/s via damping {damping_for(w):.6f}", flush=True)
