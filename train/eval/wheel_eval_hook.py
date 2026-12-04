"""Opt-in evaluator hook for altered wheel max-speed physics (active only when XT_EVAL_WHEEL_WMAX is set).

Supports two evaluation modes via XT_EVAL_WHEEL_MODE:
  * "damping" (default): raises wheel dof_damping so free-spin matches W_max while keeping v_nl = WHEEL_NO_LOAD_SPEED (38.85).
  * "vnl": lowers wheel ActuatorModel.v_nl so motor curve + nominal damping equilibrates at W_max.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import os
from pathlib import Path
import importlib.util as _ilu

_REPO = Path(__file__).resolve().parents[2]


def _load_constants():
    spec = _ilu.spec_from_file_location(
        "_xt_actuator_curves_eval",
        str(_REPO / "xterra_loco" / "actuator_curves.py"),
    )
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.constants()


def _bw_for_wmax(C, w_max: float) -> float:
    return (C.WHEEL_SATURATION_EFFORT * (1.0 - w_max / C.WHEEL_NO_LOAD_SPEED) - C.WHEEL_JOINT_FRICTIONLOSS) / w_max


def _vnl_for_wmax(C, w_max: float) -> float:
    drag = C.WHEEL_JOINT_FRICTIONLOSS + C.WHEEL_JOINT_DAMPING * w_max
    return w_max / (1.0 - drag / C.WHEEL_SATURATION_EFFORT)


def install_from_env() -> tuple[float, str] | None:
    raw = os.environ.get("XT_EVAL_WHEEL_WMAX", "").strip()
    if not raw:
        return None
    w_max = float(raw)
    mode = os.environ.get("XT_EVAL_WHEEL_MODE", "damping").strip().lower() or "damping"
    if mode not in ("damping", "vnl"):
        raise ValueError(f"unsupported XT_EVAL_WHEEL_MODE={mode!r}")

    import mujoco
    import numpy as np

    C = _load_constants()

    def _patch_model(m):
        if mode == "damping":
            bw = _bw_for_wmax(C, w_max)
            for jid in range(m.njnt):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                if name.endswith("_wheel_joint"):
                    m.dof_damping[int(m.jnt_dofadr[jid])] = bw
        return m

    if not getattr(mujoco.MjModel, "_xt_wheel_patched", False):
        orig_from_xml = mujoco.MjModel.from_xml_path
        orig_from_str = mujoco.MjModel.from_xml_string
        orig_compile = mujoco.MjSpec.compile

        def _patched_from_xml_path(path, *a, **kw):
            return _patch_model(orig_from_xml(path, *a, **kw))

        def _patched_from_xml_string(xml, *a, **kw):
            return _patch_model(orig_from_str(xml, *a, **kw))

        def _patched_compile(self, *a, **kw):
            return _patch_model(orig_compile(self, *a, **kw))

        mujoco.MjModel.from_xml_path = staticmethod(_patched_from_xml_path)
        mujoco.MjModel.from_xml_string = staticmethod(_patched_from_xml_string)
        mujoco.MjSpec.compile = _patched_compile
        mujoco.MjModel._xt_wheel_patched = True

    if mode == "vnl":
        import _actuator as _act_mod
        if not getattr(_act_mod.ActuatorModel, "_xt_wheel_vnl_patched", False):
            orig_init = _act_mod.ActuatorModel.__init__
            vnl = _vnl_for_wmax(C, w_max)

            def _patched_init(self, joint_names, effort_limit, deploy_cfg, args):
                orig_init(self, joint_names, effort_limit, deploy_cfg, args)
                for i, jn in enumerate(self.names):
                    if jn.endswith("_wheel_joint"):
                        self.v_nl[i] = vnl
                with np.errstate(invalid="ignore", divide="ignore"):
                    self.v_corner = np.where(
                        self.active, self.v_nl * (1.0 + self.effort / self.sat), np.inf
                    )

            _act_mod.ActuatorModel.__init__ = _patched_init
            _act_mod.ActuatorModel._xt_wheel_vnl_patched = True

    raw_vx = os.environ.get("XT_VIEW_VX", "").strip()
    if raw_vx:
        import mujoco.viewer as _mj_v
        if not getattr(_mj_v, "_xt_vx_patched", False):
            _orig_lp = _mj_v.launch_passive
            _steps = int(round(float(raw_vx) * 2.0))

            def _patched_lp(*a, **kw):
                v = _orig_lp(*a, **kw)
                cb = kw.get("key_callback")
                if cb is not None:
                    key = 265 if _steps >= 0 else 264  # UP (+0.5 m/s) / DOWN (-0.5 m/s)
                    for _ in range(abs(_steps)):
                        cb(key)
                return v

            _mj_v.launch_passive = _patched_lp
            _mj_v._xt_vx_patched = True

    return w_max, mode
