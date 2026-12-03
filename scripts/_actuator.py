"""Actuator torque-speed model for the sim2sim recorders.

Reproduces mjlab's ``DcMotorActuator`` law bit-for-bit, from
``mjlab/actuator/dc_actuator.py::dc_motor_clip``::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
    tau      = clamp(tau_desired, tau_min, tau_max)

The law is asymmetric, so a symmetric magnitude cap cannot express it: at the
no-load speed the motor can still BRAKE at full torque but can no longer DRIVE
at all. The achievable region in (dq, tau) is a parallelogram clipped by
+-effort_limit, not a rectangle.

Everything here is JOINT-side -- the space mjlab clips in. A geared joint such
as the DHAV-1 knee (2:1 after the actuator) reports 2x the motor torque and
half the motor speed.
"""

from __future__ import annotations

import argparse

import numpy as np

# Fallback table, used only when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a substring
# of the joint name; values are JOINT-side (sat, v_nl), all from dhav1w_constants.py (single source of truth).
# Loaded by PATH (this repo's xterra_loco/actuator_curves.py, which reads dhav1w_constants.py by path): inside the
# organisers' Terrain.py worker a package import of xterra_loco resolves to THEIR copy (their repo is the cwd there).
import importlib.util as _ilu  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_spec = _ilu.spec_from_file_location("_xt_actuator_curves_repo",
                                     str(_Path(__file__).resolve().parents[1] / "xterra_loco" / "actuator_curves.py"))
_xtc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_xtc)
_C = _xtc.constants()
# Evaluation wheel top speed (XT_WHEEL_W / XT_WHEEL_MODE, scripts/_wheel_limit.py; unset = unchanged). By path too.
_wspec = _ilu.spec_from_file_location("_xt_wheel_limit_repo", str(_Path(__file__).resolve().parent / "_wheel_limit.py"))
_wl = _ilu.module_from_spec(_wspec)
_wspec.loader.exec_module(_wl)
_wl.install()

_FALLBACK_DC = {
    "_hip_joint": (_C.EFFORT_HIP, _C.HIP_NO_LOAD_SPEED),
    "_thigh_joint": (_C.EFFORT_HIP, _C.HIP_NO_LOAD_SPEED),
    "_calf_joint": (_C.EFFORT_KNEE, _C.KNEE_NO_LOAD_SPEED),   # KNEE_REDUCTION after the motor
    # The wheel dyno curve is not published yet ("wheel curve to follow"): DC law from the constants.
    "_wheel_joint": (_C.WHEEL_SATURATION_EFFORT, _C.WHEEL_NO_LOAD_SPEED),
}


# Official XTerra leg-actuator curve (o40, G = 10; organisers' torque-sensor sweep, P50 fit, posted 2026-11-27), the
# same implementation the training actuator uses (xterra_loco/actuator_curves.py):
#   "xterra2026"         motoring = the curve, braking = the curve flipped (Review Meet 1). = the TRAINING law.
#   "xterra2026_dcbrake" motoring = the curve, braking = the DC law's limit: the law best_s2 was trained on,
#                        kept only to compare against that baseline.
XT2026_LAWS = ("xterra2026", "xterra2026_dcbrake")
xt2026_motoring = _xtc.motoring_np


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("xterra2026",), default="xterra2026",
        help="Leg torque law: 'xterra2026' = the organisers' posted o40 leg curve with flipped braking (= training). "
             "The only law (user 2026-12-03: the new motor curve everywhere, never the DC law); the wheels keep their "
             "own wheel-motor spec.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.source = ["none"] * n

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] == "dc_motor"
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        # The retired linear law's numbers in a deploy.yaml would scale the curve by 40 / 38.71 (xt_scale below):
        # refuse, never silently over-power an old export (user 2026-12-02: the posted curve everywhere).
        if getattr(args, "actuator_model", "") in XT2026_LAWS:
            for i, jn in enumerate(self.names):
                k = _C.KNEE_REDUCTION if "_calf_joint" in jn else 1.0
                if any(t in jn for t in ("_hip_joint", "_thigh_joint", "_calf_joint")) and i < len(d_vnl) \
                        and d_vnl[i] is not None and abs(float(d_vnl[i]) - _C.RETIRED_LEG_NO_LOAD_SPEED / k) < 1e-6:
                    raise SystemExit(f"[_actuator] {jn}: deploy.yaml carries the RETIRED linear law "
                                     f"(velocity_limit {d_vnl[i]}): upgrade it first with "
                                     f"python scripts/motor_curve_upgrade.py <export dir>")

        _wt = _wl.target()
        if _wt is not None and _wt[1] == "vnl":   # wheel top speed as a slower wheel motor (MJCF damping kept)
            for i, jn in enumerate(self.names):
                if "_wheel_joint" in jn and np.isfinite(self.v_nl[i]):
                    self.v_nl[i] = _wl.vnl_for(_wt[0])
        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        # Official measured leg curve (test-only): per-joint gear ratio and the scale of this joint's effort
        # cap against the nominal 40 / 80 N.m (Terrain.py's DR scales the effort; the curve scales with it).
        self.law = getattr(args, "actuator_model", "xterra2026") or "xterra2026"
        if self.law != "xterra2026":   # user 2026-12-03: the posted leg curve everywhere, never the DC law
            raise SystemExit(f"[_actuator] leg law {self.law!r} refused: only 'xterra2026' (the posted o40 curve)")
        self.xt_ratio = np.full(n, np.nan)
        self.xt_scale = np.ones(n)
        if self.law in XT2026_LAWS:
            for i, jn in enumerate(self.names):
                for key, (ratio, nominal) in _xtc.nominal().items():
                    if key in jn:
                        self.xt_ratio[i] = ratio
                        self.xt_scale[i] = float(self.effort[i]) / nominal
                        self.source[i] = self.law
        # Corner speed where the sloped curve meets the continuous cap.
        with np.errstate(invalid="ignore", divide="ignore"):
            self.v_corner = np.where(
                self.active, self.v_nl * (1.0 + self.effort / self.sat), np.inf)

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        hi = self.effort.copy()
        lo = -self.effort.copy()
        if self.any_dc:
            a = self.active
            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])
            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])
            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
        if self.law in XT2026_LAWS:
            leg = np.isfinite(self.xt_ratio)
            braking = "flipped" if self.law == "xterra2026" else "dc"
            lo[leg], hi[leg] = _xtc.limits_np(dq[leg], self.xt_ratio[leg], self.xt_scale[leg], braking=braking,
                                              dc_brake=(lo[leg], hi[leg]))
        return lo, hi

    def clip(self, tau_desired, dq):
        """Apply the torque-speed limit. Returns (tau_applied, tau_min, tau_max)."""
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        if not self.any_dc:
            return ("[INFO] Actuator model: ideal PD (flat effort cap), "
                    "no torque-speed droop.")
        srcs = sorted({s for s in self.source if s != "none"})
        lines = [f"[INFO] Actuator model: DC motor torque-speed curve "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]
        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (round(float(self.effort[i]), 3), round(float(self.sat[i]), 3),
                   round(float(self.v_nl[i]), 4), self.source[i])
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if np.isfinite(sat):
                v_corner = v_nl * (1.0 + eff / sat)
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)
