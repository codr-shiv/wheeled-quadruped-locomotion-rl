"""Actuator torque-speed model for the sim2sim recorders (Terrain.py, sim2sim, eval, extreme-PS eval).

LEG joints (hip / thigh / calf) follow xTerra's MEASURED o40 curve (dyno data, 2026-11-24; the single
copy of the formula is ``xterra_loco/mjlab/assets/dhav1w/measured_curve.py``)::

    hip, thigh:  |tau| <= min(38.71, 53.34 - 0.9759 |dq| - 0.04997 dq^2),  0 for |dq| >= 24.3 rad/s
    calf (2:1):  twice the torque at half the speed (77.42 N.m plateau, 0 at 12.15 rad/s)

symmetric in driving and braking (xTerra: no braking data yet, mirror the motoring curve).
Checkpoints exported before the measured curve carry the old linear descriptor (``kind: dc_motor``,
40 / 80 N.m stall, 19.0315 / 9.51575 rad/s no-load) in deploy.yaml. That described the actuator
model they were TRAINED with, not the hardware, so under ``--actuator-model auto`` those leg entries
are mapped onto the measured curve, keeping any domain-randomisation scale on ``saturation_effort``
(``sat_measured = sat_yaml * 38.71 / 40``). ``--actuator-model dcmotor`` applies every descriptor
exactly as written (the old linear leg law), to reproduce results from before this change.

WHEELS keep mjlab's linear ``DcMotorActuator`` law bit-for-bit, from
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

import importlib.util
from pathlib import Path

import numpy as np

# The measured curve, loaded by file path: importing it as a package would run
# xterra_loco/mjlab/assets/__init__.py, which needs mjlab (not installed in the sim2sim env).
_CURVE_PY = (Path(__file__).resolve().parents[1]
             / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "measured_curve.py")
_spec = importlib.util.spec_from_file_location("_dhav1w_measured_curve", _CURVE_PY)
_curve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_curve)
measured_torque_limit = _curve.measured_torque_limit_np

# Linear leg descriptor written into deploy.yaml before the measured curve (old dhav1w_constants:
# EFFORT_HIP 40, HIP_NO_LOAD_SPEED 19.0315, knee x2 torque / 2 speed), JOINT-side (sat, v_nl).
_LEGACY_LEG_DC = {"_hip_joint": (40.0, 19.0315), "_thigh_joint": (40.0, 19.0315),
                  "_calf_joint": (80.0, 9.51575)}
_MEASURED_LEG = {"_hip_joint": (_curve.HIP_SAT, _curve.HIP_V_NL),
                 "_thigh_joint": (_curve.HIP_SAT, _curve.HIP_V_NL),
                 "_calf_joint": (_curve.KNEE_SAT, _curve.KNEE_V_NL)}


def _leg_key(joint_name: str):
    return next((k for k in _MEASURED_LEG if k in joint_name), None)

# Fallback table, mirroring xterra_loco/mjlab/assets/*/‌*_constants.py, used only
# when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a
# substring of the joint name. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # o40 gear-10 leg actuator, xTerra's measured curve (dhav1w_constants.py): plateau, zero speed
    "_hip_joint": (_curve.HIP_SAT, _curve.HIP_V_NL),     # 38.71, 24.3
    "_thigh_joint": (_curve.HIP_SAT, _curve.HIP_V_NL),   # 38.71, 24.3
    "_calf_joint": (_curve.KNEE_SAT, _curve.KNEE_V_NL),  # 77.42, 12.15: 2:1 reduction after the motor
    # Wheel: linear DC law. PLACEHOLDER until the DHAV-1W actuator report lands: 14 N.m stall is
    # measured. No-load 38.85 rad/s = the organisers' 33-35 rad/s actual top speed (2026-12-03; team patch
    # 2026-12-04, was 45.0): free spin 14(1 - 35/38.85) = 0.2 + 0.0339*35.
    "_wheel_joint": (14.0, 38.85),
}


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("auto", "dcmotor", "ideal"), default="auto",
        help="Torque limit law. 'auto' (default): legs on xTerra's measured o40 curve "
             "(old linear leg descriptors in deploy.yaml are mapped onto it), wheels on the "
             "linear DC curve. 'dcmotor': every joint exactly as the checkpoint's deploy.yaml "
             "describes it (old checkpoints: the pre-2026-11-24 linear leg law). 'ideal' forces "
             "the flat cap, which is what runs before 2026-07-23 used.")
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
        # legs follow xTerra's measured curve (|tau| <= curve(|dq|), driving and braking)
        self.measured = np.array(["_wheel_joint" not in jn for jn in joint_names])

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] in ("dc_motor", "measured_curve")
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                self.measured[i] = d_kind[i] == "measured_curve"
                leg = _leg_key(jn)
                if (leg is not None and d_kind[i] == "dc_motor"
                        and args.actuator_model == "auto"):
                    old_sat, old_vnl = _LEGACY_LEG_DC[leg]
                    if abs(self.v_nl[i] - old_vnl) < 1e-3:
                        # old linear leg descriptor -> the measured hardware curve; the ratio
                        # keeps a domain-randomisation scale applied to saturation_effort
                        hw_sat, hw_vnl = _MEASURED_LEG[leg]
                        self.sat[i] = self.sat[i] * hw_sat / old_sat
                        self.v_nl[i] = hw_vnl
                        self.measured[i] = True
                        self.source[i] = "deploy.yaml->measured"
                    else:
                        self.source[i] = "deploy.yaml(unrecognised linear leg law)"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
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
            m = a & self.measured
            if m.any():
                lim = np.minimum(measured_torque_limit(dq[m], self.sat[m], self.v_nl[m]), self.effort[m])
                hi[m], lo[m] = lim, -lim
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
        lines = [f"[INFO] Actuator model: torque-speed curves "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]
        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (round(float(self.effort[i]), 3), round(float(self.sat[i]), 3),
                   round(float(self.v_nl[i]), 4), self.source[i], bool(self.measured[i]))
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src, meas), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if np.isfinite(sat) and meas:
                lines.append(
                    f"         {label:<20s} MEASURED curve  plateau={min(sat, eff):6.2f} N.m  "
                    f"zero torque at {v_nl:6.2f} rad/s (drive and brake)  [{src}]")
            elif np.isfinite(sat):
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
