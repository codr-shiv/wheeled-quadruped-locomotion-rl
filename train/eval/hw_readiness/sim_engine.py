"""High-fidelity MuJoCo rollout engine for the 236-scenario DHAV-1W readiness suite.

Reuses the repository's exact sim2sim & deployment contracts:
  - scripts/eval_policy_dhav1w.py (build_runtime, index_model)
  - scripts/sim2sim_mujoco_dhav1w.py (_rot_from_quat, root_link_lin_vel_b, _policy_input)
  - scripts/_actuator.py (ActuatorModel: xterra2026, xterra2026_dcbrake, auto, ideal)
  - scripts/_contacts.py (ContactProbe)
  - scripts/_scene_builder.py (flat / uneven / stairs / custom ramp & obstacle scenes)
  - scripts/deploy_audit.py (collision_pairs, pair_distance, polygon_margin)
  - train/eval/terrain_ramps.py (ramp_course continuous box ramp geometry)
  - train/eval/torque_rms_probe.py (window_rms_max, motor-side knee reduction)
"""
from __future__ import annotations

import collections
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO / "scripts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _scene_builder as scenebuild
import deploy_audit as da
import eval_policy_dhav1w as ev
import sim2sim_mujoco_dhav1w as drv
from _actuator import ActuatorModel
from _contacts import ContactProbe
from train.eval.terrain_ramps import ramp_course
from train.eval.torque_rms_probe import KINDS, PEAK, RED, window_rms_max
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C

FALL_TILT_RAD = math.radians(70.0)
G = 9.81
WHEEL_COLS = tuple(drv.WHEEL_COLUMN_IDX)
LEG_COLS = tuple(i for i in range(16) if i not in WHEEL_COLS)


@dataclass
class TipControlConfig:
    """Diagnostic pitch/roll-rate & tilt governor wrapper (used when no separate --tip-control-policy is provided)."""
    enabled: bool = False
    pitch_trig_rad: float = math.radians(14.0)
    roll_trig_rad: float = math.radians(14.0)
    rate_trig_rad_s: float = 1.6
    release_tilt_rad: float = math.radians(8.0)
    release_rate_rad_s: float = 0.8
    hold_s: float = 0.4
    release_ramp_s: float = 0.8
    cap_vx_mps: float = 2.0
    cap_wz_rad_s: float = 0.6


@dataclass
class SimScenarioSpec:
    """Complete physical, command, sensor, actuator, and wrapper specification for one rollout."""
    scenario_id: str
    title: str
    category: str
    phase: str          # A..H
    priority: str       # P0..P3
    duration: float = 10.0
    window: tuple[float, float] = (3.0, 10.0)
    cmd_kind: str = "const"
    cmd_params: dict[str, Any] = field(default_factory=dict)
    cmd_ref: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Payload: (kg, x, y, z) in base frame
    payload: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # Terrain: "flat" | "uneven:0.05" | "bump:0.06:3.0" | "bumps:0.06" | "ramp:25:8:6:8"
    terrain: str = "flat"
    spawn_yaw: float = 0.0
    # Sustained slope via tilted gravity: (angle_deg, uphill_dir_deg)
    slope: tuple[float, float] | None = None
    # Friction: scalar or 4-tuple (FL, FR, RL, RR)
    mu: float | tuple[float, float, float, float] | None = None
    mu_switch: tuple[float, float] | None = None  # (t_switch, new_mu)
    mu_spin: float | None = None
    mu_roll: float | None = None
    # Disturbances: list of dicts {t, dur, body, force:(fx,fy,fz), point:(px,py,pz)|None, torque:(tx,ty,tz)|None}
    forces: list[dict[str, Any]] = field(default_factory=list)
    # Actuator & PD / dynamics
    actuator_model: str = "xterra2026"
    effort_scale: float = 1.0
    effort_dip: tuple[float, float, float] | None = None  # (t0, t1, scale)
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    joint_damping_scale: float = 1.0
    frictionloss_scale: float = 1.0
    link_mass_scale: float = 1.0
    torque_lag_tau: float = 0.0  # first-order actuator bandwidth filter [s]
    # Sensor & timing faults
    gyro_noise: float = 0.0
    grav_noise: float = 0.0
    enc_noise: float = 0.0
    jvel_noise: float = 0.0
    enc_bias_all: float = 0.0
    enc_bias_single: tuple[int, float] | None = None  # (joint_idx, bias_rad)
    obs_delay_ticks: int = 0
    imu_tau: float = 0.0
    jitter_ticks: int = 0        # random 0..jitter_ticks extra obs delay
    ctrl_jitter_steps: int = 0   # physics-step jitter on control decimation
    miss_cycles: tuple[float, int] | None = None  # (t_start, n_missed_ticks)
    sensor_spike: tuple[float, int, float] | None = None  # (t_start, n_ticks, gyro_spike_rad_s)
    inject_nan_at: float | None = None
    # Physics / sim2sim overrides
    sim_dt_override: float | None = None
    integrator: str | None = None      # "euler" | "implicitfast" | "rk4"
    condim_override: int | None = None
    solref_override: tuple[float, float] | None = None
    solimp_override: tuple[float, float, float] | None = None
    wheel_radius_delta: float = 0.0
    # Wrapper / policy modes
    policy_mode: str = "submission"  # "submission" | "raw" | "tip_control" | "stochastic"
    tip_control: TipControlConfig = field(default_factory=TipControlConfig)
    # Evaluation expectations
    expect_fall: bool = False       # True for deliberate knockover / fall-detector test REC_08
    expect_nan_fault: bool = False  # True for REC_09 NaN fail-safe test
    advisory_only: bool = False     # True for P3 exploratory or baseline known-fall reproduction
    seeds: list[int] = field(default_factory=lambda: [0])
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Command profile generators
# --------------------------------------------------------------------------- #
def build_cmd_fn(kind: str, params: dict[str, Any], seed: int = 0) -> Callable[[float], tuple[float, float, float]]:
    if kind == "const":
        vx = float(params.get("vx", 0.0))
        vy = float(params.get("vy", 0.0))
        wz = float(params.get("wz", 0.0))
        return lambda t: (vx, vy, wz)

    if kind == "ramp":
        vx = float(params.get("vx", 0.0))
        vy = float(params.get("vy", 0.0))
        wz = float(params.get("wz", 0.0))
        t0 = float(params.get("t0", 0.5))
        tr = max(1e-3, float(params.get("t_ramp", 1.0)))
        def _f(t: float):
            a = min(max((t - t0) / tr, 0.0), 1.0)
            return (vx * a, vy * a, wz * a)
        return _f

    if kind == "steps":
        segs = params["segs"]  # list of (t_start, (vx, vy, wz))
        def _f(t: float):
            c = (0.0, 0.0, 0.0)
            for ts, cmd in segs:
                if t >= ts:
                    c = tuple(float(x) for x in cmd)
            return c
        return _f

    if kind == "cycles":
        hi = tuple(float(x) for x in params["hi"])
        lo = tuple(float(x) for x in params["lo"])
        period = float(params.get("period", 4.0))
        t0 = float(params.get("t0", 1.0))
        def _f(t: float):
            if t < t0:
                return (0.0, 0.0, 0.0)
            phase = ((t - t0) % period) / period
            return hi if phase < 0.5 else lo
        return _f

    if kind == "dropout":
        base_cmd = tuple(float(x) for x in params["cmd"])
        t_drop = float(params["t_drop"])
        dur_drop = float(params["dur_drop"])
        t_ramp = float(params.get("t_ramp", 1.0))
        def _f(t: float):
            if t_drop <= t < t_drop + dur_drop:
                return (0.0, 0.0, 0.0)
            a = min(max((t - 0.5) / max(1e-3, t_ramp), 0.0), 1.0)
            return (base_cmd[0] * a, base_cmd[1] * a, base_cmd[2] * a)
        return _f

    if kind == "random_bounded":
        rng = np.random.default_rng(seed + 777)
        interval = float(params.get("interval", 2.0))
        n_seg = int(params.get("n_seg", 20))
        vx_rng = params.get("vx", (-1.0, 4.5))
        vy_rng = params.get("vy", (-0.8, 0.8))
        wz_rng = params.get("wz", (-1.0, 1.0))
        table = [
            (
                float(rng.uniform(*vx_rng)),
                float(rng.uniform(*vy_rng)),
                float(rng.uniform(*wz_rng)),
            )
            for _ in range(n_seg)
        ]
        def _f(t: float):
            if t < 0.5:
                return (0.0, 0.0, 0.0)
            idx = min(len(table) - 1, int((t - 0.5) / interval))
            return table[idx]
        return _f

    if kind == "duty_cycle":
        # Realistic multi-phase mission: stand -> cruise -> turn L -> top speed -> brake -> lateral -> turn R -> stop
        segs = [
            (0.0, (0.0, 0.0, 0.0)),
            (2.0, (2.5, 0.0, 0.0)),
            (8.0, (3.0, 0.0, 0.7)),
            (15.0, (5.0, 0.0, 0.0)),
            (24.0, (1.5, 0.0, 0.0)),
            (29.0, (0.0, 0.7, 0.0)),
            (35.0, (3.0, 0.0, -0.7)),
            (42.0, (4.5, 0.0, 0.0)),
            (50.0, (0.0, 0.0, 0.0)),
            (54.0, (-1.0, 0.0, 0.0)),
            (58.0, (0.0, 0.0, 0.0)),
        ]
        return build_cmd_fn("steps", {"segs": segs}, seed)

    raise ValueError(f"Unknown cmd_kind: {kind}")


# --------------------------------------------------------------------------- #
# Scene builder supporting flat, uneven, bumps, and 3D continuous ramps
# --------------------------------------------------------------------------- #
def _build_custom_scene_xml(terrain: str, seed: int) -> str:
    if terrain == "flat":
        return scenebuild.build_flat_scene("dhav1w")

    if terrain.startswith("uneven:"):
        amp = float(terrain.split(":", 1)[1])
        return scenebuild.build_uneven_scene(amplitude=amp, seed=seed, robot="dhav1w")

    if terrain.startswith("bump:"):
        # bump:<height_m>:<x_pos>
        parts = terrain.split(":")
        h = float(parts[1])
        x0 = float(parts[2]) if len(parts) > 2 else 4.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geom = (
            f'    <geom name="iso_bump_0" type="box" size="0.22 3.0 {h / 2:.4f}" '
            f'pos="{x0:.3f} 0 {h / 2:.4f}" rgba="0.6 0.4 0.3 1" contype="1" conaffinity="1"/>\n'
        )
        return xml.replace("  </worldbody>", geom + "  </worldbody>", 1)

    if terrain.startswith("bumps:"):
        # Repeated uneven obstacles spaced along +x
        h = float(terrain.split(":", 1)[1])
        rng = np.random.default_rng(seed + 101)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(18):
            xk = 3.0 + k * 2.2
            yk = float(rng.uniform(-0.8, 0.8))
            hk = h * float(rng.uniform(0.7, 1.0))
            geoms.append(
                f'    <geom name="rep_bump_{k}" type="box" size="0.20 2.5 {hk / 2:.4f}" '
                f'pos="{xk:.3f} {yk:.3f} {hk / 2:.4f}" rgba="0.55 0.45 0.35 1" contype="1" conaffinity="1"/>'
            )
        return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)

    if terrain.startswith("dense_10cm"):
        # Dense staggered 10 cm obstacle gauntlet (asymmetrical wheel hits + full-width curbs)
        parts = terrain.split(":")
        n_rows = int(parts[1]) if len(parts) > 1 else 24
        rng = np.random.default_rng(seed + 202)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(n_rows):
            xk = 2.4 + k * 1.15
            if k % 4 == 0:
                # Full-width 10 cm curb
                geoms.append(
                    f'    <geom name="d10_bar_{k}" type="box" size="0.16 2.8 0.0500" '
                    f'pos="{xk:.3f} 0.0 0.0500" rgba="0.72 0.35 0.25 1" contype="1" conaffinity="1"/>'
                )
            else:
                # Staggered asymmetrical left/right 10 cm blocks so left & right legs hit asynchronously
                yk = (0.28 if k % 2 == 1 else -0.28) + float(rng.uniform(-0.12, 0.12))
                sx = float(rng.uniform(0.14, 0.22))
                sy = float(rng.uniform(0.45, 0.85))
                hk = float(rng.uniform(0.085, 0.10))
                geoms.append(
                    f'    <geom name="d10_blk_{k}" type="box" size="{sx:.3f} {sy:.3f} {hk / 2:.4f}" '
                    f'pos="{xk:.3f} {yk:.3f} {hk / 2:.4f}" rgba="0.60 0.40 0.25 1" contype="1" conaffinity="1"/>'
                )
        return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)

    if terrain.startswith("hard_gauntlet:"):
        # Combined hard environment: many 10 cm obstacles on run-up -> ramp up to angle_deg -> plateau 10 cm obstacles
        angle = float(terrain.split(":", 1)[1])
        rng = np.random.default_rng(seed + 303)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(10):
            xk = 2.5 + k * 1.15
            yk = (0.25 if k % 2 == 0 else -0.25) + float(rng.uniform(-0.10, 0.10))
            hk = 0.10 if k % 3 == 0 else float(rng.uniform(0.085, 0.10))
            sy = 2.6 if k % 3 == 0 else 0.70
            y_pos = 0.0 if k % 3 == 0 else yk
            geoms.append(
                f'    <geom name="hg_pre_{k}" type="box" size="0.16 {sy:.2f} {hk / 2:.4f}" '
                f'pos="{xk:.3f} {y_pos:.3f} {hk / 2:.4f}" rgba="0.65 0.35 0.25 1" contype="1" conaffinity="1"/>'
            )
        rlen, plat, start_x = 7.0, 5.5, 14.5
        ramp_geoms, _ = ramp_course([angle], rlen, plat, start_x, width=12.0, mat="stair")
        geoms.extend(ramp_geoms)
        # Add 10 cm obstacles on the top plateau of the ramp
        plat_z = rlen * math.sin(math.radians(angle))
        plat_x0 = start_x + rlen * math.cos(math.radians(angle)) + 0.8
        for k in range(3):
            xk = plat_x0 + k * 1.3
            geoms.append(
                f'    <geom name="hg_top_{k}" type="box" size="0.15 2.5 0.0500" '
                f'pos="{xk:.3f} 0.0 {plat_z + 0.0500:.4f}" rgba="0.75 0.30 0.25 1" contype="1" conaffinity="1"/>'
            )
        return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)

    if terrain.startswith("slope_bumps:"):
        # Repeated 10 cm staggered obstacles for tilted-gravity slope scenarios
        parts = terrain.split(":")
        h = float(parts[2]) if len(parts) > 2 else 0.10
        rng = np.random.default_rng(seed + 404)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(18):
            xk = 2.6 + k * 1.35
            yk = (0.24 if k % 2 == 0 else -0.24) + float(rng.uniform(-0.10, 0.10))
            sy = 2.5 if k % 3 == 0 else 0.75
            y_pos = 0.0 if k % 3 == 0 else yk
            hk = h * float(rng.uniform(0.85, 1.0))
            geoms.append(
                f'    <geom name="sb_bump_{k}" type="box" size="0.16 {sy:.2f} {hk / 2:.4f}" '
                f'pos="{xk:.3f} {y_pos:.3f} {hk / 2:.4f}" rgba="0.60 0.40 0.30 1" contype="1" conaffinity="1"/>'
            )
        return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)

    if terrain.startswith("ramp:"):
        # ramp:<angle_deg>:<ramp_len>:<plateau>:<start_x>
        parts = terrain.split(":")
        angle = float(parts[1])
        rlen = float(parts[2]) if len(parts) > 2 else 8.0
        plat = float(parts[3]) if len(parts) > 3 else 6.0
        start_x = float(parts[4]) if len(parts) > 4 else 8.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms, _ = ramp_course([angle], rlen, plat, start_x, width=12.0, mat="stair")
        return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)

    raise ValueError(f"Unsupported terrain spec: {terrain}")


def load_scenario_model(spec: SimScenarioSpec, seed: int) -> mujoco.MjModel:
    xml_str = _build_custom_scene_xml(spec.terrain, seed)
    xml_dir = scenebuild.ROBOTS["dhav1w"][0]
    tmp_name = f"_scene_hwread_{os.getpid()}_{seed}_{abs(hash(spec.scenario_id)) % 100000}.xml"
    tmp_path = xml_dir / tmp_name
    tmp_path.write_text(xml_str)
    try:
        kg, px, py, pz = spec.payload
        if kg > 0.0:
            mspec = mujoco.MjSpec.from_file(str(tmp_path))
            body = mspec.body("base").add_body(name="eval_payload", pos=[px, py, pz])
            g = body.add_geom(
                name="eval_payload_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.1, 0.08, 0.04],
                contype=0,
                conaffinity=0,
            )
            g.mass = float(kg)
            model = mspec.compile()
        else:
            model = mujoco.MjModel.from_xml_path(str(tmp_path))
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Apply physics & dynamics overrides
    if spec.sim_dt_override is not None:
        model.opt.timestep = float(spec.sim_dt_override)
    if spec.integrator is not None:
        imap = {
            "euler": mujoco.mjtIntegrator.mjINT_EULER,
            "rk4": mujoco.mjtIntegrator.mjINT_RK4,
            "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
            "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        }
        model.opt.integrator = int(imap[spec.integrator.lower()])

    wheel_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    if spec.mu is not None:
        mus = (spec.mu,) * 4 if isinstance(spec.mu, (int, float)) else tuple(spec.mu)
        for g, mval in zip(wheel_gids, mus):
            model.geom_friction[g, 0] = float(mval)
    if spec.mu_spin is not None:
        for g in wheel_gids:
            model.geom_friction[g, 1] = float(spec.mu_spin)
    if spec.mu_roll is not None:
        for g in wheel_gids:
            model.geom_friction[g, 2] = float(spec.mu_roll)
    if spec.condim_override is not None:
        for g in wheel_gids:
            model.geom_condim[g] = int(spec.condim_override)
    if spec.solref_override is not None:
        model.geom_solref[:, 0] = float(spec.solref_override[0])
        model.geom_solref[:, 1] = float(spec.solref_override[1])
    if spec.solimp_override is not None:
        model.geom_solimp[:, :3] = [float(x) for x in spec.solimp_override]
    if abs(spec.wheel_radius_delta) > 0.0:
        for g in wheel_gids:
            model.geom_size[g, 0] = max(0.04, float(model.geom_size[g, 0]) + float(spec.wheel_radius_delta))

    if abs(spec.joint_damping_scale - 1.0) > 1e-6:
        model.dof_damping[6:] *= float(spec.joint_damping_scale)
    if abs(spec.frictionloss_scale - 1.0) > 1e-6:
        model.dof_frictionloss[6:] *= float(spec.frictionloss_scale)
    if abs(spec.link_mass_scale - 1.0) > 1e-6:
        model.body_mass[1:] *= float(spec.link_mass_scale)
        model.body_inertia[1:] *= float(spec.link_mass_scale)

    if spec.slope is not None:
        th, ph = math.radians(spec.slope[0]), math.radians(spec.slope[1])
        g0 = float(np.linalg.norm(model.opt.gravity))
        model.opt.gravity[:] = (
            -g0 * math.sin(th) * math.cos(ph),
            -g0 * math.sin(th) * math.sin(ph),
            -g0 * math.cos(th),
        )

    return model


# --------------------------------------------------------------------------- #
# Full rollout with every sensor / timing / actuator / wrapper hook
# --------------------------------------------------------------------------- #
def _quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _compute_tracking_stats(t: np.ndarray, actual: np.ndarray, cmd: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if not mask.any():
        return {"rmse": float("nan"), "mae": float("nan"), "steady_err": float("nan"), "peak_err": float("nan"), "overshoot": 0.0, "settling_s": None}
    err = actual[mask] - cmd[mask]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    peak_err = float(np.max(np.abs(err)))
    n_ss = max(1, len(err) // 4)
    steady_err = float(np.mean(err[-n_ss:]))
    # Overshoot & settling time relative to final command
    c_final = float(cmd[mask][-1])
    overshoot = 0.0
    if abs(c_final) > 0.1:
        sgn = 1.0 if c_final > 0 else -1.0
        peak_val = float(np.max(sgn * actual[mask]))
        overshoot = max(0.0, peak_val - abs(c_final))
    tol = max(0.15, 0.15 * abs(c_final))
    outside = np.nonzero(np.abs(err) > tol)[0]
    settling_s = float(t[mask][outside[-1]] - t[mask][0]) if len(outside) else 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "steady_err": round(steady_err, 4),
        "peak_err": round(peak_err, 4),
        "overshoot": round(overshoot, 4),
        "settling_s": round(settling_s, 3),
    }


def run_single_rollout(
    spec: SimScenarioSpec,
    seed: int,
    policy_path: Path,
    deploy_path: Path,
    raw_policy_path: Path | None = None,
    tip_control_policy_path: Path | None = None,
    stochastic_std: list[float] | None = None,
    continuous_torque_nm: float | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute one seeded MuJoCo rollout and return the full plan-mandated metric record."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

    # Select which policy artifact to load
    active_policy = policy_path
    used_diagnostic_tip_wrapper = False
    if spec.policy_mode == "raw" and raw_policy_path is not None and raw_policy_path.is_file():
        active_policy = raw_policy_path
    elif spec.policy_mode == "tip_control":
        if tip_control_policy_path is not None and tip_control_policy_path.is_file():
            active_policy = tip_control_policy_path
        else:
            used_diagnostic_tip_wrapper = True

    act_args = type("A", (), {"actuator_model": spec.actuator_model, "actuator_report": False})()
    rt = ev.build_runtime(spec.scenario_id, str(active_policy), str(deploy_path), False, None, actuator_args=act_args)
    rt.spawn_yaw = float(spec.spawn_yaw)
    rt.kp = rt.kp * float(spec.kp_scale)
    rt.kd = rt.kd * float(spec.kd_scale)
    base_effort = rt.effort.copy() * float(spec.effort_scale)
    dep_cfg = drv._resolve_deploy_cfg(str(active_policy), str(deploy_path))
    rt.actuator = ActuatorModel(drv.POLICY_JOINT_NAMES, base_effort, dep_cfg, act_args)

    model = load_scenario_model(spec, seed)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    base = idx.base_id
    mass = float(mujoco.mj_getTotalmass(model))
    wheel_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    wheel_set = set(wheel_gids)
    wheel_r = np.array([float(model.geom_size[g][0]) for g in wheel_gids])
    trunk_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    pairs = da.collision_pairs(model)
    rbound = model.geom_rbound[pairs]
    # Left-vs-right leg clearance pairs (thigh/calf/wheel collision geoms between {FL, RL} and {FR, RR})
    _geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    _left_leg_gids = [
        g for g, nm in enumerate(_geom_names)
        if nm.startswith(("FL_", "RL_")) and "collision" in nm and any(k in nm for k in ("thigh", "calf", "wheel"))
    ]
    _right_leg_gids = [
        g for g, nm in enumerate(_geom_names)
        if nm.startswith(("FR_", "RR_")) and "collision" in nm and any(k in nm for k in ("thigh", "calf", "wheel"))
    ]
    lr_pairs = [(a, b) for a in _left_leg_gids for b in _right_leg_gids]
    lr_wheel_bid_pairs = [
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "FL_wheel"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "FR_wheel"),
        ),
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "RL_wheel"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "RR_wheel"),
        ),
    ]
    fromto = np.zeros(6)
    scratch = mujoco.MjData(model)

    # Gravity-projected frame for CG polygon margin
    ghat = np.asarray(model.opt.gravity, dtype=float) / max(float(np.linalg.norm(model.opt.gravity)), 1e-9)
    e1 = np.array([1.0, 0.0, 0.0]) - ghat[0] * ghat
    e1 /= max(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(-ghat, e1)

    force_bodies = {}
    for f in spec.forces:
        bname = f.get("body", "base")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            raise ValueError(f"Unknown body {bname} in {spec.scenario_id}")
        force_bodies[bname] = bid

    # Duration scaling only when --fast is explicitly requested (always logged)
    duration = float(spec.duration)
    win_lo, win_hi = float(spec.window[0]), float(spec.window[1])
    if fast and duration > 12.0:
        scale_f = 12.0 / duration
        duration = 12.0
        win_lo, win_hi = win_lo * scale_f, min(duration, win_hi * scale_f)

    sim_dt = float(model.opt.timestep)
    base_decim = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(round(duration / sim_dt))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)

    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = math.cos(0.5 * rt.spawn_yaw)
    data.qpos[qadr + 4] = 0.0
    data.qpos[qadr + 5] = 0.0
    data.qpos[qadr + 6] = math.sin(0.5 * rt.spawn_yaw)
    for i in range(16):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    cmd_fn = build_cmd_fn(spec.cmd_kind, spec.cmd_params, seed)
    enc_bias = np.zeros(16, dtype=np.float32)
    if spec.enc_bias_all > 0.0:
        enc_bias = rng.uniform(-spec.enc_bias_all, spec.enc_bias_all, size=16).astype(np.float32)
        enc_bias[list(WHEEL_COLS)] = 0.0
    if spec.enc_bias_single is not None:
        jidx, bval = spec.enc_bias_single
        enc_bias[int(jidx)] += float(bval)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(16, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(16):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    tau_prev = np.zeros(16, dtype=np.float64)

    # Sensor delay & IMU low-pass state
    max_delay = int(spec.obs_delay_ticks) + int(spec.jitter_ticks)
    sens_buf: collections.deque = collections.deque(maxlen=max_delay + 1)
    imu_filt: dict[str, np.ndarray] = {}

    # Tip-control governor state
    tc = spec.tip_control
    tc_active = False
    tc_hold_until = -1.0
    tc_release_start = -1.0
    tc_triggers = 0

    # Friction switch tracking
    mu_switched = False
    dip_active = False

    # Time-series accumulators
    T_t, T_cmd, T_v, T_w, T_rpy, T_pz = [], [], [], [], [], []
    T_q, T_dq, T_act, T_tgt = [], [], [], []
    T_tau_req, T_tau_app, T_tau_lo, T_tau_hi = [], [], [], []
    T_fz, T_fric_util, T_slip, T_cg_margin, T_clear = [], [], [], [], []
    T_lr_clear, T_lr_wheel_sep = [], []
    T_inf_ms = []
    T_raw_clipped, T_wheel_clipped = [], []

    self_col_ticks = 0
    ground_touch_ticks = 0
    trunk_contact_ticks = 0
    nan_inf_faults = 0
    trip_events = 0
    in_trip = False
    fell = False
    fall_reason = ""
    t_fall = None

    acc_fz = np.zeros(4)
    acc_futil = 0.0
    acc_selfc = 0
    acc_ground = 0
    acc_trunk = 0
    cf6 = np.zeros(6)

    next_ctrl_step = 0
    ctrl_tick = 0
    miss_remaining = 0
    miss_triggered = False
    spike_remaining = 0
    spike_triggered = False
    nan_injected = False
    stoch_arr = np.asarray(stochastic_std, dtype=np.float32) if stochastic_std is not None else None

    for step in range(max_steps):
        sim_t = float(data.time)

        # Time-switched friction
        if spec.mu_switch is not None and not mu_switched and sim_t >= spec.mu_switch[0]:
            for g in wheel_gids:
                model.geom_friction[g, 0] = float(spec.mu_switch[1])
            mu_switched = True

        # Temporary effort dip (REC_07 saturation recovery)
        if spec.effort_dip is not None:
            d0, d1, dscale = spec.effort_dip
            now_dip = d0 <= sim_t < d1
            if now_dip != dip_active:
                dip_active = now_dip
                eff_now = base_effort * (dscale if dip_active else 1.0)
                rt.actuator = ActuatorModel(drv.POLICY_JOINT_NAMES, eff_now, dep_cfg, act_args)

        # Policy tick
        if step >= next_ctrl_step:
            jitter_s = int(rng.integers(-spec.ctrl_jitter_steps, spec.ctrl_jitter_steps + 1)) if spec.ctrl_jitter_steps > 0 else 0
            next_ctrl_step = step + max(1, base_decim + jitter_s)
            ctrl_tick += 1

            raw_cmd = np.asarray(cmd_fn(sim_t), dtype=np.float32)
            jpos_true = data.qpos[qpos_idx_arr].astype(np.float32)
            jvel_true = data.qvel[dof_idx_arr].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[base])
            _g = np.asarray(model.opt.gravity, dtype=np.float64)
            proj_grav_true = (rot.T @ (_g / max(float(np.linalg.norm(_g)), 1e-9))).astype(np.float32)
            ang_vel_true = (rot.T @ data.cvel[base][:3]).astype(np.float32)
            lin_vel_true = drv.root_link_lin_vel_b(data, base, rot)
            roll, pitch, yaw = _quat_to_rpy(data.xquat[base])

            # Sensor noise, bias, spikes, IMU filter lag, and observation delay
            av_obs = ang_vel_true.copy()
            pg_obs = proj_grav_true.copy()
            jp_obs = jpos_true + enc_bias
            jv_obs = jvel_true.copy()
            if spec.gyro_noise > 0:
                av_obs += rng.uniform(-spec.gyro_noise, spec.gyro_noise, size=3).astype(np.float32)
            if spec.grav_noise > 0:
                pg_obs += rng.uniform(-spec.grav_noise, spec.grav_noise, size=3).astype(np.float32)
            if spec.enc_noise > 0:
                jp_obs += rng.uniform(-spec.enc_noise, spec.enc_noise, size=16).astype(np.float32)
            if spec.jvel_noise > 0:
                jv_obs += rng.uniform(-spec.jvel_noise, spec.jvel_noise, size=16).astype(np.float32)
            if spec.sensor_spike is not None and not spike_triggered and sim_t >= spec.sensor_spike[0]:
                spike_triggered = True
                spike_remaining = int(spec.sensor_spike[1])
            if spike_remaining > 0:
                av_obs[0] += float(spec.sensor_spike[2])
                av_obs[1] += float(spec.sensor_spike[2]) * 0.5
                spike_remaining -= 1
            if spec.imu_tau > 0:
                alpha = rt.policy_dt / (spec.imu_tau + rt.policy_dt)
                if not imu_filt:
                    imu_filt["av"], imu_filt["pg"] = av_obs.copy(), pg_obs.copy()
                imu_filt["av"] += alpha * (av_obs - imu_filt["av"])
                imu_filt["pg"] += alpha * (pg_obs - imu_filt["pg"])
                av_obs, pg_obs = imu_filt["av"].copy(), imu_filt["pg"].copy()

            sens_buf.append((av_obs, pg_obs, jp_obs, jv_obs))
            eff_delay = int(spec.obs_delay_ticks) + (int(rng.integers(0, spec.jitter_ticks + 1)) if spec.jitter_ticks > 0 else 0)
            if len(sens_buf) > eff_delay:
                av_use, pg_use, jp_use, jv_use = sens_buf[-1 - eff_delay]
            else:
                av_use, pg_use, jp_use, jv_use = sens_buf[0]

            # Optional diagnostic tip-control governor
            cmd_eff = raw_cmd.copy()
            if used_diagnostic_tip_wrapper or tc.enabled:
                tilt_trig = abs(pitch) >= tc.pitch_trig_rad or abs(roll) >= tc.roll_trig_rad
                rate_trig = abs(float(ang_vel_true[0])) >= tc.rate_trig_rad_s or abs(float(ang_vel_true[1])) >= tc.rate_trig_rad_s
                if tilt_trig or rate_trig:
                    if not tc_active:
                        tc_triggers += 1
                    tc_active = True
                    tc_hold_until = sim_t + tc.hold_s
                    tc_release_start = -1.0
                elif tc_active and sim_t >= tc_hold_until:
                    if abs(pitch) <= tc.release_tilt_rad and abs(roll) <= tc.release_tilt_rad and max(abs(float(ang_vel_true[0])), abs(float(ang_vel_true[1]))) <= tc.release_rate_rad_s:
                        if tc_release_start < 0:
                            tc_release_start = sim_t
                        frac = min(1.0, (sim_t - tc_release_start) / max(1e-3, tc.release_ramp_s))
                        if frac >= 1.0:
                            tc_active = False
                        else:
                            cap_v = tc.cap_vx_mps + frac * (abs(float(cmd_eff[0])) - tc.cap_vx_mps)
                            cmd_eff[0] = np.clip(cmd_eff[0], -cap_v, cap_v)
                            cmd_eff[2] = np.clip(cmd_eff[2], -tc.cap_wz_rad_s, tc.cap_wz_rad_s)
                if tc_active and tc_release_start < 0:
                    cmd_eff[0] = np.clip(cmd_eff[0], -tc.cap_vx_mps, tc.cap_vx_mps)
                    cmd_eff[2] = np.clip(cmd_eff[2], -tc.cap_wz_rad_s, tc.cap_wz_rad_s)

            # Missed-cycle injection
            if spec.miss_cycles is not None and not miss_triggered and sim_t >= spec.miss_cycles[0]:
                miss_triggered = True
                miss_remaining = int(spec.miss_cycles[1])

            t_inf0 = time.perf_counter()
            if miss_remaining > 0:
                miss_remaining -= 1
                actions = last_action.copy()
                inf_ms = 0.0
            else:
                joint_pos_rel = jp_use - rt.default_joint_pos
                for j in WHEEL_COLS:
                    joint_pos_rel[j] = 0.0
                def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                    clip = rt.term_clips.get(name)
                    if clip is not None:
                        raw = np.clip(raw, clip[0], clip[1])
                    return raw * scale
                parts = [
                    _term("velocity_commands", cmd_eff),
                    _term("base_ang_vel", av_use, rt.ang_vel_scale),
                    _term("projected_gravity", pg_use),
                    _term("joint_pos_rel", joint_pos_rel),
                    _term("joint_vel_rel", jv_use, rt.joint_vel_scale),
                    _term("last_action", last_action),
                ]
                if rt.has_pose_cmd:
                    parts.append(_term("pose_commands", rt.cmd_pose))
                current_obs = np.concatenate(parts).astype(np.float32)

                if spec.inject_nan_at is not None and not nan_injected and sim_t >= spec.inject_nan_at:
                    nan_injected = True
                    current_obs[3] = np.nan

                if not np.all(np.isfinite(current_obs)):
                    nan_inf_faults += 1
                    # Fail-safe: hold safe default leg stance, zero wheels
                    actions = np.zeros(16, dtype=np.float32)
                    targets = rt.default_joint_pos.copy()
                    for j in WHEEL_COLS:
                        targets[j] = 0.0
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                else:
                    if not history_primed and rt.backfill_history:
                        obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
                    else:
                        obs_history = np.concatenate([current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs]])
                    history_primed = True
                    net_in = drv._policy_input(obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
                    with torch.inference_mode():
                        obs_t = torch.from_numpy(net_in).unsqueeze(0)
                        a_t = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                        actions = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                    if spec.policy_mode == "stochastic" and stoch_arr is not None:
                        actions = actions + rng.normal(0.0, stoch_arr).astype(np.float32)
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                    if not np.all(np.isfinite(actions)):
                        nan_inf_faults += 1
                        actions = np.zeros(16, dtype=np.float32)
                    raw_clip_hit = np.zeros(16, dtype=bool)
                    if rt.raw_action_clip is not None:
                        raw_clip_hit = np.abs(actions) > rt.raw_action_clip
                        actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
                    T_raw_clipped.append(raw_clip_hit)
                    last_action = actions.copy()
                    tgt_raw = np.where(pos_mask, rt.default_joint_pos + rt.per_joint_scale * actions, rt.per_joint_scale * actions)
                    w_clip_hit = (tgt_raw < rt.target_lo) | (tgt_raw > rt.target_hi)
                    T_wheel_clipped.append(w_clip_hit)
                    targets = np.clip(tgt_raw, rt.target_lo, rt.target_hi).astype(np.float32)

            # Compute requested / available / applied torque at this tick
            tau_req = np.where(pos_mask, rt.kp * (targets - jpos_true) - rt.kd * jvel_true, rt.kd * (targets - jvel_true))
            tau_app, tau_lo, tau_hi = rt.actuator.clip(tau_req, jvel_true)

            # CG margin & minimum self-clearance
            cp = np.stack([data.geom_xpos[g] - np.array([0.0, 0.0, r]) for g, r in zip(wheel_gids, wheel_r)])[[0, 1, 3, 2]]
            wxy = np.stack([cp @ e1, cp @ e2], axis=-1)
            c3 = data.subtree_com[base]
            cxy = np.array([c3 @ e1, c3 @ e2])
            cg_m = float(da.polygon_margin(wxy, cxy))

            cen = data.geom_xpos
            dc = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1) - rbound.sum(axis=1)
            cand = np.nonzero(dc < 0.05)[0]
            best_cl = 0.05
            for k in cand:
                dist = da.pair_distance(model, data, scratch, int(pairs[k, 0]), int(pairs[k, 1]), 0.05, fromto)
                if dist < best_cl:
                    best_cl = dist

            # Left-vs-right leg surface clearance & wheel-center separation
            best_lr_cl = 1.0
            for ga, gb in lr_pairs:
                d_lr = da.pair_distance(model, data, scratch, ga, gb, 1.0, fromto)
                if d_lr < best_lr_cl:
                    best_lr_cl = d_lr
            lr_w_sep = min(
                float(np.linalg.norm(data.xpos[ba] - data.xpos[bb]))
                for ba, bb in lr_wheel_bid_pairs
            )

            # Wheel slip proxy: |mean(wheel_r * w_wheel) - vx_body|
            w_spd = jvel_true[list(WHEEL_COLS)] * wheel_r
            slip = float(np.mean(np.abs(w_spd - float(lin_vel_true[0]))))

            # Log tick
            T_t.append(sim_t)
            T_cmd.append(raw_cmd.copy())
            T_v.append(lin_vel_true.copy())
            T_w.append(ang_vel_true.copy())
            T_rpy.append((roll, pitch, yaw))
            T_pz.append(float(data.xpos[base][2]))
            T_q.append(jpos_true.copy())
            T_dq.append(jvel_true.copy())
            T_act.append(last_action.copy())
            T_tgt.append(targets.copy())
            T_tau_req.append(tau_req.copy())
            T_tau_app.append(tau_app.copy())
            T_tau_lo.append(tau_lo.copy())
            T_tau_hi.append(tau_hi.copy())
            T_fz.append(acc_fz.copy())
            T_fric_util.append(acc_futil)
            T_slip.append(slip)
            T_cg_margin.append(cg_m)
            T_clear.append(best_cl)
            T_lr_clear.append(best_lr_cl)
            T_lr_wheel_sep.append(lr_w_sep)
            T_inf_ms.append(inf_ms)

            if acc_selfc > 0:
                self_col_ticks += 1
            if acc_ground > 0:
                ground_touch_ticks += 1
            if acc_trunk > 0:
                trunk_contact_ticks += 1
            acc_fz = np.zeros(4)
            acc_futil = 0.0
            acc_selfc = 0
            acc_ground = 0
            acc_trunk = 0

            # Trip detection: commanded moving > 1 m/s and |tilt| > 20 deg or speed drops < 0.5*cmd
            tilt_abs = max(abs(roll), abs(pitch))
            now_trip = sim_t > 1.0 and (tilt_abs > math.radians(20.0) or (raw_cmd[0] > 1.5 and lin_vel_true[0] < 0.4 * raw_cmd[0]))
            if now_trip and not in_trip:
                trip_events += 1
            in_trip = now_trip

            # Fall / termination check
            tilt_grav = math.acos(max(-1.0, min(1.0, -float(proj_grav_true[2]))))
            if sim_t > 0.3 and (tilt_grav >= FALL_TILT_RAD or float(data.xpos[base][2]) < 0.14 or trunk_contact_ticks > 0):
                fell = True
                t_fall = sim_t
                if trunk_contact_ticks > 0:
                    fall_reason = "trunk_contact"
                elif tilt_grav >= FALL_TILT_RAD:
                    fall_reason = f"tilt_{math.degrees(tilt_grav):.1f}deg"
                else:
                    fall_reason = f"low_height_{data.xpos[base][2]:.2f}m"
                break

        # Physics-rate control & disturbances
        jpos_p = data.qpos[qpos_idx_arr]
        jvel_p = data.qvel[dof_idx_arr]
        tau_d = np.where(pos_mask, rt.kp * (targets - jpos_p) - rt.kd * jvel_p, rt.kd * (targets - jvel_p))
        tau_c, _, _ = rt.actuator.clip(tau_d, jvel_p)
        if spec.torque_lag_tau > 0.0:
            a_t = sim_dt / (spec.torque_lag_tau + sim_dt)
            tau_prev = tau_prev + a_t * (tau_c - tau_prev)
            tau_apply = tau_prev
        else:
            tau_apply = tau_c
        for i in range(16):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_apply[i]):
                data.ctrl[idx.act_idx[i]] = tau_apply[i]

        # External forces & torques
        for bid in set(force_bodies.values()) | {base}:
            data.xfrc_applied[bid, :] = 0.0
        for f in spec.forces:
            tf, dur = float(f["t"]), float(f["dur"])
            if tf <= sim_t < tf + dur:
                bid = force_bodies[f.get("body", "base")]
                R = data.xmat[base].reshape(3, 3)
                if f.get("force") is not None:
                    F = R @ np.asarray(f["force"], dtype=float)
                    data.xfrc_applied[bid, :3] += F
                    if f.get("point") is not None:
                        r = R @ np.asarray(f["point"], dtype=float) + data.xpos[bid] - data.xipos[bid]
                        data.xfrc_applied[bid, 3:] += np.cross(r, F)
                if f.get("torque") is not None:
                    data.xfrc_applied[bid, 3:] += R @ np.asarray(f["torque"], dtype=float)

        mujoco.mj_step(model, data)

        # Physics-rate contact inspection
        normal, _, _ = probe.read(model, data)
        acc_fz = np.maximum(acc_fz, normal)
        for ci in range(data.ncon):
            c = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if c.geom1 == trunk_gid or c.geom2 == trunk_gid:
                acc_trunk += 1
            if b1 > 0 and b2 > 0:
                acc_selfc += 1
            elif (b1 == 0) != (b2 == 0):
                g = int(c.geom2 if b1 == 0 else c.geom1)
                if g not in wheel_set:
                    acc_ground += 1
                else:
                    mujoco.mj_contactForce(model, data, ci, cf6)
                    fn = max(1e-3, abs(float(cf6[0])))
                    ft = math.hypot(float(cf6[1]), float(cf6[2]))
                    mu_c = max(1e-3, float(c.friction[0]))
                    acc_futil = max(acc_futil, ft / (mu_c * fn))

    # Convert to arrays and compute full required metrics
    t_arr = np.asarray(T_t, dtype=float)
    cmd_arr = np.asarray(T_cmd, dtype=float)
    v_arr = np.asarray(T_v, dtype=float)
    w_arr = np.asarray(T_w, dtype=float)
    rpy_arr = np.asarray(T_rpy, dtype=float)
    pz_arr = np.asarray(T_pz, dtype=float)
    dq_arr = np.asarray(T_dq, dtype=float)
    act_arr = np.asarray(T_act, dtype=float)
    tau_req_arr = np.asarray(T_tau_req, dtype=float)
    tau_app_arr = np.asarray(T_tau_app, dtype=float)
    tau_lo_arr = np.asarray(T_tau_lo, dtype=float)
    tau_hi_arr = np.asarray(T_tau_hi, dtype=float)
    fz_arr = np.asarray(T_fz, dtype=float)
    futil_arr = np.asarray(T_fric_util, dtype=float)
    slip_arr = np.asarray(T_slip, dtype=float)
    cgm_arr = np.asarray(T_cg_margin, dtype=float)
    clr_arr = np.asarray(T_clear, dtype=float)
    lr_clr_arr = np.asarray(T_lr_clear, dtype=float)
    lr_wsep_arr = np.asarray(T_lr_wheel_sep, dtype=float)
    inf_arr = np.asarray(T_inf_ms, dtype=float)

    mask = (t_arr >= win_lo) & (t_arr <= win_hi)
    if not mask.any() and len(t_arr) > 0:
        mask = np.ones(len(t_arr), dtype=bool)
    dt = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else rt.policy_dt

    # Tracking
    tr_vx = _compute_tracking_stats(t_arr, v_arr[:, 0], cmd_arr[:, 0], mask) if len(t_arr) else {}
    tr_vy = _compute_tracking_stats(t_arr, v_arr[:, 1], cmd_arr[:, 1], mask) if len(t_arr) else {}
    tr_wz = _compute_tracking_stats(t_arr, w_arr[:, 2], cmd_arr[:, 2], mask) if len(t_arr) else {}

    # Actuator metrics (motor-side for legs; explicit torque-duty proxy!)
    sat_mask = (np.abs(tau_req_arr - tau_app_arr) > 1e-3) if len(t_arr) else np.zeros((1, 16), dtype=bool)
    mech_power = np.sum(np.abs(tau_app_arr * dq_arr), axis=1) if len(t_arr) else np.zeros(1)
    act_by_kind = {}
    for kname in KINDS:
        cols = [i for i in range(16) if i % 4 == KINDS.index(kname)]
        m_tau = np.abs(tau_app_arr[:, cols]) / RED[kname]
        rms_leg = np.sqrt((m_tau ** 2).mean(axis=0))
        win5 = float(max(window_rms_max(m_tau[:, j], dt, 5.0) for j in range(4)))
        pk = PEAK[kname] or float(_C.EFFORT_WHEEL)
        cont_ref = float(continuous_torque_nm) if (continuous_torque_nm is not None and kname != "wheel") else 0.5 * pk
        act_by_kind[kname] = {
            "motor_rms_nm_worst_leg": round(float(rms_leg.max()), 3),
            "motor_win5s_rms_nm": round(win5, 3),
            "motor_peak_nm": round(float(m_tau.max()), 3),
            "motor_p95_nm": round(float(np.percentile(m_tau, 95)), 3),
            "frac_gt_50pct_peak": round(float((m_tau > 0.5 * pk).mean()), 4),
            "frac_gt_80pct_peak": round(float((m_tau > 0.8 * pk).mean()), 4),
            "frac_gt_cont_proxy": round(float((m_tau > cont_ref).mean()), 4),
            "saturation_frac": round(float(sat_mask[:, cols].mean()), 4),
        }

    # Policy action stats
    da_dt = np.abs(np.diff(act_arr, axis=0)) / max(1e-6, dt) if len(act_arr) > 1 else np.zeros((1, 16))
    raw_clip_frac = float(np.mean(T_raw_clipped)) if T_raw_clipped else 0.0
    wheel_clip_frac = float(np.mean(T_wheel_clipped)) if T_wheel_clipped else 0.0

    # Recovery time after last disturbance (if any)
    recovery_s = None
    if spec.forces and not fell and len(t_arr):
        t_last = max(float(f["t"]) + float(f["dur"]) for f in spec.forces)
        post = t_arr >= t_last
        if post.any():
            tilt_post = np.maximum(np.abs(rpy_arr[post, 0]), np.abs(rpy_arr[post, 1]))
            bad = np.nonzero(tilt_post > math.radians(10.0))[0]
            recovery_s = round(float(t_arr[post][bad[-1]] - t_last), 3) if len(bad) else 0.0

    # Linear-motion drift check (+-0.10 warning margin on uncommanded axes during linear speed)
    lin_drift_warn = False
    lin_drift_fail = False
    lin_drift_info: dict[str, Any] = {"applicable": False}
    if len(t_arr) and mask.any():
        cw = cmd_arr[mask]
        vw = v_arr[mask]
        ww = w_arr[mask]
        # Pure forward/reverse linear ticks: |cmd_vy| < 1e-3 and |cmd_wz| < 1e-3 and |cmd_vx| > 0.05
        lin_fwd_mask = (np.abs(cw[:, 1]) < 1e-3) & (np.abs(cw[:, 2]) < 1e-3) & (np.abs(cw[:, 0]) > 0.05)
        # Zero-command hold ticks
        hold_mask = (np.abs(cw[:, 0]) < 1e-3) & (np.abs(cw[:, 1]) < 1e-3) & (np.abs(cw[:, 2]) < 1e-3)
        if lin_fwd_mask.sum() >= 10:
            vy_d_mean = float(abs(np.mean(vw[lin_fwd_mask, 1])))
            vy_d_p95 = float(np.percentile(np.abs(vw[lin_fwd_mask, 1]), 95))
            wz_d_mean = float(abs(np.mean(ww[lin_fwd_mask, 2])))
            wz_d_p95 = float(np.percentile(np.abs(ww[lin_fwd_mask, 2]), 95))
            max_drift = max(vy_d_mean, wz_d_mean)
            lin_drift_warn = max_drift > 0.10
            lin_drift_fail = max_drift > 0.25
            lin_drift_info = {
                "applicable": True,
                "mode": "pure_linear_vx",
                "vy_drift_mean_mps": round(vy_d_mean, 4),
                "vy_drift_p95_mps": round(vy_d_p95, 4),
                "wz_drift_mean_rad_s": round(wz_d_mean, 4),
                "wz_drift_p95_rad_s": round(wz_d_p95, 4),
                "max_mean_drift": round(max_drift, 4),
                "warn_margin": 0.10,
                "warn": lin_drift_warn,
                "severe_fail": lin_drift_fail,
            }
        elif hold_mask.sum() >= 10:
            v_hold = float(np.hypot(np.mean(vw[hold_mask, 0]), np.mean(vw[hold_mask, 1])))
            wz_hold = float(abs(np.mean(ww[hold_mask, 2])))
            max_drift = max(v_hold, wz_hold)
            lin_drift_warn = max_drift > 0.10
            lin_drift_fail = max_drift > 0.25
            lin_drift_info = {
                "applicable": True,
                "mode": "zero_hold",
                "lin_drift_mean_mps": round(v_hold, 4),
                "wz_drift_mean_rad_s": round(wz_hold, 4),
                "max_mean_drift": round(max_drift, 4),
                "warn_margin": 0.10,
                "warn": lin_drift_warn,
                "severe_fail": lin_drift_fail,
            }

    # Pre-compute stability & clearance summary values used in judging
    self_clear_min = float(np.min(clr_arr)) if len(clr_arr) else 0.0
    lr_clear_min = float(np.min(lr_clr_arr)) if len(lr_clr_arr) else 0.0
    lr_wsep_min = float(np.min(lr_wsep_arr)) if len(lr_wsep_arr) else 0.0
    roll_peak_deg = float(np.degrees(np.max(np.abs(rpy_arr[:, 0])))) if len(rpy_arr) else 0.0
    roll_rms_deg = float(np.degrees(np.sqrt(np.mean(rpy_arr[mask, 0] ** 2)))) if (len(rpy_arr) and mask.any()) else 0.0
    pitch_peak_deg = float(np.degrees(np.max(np.abs(rpy_arr[:, 1])))) if len(rpy_arr) else 0.0
    pitch_rms_deg = float(np.degrees(np.sqrt(np.mean(rpy_arr[mask, 1] ** 2)))) if (len(rpy_arr) and mask.any()) else 0.0
    max_tilt_deg = max(roll_peak_deg, pitch_peak_deg)
    pz_mean = float(np.mean(pz_arr[mask])) if (len(pz_arr) and mask.any()) else 0.0
    pz_std = float(np.std(pz_arr[mask])) if (len(pz_arr) and mask.any()) else 0.0
    cg_margin_min = float(np.min(cgm_arr)) if len(cgm_arr) else 0.0
    trips_pm = trip_events / max(1e-3, (float(t_arr[-1]) if len(t_arr) else 1.0) / 60.0)
    calf_5s_rms = act_by_kind["calf"]["motor_win5s_rms_nm"]
    sat_frac_all = float(sat_mask.mean()) if len(t_arr) else 0.0

    # Determine pass/warn/fail under strict XTerra judging criteria
    if spec.expect_fall:
        passed = fell
        status = "PASS" if passed else "FAIL"
        fail_msg = "" if passed else "Deliberate knockover failed to trigger fall detector"
    elif spec.expect_nan_fault:
        passed = nan_inf_faults > 0 and not fell
        status = "PASS" if passed else "FAIL"
        fail_msg = "" if passed else f"NaN fail-safe issue: faults={nan_inf_faults}, fell={fell}"
    else:
        reasons: list[str] = []
        warnings_list: list[str] = []

        # Judge strictly on falls and collisions (plus NaN safety)
        if fell:
            reasons.append(f"fell({fall_reason}@{t_fall:.2f}s)")
        if self_col_ticks > 0:
            reasons.append(f"self_collision({self_col_ticks}t)")
        if ground_touch_ticks > 0:
            reasons.append(f"ground_touch({ground_touch_ticks}t)")
        if trunk_contact_ticks > 0:
            reasons.append(f"trunk_contact({trunk_contact_ticks}t)")
        if nan_inf_faults > 0:
            reasons.append(f"nan_inf({nan_inf_faults})")

        # Linear-motion drift (+-0.10 margin -> warning only, never fail)
        if lin_drift_warn:
            warnings_list.append(f"linear_drift_warn({lin_drift_info['max_mean_drift']:.3f}>0.10)")

        if spec.advisory_only:
            passed = True
            status = "ADVISORY"
            fail_msg = "; ".join(reasons + warnings_list)
        elif reasons:
            passed = False
            status = "FAIL"
            fail_msg = "; ".join(reasons + warnings_list)
        elif warnings_list:
            passed = True
            status = "WARN"
            fail_msg = "; ".join(warnings_list)
        else:
            passed = True
            status = "PASS"
            fail_msg = ""

    return {
        "seed": seed,
        "passed": passed,
        "status": status,
        "failure_reason": fail_msg,
        "linear_drift": lin_drift_info,
        "outcome": {
            "fell": fell,
            "t_fall": round(t_fall, 3) if t_fall is not None else None,
            "fall_reason": fall_reason,
            "t_end": round(float(t_arr[-1]), 3) if len(t_arr) else 0.0,
            "duration_target": round(duration, 3),
            "scaled_fast_mode": fast and duration < spec.duration,
            "self_collision_ticks": self_col_ticks,
            "ground_touch_ticks": ground_touch_ticks,
            "trunk_contact_ticks": trunk_contact_ticks,
            "trip_events": trip_events,
            "trips_per_min": round(trips_pm, 3),
            "recovery_s": recovery_s,
        },
        "tracking": {"vx": tr_vx, "vy": tr_vy, "yaw": tr_wz},
        "stability": {
            "roll_peak_deg": round(roll_peak_deg, 2) if len(rpy_arr) else None,
            "roll_rms_deg": round(roll_rms_deg, 2) if len(rpy_arr) else None,
            "pitch_peak_deg": round(pitch_peak_deg, 2) if len(rpy_arr) else None,
            "pitch_rms_deg": round(pitch_rms_deg, 2) if len(rpy_arr) else None,
            "ang_rate_peak_rad_s": round(float(np.max(np.abs(w_arr[:, :2]))), 3) if len(w_arr) else None,
            "height_mean_m": round(pz_mean, 4) if len(pz_arr) else None,
            "height_min_m": round(float(np.min(pz_arr)), 4) if len(pz_arr) else None,
            "height_std_m": round(pz_std, 4) if len(pz_arr) else None,
            "cg_margin_min_m": round(cg_margin_min, 4) if len(cgm_arr) else None,
            "self_clearance_min_m": round(self_clear_min, 4) if len(clr_arr) else None,
            "lr_leg_clear_min_m": round(lr_clear_min, 4) if len(lr_clr_arr) else None,
            "lr_wheel_sep_min_m": round(lr_wsep_min, 4) if len(lr_wsep_arr) else None,
            "wheel_unloading_frac": round(float(np.mean(fz_arr < 1.0)), 4) if len(fz_arr) else None,
        },
        "traction": {
            "wheel_slip_mean_mps": round(float(np.mean(slip_arr)), 3) if len(slip_arr) else None,
            "wheel_slip_p95_mps": round(float(np.percentile(slip_arr, 95)), 3) if len(slip_arr) else None,
            "fz_impact_peak_N": round(float(np.max(fz_arr)), 1) if len(fz_arr) else None,
            "fz_peak_x_weight": round(float(np.max(fz_arr) / (mass * G)), 3) if len(fz_arr) else None,
            "friction_util_p95": round(float(np.percentile(futil_arr, 95)), 3) if len(futil_arr) else None,
            "friction_util_max": round(float(np.max(futil_arr)), 3) if len(futil_arr) else None,
        },
        "actuator": {
            "law": spec.actuator_model,
            "effort_scale": spec.effort_scale,
            "thermal_validation": continuous_torque_nm is not None,
            "continuous_rating_note": (
                f"official continuous limit {continuous_torque_nm} Nm supplied"
                if continuous_torque_nm is not None
                else "TORQUE-DUTY PROXY ONLY (no continuous thermal rating supplied; not thermal validation)"
            ),
            "power_mean_W": round(float(np.mean(mech_power)), 1),
            "power_peak_W": round(float(np.max(mech_power)), 1),
            "req_torque_peak_nm": round(float(np.max(np.abs(tau_req_arr))), 2) if len(tau_req_arr) else None,
            "app_torque_peak_nm": round(float(np.max(np.abs(tau_app_arr))), 2) if len(tau_app_arr) else None,
            "avail_torque_min_hi_nm": round(float(np.min(tau_hi_arr)), 2) if len(tau_hi_arr) else None,
            "saturation_frac_all": round(float(sat_mask.mean()), 4),
            "by_kind": act_by_kind,
        },
        "policy": {
            "mode": spec.policy_mode,
            "tip_control_wrapper_used": used_diagnostic_tip_wrapper or tc.enabled,
            "tip_control_triggers": tc_triggers,
            "action_mean": round(float(np.mean(act_arr)), 4) if len(act_arr) else None,
            "action_std": round(float(np.std(act_arr)), 4) if len(act_arr) else None,
            "action_abs_p95": round(float(np.percentile(np.abs(act_arr), 95)), 4) if len(act_arr) else None,
            "action_rate_p95": round(float(np.percentile(da_dt, 95)), 3),
            "action_rate_max": round(float(np.max(da_dt)), 3),
            "raw_clip_frac": round(raw_clip_frac, 5),
            "wheel_clip_frac": round(wheel_clip_frac, 5),
        },
        "runtime": {
            "inf_p50_ms": round(float(np.percentile(inf_arr, 50)), 3) if len(inf_arr) else None,
            "inf_p95_ms": round(float(np.percentile(inf_arr, 95)), 3) if len(inf_arr) else None,
            "inf_p99_ms": round(float(np.percentile(inf_arr, 99)), 3) if len(inf_arr) else None,
            "inf_max_ms": round(float(np.max(inf_arr)), 3) if len(inf_arr) else None,
            "deadline_misses_gt_20ms": int(np.sum(inf_arr > 20.0)) if len(inf_arr) else 0,
            "nan_inf_faults": nan_inf_faults,
        },
    }

