"""High-fidelity MuJoCo rollout engine for the DHAV-1W hardware readiness suite.

Reuses the repository's exact sim2sim & deployment contracts:
  - scripts/eval_policy_dhav1w.py (build_runtime, index_model)
  - scripts/sim2sim_mujoco_dhav1w.py (_rot_from_quat, root_link_lin_vel_b, _policy_input)
  - scripts/_actuator.py (ActuatorModel: xterra2026, xterra2026_dcbrake, auto, ideal)
  - scripts/_contacts.py (ContactProbe)
  - scripts/_scene_builder.py (flat / uneven / stairs / custom ramp & obstacle scenes)
  - scripts/deploy_audit.py (collision_pairs, pair_distance, polygon_margin)
  - train/eval/terrain_ramps.py (ramp_course continuous box ramp geometry)
  - train/eval/torque_rms_probe.py (window_rms_max, motor-side knee reduction)

Integrates:
  - ContactMonitor (physics-rate impulse, force, duration, pair-rule classification)
  - FallDetector (multi-signal persistence, hysteresis, 5 explicit classifications)
  - ThresholdConfig (versioned, centralized Class 1/2/3 calibrated thresholds)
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

from .contact_monitor import ContactMonitor, SEVERITY_RANK
from .fall_detector import FALL_CONFIRMED, NEAR_FALL, NOMINAL, RECOVERED, TRANSIENT_INSTABILITY, UNRECOVERABLE, FallDetector
from .thresholds import ThresholdConfig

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
    # Terrain: flat | uneven:<amp> | bump:<h>:<x> | bumps:<h> | obs_single:<h>:<w>:<y>:<x> |
    # narrow_gap:<gap>:<h>:<x> | wall_corridor:<gap>:<len>:<x0> | slalom_obs:<h>:<spacing>:<n> |
    # ditch:<depth>:<width>:<x> | step_edge:<h>:<x> | body_bar:<z_bot>:<thick>:<y>:<x> |
    # random_obs:<n>:<max_h> | dense_10cm:<n> | hard_gauntlet:<deg> | slope_bumps:<deg>:<h> |
    # ramp:<deg>:<len>:<plat>:<x> | ramp_then_obs:<deg>:<h>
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
    advisory_only: bool = False     # Only for diagnostic non-safety experiments (STD_05, WRP_02)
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
        segs = params["segs"]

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
# Custom Scene Builder (flat, uneven, bumps, narrow gaps, ditches, ramps, walls)
# --------------------------------------------------------------------------- #
def _inject_geoms(xml: str, geoms: list[str]) -> str:
    return xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)


def _box_geom(name: str, sx: float, sy: float, sz: float, x: float, y: float, z: float, rgba: str = "0.6 0.4 0.3 1") -> str:
    return (
        f'    <geom name="{name}" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" '
        f'pos="{x:.4f} {y:.4f} {z:.4f}" rgba="{rgba}" contype="1" conaffinity="1"/>'
    )


def _build_custom_scene_xml(terrain: str, seed: int) -> str:
    if terrain == "flat":
        return scenebuild.build_flat_scene("dhav1w")

    if terrain.startswith("uneven:"):
        amp = float(terrain.split(":", 1)[1])
        return scenebuild.build_uneven_scene(amplitude=amp, seed=seed, robot="dhav1w")

    if terrain.startswith("bump:"):
        parts = terrain.split(":")
        h = float(parts[1])
        x0 = float(parts[2]) if len(parts) > 2 else 4.0
        xml = scenebuild.build_flat_scene("dhav1w")
        return _inject_geoms(xml, [_box_geom("iso_bump_0", 0.22, 3.0, h / 2.0, x0, 0.0, h / 2.0)])

    if terrain.startswith("obs_single:"):
        # obs_single:<height_m>:<half_width_y>:<y_center>:<x_pos>[:<half_len_x>]
        parts = terrain.split(":")
        h = float(parts[1])
        hy = float(parts[2]) if len(parts) > 2 else 1.5
        yc = float(parts[3]) if len(parts) > 3 else 0.0
        x0 = float(parts[4]) if len(parts) > 4 else 5.0
        hx = float(parts[5]) if len(parts) > 5 else 0.20
        xml = scenebuild.build_flat_scene("dhav1w")
        return _inject_geoms(xml, [_box_geom("obs_single_0", hx, hy, h / 2.0, x0, yc, h / 2.0, "0.75 0.35 0.20 1")])

    if terrain.startswith("narrow_gap:"):
        # narrow_gap:<gap_width_m>:<height_m>:<x_pos>[:<y_offset>]
        parts = terrain.split(":")
        gap = float(parts[1])
        h = float(parts[2]) if len(parts) > 2 else 0.30
        x0 = float(parts[3]) if len(parts) > 3 else 6.0
        y_off = float(parts[4]) if len(parts) > 4 else 0.0
        wall_w = 2.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = [
            _box_geom("narrow_left", 0.30, wall_w / 2.0, h / 2.0, x0, y_off + gap / 2.0 + wall_w / 2.0, h / 2.0, "0.70 0.25 0.25 1"),
            _box_geom("narrow_right", 0.30, wall_w / 2.0, h / 2.0, x0, y_off - gap / 2.0 - wall_w / 2.0, h / 2.0, "0.70 0.25 0.25 1"),
        ]
        return _inject_geoms(xml, geoms)

    if terrain.startswith("wall_corridor:"):
        # wall_corridor:<gap_width_m>:<corridor_len>:<x_start>[:<height_m>]
        parts = terrain.split(":")
        gap = float(parts[1])
        clen = float(parts[2]) if len(parts) > 2 else 12.0
        x0 = float(parts[3]) if len(parts) > 3 else 4.0
        h = float(parts[4]) if len(parts) > 4 else 0.45
        wall_thick = 0.25
        xc = x0 + clen / 2.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = [
            _box_geom("wall_left", clen / 2.0, wall_thick / 2.0, h / 2.0, xc, gap / 2.0 + wall_thick / 2.0, h / 2.0, "0.55 0.30 0.30 1"),
            _box_geom("wall_right", clen / 2.0, wall_thick / 2.0, h / 2.0, xc, -gap / 2.0 - wall_thick / 2.0, h / 2.0, "0.55 0.30 0.30 1"),
        ]
        return _inject_geoms(xml, geoms)

    if terrain.startswith("slalom_obs:"):
        # slalom_obs:<height_m>:<spacing_m>:<n>[:<x0>]
        parts = terrain.split(":")
        h = float(parts[1])
        sp = float(parts[2]) if len(parts) > 2 else 1.8
        n = int(parts[3]) if len(parts) > 3 else 12
        x0 = float(parts[4]) if len(parts) > 4 else 3.5
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(n):
            xk = x0 + k * sp
            yk = 0.30 if k % 2 == 0 else -0.30
            geoms.append(_box_geom(f"obs_slalom_{k}", 0.18, 0.25, h / 2.0, xk, yk, h / 2.0, "0.70 0.40 0.20 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("ditch:"):
        # Shallow depression: raised entry & exit decks at z = depth above ground plane around a trench at x0..x0+width
        parts = terrain.split(":")
        depth = float(parts[1])
        width = float(parts[2]) if len(parts) > 2 else 0.45
        x0 = float(parts[3]) if len(parts) > 3 else 5.0
        xml = scenebuild.build_flat_scene("dhav1w")
        # Entry platform covers x in [-4, x0], exit covers [x0 + width, 45]
        # Shift robot z via spawn_dz in run_single_rollout? No — simpler: put a recessed trough plate?
        # Even cleaner: place 2 raised blocks of height=depth before and after the ditch, and raise spawn_z by +depth in rollout!
        geoms = [
            _box_geom("ditch_entry_deck", (x0 + 4.0) / 2.0, 4.0, depth / 2.0, (x0 - 4.0) / 2.0, 0.0, depth / 2.0, "0.45 0.48 0.52 1"),
            _box_geom("ditch_exit_deck", 20.0, 4.0, depth / 2.0, x0 + width + 20.0, 0.0, depth / 2.0, "0.45 0.48 0.52 1"),
        ]
        return _inject_geoms(xml, geoms)

    if terrain.startswith("step_edge:"):
        # Sharp vertical step block with wide landing plateau (tests vertical face catch + edge landing)
        parts = terrain.split(":")
        h = float(parts[1])
        x0 = float(parts[2]) if len(parts) > 2 else 5.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = [
            _box_geom("step_block_0", 2.0, 3.0, h / 2.0, x0 + 2.0, 0.0, h / 2.0, "0.65 0.42 0.25 1"),
        ]
        return _inject_geoms(xml, geoms)

    if terrain.startswith("body_bar:"):
        # Elevated/body-height bar or side barrier at z_bot..z_bot+thick
        parts = terrain.split(":")
        z_bot = float(parts[1])
        thick = float(parts[2]) if len(parts) > 2 else 0.12
        yc = float(parts[3]) if len(parts) > 3 else 0.0
        x0 = float(parts[4]) if len(parts) > 4 else 5.5
        hy = float(parts[5]) if len(parts) > 5 else 1.5
        xml = scenebuild.build_flat_scene("dhav1w")
        return _inject_geoms(xml, [_box_geom("obs_bodybar_0", 0.18, hy, thick / 2.0, x0, yc, z_bot + thick / 2.0, "0.8 0.2 0.2 1")])

    if terrain.startswith("random_obs:"):
        # Seeded random obstacle field: random_obs:<n>:<max_h>[:<x0>:<x1>]
        parts = terrain.split(":")
        n = int(parts[1])
        max_h = float(parts[2]) if len(parts) > 2 else 0.10
        x0 = float(parts[3]) if len(parts) > 3 else 3.0
        x1 = float(parts[4]) if len(parts) > 4 else 28.0
        rng = np.random.default_rng(seed + 505)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(n):
            xk = float(rng.uniform(x0, x1))
            yk = float(rng.uniform(-1.4, 1.4))
            hk = float(rng.uniform(0.04, max_h))
            sx = float(rng.uniform(0.12, 0.28))
            sy = float(rng.uniform(0.20, 0.90))
            geoms.append(_box_geom(f"obs_rand_{k}", sx, sy, hk / 2.0, xk, yk, hk / 2.0))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("bumps:"):
        h = float(terrain.split(":", 1)[1])
        rng = np.random.default_rng(seed + 101)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(18):
            xk = 3.0 + k * 2.2
            yk = float(rng.uniform(-0.8, 0.8))
            hk = h * float(rng.uniform(0.7, 1.0))
            geoms.append(_box_geom(f"rep_bump_{k}", 0.20, 2.5, hk / 2.0, xk, yk, hk / 2.0, "0.55 0.45 0.35 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("dense_10cm"):
        parts = terrain.split(":")
        n_rows = int(parts[1]) if len(parts) > 1 else 24
        rng = np.random.default_rng(seed + 202)
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms = []
        for k in range(n_rows):
            xk = 2.4 + k * 1.15
            if k % 4 == 0:
                geoms.append(_box_geom(f"d10_bar_{k}", 0.16, 2.8, 0.050, xk, 0.0, 0.050, "0.72 0.35 0.25 1"))
            else:
                yk = (0.28 if k % 2 == 1 else -0.28) + float(rng.uniform(-0.12, 0.12))
                sx = float(rng.uniform(0.14, 0.22))
                sy = float(rng.uniform(0.45, 0.85))
                hk = float(rng.uniform(0.085, 0.10))
                geoms.append(_box_geom(f"d10_blk_{k}", sx, sy, hk / 2.0, xk, yk, hk / 2.0, "0.60 0.40 0.25 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("hard_gauntlet:"):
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
            geoms.append(_box_geom(f"hg_pre_{k}", 0.16, sy, hk / 2.0, xk, y_pos, hk / 2.0, "0.65 0.35 0.25 1"))
        rlen, plat, start_x = 7.0, 5.5, 14.5
        ramp_geoms, _ = ramp_course([angle], rlen, plat, start_x, width=12.0, mat="stair")
        geoms.extend(ramp_geoms)
        plat_z = rlen * math.sin(math.radians(angle))
        plat_x0 = start_x + rlen * math.cos(math.radians(angle)) + 0.8
        for k in range(3):
            xk = plat_x0 + k * 1.3
            geoms.append(_box_geom(f"hg_top_{k}", 0.15, 2.5, 0.050, xk, 0.0, plat_z + 0.050, "0.75 0.30 0.25 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("ramp_then_obs:"):
        # Downhill/ramp followed by obstacles right after exit
        parts = terrain.split(":")
        angle = float(parts[1])
        obs_h = float(parts[2]) if len(parts) > 2 else 0.08
        rlen, plat, start_x = 5.0, 3.0, 4.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms, ramp_info = ramp_course([angle], rlen, plat, start_x, width=12.0, mat="stair")
        end_x = float(ramp_info["x_end"])
        for k in range(4):
            geoms.append(_box_geom(f"obs_postramp_{k}", 0.18, 2.5, obs_h / 2.0, end_x + 1.2 + k * 2.0, 0.0, obs_h / 2.0, "0.70 0.35 0.25 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("slope_bumps:"):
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
            geoms.append(_box_geom(f"sb_bump_{k}", 0.16, sy, hk / 2.0, xk, y_pos, hk / 2.0, "0.60 0.40 0.30 1"))
        return _inject_geoms(xml, geoms)

    if terrain.startswith("ramp:"):
        parts = terrain.split(":")
        angle = float(parts[1])
        rlen = float(parts[2]) if len(parts) > 2 else 8.0
        plat = float(parts[3]) if len(parts) > 3 else 6.0
        start_x = float(parts[4]) if len(parts) > 4 else 8.0
        xml = scenebuild.build_flat_scene("dhav1w")
        geoms, _ = ramp_course([angle], rlen, plat, start_x, width=12.0, mat="stair")
        return _inject_geoms(xml, geoms)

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


def _evaluate_linear_drift(
    spec: SimScenarioSpec,
    t_arr: np.ndarray,
    cmd_arr: np.ndarray,
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    pxy_arr: np.ndarray,
    yaw_arr: np.ndarray,
    mask: np.ndarray,
    cfg: ThresholdConfig,
) -> tuple[dict[str, Any], bool, str]:
    """Scenario-aware diagnostic linear drift evaluation (separated by regime)."""
    if not len(t_arr) or not mask.any():
        return {"applicable": False}, False, ""

    cw = cmd_arr[mask]
    vw = v_arr[mask]
    ww = w_arr[mask]
    tw = t_arr[mask]
    pxyw = pxy_arr[mask]
    yaww = np.unwrap(yaw_arr[mask])
    dt_win = max(1e-3, float(tw[-1] - tw[0]))

    lin_fwd_mask = (np.abs(cw[:, 1]) < 1e-3) & (np.abs(cw[:, 2]) < 1e-3) & (np.abs(cw[:, 0]) > 0.05)
    hold_mask = (np.abs(cw[:, 0]) < 1e-3) & (np.abs(cw[:, 1]) < 1e-3) & (np.abs(cw[:, 2]) < 1e-3)
    is_flat_unpushed = spec.terrain == "flat" and spec.slope is None and not spec.forces and spec.mu_switch is None

    if lin_fwd_mask.sum() >= 10:
        vy_mean = float(abs(np.mean(vw[lin_fwd_mask, 1])))
        vy_p95 = float(np.percentile(np.abs(vw[lin_fwd_mask, 1]), 95))
        wz_mean = float(abs(np.mean(ww[lin_fwd_mask, 2])))
        wz_p95 = float(np.percentile(np.abs(ww[lin_fwd_mask, 2]), 95))
        vx_mean = float(np.mean(vw[lin_fwd_mask, 0]))
        cmd_vx_mean = float(np.mean(cw[lin_fwd_mask, 0]))
        # Path lateral excursion perpendicular to initial heading
        h0 = float(yaww[0])
        lat_vec = np.array([-math.sin(h0), math.cos(h0)])
        fwd_vec = np.array([math.cos(h0), math.sin(h0)])
        disp = pxyw[-1] - pxyw[0]
        lat_disp_m = float(abs(disp @ lat_vec))
        fwd_disp_m = float(disp @ fwd_vec)
        fwd_err_m = float(fwd_disp_m - cmd_vx_mean * dt_win)
        hdg_err_deg = float(abs(math.degrees(yaww[-1] - yaww[0])))
        norm_lat_drift = lat_disp_m / max(0.5, abs(fwd_disp_m))

        lat_lim = float(cfg.val("linear_lateral_drift_warn_mps"))
        hdg_lim = float(cfg.val("linear_heading_drift_warn_rad_s"))
        # Only warn on flat unpushed pure-linear scenarios (slopes/pushes naturally induce lateral force)
        warn = is_flat_unpushed and (vy_mean > lat_lim or wz_mean > hdg_lim)
        msg = f"linear_drift_diag(vy={vy_mean:.3f}m/s, wz={wz_mean:.3f}rad/s, lat={lat_disp_m:.2f}m)" if warn else ""
        return (
            {
                "applicable": True,
                "regime": "flat_pure_linear" if is_flat_unpushed else "disturbed_or_slope_linear",
                "vy_drift_mean_mps": round(vy_mean, 4),
                "vy_drift_p95_mps": round(vy_p95, 4),
                "wz_drift_mean_rad_s": round(wz_mean, 4),
                "wz_drift_p95_rad_s": round(wz_p95, 4),
                "forward_disp_m": round(fwd_disp_m, 3),
                "forward_disp_err_m": round(fwd_err_m, 3),
                "lateral_disp_m": round(lat_disp_m, 3),
                "heading_err_deg": round(hdg_err_deg, 2),
                "normalized_lateral_drift": round(norm_lat_drift, 4),
                "max_mean_drift": round(max(vy_mean, wz_mean), 4),
                "warn": warn,
            },
            warn,
            msg,
        )

    if hold_mask.sum() >= 10:
        v_hold = float(np.hypot(np.mean(vw[hold_mask, 0]), np.mean(vw[hold_mask, 1])))
        wz_hold = float(abs(np.mean(ww[hold_mask, 2])))
        disp_m = float(np.linalg.norm(pxyw[-1] - pxyw[0]))
        hdg_deg = float(abs(math.degrees(yaww[-1] - yaww[0])))
        st_lim = float(cfg.val("stationary_drift_warn_mps"))
        warn = is_flat_unpushed and (spec.cmd_kind == "const") and (v_hold > st_lim or wz_hold > st_lim)
        msg = f"stationary_drift_diag(v={v_hold:.3f}m/s, disp={disp_m:.2f}m)" if warn else ""
        return (
            {
                "applicable": True,
                "regime": "stationary_hold" if spec.cmd_kind == "const" else "post_transient_hold",
                "stationary_speed_mps": round(v_hold, 4),
                "wz_drift_mean_rad_s": round(wz_hold, 4),
                "accumulated_disp_m": round(disp_m, 3),
                "heading_err_deg": round(hdg_deg, 2),
                "max_mean_drift": round(max(v_hold, wz_hold), 4),
                "warn": warn,
            },
            warn,
            msg,
        )

    return {"applicable": False}, False, ""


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
    thresholds: ThresholdConfig | None = None,
    inference_device: str = "cpu",
) -> dict[str, Any]:
    """Execute one seeded MuJoCo rollout with physical contact & fall monitoring."""
    cfg = thresholds or ThresholdConfig()
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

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
    if inference_device != "cpu" and rt.kind != "mlp":
        rt.policy = rt.policy.to(inference_device)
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
    wheel_r = np.array([float(model.geom_size[g][0]) for g in wheel_gids])
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    pairs = da.collision_pairs(model)
    rbound = model.geom_rbound[pairs]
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

    contact_mon = ContactMonitor(model, spec.scenario_id, seed, cfg)
    fall_det = FallDetector(spec.scenario_id, seed, cfg)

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

    spawn_dz = float(spec.terrain.split(":")[1]) if spec.terrain.startswith("ditch:") else 0.0
    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z + spawn_dz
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

    max_delay = int(spec.obs_delay_ticks) + int(spec.jitter_ticks)
    sens_buf: collections.deque = collections.deque(maxlen=max_delay + 1)
    imu_filt: dict[str, np.ndarray] = {}

    tc = spec.tip_control
    tc_active = False
    tc_hold_until = -1.0
    tc_release_start = -1.0
    tc_triggers = 0

    mu_switched = False
    dip_active = False

    T_t, T_cmd, T_v, T_w, T_rpy, T_pz, T_pxy = [], [], [], [], [], [], []
    T_q, T_dq, T_act, T_tgt = [], [], [], []
    T_tau_req, T_tau_app, T_tau_lo, T_tau_hi = [], [], [], []
    T_fz, T_slip, T_cg_margin, T_clear, T_lr_wheel_sep = [], [], [], [], []
    T_inf_ms = []
    T_raw_clipped, T_wheel_clipped = [], []

    nan_inf_faults = 0
    trip_events = 0
    in_trip = False
    acc_fz = np.zeros(4)
    acc_chassis_steps = 0
    raw_cmd = np.zeros(3, dtype=np.float32)

    next_ctrl_step = 0
    miss_remaining = 0
    miss_triggered = False
    spike_remaining = 0
    spike_triggered = False
    nan_injected = False
    stoch_arr = np.asarray(stochastic_std, dtype=np.float32) if stochastic_std is not None else None
    chassis_crit_fn = float(cfg.val("chassis_critical_fn_n"))

    for step in range(max_steps):
        sim_t = float(data.time)

        if spec.mu_switch is not None and not mu_switched and sim_t >= spec.mu_switch[0]:
            for g in wheel_gids:
                model.geom_friction[g, 0] = float(spec.mu_switch[1])
            mu_switched = True

        if spec.effort_dip is not None:
            d0, d1, dscale = spec.effort_dip
            now_dip = d0 <= sim_t < d1
            if now_dip != dip_active:
                dip_active = now_dip
                eff_now = base_effort * (dscale if dip_active else 1.0)
                rt.actuator = ActuatorModel(drv.POLICY_JOINT_NAMES, eff_now, dep_cfg, act_args)

        if step >= next_ctrl_step:
            jitter_s = int(rng.integers(-spec.ctrl_jitter_steps, spec.ctrl_jitter_steps + 1)) if spec.ctrl_jitter_steps > 0 else 0
            next_ctrl_step = step + max(1, base_decim + jitter_s)

            raw_cmd = np.asarray(cmd_fn(sim_t), dtype=np.float32)
            jpos_true = data.qpos[qpos_idx_arr].astype(np.float32)
            jvel_true = data.qvel[dof_idx_arr].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[base])
            _g = np.asarray(model.opt.gravity, dtype=np.float64)
            proj_grav_true = (rot.T @ (_g / max(float(np.linalg.norm(_g)), 1e-9))).astype(np.float32)
            ang_vel_true = (rot.T @ data.cvel[base][:3]).astype(np.float32)
            lin_vel_true = drv.root_link_lin_vel_b(data, base, rot)
            roll, pitch, yaw = _quat_to_rpy(data.xquat[base])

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
                        if inference_device != "cpu":
                            obs_t = obs_t.to(inference_device)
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

            tau_req = np.where(pos_mask, rt.kp * (targets - jpos_true) - rt.kd * jvel_true, rt.kd * (targets - jvel_true))
            tau_app, tau_lo, tau_hi = rt.actuator.clip(tau_req, jvel_true)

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
            lr_w_sep = min(float(np.linalg.norm(data.xpos[ba] - data.xpos[bb])) for ba, bb in lr_wheel_bid_pairs)

            w_spd = jvel_true[list(WHEEL_COLS)] * wheel_r
            slip = float(np.mean(np.abs(w_spd - float(lin_vel_true[0]))))
            base_z = float(data.xpos[base][2]) - spawn_dz

            T_t.append(sim_t)
            T_cmd.append(raw_cmd.copy())
            T_v.append(lin_vel_true.copy())
            T_w.append(ang_vel_true.copy())
            T_rpy.append((roll, pitch, yaw))
            T_pz.append(base_z)
            T_pxy.append(data.xpos[base][:2].copy())
            T_q.append(jpos_true.copy())
            T_dq.append(jvel_true.copy())
            T_act.append(last_action.copy())
            T_tgt.append(targets.copy())
            T_tau_req.append(tau_req.copy())
            T_tau_app.append(tau_app.copy())
            T_tau_lo.append(tau_lo.copy())
            T_tau_hi.append(tau_hi.copy())
            T_fz.append(acc_fz.copy())
            T_slip.append(slip)
            T_cg_margin.append(cg_m)
            T_clear.append(best_cl)
            T_lr_wheel_sep.append(lr_w_sep)
            T_inf_ms.append(inf_ms)

            # Trip detection
            tilt_abs = max(abs(roll), abs(pitch))
            now_trip = sim_t > 1.0 and (tilt_abs > math.radians(20.0) or (raw_cmd[0] > 1.5 and lin_vel_true[0] < 0.4 * raw_cmd[0]))
            if now_trip and not in_trip:
                trip_events += 1
            in_trip = now_trip

            # Multi-signal fall & recovery detector update (at policy tick dt)
            tilt_grav_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(proj_grav_true[2])))))
            # When gravity itself is rotated (spec.slope), roll/pitch are ground-relative angles up to
            # slope_deg even while balanced upright against gravity; evaluate tilt_grav_deg directly.
            roll_fall_deg = 0.0 if spec.slope is not None else math.degrees(roll)
            pitch_fall_deg = 0.0 if spec.slope is not None else math.degrees(pitch)
            ang_rate_xy = float(math.hypot(float(ang_vel_true[0]), float(ang_vel_true[1])))
            n_grounded = int(np.sum(acc_fz >= 1.0))
            # Critical chassis/ground contact: sustained >= 0.03s (6 physics steps) or active high force
            trunk_crit_now = acc_chassis_steps >= 6 or any(
                ep["cls"].is_chassis and ep["peak_fn"] >= chassis_crit_fn
                for ep in contact_mon._active.values()
            )
            state_snap = {
                "t": round(sim_t, 3),
                "pos": [round(float(x), 3) for x in data.xpos[base]],
                "rpy_deg": [round(math.degrees(roll), 2), round(math.degrees(pitch), 2), round(math.degrees(yaw), 2)],
                "lin_vel": [round(float(x), 3) for x in lin_vel_true],
                "ang_vel": [round(float(x), 3) for x in ang_vel_true],
                "cmd": [round(float(x), 3) for x in raw_cmd],
            }
            confirmed = fall_det.update(
                sim_t=sim_t,
                dt=rt.policy_dt,
                roll_deg=roll_fall_deg,
                pitch_deg=pitch_fall_deg,
                tilt_grav_deg=tilt_grav_deg,
                base_z_m=base_z,
                ang_rate_xy_rad_s=ang_rate_xy,
                n_wheels_grounded=n_grounded,
                cg_margin_m=cg_m,
                trunk_critical_contact=trunk_crit_now,
                robot_state=state_snap,
            )
            acc_fz = np.zeros(4)
            acc_chassis_steps = 0
            if confirmed:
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

        # Physics-rate wheel normal force + ContactMonitor episode tracking
        normal, _, _ = probe.read(model, data)
        acc_fz = np.maximum(acc_fz, normal)
        rot_s = drv._rot_from_quat(data.xquat[base])
        r_s, p_s, y_s = _quat_to_rpy(data.xquat[base])
        tilt_step_deg = max(abs(math.degrees(r_s)), abs(math.degrees(p_s)))
        snap_s = {
            "t": round(float(data.time), 4),
            "pos": [round(float(x), 3) for x in data.xpos[base]],
            "rpy_deg": [round(math.degrees(r_s), 2), round(math.degrees(p_s), 2), round(math.degrees(y_s), 2)],
            "lin_vel": [round(float(x), 3) for x in drv.root_link_lin_vel_b(data, base, rot_s)],
            "ang_vel": [round(float(x), 3) for x in (rot_s.T @ data.cvel[base][:3])],
            "cmd": [round(float(x), 3) for x in raw_cmd],
        }
        c_step = contact_mon.step(data, float(data.time), snap_s, tilt_step_deg)
        acc_chassis_steps += c_step["chassis_steps"]

    # Convert logs
    t_arr = np.asarray(T_t, dtype=float)
    cmd_arr = np.asarray(T_cmd, dtype=float)
    v_arr = np.asarray(T_v, dtype=float)
    w_arr = np.asarray(T_w, dtype=float)
    rpy_arr = np.asarray(T_rpy, dtype=float)
    pz_arr = np.asarray(T_pz, dtype=float)
    pxy_arr = np.asarray(T_pxy, dtype=float)
    dq_arr = np.asarray(T_dq, dtype=float)
    act_arr = np.asarray(T_act, dtype=float)
    tau_req_arr = np.asarray(T_tau_req, dtype=float)
    tau_app_arr = np.asarray(T_tau_app, dtype=float)
    tau_lo_arr = np.asarray(T_tau_lo, dtype=float)
    tau_hi_arr = np.asarray(T_tau_hi, dtype=float)
    fz_arr = np.asarray(T_fz, dtype=float)
    slip_arr = np.asarray(T_slip, dtype=float)
    cgm_arr = np.asarray(T_cg_margin, dtype=float)
    clr_arr = np.asarray(T_clear, dtype=float)
    lr_wsep_arr = np.asarray(T_lr_wheel_sep, dtype=float)
    inf_arr = np.asarray(T_inf_ms, dtype=float)

    mask = (t_arr >= win_lo) & (t_arr <= win_hi)
    if not mask.any() and len(t_arr) > 0:
        mask = np.ones(len(t_arr), dtype=bool)
    dt = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else rt.policy_dt

    tr_vx = _compute_tracking_stats(t_arr, v_arr[:, 0], cmd_arr[:, 0], mask) if len(t_arr) else {}
    tr_vy = _compute_tracking_stats(t_arr, v_arr[:, 1], cmd_arr[:, 1], mask) if len(t_arr) else {}
    tr_wz = _compute_tracking_stats(t_arr, w_arr[:, 2], cmd_arr[:, 2], mask) if len(t_arr) else {}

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

    da_dt = np.abs(np.diff(act_arr, axis=0)) / max(1e-6, dt) if len(act_arr) > 1 else np.zeros((1, 16))
    raw_clip_frac = float(np.mean(T_raw_clipped)) if T_raw_clipped else 0.0
    wheel_clip_frac = float(np.mean(T_wheel_clipped)) if T_wheel_clipped else 0.0

    last_state = {
        "t": round(float(t_arr[-1]), 3) if len(t_arr) else 0.0,
        "pos": [round(float(x), 3) for x in data.xpos[base]],
        "rpy_deg": [round(math.degrees(x), 2) for x in (T_rpy[-1] if T_rpy else (0.0, 0.0, 0.0))],
        "lin_vel": [round(float(x), 3) for x in (T_v[-1] if T_v else (0.0, 0.0, 0.0))],
        "cmd": [round(float(x), 3) for x in raw_cmd],
    }
    fall_summary = fall_det.finalize(float(t_arr[-1]) if len(t_arr) else 0.0, last_state)
    fell = bool(fall_summary["fall_confirmed"])
    t_fall = fall_summary["t_fall"]
    fall_reason = fall_summary["fall_reason"]

    contact_episodes = contact_mon.finalize(fell=fell, t_fall=t_fall)
    n_minor = sum(1 for e in contact_episodes if e.severity == "MINOR")
    n_major = sum(1 for e in contact_episodes if e.severity == "MAJOR")
    n_crit = sum(1 for e in contact_episodes if e.severity == "CRITICAL")
    n_self_ep = sum(1 for e in contact_episodes if e.category == "PROHIBITED_SELF")
    max_col_sev = "INTENDED"
    for e in contact_episodes:
        if SEVERITY_RANK[e.severity] > SEVERITY_RANK[max_col_sev]:
            max_col_sev = e.severity

    recovery_s = None
    if spec.forces and not fell and len(t_arr):
        t_last = max(float(f["t"]) + float(f["dur"]) for f in spec.forces)
        post = t_arr >= t_last
        if post.any():
            tilt_post = np.maximum(np.abs(rpy_arr[post, 0]), np.abs(rpy_arr[post, 1]))
            bad = np.nonzero(tilt_post > math.radians(float(cfg.val("recover_tilt_deg"))))[0]
            recovery_s = round(float(t_arr[post][bad[-1]] - t_last), 3) if len(bad) else 0.0

    lin_drift_info, lin_drift_warn, lin_drift_msg = _evaluate_linear_drift(
        spec, t_arr, cmd_arr, v_arr, w_arr, pxy_arr, rpy_arr[:, 2] if len(rpy_arr) else np.zeros(0), mask, cfg
    )

    self_clear_min = float(np.min(clr_arr)) if len(clr_arr) else 0.0
    lr_wsep_min = float(np.min(lr_wsep_arr)) if len(lr_wsep_arr) else 0.0
    roll_peak_deg = float(np.degrees(np.max(np.abs(rpy_arr[:, 0])))) if len(rpy_arr) else 0.0
    roll_rms_deg = float(np.degrees(np.sqrt(np.mean(rpy_arr[mask, 0] ** 2)))) if (len(rpy_arr) and mask.any()) else 0.0
    pitch_peak_deg = float(np.degrees(np.max(np.abs(rpy_arr[:, 1])))) if len(rpy_arr) else 0.0
    pitch_rms_deg = float(np.degrees(np.sqrt(np.mean(rpy_arr[mask, 1] ** 2)))) if (len(rpy_arr) and mask.any()) else 0.0
    pz_mean = float(np.mean(pz_arr[mask])) if (len(pz_arr) and mask.any()) else 0.0
    pz_std = float(np.std(pz_arr[mask])) if (len(pz_arr) and mask.any()) else 0.0
    cg_margin_min = float(np.min(cgm_arr)) if len(cgm_arr) else 0.0
    trips_pm = trip_events / max(1e-3, (float(t_arr[-1]) if len(t_arr) else 1.0) / 60.0)

    # Judge Class 1 Hard Safety & Class 2 Warnings
    reasons: list[str] = []
    warnings_list: list[str] = []
    major_is_fail = bool(cfg.val("major_collision_is_hard_fail"))

    if spec.expect_fall:
        passed = fell
        status = "PASS" if passed else "FAIL"
        fail_msg = "" if passed else "Deliberate knockover failed to trigger FALL_CONFIRMED"
    elif spec.expect_nan_fault:
        passed = nan_inf_faults > 0 and not fell
        status = "PASS" if passed else "FAIL"
        fail_msg = "" if passed else f"NaN fail-safe issue: faults={nan_inf_faults}, fell={fell}"
    else:
        if fell:
            reasons.append(f"FALL_CONFIRMED({fall_reason}@{t_fall:.2f}s)")
        elif fall_summary["unrecoverable"]:
            reasons.append("UNRECOVERABLE_INSTABILITY")
        if nan_inf_faults > 0:
            reasons.append(f"nan_inf({nan_inf_faults})")
        if n_crit > 0:
            crit_eps = [e for e in contact_episodes if e.severity == "CRITICAL"]
            reasons.append(f"CRITICAL_COLLISION(x{n_crit}: {crit_eps[0].geom_a}<->{crit_eps[0].geom_b} fn={crit_eps[0].peak_normal_force_N:.0f}N)")
        if n_major > 0:
            maj_eps = [e for e in contact_episodes if e.severity == "MAJOR"]
            msg_m = f"MAJOR_COLLISION(x{n_major}: {maj_eps[0].geom_a}<->{maj_eps[0].geom_b} fn={maj_eps[0].peak_normal_force_N:.0f}N)"
            if major_is_fail:
                reasons.append(msg_m)
            else:
                warnings_list.append(msg_m)

        # Class 2 warnings (never cause SAFETY_FAIL by themselves)
        if n_minor > 0:
            warnings_list.append(f"minor_contact(x{n_minor})")
        if fall_summary["had_near_fall"] and not fell and not fall_summary["unrecoverable"]:
            warnings_list.append(f"NEAR_FALL_RECOVERED(tilt={fall_summary['peak_tilt_deg']:.1f}deg)")
        elif fall_summary["had_transient_instability"] and not fell and not fall_summary["unrecoverable"]:
            warnings_list.append(f"TRANSIENT_INSTABILITY_RECOVERED(tilt={fall_summary['peak_tilt_deg']:.1f}deg)")
        if self_clear_min < float(cfg.val("cross_leg_clearance_warn_m")):
            warnings_list.append(f"low_cross_leg_clear({self_clear_min:.3f}m)")
        if lr_wsep_min < float(cfg.val("lr_wheel_sep_warn_m")):
            warnings_list.append(f"low_lr_wheel_sep({lr_wsep_min:.3f}m)")
        if lin_drift_warn and lin_drift_msg:
            warnings_list.append(lin_drift_msg)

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
        "fall_analysis": fall_summary,
        "collisions": {
            "total_episodes": len(contact_episodes),
            "max_severity": max_col_sev,
            "critical_count": n_crit,
            "major_count": n_major,
            "minor_count": n_minor,
            "prohibited_self_count": n_self_ep,
            "intended_wheel_steps": contact_mon.intended_wheel_ticks,
            "events": [e.to_dict() for e in contact_episodes],
        },
        "outcome": {
            "fell": fell,
            "fall_classification": fall_summary["final_classification"],
            "t_fall": t_fall,
            "fall_reason": fall_reason,
            "t_end": round(float(t_arr[-1]), 3) if len(t_arr) else 0.0,
            "duration_target": round(duration, 3),
            "scaled_fast_mode": fast and duration < spec.duration,
            "self_collision_ticks": contact_mon.self_contact_steps,
            "ground_touch_ticks": contact_mon.nonwheel_world_steps,
            "trunk_contact_ticks": contact_mon.chassis_contact_steps,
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
            "lr_wheel_sep_min_m": round(lr_wsep_min, 4) if len(lr_wsep_arr) else None,
            "wheel_unloading_frac": round(float(np.mean(fz_arr < 1.0)), 4) if len(fz_arr) else None,
        },
        "traction": {
            "wheel_slip_mean_mps": round(float(np.mean(slip_arr)), 3) if len(slip_arr) else None,
            "wheel_slip_p95_mps": round(float(np.percentile(slip_arr, 95)), 3) if len(slip_arr) else None,
            "fz_impact_peak_N": round(float(np.max(fz_arr)), 1) if len(fz_arr) else None,
            "fz_peak_x_weight": round(float(np.max(fz_arr) / (mass * G)), 3) if len(fz_arr) else None,
            "friction_util_max": round(float(contact_mon.max_friction_util), 3),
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
            "deadline_misses_gt_20ms": int(np.sum(inf_arr > float(cfg.val("cycle_budget_ms")))) if len(inf_arr) else 0,
            "nan_inf_faults": nan_inf_faults,
        },
        "scenario_params": {
            "terrain": spec.terrain,
            "payload": list(spec.payload),
            "slope": list(spec.slope) if spec.slope else None,
            "mu": spec.mu,
            "cmd_kind": spec.cmd_kind,
            "cmd_ref": list(spec.cmd_ref),
        },
    }


def compare_cpu_gpu_rollout(
    policy_path: Path,
    deploy_path: Path,
    thresholds: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Verify behavioral parity of CPU vs CUDA inference across an actual 4-s MuJoCo rollout."""
    if not torch.cuda.is_available():
        return {"executed": False}
    probe_spec = SimScenarioSpec(
        scenario_id="TIM_06_PARITY",
        title="CPU vs GPU rollout parity",
        category="Timing/runtime",
        phase="A",
        priority="P1",
        duration=4.0,
        window=(1.0, 4.0),
        cmd_kind="ramp",
        cmd_params={"vx": 3.5},
        cmd_ref=(3.5, 0.0, 0.0),
    )
    res_cpu = run_single_rollout(probe_spec, 0, policy_path, deploy_path, thresholds=thresholds, inference_device="cpu")
    res_gpu = run_single_rollout(probe_spec, 0, policy_path, deploy_path, thresholds=thresholds, inference_device="cuda:0")
    vx_diff = abs(float(res_cpu["tracking"]["vx"]["rmse"]) - float(res_gpu["tracking"]["vx"]["rmse"]))
    tilt_diff = abs(float(res_cpu["stability"]["pitch_peak_deg"]) - float(res_gpu["stability"]["pitch_peak_deg"]))
    return {
        "executed": True,
        "cpu_fell": res_cpu["outcome"]["fell"],
        "gpu_fell": res_gpu["outcome"]["fell"],
        "vx_rmse_diff": round(vx_diff, 5),
        "pitch_peak_diff_deg": round(tilt_diff, 3),
        "behavioral_match": (res_cpu["outcome"]["fell"] == res_gpu["outcome"]["fell"]) and vx_diff < 0.02 and tilt_diff < 0.5,
    }
