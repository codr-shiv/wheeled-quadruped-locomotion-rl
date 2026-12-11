#!/usr/bin/env python3
"""Terrain.py - Interactive DHAV-1W Driving on 3D Rough Grass Terrain with Domain Randomization.

Single-entry driving script controlled by just two flags:
  --model : Path to policy .pt checkpoint (default: submission/final.pt)
  --gamma : Domain Randomization severity from 0.0 to 1.0 (default: 1.0)
            * gamma = 0.0 : Flat smooth grass plane, 0kg load, identical 0.80 friction on all wheels, 0 shoves.
            * gamma = 1.0 : Rugged 3D rough grass heightfield, frequent obstacles (speed bumps, stones,
                            boulders, logs, curbs, moguls), 10kg extreme corner load, independent per-wheel
                            friction varying across all 4 wheels (FL=0.35, FR=0.95, RL=0.60, RR=0.25),
                            250N periodic lateral shoves, motor delay & sensor noise.

Keyboard driving controls (works in MuJoCo GUI window OR terminal):
  UP / DOWN Arrow    : Accelerate / decelerate (±0.5 m/s, -1.5..7.0 m/s)
  LEFT / RIGHT Arrow : Steer direction (nudges heading ±15° and locks hold)
  SPACE / X / Z      : Immediate brake / stop (vx=0, vy=0, wz=0)
  T                  : Cycle speed presets (0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 m/s)
  P / O              : Manual 250N lateral shove (+Y / -Y)
  G / Shift+G        : Adjust gamma live on the fly (±0.1)
  R                  : Reset robot to standing pose at spawn

Usage:
  python3 scripts/Terrain.py --model submission/final.pt --gamma 1.0
  python3 scripts/Terrain.py --gamma 0.5
  python3 scripts/Terrain.py -g 0
  python3 scripts/Terrain.py
"""

from __future__ import annotations

import argparse
import collections
from collections import deque
import math
import os
import queue
import re
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from typing import Any

if "MUJOCO_GL" not in os.environ and ("--video-out" in sys.argv or not os.environ.get("DISPLAY")):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
import torch

# Fast inference threading: 2 threads is 50-60x faster than 16 threads for batch-1 forward passes (avoids thread contention)
torch.set_num_threads(2)

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sim2sim_mujoco_dhav1w as drv
import _ps_dr as pdr
import _scene_builder as scenebuild
from _contacts import SelfContactProbe
from _cog_overlay import CogOverlay


# --------------------------------------------------------------------------- #
# 1. Dynamic Gamma Scene Builder (Flat Plane at gamma=0 -> Rough + Obstacles at 1)
# --------------------------------------------------------------------------- #
# Tallest obstacle at gamma = 1 (metres): the problem statement's ~10 cm obstacles. Every obstacle
# type (plateaus, speed bumps, mounds, stones, rocks, logs, slabs) scales its height up to this.
OBSTACLE_H_MAX = 0.10


def obstacle_h_max(gamma: float, h0: float = 0.040) -> float:
    """Height ceiling for obstacles at this gamma: h0 at gamma 0 -> OBSTACLE_H_MAX at gamma 1."""
    return float(h0 + (OBSTACLE_H_MAX - h0) * gamma)


_POS_RE = re.compile(r'\spos="([^"]+)"')


def _as_mocap_body(geom_xml: str) -> str:
    """Wrap one obstacle geom in its own mocap body (body at the geom's position, geom at the origin).

    Obstacles are streamed ahead of the robot at runtime. A geom attached to the world body cannot be
    moved by writing ``model.geom_pos``: MuJoCo builds the world body's collision BVH once at compile
    time from the original positions, so a moved world geom is still drawn at its new place but no
    longer collides (the wheels drive straight through it). A mocap body is the supported way to move
    static scenery: ``data.mocap_pos`` updates its pose every step and its geom keeps colliding.
    """
    m = _POS_RE.search(geom_xml)
    if m is None:
        return geom_xml
    name = re.search(r'name="([^"]+)"', geom_xml).group(1)
    inner = _POS_RE.sub(' pos="0 0 0"', geom_xml, count=1).strip()
    return f'    <body name="{name}_b" mocap="true" pos="{m.group(1)}">{inner}</body>'


def _footprint_radius(model: mujoco.MjModel, gid: int, z_center: float) -> float:
    """Approximate horizontal radius of an obstacle above the ground (for non-overlapping placement)."""
    t, s = int(model.geom_type[gid]), model.geom_size[gid]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(math.hypot(s[0], s[1]))
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:  # mostly buried: only the cap above z = 0 matters
        return float(math.sqrt(max(s[0] ** 2 - z_center ** 2, 0.0))) if z_center < 0 else float(s[0])
    if t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(max(s[0], s[1]))
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:  # lying on its side (logs, curbs, speed bumps), maybe half-buried
        chord = math.sqrt(max(s[0] ** 2 - z_center ** 2, 0.0)) if z_center < 0 else float(s[0])
        return float(math.hypot(chord, s[1]))
    return float(model.geom_rbound[gid])


def build_gamma_scene(
    gamma: float,
    seed: int = 101,
    robot: str = "dhav1w",
) -> Path:
    """Build terrain XML: flat plane at gamma=0, 3D rough heightfield + frequent obstacles at gamma=1."""
    gamma = float(np.clip(gamma, 0.0, 1.0))

    if gamma <= 0.005:
        # gamma=0: completely flat smooth grass plane, zero obstacles
        return scenebuild.write_scene(
            scenebuild.build_flat_scene(robot=robot),
            "scene_terrain_gamma.xml",
            robot=robot,
        )

    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0

    x_start = 2.5
    x_end = 70.0
    y_half = 2.6

    # 1. Raised Plateaus / Mesas: elevated flat-topped tablelands with rounded transition curbs
    plat_spacing = float(8.0 - 2.5 * gamma)
    for px in np.arange(x_start + 4.0, x_end, plat_spacing):
        hx = float(rng.uniform(0.7, 1.4))
        hy = float(rng.uniform(0.9, 1.6))
        h = float(rng.uniform(0.025, obstacle_h_max(gamma)))
        py = float(rng.uniform(-0.9, 0.9))
        mat = str(rng.choice(["stone_sand", "stone_light", "bump_turf"]))
        # Flat tableland top
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="box" material="{mat}" '
            f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{px:.3f} {py:.3f} {h/2:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
        )
        idx += 1
        # Leading transition curb (rounded cylinder along Y edge to prevent knife-edge clipping)
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{h/2:.4f} {hy:.3f}" pos="{px - hx:.3f} {py:.3f} {h/2:.4f}" '
            f'quat="0.707107 0.707107 0 0" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
        )
        idx += 1
        # Trailing transition curb
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{h/2:.4f} {hy:.3f}" pos="{px + hx:.3f} {py:.3f} {h/2:.4f}" '
            f'quat="0.707107 0.707107 0 0" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
        )
        idx += 1

    # 2. Speed Bumps: spacing scales from 5.5m down to 3.5m at gamma=1
    sb_spacing = float(5.5 - 2.0 * gamma)
    for sb_x in np.arange(x_start + 2.0, x_end, sb_spacing):
        r_sb = float(rng.uniform(0.30, 0.46))
        h_sb = float(rng.uniform(0.030, obstacle_h_max(gamma)))
        w_sb = float(rng.uniform(2.2, 3.2))
        y_center = float(rng.uniform(-0.35, 0.35))
        mat = "speedbump_yellow" if rng.random() < 0.65 else "speedbump_white"
        yaw_deg = float(rng.uniform(-8.0, 8.0))
        yaw_rad = math.radians(yaw_deg)
        c_y, s_y = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
        q0 = c_y * 0.707107
        q1 = c_y * 0.707107
        q2 = -s_y * 0.707107
        q3 = s_y * 0.707107
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{r_sb:.3f} {w_sb:.3f}" pos="{sb_x:.3f} {y_center:.3f} {h_sb - r_sb:.4f}" '
            f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
        )
        idx += 1

    # 3. Dense Multi-scale obstacles (plateaus, moguls, boulders, logs, curbs, stones)
    band_step = float(1.4 - 0.5 * gamma)
    max_h = obstacle_h_max(gamma)

    for x_band in np.arange(x_start, x_end, band_step):
        n_items = int(rng.integers(2, 4 + int(round(2.0 * gamma))))
        for _ in range(n_items):
            cx = float(x_band + rng.uniform(-0.35, 0.35))
            cy = float(rng.uniform(-y_half, y_half))
            choice = rng.random()

            if choice < 0.16:
                # Mini Plateau / Stepped Mesa (flat-topped box)
                hx = float(rng.uniform(0.40, 0.85))
                hy = float(rng.uniform(0.50, 1.10))
                h = float(rng.uniform(0.030, max_h))
                mat = str(rng.choice(["stone_sand", "stone_light", "bump_turf"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="box" material="{mat}" '
                    f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{cx:.3f} {cy:.3f} {h/2:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            elif choice < 0.34:
                # Smooth turf mound / grass mogul (gentle rounded hillock)
                r = float(rng.uniform(0.45, 1.05))
                h = float(rng.uniform(0.030, max_h))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="bump_turf" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            elif choice < 0.50:
                # River stone / rounded granite boulder (sphere)
                r = float(rng.uniform(0.09, 0.22))
                h = float(rng.uniform(0.025, max_h))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="{mat}" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            elif choice < 0.66:
                # Oblong granite rock (ellipsoid)
                rx = float(rng.uniform(0.12, 0.28))
                ry = float(rng.uniform(0.10, 0.24))
                rz = float(rng.uniform(0.06, 0.14))
                h = float(rng.uniform(0.025, max_h))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="ellipsoid" material="{mat}" '
                    f'size="{rx:.3f} {ry:.3f} {rz:.3f}" pos="{cx:.3f} {cy:.3f} {h - rz:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            elif choice < 0.82:
                # Fallen timber log (horizontal cylinder)
                r_log = float(rng.uniform(0.035, max(0.035, max_h / 2)))  # diameter up to max_h
                len_log = float(rng.uniform(1.0, 2.0))
                ang = float(rng.uniform(-35.0, 35.0))
                ang_rad = math.radians(ang)
                c_a, s_a = math.cos(ang_rad / 2), math.sin(ang_rad / 2)
                q0, q1, q2, q3 = c_a * 0.707107, c_a * 0.707107, -s_a * 0.707107, s_a * 0.707107
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="cylinder" material="wood_log" '
                    f'size="{r_log:.3f} {len_log/2:.3f}" pos="{cx:.3f} {cy:.3f} {r_log:.4f}" '
                    f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            else:
                # Low natural stone slab / flat stepping curb
                hx = float(rng.uniform(0.20, 0.45))
                hy = float(rng.uniform(0.25, 0.55))
                h = float(rng.uniform(0.025, max_h))
                mat = str(rng.choice(["stone_light", "stone_sand", "stone_dark"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="box" material="{mat}" '
                    f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{cx:.3f} {cy:.3f} {h/2:.4f}" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
                )
            idx += 1

    roughness = float(0.018 * gamma)
    hfield_asset = (
        f'    <hfield name="rough_grass" file="../meshes/hfield_lrough03.png" '
        f'size="150 15 {roughness:.4f} 0.1"/>\n'
    )
    hdr = scenebuild._scene_header(f"{robot}_terrain_gamma", robot)
    hdr = hdr.replace("  </asset>", pdr._EXTRA_MATERIALS + hfield_asset + "  </asset>")
    floor_geoms = (
        '    <geom name="bedrock" type="plane" size="0 0 0.05" material="grass" pos="0 0 0" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>\n'
        '    <geom name="floor" type="hfield" hfield="rough_grass" material="grass" pos="152.5 0 0" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>\n'
    )
    xml_str = (
        hdr
        + "  <worldbody>\n"
        + scenebuild._SCENE_LIGHT
        + floor_geoms
        + "\n".join(_as_mocap_body(g) for g in geoms)
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )
    return scenebuild.write_scene(xml_str, "scene_terrain_gamma.xml", robot=robot)


def build_line_10cm_scene(
    seed: int = 101,
    robot: str = "dhav1w",
) -> Path:
    """Build flat checkerboard ground XML with evenly spaced 10 cm cylinder obstacles along +X."""
    geoms: list[str] = []
    r_cyl = 0.05  # radius 5 cm -> 10 cm tall cylinder resting on z=0
    w_half = 1.50  # 3.0 m wide across Y=0
    spacing = 12.0

    for idx, x in enumerate(np.arange(3.5, 240.0, spacing)):
        mat = "speedbump_yellow" if idx % 2 == 0 else "speedbump_white"
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{r_cyl:.3f} {w_half:.3f}" pos="{x:.3f} 0.000 {r_cyl:.4f}" '
            f'quat="0.707107 0.707107 0 0" contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>'
        )

    hdr = scenebuild._scene_header(f"{robot}_terrain_line10", robot)
    hdr = hdr.replace("  </asset>", pdr._EXTRA_MATERIALS + "  </asset>")
    floor_geom = (
        '    <geom name="floor" type="plane" size="0 0 0.05" material="grass" pos="0 0 0" '
        'contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"/>\n'
    )
    xml_str = (
        hdr
        + "  <worldbody>\n"
        + scenebuild._SCENE_LIGHT
        + floor_geom
        + "\n".join(_as_mocap_body(g) for g in geoms)
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )
    return scenebuild.write_scene(xml_str, "scene_terrain_line10.xml", robot=robot)


# --------------------------------------------------------------------------- #
# 2. Gamma Domain Randomization Mapping (Per-Wheel Friction Variance)
# --------------------------------------------------------------------------- #
def get_gamma_dr_params(gamma: float, rng: np.random.Generator) -> pdr.DRParams:
    """Derive full domain randomization parameters continuously from gamma in [0.0, 1.0]."""
    gamma = float(np.clip(gamma, 0.0, 1.0))

    # Payload: always 10 kg at extreme corner (+7cm, +7cm, +14cm) regardless of gamma
    pkg = 10.0
    pdx = 0.07
    pdy = 0.07
    pdz = 0.14

    # Per-wheel friction: at gamma=0, all wheels are identical 0.80.
    # At gamma=1, wheels vary widely: FL=0.35, FR=0.95, RL=0.60, RR=0.25
    mu_fl = float(0.80 - 0.45 * gamma)
    mu_fr = float(0.80 + 0.15 * gamma)
    mu_rl = float(0.80 - 0.20 * gamma)
    mu_rr = float(0.80 - 0.55 * gamma)

    wheel_mu_dict = {
        "FL": mu_fl,
        "FR": mu_fr,
        "RL": mu_rl,
        "RR": mu_rr,
    }

    # Actuator kp/kd scaling jitter scales with gamma
    kp_s = float(1.0 + gamma * rng.uniform(-0.20, 0.20))
    kd_s = float(1.0 + gamma * rng.uniform(-0.20, 0.20))
    eff_s = float(1.0 - gamma * rng.uniform(0.0, 0.15))
    mass_s = float(1.0 + gamma * rng.uniform(-0.06, 0.06))
    damp_s = float(1.0 + gamma * rng.uniform(-0.15, 0.15))

    # Delay steps: 0 at gamma=0 -> 2 substeps at gamma=1
    delay_steps = int(round(2.0 * gamma))

    # Lateral shove: 0 N at gamma=0 -> 250 N at gamma=1
    push_n = float(250.0 * gamma)

    return pdr.DRParams(
        payload_kg=pkg,
        payload_dx=pdx,
        payload_dy=pdy,
        payload_dz=pdz,
        wheel_mu_slide=0.80,
        wheel_mu_spin=float(0.02 * (1.0 - 0.5 * gamma)),
        wheel_mu_roll=float(0.01 * (1.0 - 0.5 * gamma)),
        wheel_mu_per_leg=wheel_mu_dict,
        kp_scale=kp_s,
        kd_scale=kd_s,
        effort_scale=eff_s,
        link_mass_scale=mass_s,
        joint_damping_scale=damp_s,
        encoder_bias_max_rad=float(0.025 * gamma),
        obs_noise_scale=float(0.5 * gamma),
        physics_delay_steps=delay_steps,
        extra_control_delay=0,
        push_force_n=push_n,
        push_dur_s=0.10 if push_n > 1.0 else 0.0,
        push_start_s=4.0,
        push_angle_rad=1.5708,  # +Y lateral shove
    )


# --------------------------------------------------------------------------- #
# 3. Dual Terminal & GLFW Keyboard Reader
# --------------------------------------------------------------------------- #
class _TerminalKeyReader:
    def __init__(self):
        self._orig = None
        self._pipe_r, self._pipe_w = os.pipe()
        self._thread = None
        self._stop = False
        self._q = queue.SimpleQueue()

    def __enter__(self):
        if sys.stdin.isatty():
            try:
                self._orig = termios.tcgetattr(sys.stdin)
                tty.setcbreak(sys.stdin.fileno())
            except Exception:
                self._orig = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop = True
        try:
            os.write(self._pipe_w, b"x")
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=0.3)
        try:
            os.close(self._pipe_r)
            os.close(self._pipe_w)
        except Exception:
            pass
        if self._orig is not None and sys.stdin.isatty():
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._orig)
            except Exception:
                pass

    def _run(self):
        if not sys.stdin.isatty():
            return
        fd = sys.stdin.fileno()
        while not self._stop:
            try:
                rlist, _, _ = select.select([fd, self._pipe_r], [], [], 0.1)
            except Exception:
                break
            if self._stop:
                break
            if self._pipe_r in rlist:
                break
            if fd in rlist:
                try:
                    ch = os.read(fd, 32).decode("utf-8", errors="ignore")
                except Exception:
                    break
                if not ch:
                    break
                i = 0
                while i < len(ch):
                    if ch[i:i + 3] == "\x1b[A":
                        self._q.put("UP"); i += 3
                    elif ch[i:i + 3] == "\x1b[B":
                        self._q.put("DOWN"); i += 3
                    elif ch[i:i + 3] == "\x1b[C":
                        self._q.put("RIGHT"); i += 3
                    elif ch[i:i + 3] == "\x1b[D":
                        self._q.put("LEFT"); i += 3
                    elif ch[i] in ("\x1b", "\x03"):
                        self._q.put("ESC"); i += 1
                    else:
                        c = ch[i]
                        if c == " ": self._q.put("SPACE")
                        elif c == "\r" or c == "\n": self._q.put("ENTER")
                        else: self._q.put(c.upper())
                        i += 1

    def poll_keys(self) -> list[str]:
        keys = []
        while not self._q.empty():
            try:
                keys.append(self._q.get_nowait())
            except queue.Empty:
                break
        return keys


def _map_glfw_keycode(keycode: int) -> str | None:
    code_map = {
        265: "UP", 264: "DOWN", 263: "LEFT", 262: "RIGHT",
        32: "SPACE", 256: "ESC", 257: "ENTER", 259: "BACKSPACE",
        87: "W", 83: "S", 65: "A", 68: "D", 81: "Q", 69: "E",
        74: "J", 76: "L",
        88: "X", 90: "Z", 67: "C", 82: "R", 84: "T", 72: "H",
        80: "P", 79: "O", 71: "G", 75: "K", 86: "V", 77: "M",
        48: "0", 49: "1", 50: "2", 51: "3", 52: "4", 53: "5", 54: "6", 55: "7", 56: "8", 57: "9",
    }
    return code_map.get(keycode)


def _update_user_arrows(
    viewer,
    base_pos: np.ndarray,
    rot: np.ndarray,
    cmd_vel: np.ndarray,
    actual_vel: np.ndarray,
    anchor_yaw: float,
    push_vec: np.ndarray | None,
) -> None:
    scn = getattr(viewer, "user_scn", None)
    if scn is None:
        return
    scn.ngeom = 0
    origin = base_pos + np.array([0.0, 0.0, 0.28], dtype=np.float64)

    # Yellow arrow: straight-course anchor heading reference
    if scn.ngeom < scn.maxgeom:
        anc_dir = np.array([math.cos(anchor_yaw), math.sin(anchor_yaw), 0.0], dtype=np.float64)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array([1.0, 0.85, 0.15, 0.70], dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            0.015,
            origin + np.array([0.0, 0.0, 0.05], dtype=np.float64),
            origin + np.array([0.0, 0.0, 0.05], dtype=np.float64) + anc_dir * 1.15,
        )
        scn.ngeom += 1

    # Green arrow: commanded velocity in world frame
    cmd_b = np.array([cmd_vel[0], cmd_vel[1], 0.0], dtype=np.float64)
    speed = float(np.linalg.norm(cmd_b))
    if speed > 0.05 and scn.ngeom < scn.maxgeom:
        cmd_w = rot @ cmd_b
        cmd_w[2] = 0.0
        length = min(max(speed * 0.25, 0.25), 1.6)
        dir_w = cmd_w / max(float(np.linalg.norm(cmd_w)), 1e-6)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array([0.15, 0.95, 0.35, 0.90], dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            0.028,
            origin,
            origin + dir_w * length,
        )
        scn.ngeom += 1

    # Cyan arrow: actual velocity vector in world frame (shows slip / drift angle vs green)
    act_b = np.array([actual_vel[0], actual_vel[1], 0.0], dtype=np.float64)
    act_speed = float(np.linalg.norm(act_b))
    if act_speed > 0.10 and scn.ngeom < scn.maxgeom:
        act_w = rot @ act_b
        act_w[2] = 0.0
        alen = min(max(act_speed * 0.25, 0.25), 1.6)
        adir_w = act_w / max(float(np.linalg.norm(act_w)), 1e-6)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array([0.10, 0.85, 1.0, 0.90], dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            0.020,
            origin - np.array([0.0, 0.0, 0.03], dtype=np.float64),
            origin - np.array([0.0, 0.0, 0.03], dtype=np.float64) + adir_w * alen,
        )
        scn.ngeom += 1

    # Red arrow: active external shove
    if push_vec is not None and float(np.linalg.norm(push_vec)) > 1.0 and scn.ngeom < scn.maxgeom:
        pnorm = float(np.linalg.norm(push_vec))
        pdir = push_vec / pnorm
        plen = min(max(pnorm / 250.0 * 0.7, 0.35), 1.3)
        start = base_pos + np.array([0.0, 0.0, 0.08], dtype=np.float64) - pdir * plen
        end = base_pos + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array([1.0, 0.15, 0.15, 0.95], dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            0.040,
            start,
            end,
        )
        scn.ngeom += 1


# --------------------------------------------------------------------------- #
# 4. Main Simulation & Driving Loop
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Interactive DHAV-1W Driving on 3D Rough Grass Terrain with Domain Randomization."
    )
    ap.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to trained policy .pt checkpoint (default: submission/final.pt)",
    )
    ap.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        help="Optional positional path to model .pt (e.g. 'python3 scripts/terrain.py submission/final.pt')",
    )
    ap.add_argument(
        "--gamma", "-g",
        type=float,
        default=1.0,
        help="Domain Randomization & terrain severity from 0.0 (flat/no load) to 1.0 (rough/extreme load, default: 1.0)",
    )
    ap.add_argument(
        "--terrain",
        choices=["gamma", "line10"],
        default="gamma",
        help="Terrain mode: 'gamma' (default rough+obstacles) or 'line10' (flat ground + line of 10 cm obstacles).",
    )
    ap.add_argument("--vx", type=float, default=0.0, help="Initial forward velocity command [m/s] (default: 0.0).")
    ap.add_argument("--duration", type=float, default=0.0, help="Stop after this many sim seconds (0 = unlimited).")
    ap.add_argument("--video-out", type=str, default=None, help="Headless GPU-rendered MP4 output path (requires --duration or defaults to 15s).")
    ap.add_argument("--no-hud", action="store_true", help="Hide MuJoCo HUD overlay text.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed.")
    ap.add_argument("--cog", action=argparse.BooleanOptionalAction, default=True,
                    help="Live centre-of-gravity marker + height-vs-time graph (default on).")
    ap.add_argument("--rc", nargs="?", const="/dev/ttyUSB0", default=None, metavar="PORT",
                    help="Drive with the FlySky CT6B via the ESP32 (default port /dev/ttyUSB0). "
                         "Calibrate first: python scripts/rc_calibrate.py")
    ap.add_argument("--rc-cal", default=None, help="RC calibration file (default ~/.config/xterra/rc_calibration.json).")
    args = ap.parse_args()

    gamma = float(np.clip(args.gamma, 0.0, 1.0))
    model_path = args.model_pos or args.model or "submission/final.pt"

    if not Path(model_path).is_file():
        candidates = [
            _REPO_ROOT / "submission" / "final.pt",
            _REPO_ROOT / "models" / "mujica_stroke4" / "model_499.pt",
            _REPO_ROOT / "models" / "bestmodel.pt",
        ]
        for c in candidates:
            if c.is_file():
                model_path = str(c)
                break

    print("\n" + "=" * 76)
    print(f"  DHAV-1W INTERACTIVE TELEOP [GAMMA = {gamma:.2f}]")
    print("=" * 76)
    print(f"  Model       : {model_path}")
    print(f"  Gamma       : {gamma:.2f} (0.0 = flat plane/no load  <-->  1.0 = rough heightfield/extreme load)")

    rng = np.random.default_rng(args.seed)
    bundle = pdr.load_policy_bundle(model_path)

    # 1. Build & compile terrain scene
    if args.terrain == "line10":
        scene_path = build_line_10cm_scene(seed=args.seed)
    else:
        scene_path = build_gamma_scene(gamma=gamma, seed=args.seed)
    print(f"  Scene       : {scene_path.name}")
    model, handles = pdr.compile_model_with_payload_slot(str(scene_path))
    # Semi-implicit Euler gives 3.3x speedup over RK4 4-pass sub-stepping while maintaining contact stability
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    data = mujoco.MjData(model)

    # Prevent near-plane mesh clipping through robot body and disable dark horizon fog
    model.vis.map.znear = 0.002
    model.vis.map.zfar = 150.0
    model.vis.map.fogstart = 100.0
    model.vis.map.fogend = 150.0

    # Joint & Actuator indices
    qpos_idx = np.asarray([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in drv.POLICY_JOINT_NAMES], dtype=np.intp)
    dof_idx = np.asarray([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in drv.POLICY_JOINT_NAMES], dtype=np.intp)
    act_idx = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in drv.POLICY_ACT_NAMES]
    is_pos_joint = np.asarray([k == "position" for k in bundle.per_joint_kind], dtype=bool)
    base_id = handles["base_id"]
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    trunk_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
    self_probe = SelfContactProbe(model)

    # Obstacle geoms for endless forward streaming
    # Each streamed obstacle is a mocap body holding one geom (see _as_mocap_body): moving it through
    # data.mocap_pos keeps it solid. recycle_geom_ids keeps its name for the count printed below.
    recycle_geom_ids = [
        i for i in range(model.ngeom)
        if model.geom(i).name and any(model.geom(i).name.startswith(pfx) for pfx in ("tr_obs_", "tr_bump_", "g_obs_"))
        and int(model.body_mocapid[model.geom_bodyid[i]]) >= 0
    ]
    obs_mocap = {gid: int(model.body_mocapid[model.geom_bodyid[gid]]) for gid in recycle_geom_ids}
    geom_z0 = {gid: float(model.body_pos[model.geom_bodyid[gid]][2]) for gid in recycle_geom_ids}
    obs_radius = {gid: _footprint_radius(model, gid, geom_z0[gid]) for gid in recycle_geom_ids}

    # 2. Derive & apply initial Gamma DR (per-wheel friction, payload, actuator scaling)
    dr_params = get_gamma_dr_params(gamma, rng)
    if args.terrain == "line10":
        dr_params.wheel_mu_per_leg = {"FL": 0.80, "FR": 0.80, "RL": 0.80, "RR": 0.80}
    robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
    actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr_params)
    encoder_bias = pdr.sample_encoder_bias(rng, dr_params.encoder_bias_max_rad)

    # Newton's 3rd Law solid contact enforcement: prevent wheels entering objects
    wheel_gids = set(handles.get("wheel_gids", []))
    for gid in wheel_gids:
        if gid >= 0:
            model.geom_solref[gid] = [0.002, 1.0]
            model.geom_solimp[gid] = [0.95, 0.99, 0.001, 0.5, 2.0]

    for i in range(model.ngeom):
        name = model.geom(i).name
        if name in ("floor", "bedrock") or (name and name.startswith("tr_obs_")):
            model.geom_solref[i] = [0.002, 1.0]
            model.geom_solimp[i] = [0.95, 0.99, 0.001, 0.5, 2.0]

    mu_dict = dr_params.wheel_mu_per_leg or {"FL": 0.8, "FR": 0.8, "RL": 0.8, "RR": 0.8}
    print(f"  Payload     : {dr_params.payload_kg:.1f} kg @ ({dr_params.payload_dx*100:+.1f}, {dr_params.payload_dy*100:+.1f}, {dr_params.payload_dz*100:+.1f}) cm (total={robot_mass:.2f} kg)")
    print(f"  Frictions   : FL={mu_dict['FL']:.2f} | FR={mu_dict['FR']:.2f} | RL={mu_dict['RL']:.2f} | RR={mu_dict['RR']:.2f} (varying across 4 wheels)")
    print(f"  Motor scale : kp={dr_params.kp_scale:.2f}x  kd={dr_params.kd_scale:.2f}x  eff={dr_params.effort_scale:.2f}x  delay={dr_params.physics_delay_steps}substeps")
    print(f"  Obstacles   : {len(recycle_geom_ids)} active geoms streaming endlessly ahead")
    print("-" * 76)
    print("  KEYBOARD CONTROLS (works in MuJoCo GUI window OR terminal):")
    print("    UP / DOWN Arrows   : Adjust vx speed [-10.0 .. +10.0 m/s] (±0.5 m/s step)")
    print("    LEFT / RIGHT Arrows: Adjust vy lateral speed [-10.0 .. +10.0 m/s] (±0.5 m/s step)")
    print("    Q / E              : Steer heading direction (yaw target ±15° and lock hold)")
    print("    J / L              : Adjust continuous yaw rate wz [-1.5 .. +1.5 rad/s] (±0.2 rad/s)")
    print("    W / S              : Adjust vx forward / reverse [-10.0 .. +10.0 m/s]")
    print("    A / D              : Adjust vy strafe left / right [-10.0 .. +10.0 m/s]")
    print("    SPACE / X / Z      : Immediate brake / stop (vx=0, vy=0, wz=0)")
    print("    C                  : Zero yaw & re-anchor straight heading hold")
    print("    M                  : Toggle arrow mode (Speed vx/vy vs Steer yaw)")
    print("    T                  : Cycle forward speed (0 -> 1 -> 2 -> ... -> 10 m/s)")
    print("    0 .. 9             : Set vx directly (0 to 9 m/s)")
    print("    K                  : Re-randomize wheel friction along path")
    print("    P / O              : Apply 250N lateral shove (+Y / -Y) right now")
    print("    G / Shift+G        : Adjust gamma live on the fly (±0.1)")
    print("    H                  : Toggle on-screen HUD overlay text (ON / OFF)")
    print("    R                  : Reset robot to standing pose at spawn")
    print("=" * 76 + "\n")

    def reset_robot():
        nonlocal wall_start, sim_anchor, last_sim_time, last_sync_t, last_hud_t
        mujoco.mj_resetData(model, data)
        adr = model.jnt_qposadr[bjid]
        data.qpos[adr + 0] = 0.0
        data.qpos[adr + 1] = 0.0
        data.qpos[adr + 2] = bundle.init_pos_z
        data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        for i in range(drv.NUM_JOINTS):
            data.qpos[qpos_idx[i]] = bundle.default_joint_pos[i]
        mujoco.mj_forward(model, data)
        wall_start = time.perf_counter()
        sim_anchor = float(data.time)
        last_sim_time = float(data.time)
        last_sync_t = 0.0
        last_hud_t = 0.0

    reset_robot()

    sim_dt = float(model.opt.timestep)
    decimation = int(round(bundle.policy_dt / sim_dt))
    delay_buf: deque[np.ndarray] = deque(maxlen=16)

    cmd_vel = np.array([float(args.vx), 0.0, 0.0], dtype=np.float32)
    cmd_pose = bundle.default_pose_cmd.copy()
    heading_hold = drv.HeadingHold.from_deploy_cfg(
        bundle.deploy_cfg, stiffness=(6.0 if args.terrain == "line10" else 2.0)
    )

    rc_in, rc_state = None, None
    if args.rc:
        import _rc_input  # noqa: PLC0415  (optional: needs pyserial and a calibration file)

        rc_in = _rc_input.RCInput(args.rc, args.rc_cal or _rc_input.DEFAULT_CAL)   # limits: _rc_input.LIMITS
        print(f"[RC] FlySky on {args.rc}: limits vx {rc_in.limits['vx']} vy {rc_in.limits['vy']} wz {rc_in.limits['wz']}")
        print("[RC] RIGHT stick up/down = vx, RIGHT stick left/right = vy, LEFT stick left/right = wz;"
              " let go = stop. Keyboard speed keys are overridden while --rc is on.")

    key_q: queue.SimpleQueue[str] = queue.SimpleQueue()

    def _viewer_key_cb(keycode: int) -> None:
        mapped = _map_glfw_keycode(keycode)
        if mapped is not None:
            key_q.put(mapped)

    _series_label = (
        f"{dr_params.payload_kg:.0f} kg at a corner" if dr_params.payload_kg >= 0.5 else "No payload"
    )
    cog_overlay = CogOverlay(series_label=_series_label) if args.cog else None

    duration_s = float(args.duration) if args.duration > 0.0 else (15.0 if args.video_out else 0.0)
    renderer = None
    frames: list[np.ndarray] = []

    if args.video_out:
        import contextlib  # noqa: PLC0415

        class _HeadlessViewer:
            _headless = True

            def __init__(self) -> None:
                self.cam = mujoco.MjvCamera()
                self.user_scn = None
                self._running = True

            def is_running(self) -> bool:
                return self._running

            def lock(self):
                return contextlib.nullcontext()

            def sync(self) -> None:
                pass

            def set_texts(self, _texts) -> None:
                pass

            def set_figures(self, _figs) -> None:
                pass

            def close(self) -> None:
                self._running = False

        viewer = _HeadlessViewer()
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 1280)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), 720)
        renderer = mujoco.Renderer(model, width=1280, height=720)
    else:
        from mujoco import viewer as _mj_viewer
        viewer = _mj_viewer.launch_passive(
            model, data, key_callback=_viewer_key_cb, show_right_ui=False
        )
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = base_id
    viewer.cam.distance = 3.2
    viewer.cam.elevation = -18.0
    viewer.cam.azimuth = 135.0

    step = 0
    ps = 0
    obs_history = np.zeros(bundle.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = bundle.default_joint_pos.copy()
    for ii in range(drv.NUM_JOINTS):
        if bundle.per_joint_kind[ii] == "velocity":
            targets[ii] = 0.0

    active_push_vec: np.ndarray | None = None
    push_end_t = -1.0
    next_shove_t = 5.0
    last_sim_time = data.time
    last_print_t = -1.0
    wall_start = time.perf_counter()
    sim_anchor = float(data.time)
    last_sync_t = 0.0
    last_hud_t = 0.0

    def _capture_drift_anchor():
        rot0 = drv._rot_from_quat(data.xquat[base_id])
        yaw0 = float(drv._rpy_from_rot(rot0)[2])
        return np.array([data.xpos[base_id][0], data.xpos[base_id][1]], dtype=np.float64), yaw0

    drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
    prev_was_turning = False
    prev_was_stopped = True
    max_tilt_deg = 0.0
    self_cols = 0
    fall_reason = None
    show_hud = not args.no_hud
    arrow_mode = "steer"  # "steer" (Left/Right steers heading hold) or "speed" (vy)
    next_friction_t = 3.0

    lin_v = np.zeros(3, dtype=np.float32)
    ang_v = np.zeros(3, dtype=np.float32)
    hdg_drift_deg = 0.0
    path_drift_deg = 0.0
    slip_angle_deg = 0.0
    d_lat = 0.0
    tilt_deg = 0.0

    def _trigger_shove(direction_y: float = 1.0, force_n: float | None = None):
        nonlocal active_push_vec, push_end_t
        f = (dr_params.push_force_n if force_n is None else force_n)
        if f <= 1.0:
            return
        active_push_vec = np.array([0.0, direction_y * f, 0.0], dtype=np.float64)
        push_end_t = float(data.time) + 0.10
        print(f"\n[SHOVE] Applied {f:.0f} N lateral push ({'LEFT' if direction_y > 0 else 'RIGHT'}) at t={data.time:.1f}s")

    def _handle_key(k: str):
        nonlocal cmd_vel, gamma, dr_params, robot_mass, actuator, kp_arr, kd_arr, encoder_bias
        nonlocal targets, obs_history, history_primed, last_action
        nonlocal show_hud, max_tilt_deg, self_cols, drift_anchor_xy, drift_anchor_yaw
        nonlocal prev_was_turning, prev_was_stopped, fall_reason, active_push_vec
        nonlocal arrow_mode, next_friction_t

        if k in ("UP", "W"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] + 0.5, -10.0, 10.0))
            print(f"[CMD] vx: {cmd_vel[0]:+.1f} m/s")
        elif k in ("DOWN", "S"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] - 0.5, -10.0, 10.0))
            print(f"[CMD] vx: {cmd_vel[0]:+.1f} m/s")
        elif k == "LEFT":
            if arrow_mode == "speed":
                cmd_vel[1] = float(np.clip(cmd_vel[1] + 0.5, -10.0, 10.0))
                print(f"[CMD] vy (lateral left): {cmd_vel[1]:+.1f} m/s")
            else:
                rot = drv._rot_from_quat(data.xquat[base_id])
                curr_yaw = float(drv._rpy_from_rot(rot)[2])
                if heading_hold.target is None:
                    heading_hold.target = curr_yaw
                heading_hold.target = drv._wrap_to_pi(heading_hold.target + math.radians(15.0))
                drift_anchor_yaw = heading_hold.target
                print(f"[STEER] Steered heading LEFT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
        elif k == "RIGHT":
            if arrow_mode == "speed":
                cmd_vel[1] = float(np.clip(cmd_vel[1] - 0.5, -10.0, 10.0))
                print(f"[CMD] vy (lateral right): {cmd_vel[1]:+.1f} m/s")
            else:
                rot = drv._rot_from_quat(data.xquat[base_id])
                curr_yaw = float(drv._rpy_from_rot(rot)[2])
                if heading_hold.target is None:
                    heading_hold.target = curr_yaw
                heading_hold.target = drv._wrap_to_pi(heading_hold.target - math.radians(15.0))
                drift_anchor_yaw = heading_hold.target
                print(f"[STEER] Steered heading RIGHT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
        elif k == "A":
            cmd_vel[1] = float(np.clip(cmd_vel[1] + 0.5, -10.0, 10.0))
            print(f"[CMD] vy (strafe left): {cmd_vel[1]:+.1f} m/s")
        elif k == "D":
            cmd_vel[1] = float(np.clip(cmd_vel[1] - 0.5, -10.0, 10.0))
            print(f"[CMD] vy (strafe right): {cmd_vel[1]:+.1f} m/s")
        elif k in ("Q", "STEER_LEFT"):
            rot = drv._rot_from_quat(data.xquat[base_id])
            curr_yaw = float(drv._rpy_from_rot(rot)[2])
            if heading_hold.target is None:
                heading_hold.target = curr_yaw
            heading_hold.target = drv._wrap_to_pi(heading_hold.target + math.radians(15.0))
            drift_anchor_yaw = heading_hold.target
            print(f"[STEER] Steered heading LEFT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
        elif k in ("E", "STEER_RIGHT"):
            rot = drv._rot_from_quat(data.xquat[base_id])
            curr_yaw = float(drv._rpy_from_rot(rot)[2])
            if heading_hold.target is None:
                heading_hold.target = curr_yaw
            heading_hold.target = drv._wrap_to_pi(heading_hold.target - math.radians(15.0))
            drift_anchor_yaw = heading_hold.target
            print(f"[STEER] Steered heading RIGHT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
        elif k == "J":
            cmd_vel[2] = float(np.clip(cmd_vel[2] + 0.2, -1.5, 1.5))
            print(f"[CMD] wz (yaw rate left): {cmd_vel[2]:+.2f} rad/s")
        elif k == "L":
            cmd_vel[2] = float(np.clip(cmd_vel[2] - 0.2, -1.5, 1.5))
            print(f"[CMD] wz (yaw rate right): {cmd_vel[2]:+.2f} rad/s")
        elif k == "M":
            arrow_mode = "steer" if arrow_mode == "speed" else "speed"
            print(f"[MODE] Arrow keys mode switched to: {arrow_mode.upper()} ({'vx & vy speed commands up to 10 m/s' if arrow_mode == 'speed' else 'vx speed & yaw steer'})")
        elif k in ("SPACE", "X", "Z"):
            cmd_vel[:] = 0.0
            print("[CMD] ZERO STOP (Brake applied)")
        elif k == "C":
            rot = drv._rot_from_quat(data.xquat[base_id])
            curr_yaw = float(drv._rpy_from_rot(rot)[2])
            heading_hold.target = curr_yaw
            cmd_vel[1] = 0.0
            cmd_vel[2] = 0.0
            drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
            print(f"\n[DRIFT] Re-anchored heading hold at yaw={math.degrees(drift_anchor_yaw):+.1f}°")
        elif k == "H":
            show_hud = not show_hud
            print(f"[HUD] Toggled overlay: {'ON' if show_hud else 'OFF'}")
        elif k == "T":
            speeds = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
            cur_s = round(float(cmd_vel[0]))
            nxt_s = speeds[(int(cur_s) + 1) % len(speeds)] if cur_s in speeds else 1.0
            cmd_vel[0] = float(nxt_s)
            print(f"[CMD] Speed preset: vx={cmd_vel[0]:.1f} m/s")
        elif k in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
            cmd_vel[0] = float(int(k))
            print(f"[CMD] Set vx directly: {cmd_vel[0]:.1f} m/s")
        elif k == "K":
            # Re-randomize wheel friction along run
            fl_mu = float(np.clip(0.80 - 0.55 * gamma + rng.uniform(-0.30, 0.30) * gamma, 0.15, 1.25))
            fr_mu = float(np.clip(0.80 + 0.15 * gamma + rng.uniform(-0.30, 0.30) * gamma, 0.15, 1.25))
            rl_mu = float(np.clip(0.80 - 0.20 * gamma + rng.uniform(-0.30, 0.30) * gamma, 0.15, 1.25))
            rr_mu = float(np.clip(0.80 - 0.50 * gamma + rng.uniform(-0.30, 0.30) * gamma, 0.15, 1.25))
            dr_params.wheel_mu_per_leg = {"FL": fl_mu, "FR": fr_mu, "RL": rl_mu, "RR": rr_mu}
            with viewer.lock():
                leg_order = ["FL", "FR", "RL", "RR"]
                for i, g in enumerate(handles["wheel_gids"]):
                    if g >= 0 and i < len(leg_order):
                        model.geom_friction[g, 0] = dr_params.wheel_mu_per_leg[leg_order[i]]
            print(f"\n[FRICTION SHIFT] Wheels mu: FL={fl_mu:.2f} FR={fr_mu:.2f} RL={rl_mu:.2f} RR={rr_mu:.2f}")
        elif k == "P":
            _trigger_shove(direction_y=+1.0)
        elif k == "O":
            _trigger_shove(direction_y=-1.0)
        elif k == "G":
            gamma = float(np.clip(gamma + 0.1, 0.0, 1.0))
            dr_params = get_gamma_dr_params(gamma, rng)
            if args.terrain == "line10":
                dr_params.wheel_mu_per_leg = {"FL": 0.80, "FR": 0.80, "RL": 0.80, "RR": 0.80}
            with viewer.lock():
                robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
            actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr_params)
            if cog_overlay is not None:
                cog_overlay.series_label = (
                    f"{dr_params.payload_kg:.0f} kg at a corner" if dr_params.payload_kg >= 0.5 else "No payload"
                )
            mu_d = dr_params.wheel_mu_per_leg
            print(f"\n[GAMMA UP] gamma={gamma:.2f} | Payload={dr_params.payload_kg:.1f}kg | Wheels mu: FL={mu_d['FL']:.2f}, FR={mu_d['FR']:.2f}, RL={mu_d['RL']:.2f}, RR={mu_d['RR']:.2f}")
        elif k == "R":
            with viewer.lock():
                reset_robot()
            cmd_vel[:] = 0.0
            heading_hold.reset()
            obs_history[:] = 0.0
            history_primed = False
            last_action[:] = 0.0
            targets[:] = bundle.default_joint_pos
            delay_buf.clear()
            drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
            prev_was_turning = False
            prev_was_stopped = True
            max_tilt_deg = 0.0
            self_cols = 0
            fall_reason = None
            active_push_vec = None
            next_friction_t = data.time + 3.0
            print("\n[RESET] Robot reset to standing pose at spawn.")

    with _TerminalKeyReader() as term_keys:
        try:
            while viewer.is_running():
                while not key_q.empty():
                    _handle_key(key_q.get_nowait())
                for tk in term_keys.poll_keys():
                    _handle_key(tk)
                if rc_in is not None:
                    rc_cmd = rc_in.command()
                    cmd_vel[:] = (rc_cmd.vx, rc_cmd.vy, rc_cmd.wz)
                    if rc_cmd.reason != rc_state:
                        rc_state = rc_cmd.reason
                        print(f"[RC] {rc_state}")

                last_sim_time = data.time

                # Control policy tick (50 Hz)
                if step % decimation == 0:
                    ps += 1
                    rot = drv._rot_from_quat(data.xquat[base_id])
                    rpy = drv._rpy_from_rot(rot)
                    ang_vel_b = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)
                    proj_grav = (rot.T @ np.array([0, 0, -1], dtype=np.float32)).astype(np.float32)

                    jp_raw = (data.qpos[qpos_idx] - bundle.default_joint_pos).astype(np.float32)
                    for ii in range(drv.NUM_JOINTS):
                        if bundle.per_joint_kind[ii] == "velocity":
                            jp_raw[ii] = 0.0
                    jv_raw = data.qvel[dof_idx].astype(np.float32)

                    # Sensor noise & bias
                    if dr_params.obs_noise_scale > 0:
                        ang_v_obs, pg_obs, jp_obs, jv_obs = pdr.apply_obs_noise_and_bias(
                            ang_vel_b, proj_grav, jp_raw, jv_raw, encoder_bias, dr_params.obs_noise_scale, rng
                        )
                    else:
                        ang_v_obs, pg_obs, jp_obs, jv_obs = ang_vel_b, proj_grav, jp_raw, jv_raw

                    # Closed-loop heading hold
                    eff_cmd_vel = heading_hold.apply(cmd_vel, float(rpy[2]))
                    if args.terrain == "line10" and abs(float(cmd_vel[1])) < 1e-3 and abs(float(cmd_vel[2])) < 1e-3:
                        eff_cmd_vel[1] = float(np.clip(-1.5 * float(data.xpos[base_id][1]), -0.5, 0.5))

                    # Drift tracking & metrics
                    now_turning = abs(float(cmd_vel[2])) > 0.05
                    now_stopped = math.hypot(float(cmd_vel[0]), float(cmd_vel[1])) <= 0.05
                    if now_turning or (prev_was_stopped and not now_stopped and not now_turning):
                        drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
                    prev_was_turning = now_turning
                    prev_was_stopped = now_stopped

                    lin_v = drv.root_link_lin_vel_b(data, base_id, rot)
                    ang_v = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)

                    yaw = float(rpy[2])
                    target_yaw = heading_hold.target if heading_hold.target is not None else drift_anchor_yaw
                    dyaw = (yaw - target_yaw + math.pi) % (2.0 * math.pi) - math.pi
                    hdg_drift_deg = float(math.degrees(dyaw))

                    dx_w = float(data.xpos[base_id][0] - drift_anchor_xy[0])
                    dy_w = float(data.xpos[base_id][1] - drift_anchor_xy[1])
                    c0, s0 = math.cos(drift_anchor_yaw), math.sin(drift_anchor_yaw)
                    d_fwd = c0 * dx_w + s0 * dy_w
                    d_lat = -s0 * dx_w + c0 * dy_w
                    path_drift_deg = float(math.degrees(math.atan2(d_lat, abs(d_fwd)))) if abs(d_fwd) > 0.20 else 0.0

                    cmd_spd = math.hypot(float(cmd_vel[0]), float(cmd_vel[1]))
                    act_spd = math.hypot(float(lin_v[0]), float(lin_v[1]))
                    if cmd_spd > 0.15 and act_spd > 0.15:
                        dslip = (
                            math.atan2(float(lin_v[1]), float(lin_v[0]))
                            - math.atan2(float(cmd_vel[1]), float(cmd_vel[0]))
                            + math.pi
                        ) % (2.0 * math.pi) - math.pi
                        slip_angle_deg = float(math.degrees(dslip))
                    else:
                        slip_angle_deg = 0.0

                    with viewer.lock():
                        _update_user_arrows(
                            viewer, data.xpos[base_id], rot, cmd_vel, lin_v, target_yaw, active_push_vec
                        )
                        if cog_overlay is not None:
                            cog_overlay.draw(viewer, model, data)

                    jvel_obs = jv_obs[bundle.legacy_jvel_perm] if bundle.legacy_jvel_perm is not None else jv_obs

                    # Assemble 60-d observation
                    def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                        clip = bundle.term_clips.get(name)
                        if clip is not None:
                            raw = np.clip(raw, clip[0], clip[1])
                        return (raw * scale).astype(np.float32)

                    parts = [
                        _term("velocity_commands", eff_cmd_vel),
                        _term("base_ang_vel", ang_v_obs, bundle.ang_vel_scale),
                        _term("projected_gravity", pg_obs),
                        _term("joint_pos_rel", jp_obs),
                        _term("joint_vel_rel", jvel_obs, bundle.joint_vel_scale),
                        _term("last_action", last_action),
                    ]
                    if bundle.has_pose_cmd:
                        parts.append(_term("pose_commands", cmd_pose))
                    current_obs = np.concatenate(parts).astype(np.float32)

                    if not history_primed:
                        obs_history = np.tile(current_obs, bundle.num_obs_history // bundle.num_one_step_obs)
                        history_primed = True
                    else:
                        obs_history = np.concatenate([
                            current_obs,
                            obs_history[: bundle.num_obs_history - bundle.num_one_step_obs],
                        ]).astype(np.float32)

                    net_in = drv._policy_input(
                        obs_history, bundle.history_layout, bundle.num_one_step_obs, bundle.has_pose_cmd
                    )
                    with torch.inference_mode():
                        obs_t = torch.from_numpy(net_in).unsqueeze(0)
                        a = bundle.module(obs_t) if bundle.kind != "mlp" else bundle.module.act_inference(obs_t)
                        actions = a.squeeze(0).cpu().numpy().astype(np.float32)

                    if not np.all(np.isfinite(actions)):
                        actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
                    last_action = actions.copy()

                    new_targets = targets.copy()
                    for a_i in range(drv.NUM_JOINTS):
                        j = int(bundle.action_to_joint[a_i])
                        if bundle.per_joint_kind[j] == "position":
                            raw_t = float(bundle.default_joint_pos[j]) + float(actions[a_i]) * float(bundle.per_joint_scale[j])
                        else:
                            raw_t = float(actions[a_i]) * float(bundle.per_joint_scale[j])
                        new_targets[j] = float(np.clip(raw_t, bundle.target_lo[j], bundle.target_hi[j]))
                    targets = new_targets

                    # Endless obstacle recycling ahead of robot (every 2 policy ticks, outside lock)
                    if recycle_geom_ids and (ps % 2 == 0) and (abs(float(cmd_vel[0])) > 0.05 or abs(float(cmd_vel[1])) > 0.05):
                        rx = float(data.xpos[base_id][0])
                        ry = float(data.xpos[base_id][1])
                        mp = data.mocap_pos
                        if args.terrain == "line10":
                            behind = [gid for gid in recycle_geom_ids if float(mp[obs_mocap[gid]][0]) < rx - 4.0]
                            if behind:
                                max_x = max(float(mp[obs_mocap[g]][0]) for g in recycle_geom_ids)
                                with viewer.lock():
                                    for gid in sorted(behind, key=lambda g: float(mp[obs_mocap[g]][0])):
                                        max_x += 12.0
                                        k = obs_mocap[gid]
                                        data.mocap_pos[k][0] = max_x
                                        data.mocap_pos[k][1] = 0.0
                                        data.mocap_pos[k][2] = geom_z0[gid]
                        else:
                            yaw_dir = float(rpy[2])
                            cos_y, sin_y = math.cos(yaw_dir), math.sin(yaw_dir)
                            recycles = []
                            behind = []
                            for gid in recycle_geom_ids:
                                gx, gy = float(mp[obs_mocap[gid]][0]), float(mp[obs_mocap[gid]][1])
                                if (gx - rx) * cos_y + (gy - ry) * sin_y < -4.0:
                                    behind.append(gid)
                            if behind:
                                # obstacles that stay where they are (the placement must not overlap them)
                                moving = set(behind)
                                fixed = [(float(mp[obs_mocap[g]][0]), float(mp[obs_mocap[g]][1]), obs_radius[g])
                                         for g in recycle_geom_ids if g not in moving]
                                for gid in behind:
                                    r_new = obs_radius[gid]
                                    for _ in range(12):  # rejection sampling; keep the last try if all overlap
                                        new_s = float(rng.uniform(45.0, 75.0))
                                        new_l = float(rng.uniform(-2.6, 2.6))
                                        ngx = rx + new_s * cos_y - new_l * sin_y
                                        ngy = ry + new_s * sin_y + new_l * cos_y
                                        if all(math.hypot(ngx - fx, ngy - fy) > r_new + fr + 0.10
                                               for fx, fy, fr in fixed
                                               if abs(ngx - fx) < r_new + fr + 0.10 and abs(ngy - fy) < r_new + fr + 0.10):
                                            break
                                    fixed.append((ngx, ngy, r_new))
                                    recycles.append((gid, ngx, ngy))
                            if recycles:
                                with viewer.lock():
                                    for gid, ngx, ngy in recycles:
                                        k = obs_mocap[gid]
                                        data.mocap_pos[k][0] = ngx
                                        data.mocap_pos[k][1] = ngy
                                        data.mocap_pos[k][2] = geom_z0[gid]

                    # Track self-collisions and tilt at policy tick
                    sc_n, _, _ = self_probe.read(model, data)
                    if sc_n > 0:
                        self_cols += 1

                # Physics step actuator law with delay
                delay_buf.append(targets.copy())
                lag = min(int(dr_params.physics_delay_steps), len(delay_buf) - 1)
                eff_targets = delay_buf[-1 - lag]

                _q = data.qpos[qpos_idx]
                _dq = data.qvel[dof_idx]
                tau_des = np.where(
                    is_pos_joint,
                    kp_arr * (eff_targets - _q) + kd_arr * (-_dq),
                    kd_arr * (eff_targets - _dq),
                )
                tau_app, _, _ = actuator.clip(tau_des, _dq)
                for i in range(drv.NUM_JOINTS):
                    if act_idx[i] >= 0 and np.isfinite(tau_app[i]):
                        data.ctrl[act_idx[i]] = float(tau_app[i])

                # Apply active lateral shove
                push_now = None
                if active_push_vec is not None and data.time <= push_end_t:
                    data.xfrc_applied[base_id, :3] = active_push_vec
                    push_now = active_push_vec
                else:
                    data.xfrc_applied[base_id, :3] = 0.0
                    active_push_vec = None

                # Periodic auto-shove at gamma > 0
                if gamma > 0.05 and data.time >= next_shove_t:
                    sgn = float(rng.choice([-1.0, 1.0]))
                    _trigger_shove(direction_y=sgn)
                    next_shove_t = float(data.time) + 6.0

                # Dynamic per-wheel friction varying along the run of the episode
                if gamma > 0.02 and data.time >= next_friction_t:
                    next_friction_t = float(data.time) + float(rng.uniform(2.5, 4.0))
                    fl_mu = float(np.clip(0.80 - 0.55 * gamma + rng.uniform(-0.25, 0.25) * gamma, 0.15, 1.25))
                    fr_mu = float(np.clip(0.80 + 0.15 * gamma + rng.uniform(-0.25, 0.25) * gamma, 0.15, 1.25))
                    rl_mu = float(np.clip(0.80 - 0.20 * gamma + rng.uniform(-0.25, 0.25) * gamma, 0.15, 1.25))
                    rr_mu = float(np.clip(0.80 - 0.50 * gamma + rng.uniform(-0.25, 0.25) * gamma, 0.15, 1.25))
                    dr_params.wheel_mu_per_leg = {"FL": fl_mu, "FR": fr_mu, "RL": rl_mu, "RR": rr_mu}
                    with viewer.lock():
                        leg_order = ["FL", "FR", "RL", "RR"]
                        for i, g in enumerate(handles["wheel_gids"]):
                            if g >= 0 and i < len(leg_order):
                                model.geom_friction[g, 0] = dr_params.wheel_mu_per_leg[leg_order[i]]

                mujoco.mj_step(model, data)

                # Track tilt, trunk hit & fall conditions
                rot_curr = drv._rot_from_quat(data.xquat[base_id])
                rpy_curr = drv._rpy_from_rot(rot_curr)
                tilt_deg = float(max(abs(math.degrees(rpy_curr[0])), abs(math.degrees(rpy_curr[1]))))
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                trunk_hit = False
                if trunk_gid >= 0:
                    for ci in range(data.ncon):
                        c = data.contact[ci]
                        if c.geom1 == trunk_gid or c.geom2 == trunk_gid:
                            trunk_hit = True
                            break

                fall_reason = None
                if data.time >= 0.30:
                    if tilt_deg >= 70.0:
                        fall_reason = f"tilt {tilt_deg:.1f}° >= 70°"
                    elif trunk_hit:
                        fall_reason = "trunk contact"
                    elif float(data.xpos[base_id][2]) < 0.14:
                        fall_reason = f"body z={data.xpos[base_id][2]:.2f}m < 0.14m"

                # Periodic console update (1 Hz)
                if data.time - last_print_t >= 1.0:
                    last_print_t = data.time
                    rot = drv._rot_from_quat(data.xquat[base_id])
                    rpy = drv._rpy_from_rot(rot)
                    mu_d = dr_params.wheel_mu_per_leg or {"FL": 0.8, "FR": 0.8, "RL": 0.8, "RR": 0.8}
                    target_deg = math.degrees(heading_hold.target) if heading_hold.target is not None else 0.0
                    print(
                        f"[t={data.time:5.1f}s] CMD vx={cmd_vel[0]:+.1f} m/s | "
                        f"YAW={math.degrees(rpy[2]):+5.1f}° -> HOLD={target_deg:+5.1f}° (wz_corr={eff_cmd_vel[2]:+.2f} rad/s) | "
                        f"POS=({data.xpos[base_id][0]:+5.1f}, {data.xpos[base_id][1]:+4.1f})m | "
                        f"GAMMA={gamma:.2f}"
                    )

                step += 1

                if renderer is not None:
                    if step % (decimation * 2) == 0:
                        renderer.update_scene(data, camera=viewer.cam)
                        if cog_overlay is not None:
                            viewer.user_scn = renderer.scene
                            cog_overlay.draw(viewer, model, data)
                            frame = renderer.render()
                            frame = cog_overlay.overlay_graphs_on_frame(frame)
                            frames.append(frame)
                        else:
                            frames.append(renderer.render())
                    if duration_s > 0.0 and data.time >= duration_s:
                        break
                    continue

                if duration_s > 0.0 and data.time >= duration_s:
                    break

                # 60 FPS viewer sync & 20 Hz HUD text updates (no rendering choke)
                now_wall = time.perf_counter()
                if (now_wall - last_sync_t >= 1.0 / 60.0) or (step % decimation == 0 and now_wall - last_sync_t >= 1.0 / 75.0):
                    last_sync_t = now_wall
                    if show_hud and (now_wall - last_hud_t >= 0.05):
                        last_hud_t = now_wall
                        push_str = (
                            f"ACTIVE {np.linalg.norm(push_now):.0f} N!"
                            if push_now is not None else "idle (press P/O)"
                        )
                        status_str = (
                            f"BODY FELL ({fall_reason})!"
                            if fall_reason is not None
                            else ("OK" if self_cols == 0 else f"SELF-COL ({self_cols})")
                        )
                        hold_str = f"HOLD k={heading_hold.k:.1f}" if heading_hold is not None else "FREE YAW"
                        mu_d = dr_params.wheel_mu_per_leg or {"FL": 0.8, "FR": 0.8, "RL": 0.8, "RR": 0.8}
                        left_col = (
                            "CMD (vx, vy, wz)\n"
                            "MEAS (vx, vy, wz)\n"
                            "DRIFT (hdg|path|slip)\n"
                            "POS (x, y, z | lat)\n"
                            "TILT (deg / max)\n"
                            "PAYLOAD\n"
                            "FRICTION mu\n"
                            "GAINS kp / kd / lag\n"
                            "SHOVE / YAW MODE\n"
                            "TERRAIN / AUTO-DR"
                        )
                        right_col = (
                            f"{cmd_vel[0]:+.2f}, {cmd_vel[1]:+.2f}, {cmd_vel[2]:+.2f}  [MANUAL - ARROWS:{arrow_mode.upper()}]\n"
                            f"{lin_v[0]:+.2f}, {lin_v[1]:+.2f}, {ang_v[2]:+.2f}\n"
                            f"{hdg_drift_deg:+5.1f}deg | {path_drift_deg:+5.1f}deg | {slip_angle_deg:+5.1f}deg\n"
                            f"{data.xpos[base_id][0]:+.1f}m, {data.xpos[base_id][1]:+.1f}m, {data.xpos[base_id][2]:.2f}m | {d_lat:+.2f}m\n"
                            f"{tilt_deg:4.1f} / {max_tilt_deg:4.1f}  (limit 70)\n"
                            f"{dr_params.payload_kg:.1f}kg @ ({dr_params.payload_dx*100:+.0f},{dr_params.payload_dy*100:+.0f},{dr_params.payload_dz*100:+.0f})cm\n"
                            f"FL:{mu_d['FL']:.2f} FR:{mu_d['FR']:.2f} RL:{mu_d['RL']:.2f} RR:{mu_d['RR']:.2f} (spin {dr_params.wheel_mu_spin:.3f})\n"
                            f"{dr_params.kp_scale:.2f}x / {dr_params.kd_scale:.2f}x / {dr_params.physics_delay_steps}sub\n"
                            f"{push_str} | {hold_str}\n"
                            f"GAMMA {gamma:.2f} ({'ROUGH' if gamma > 0.05 else 'FLAT'}) | {status_str}"
                        )
                        help_col = (
                            f"Arrows: UP/DOWN vx ({cmd_vel[0]:+.1f}), LEFT/RIGHT vy ({cmd_vel[1]:+.1f}) [-10..10] | Q/E: steer 15° | Space: STOP\n"
                            "W/S: vx | A/D: vy | C: lock heading | K: resample friction | G: gamma | H: HUD | M: arrow mode | R: reset"
                        )
                        viewer.set_texts([
                            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left_col, right_col),
                            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, help_col, ""),
                        ])
                    elif not show_hud and last_hud_t != -1.0:
                        last_hud_t = -1.0
                        viewer.set_texts([])
                    viewer.sync()

                # Real-time wall-clock pacing (1:1 true time playback, eliminates simulation lag)
                target_wall = wall_start + (data.time - sim_anchor)
                now_wall = time.perf_counter()
                if now_wall < target_wall:
                    time.sleep(target_wall - now_wall)
                elif (now_wall - target_wall) > 0.20:
                    wall_start = now_wall
                    sim_anchor = float(data.time)

        except KeyboardInterrupt:
            pass
        finally:
            if rc_in is not None:
                rc_in.close()
            if renderer is not None:
                renderer.close()
            viewer.close()
            if args.video_out and frames:
                import imageio  # noqa: PLC0415

                out_p = Path(args.video_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(str(out_p), frames, fps=25)
                print(f"[VIDEO] Saved {len(frames)} frames ({data.time:.1f}s) to {out_p}")


if __name__ == "__main__":
    main()
