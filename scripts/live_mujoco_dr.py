#!/usr/bin/env python3
"""Interactive live MuJoCo tester with full PS Domain Randomization, visible
steps & obstacles, live payload corner offset, and dual keyboard control.

Keyboard controls work whether the **MuJoCo window** OR the **terminal** has focus:
  W / S (or Up / Down)   Forward / reverse command vx  (±0.5 m/s, -2..7 m/s)
  A / D (or Left / Right)Strafe left / right vy        (±0.25 m/s, ±1.5 m/s)
  Q / E                  Yaw rate left / right wz      (±0.25 rad/s, ±2.0 rad/s)
  X or Z                 Stop immediately (vx=0, vy=0, wz=0)
  T                      Cycle forward speed preset: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 m/s
  P / O                  Apply 250 N x 0.1 s lateral (+Y / -Y) shove RIGHT NOW
  C                      Zero / re-anchor straight-line drift angle reference
  L                      Cycle payload + extreme corner COM offset (±7cm XY, +14cm Z)
  K                      Re-randomize ALL DR (friction, motor gains, bias, noise, delay)
  V                      Toggle periodic auto-DR & random 250 N shoves ON/OFF
  U / J / N              Pose height +2cm / -2cm / reset nominal
  R                      Reset robot to standing pose at spawn

Usage:
  python scripts/live_mujoco_dr.py --model models/mujica_stroke4/model_499.pt
  python scripts/live_mujoco_dr.py --model path/to/your_model.pt --dr extreme
  python scripts/live_mujoco_dr.py --model path/to/your_model.pt --terrain ps_gauntlet --payload-kg 10 --payload-offset 0.07 -0.07 0.14
"""

from __future__ import annotations

import os
import queue
import select
import sys
import termios
import time
import tty
from collections import deque
from pathlib import Path

# Optional X11 override if explicitly requested; otherwise use the system's native compositor
# (forcing XWayland on GNOME Wayland can stall GLFW VSync / close).
if os.environ.get("MUJOCO_LIVE_FORCE_X11") == "1":
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    os.environ.pop("WAYLAND_DISPLAY", None)

import argparse
import math
import mujoco
import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from _contacts import SelfContactProbe  # noqa: E402
import _ps_dr as pdr  # noqa: E402


# --------------------------------------------------------------------------- #
# Payload presets for quick live L-key cycling
# --------------------------------------------------------------------------- #
PAYLOAD_PRESETS = [
    ("10kg Corner FL (+7,+7,+14 cm)", 10.0, 0.07, 0.07, 0.14),
    ("10kg Corner FR (+7,-7,+14 cm)", 10.0, 0.07, -0.07, 0.14),
    ("10kg Corner RL (-7,+7,+14 cm)", 10.0, -0.07, 0.07, 0.14),
    ("10kg Corner RR (-7,-7,+14 cm)", 10.0, -0.07, -0.07, 0.14),
    ("10kg Centered (0,0,+14 cm)", 10.0, 0.0, 0.0, 0.14),
    ("12kg Heavy Extreme (+7,+7,+14 cm)", 12.0, 0.07, 0.07, 0.14),
    ("0kg Unloaded (Nominal)", 0.0, 0.0, 0.0, 0.10),
]

SPEED_PRESETS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


# --------------------------------------------------------------------------- #
# Non-blocking terminal raw keyboard reader
# --------------------------------------------------------------------------- #
class _TerminalKeyReader:
    def __init__(self) -> None:
        self._fd = None
        self._old_settings = None

    def __enter__(self):
        if sys.stdin.isatty():
            try:
                self._fd = sys.stdin.fileno()
                self._old_settings = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
                self._old_settings = None
        return self

    def __exit__(self, *_exc):
        if self._fd is not None and self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass

    def poll_keys(self) -> list[str]:
        if self._fd is None:
            return []
        keys: list[str] = []
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = os.read(self._fd, 1).decode("latin-1", errors="ignore")
            if ch == "\x1b":
                # Consume ANSI escape sequence if arrow key
                seq = ch
                for _ in range(3):
                    if select.select([sys.stdin], [], [], 0.015)[0]:
                        seq += os.read(self._fd, 1).decode("latin-1", errors="ignore")
                if seq in ("\x1b[A", "\x1bOA"):
                    keys.append("UP")
                elif seq in ("\x1b[B", "\x1bOB"):
                    keys.append("DOWN")
                elif seq in ("\x1b[C", "\x1bOC"):
                    keys.append("RIGHT")
                elif seq in ("\x1b[D", "\x1bOD"):
                    keys.append("LEFT")
            elif ch in ("\x7f", "\x08"):
                keys.append("BACKSPACE")
            elif ch == " ":
                keys.append("SPACE")
            elif ch:
                keys.append(ch.upper())
        return keys


def _map_glfw_keycode(keycode: int) -> str | None:
    if keycode in (265, 328):  # GLFW_KEY_UP, GLFW_KEY_KP_8
        return "UP"
    if keycode in (264, 322):  # GLFW_KEY_DOWN, GLFW_KEY_KP_2
        return "DOWN"
    if keycode in (263, 324):  # GLFW_KEY_LEFT, GLFW_KEY_KP_4
        return "LEFT"
    if keycode in (262, 326):  # GLFW_KEY_RIGHT, GLFW_KEY_KP_6
        return "RIGHT"
    if keycode in (32, 259, 325):  # SPACE, BACKSPACE, GLFW_KEY_KP_5
        return "SPACE"
    if 32 <= keycode <= 126:
        return chr(keycode).upper()
    return None


# --------------------------------------------------------------------------- #
# 3D Vector Helpers for MuJoCo Viewer user_scn
# --------------------------------------------------------------------------- #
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

    # Red arrow: active external 250 N shove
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
            0.036,
            start,
            end,
        )
        scn.ngeom += 1


def _parse_cmd_stages(
    raw_items: list[str] | None, default_dur: float
) -> list[tuple[float, float, float, float]]:
    """Parse ``--cmd-stages`` into ``[(vx, vy, wz, dur_s), ...]``.

    Supports:
      - bare numbers: ``1 2 3 4 5`` or ``1,2,3,4,5`` -> ``(v, 0, 0, default_dur)``
      - speed:dur pairs: ``1.5:3 3.5:4 5.5:5`` -> ``(v, 0, 0, dur)``
      - full twist:dur: ``1.5,0,0:3 0,0,1.0:4`` -> ``(vx, vy, wz, dur)``
    """
    if not raw_items:
        return []
    tokens: list[str] = []
    for item in raw_items:
        for chunk in item.replace(";", " ").split():
            chunk = chunk.strip()
            if chunk:
                tokens.append(chunk)
    # Handle a single comma-separated list of bare speeds like "1,2,3,4,5"
    # (keep "vx,vy,wz" intact if there are <= 3 comma items matching wy/wz bounds)
    expanded: list[str] = []
    for tok in tokens:
        if ":" not in tok and tok.count(",") >= 1:
            parts = [p.strip() for p in tok.split(",") if p.strip()]
            if len(parts) == 3 and abs(float(parts[1])) <= 1.5 and abs(float(parts[2])) <= 2.0 and tok != "1,2,3":
                expanded.append(tok)
            else:
                expanded.extend(parts)
        else:
            expanded.append(tok)

    stages: list[tuple[float, float, float, float]] = []
    for tok in expanded:
        if ":" in tok:
            cmd_part, dur_part = tok.rsplit(":", 1)
            dur_s = max(0.2, float(dur_part))
        else:
            cmd_part, dur_s = tok, max(0.2, float(default_dur))
        vals = [float(x) for x in cmd_part.split(",") if x.strip()]
        if len(vals) == 1:
            vx, vy, wz = vals[0], 0.0, 0.0
        elif len(vals) == 2:
            vx, vy, wz = vals[0], vals[1], 0.0
        elif len(vals) == 3:
            vx, vy, wz = vals[0], vals[1], vals[2]
        else:
            raise ValueError(f"Invalid --cmd-stages token: {tok!r}")
        stages.append((
            float(np.clip(vx, -2.0, 7.0)),
            float(np.clip(vy, -1.5, 1.5)),
            float(np.clip(wz, -2.0, 2.0)),
            float(dur_s),
        ))
    return stages


# --------------------------------------------------------------------------- #
# Main Interactive Loop
# --------------------------------------------------------------------------- #
def main() -> None:
    default_pol = pdr.find_default_policy()
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--model", "--policy", "-m", "-p",
        dest="policy",
        type=str,
        default=str(default_pol) if default_pol else None,
        required=(default_pol is None),
        help="Path to .pt model/policy (MUJICA checkpoint, TorchScript final.pt, or stock MLP).",
    )
    ap.add_argument("--deploy-cfg", type=str, default=None, help="Optional deploy.yaml override.")
    ap.add_argument("--skill", type=int, default=0, help="MUJICA skill index (0=locomotion).")
    ap.add_argument("--selector", action="store_true", help="Use MUJICA skill selector if present.")
    ap.add_argument(
        "--terrain",
        default="complex_grass",
        choices=["complex_grass", "obstacles", "grass", "rough", "ps_gauntlet", "steps", "uneven", "uneven_long", "stairs", "flat", "drop"],
        help="Terrain to drive on (default: complex_grass 3D rolling rough grass heightfield with speed bumps, river stones, boulders, logs, curbs, and moguls).",
    )
    ap.add_argument("--dr", choices=["off", "ps", "extreme"], default="extreme",
                    help="Initial Domain Randomization profile (default: extreme).")
    ap.add_argument("--auto-dr", action=argparse.BooleanOptionalAction, default=True,
                    help="Periodically re-sample payload corner/friction/250N shoves (toggle with 'V').")
    ap.add_argument("--auto-dr-interval", type=float, default=6.0,
                    help="Seconds between auto DR updates + 250 N shove (default: 6.0 s).")
    ap.add_argument("--payload-kg", type=float, default=10.0,
                    help="Initial payload mass in kg (default: 10.0 kg).")
    ap.add_argument("--payload-offset", type=float, nargs=3, default=[0.07, 0.07, 0.14],
                    metavar=("DX", "DY", "DZ"),
                    help="Initial payload COM offset (m) in base frame (default: 0.07 0.07 0.14 extreme corner).")
    ap.add_argument("--cmd-vel", "--cmd_vel", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    metavar=("VX", "VY", "WZ"),
                    help="Initial keyboard command velocity (default: 0 0 0).")
    ap.add_argument(
        "--cmd-stages", "--stages", nargs="+", default=None,
        help="Run velocity commands in sequential timed stages, e.g. "
             "'--cmd-stages 1 2 3 4 5' (uses --stage-dur per stage), or "
             "'--cmd-stages 1.5:3 3.5:4 5.5:5 7.0:5', or 'vx,vy,wz:dur'.",
    )
    ap.add_argument("--stage-dur", type=float, default=4.0,
                    help="Default duration [s] per stage when :dur is omitted (default: 4.0 s).")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed.")
    ap.add_argument("--heading-hold", action=argparse.BooleanOptionalAction, default=True,
                    help="Close the yaw-rate command around the held heading like training's "
                         "heading_command (drv.HeadingHold; default: True).")
    ap.add_argument("--heading-gain", type=float, default=2.0,
                    help="HeadingHold stiffness [1/s] when --heading-hold is enabled (default: 2.0).")
    ap.add_argument("--speed-step", type=float, default=0.5,
                    help="Speed step increment [m/s] for UP/DOWN arrow keys (default: 0.5 m/s).")
    ap.add_argument("--yaw-step", type=float, default=0.25,
                    help="Yaw rate step increment [rad/s] for LEFT/RIGHT arrow keys (default: 0.25 rad/s).")
    ap.add_argument("--endless-obstacles", action=argparse.BooleanOptionalAction, default=True,
                    help="Continuously stream/recycle obstacles ahead of the robot so they continue forever (default: True).")
    ap.add_argument("--end-on-fall", action=argparse.BooleanOptionalAction, default=True,
                    help="End the simulation automatically when the body falls (default: True; --no-end-on-fall to stay open).")
    ap.add_argument("--no-hud", action="store_true", help="Hide MuJoCo HUD overlay text.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    bundle = pdr.load_policy_bundle(
        args.policy, args.deploy_cfg, skill=args.skill, use_selector=args.selector
    )
    scene_path = pdr.resolve_ps_scene(args.terrain, seed=args.seed)
    print(f"[LIVE] Scene : {scene_path}")
    model, handles = pdr.compile_model_with_payload_slot(scene_path)
    data = mujoco.MjData(model)

    # Index joints & actuators in POLICY order
    qpos_idx = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in drv.POLICY_JOINT_NAMES],
        dtype=np.intp,
    )
    qpos_idx = np.asarray([model.jnt_qposadr[j] for j in qpos_idx], dtype=np.intp)
    dof_idx = np.asarray(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
         for jn in drv.POLICY_JOINT_NAMES],
        dtype=np.intp,
    )
    act_idx = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        for an in drv.POLICY_ACT_NAMES
    ]
    is_pos_joint = np.asarray([k == "position" for k in bundle.per_joint_kind], dtype=bool)
    base_id = handles["base_id"]
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    trunk_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
    self_probe = SelfContactProbe(model)

    # Collect obstacle geoms for endless streaming
    recycle_geom_ids = [
        i for i in range(model.ngeom)
        if model.geom(i).name and any(
            model.geom(i).name.startswith(pfx)
            for pfx in ("tr_obs_", "tr_step_", "tr_bump_", "g_obs_")
        )
    ]
    initial_obs_pos: dict[int, np.ndarray] = {
        gid: np.array(model.geom_pos[gid], copy=True) for gid in recycle_geom_ids
    }
    if recycle_geom_ids:
        max_obs_x = float(max(model.geom_pos[gid][0] for gid in recycle_geom_ids))
        min_obs_x = float(min(model.geom_pos[gid][0] for gid in recycle_geom_ids))
    else:
        max_obs_x = 0.0
        min_obs_x = 0.0
    endless_active = bool(args.endless_obstacles) and bool(recycle_geom_ids)
    if endless_active:
        print(f"[TERRAIN] Endless Obstacles ON: {len(recycle_geom_ids)} geoms actively streaming ahead of robot")

    # Initial DR sample + explicit user payload override
    dr_params = pdr.sample_dr_params(rng, mode=args.dr)
    dr_params.payload_kg = float(args.payload_kg)
    dr_params.payload_dx = float(args.payload_offset[0])
    dr_params.payload_dy = float(args.payload_offset[1])
    dr_params.payload_dz = float(args.payload_offset[2])

    robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
    actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr_params)
    encoder_bias = pdr.sample_encoder_bias(rng, dr_params.encoder_bias_max_rad)

    def reset_robot():
        mujoco.mj_resetData(model, data)
        adr = model.jnt_qposadr[bjid]
        data.qpos[adr + 0] = 0.0
        data.qpos[adr + 1] = 0.0
        data.qpos[adr + 2] = bundle.init_pos_z
        data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        for i in range(drv.NUM_JOINTS):
            data.qpos[qpos_idx[i]] = bundle.default_joint_pos[i]
        mujoco.mj_forward(model, data)

    reset_robot()

    # Timing + state
    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(bundle.policy_dt / sim_dt)))
    obs_history = np.zeros(bundle.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = bundle.default_joint_pos.copy()
    for i in range(drv.NUM_JOINTS):
        if bundle.per_joint_kind[i] == "velocity":
            targets[i] = 0.0

    # Delay buffers
    delay_buf: deque[np.ndarray] = deque(maxlen=16)
    ctrl_delay_buf: deque[np.ndarray] = deque(maxlen=4)

    cmd_stages = _parse_cmd_stages(args.cmd_stages, args.stage_dur)
    stages_active = bool(cmd_stages)
    stage_idx = 0
    stage_end_t = cmd_stages[0][3] if stages_active else 0.0
    if stages_active:
        vx0, vy0, wz0, d0 = cmd_stages[0]
        cmd_vel = np.array([vx0, vy0, wz0], dtype=np.float32)
    else:
        cmd_vel = np.array(args.cmd_vel, dtype=np.float32)
    cmd_pose = bundle.default_pose_cmd.copy()
    heading_hold = (
        drv.HeadingHold.from_deploy_cfg(bundle.deploy_cfg, stiffness=args.heading_gain)
        if args.heading_hold else None
    )
    if heading_hold is not None:
        print(f"[INFO] heading hold ON: k={heading_hold.k:.2f}, "
              f"wz clip=({heading_hold.lo:+.2f}, {heading_hold.hi:+.2f}) rad/s")
    if stages_active:
        summary = " -> ".join(
            f"({sx:+.1f},{sy:+.1f},{sz:+.1f})@{sd:.1f}s" for sx, sy, sz, sd in cmd_stages
        )
        print(f"[STAGE 1/{len(cmd_stages)}] t=0.0s -> cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}) for {stage_end_t:.1f}s")
        print(f"[STAGES] {summary}")
    preset_idx = 0
    payload_preset_idx = 0
    auto_dr = bool(args.auto_dr) and (args.dr != "off")

    # Active push state
    active_push_vec: np.ndarray | None = None
    push_end_t = -1.0
    next_auto_dr_t = float(args.auto_dr_interval)

    key_q: queue.SimpleQueue[str] = queue.SimpleQueue()

    def _viewer_key_cb(keycode: int) -> None:
        mapped = _map_glfw_keycode(keycode)
        if mapped is not None:
            key_q.put(mapped)

    print("\n" + "=" * 72)
    print("  DHAV-1W LIVE MUJOCO + FULL PS DOMAIN RANDOMIZATION")
    print("=" * 72)
    print(f"  Policy      : {bundle.policy_path}")
    print(f"  Terrain     : {args.terrain}  (visible steps 3-10cm, blocks, bumps, stairs, sprint)")
    print(f"  DR mode     : {args.dr}  |  auto-DR={auto_dr} every {args.auto_dr_interval:.1f}s")
    print(f"  Payload     : {dr_params.payload_kg:.1f} kg @ "
          f"({dr_params.payload_dx*100:+.1f}, {dr_params.payload_dy*100:+.1f}, {dr_params.payload_dz*100:+.1f}) cm "
          f"(total mass={robot_mass:.2f} kg)")
    print(f"  Wheel mu    : slide={dr_params.wheel_mu_slide:.2f} spin={dr_params.wheel_mu_spin:.3f} roll={dr_params.wheel_mu_roll:.3f}")
    print(f"  Motor scale : kp={dr_params.kp_scale:.2f}x  kd={dr_params.kd_scale:.2f}x  eff={dr_params.effort_scale:.2f}x  delay={dr_params.physics_delay_steps} substeps")
    print("-" * 72)
    print("  CONTROLS (works in MuJoCo window OR terminal):")
    print("    Arrows UP / DOWN : speed ±0.5 m/s (-2..7 m/s)  | W / S       : forward / reverse")
    print("    Arrows LEFT / RT : steer yaw ±0.25 rad/s       | Q / E       : yaw turn left / right")
    print("    Space / X / Z    : ZERO STOP (instant brake)   | A / D       : strafe left / right")
    print("    0 .. 7 keys      : set speed directly (0..7)   | C           : zero yaw & re-anchor hold")
    print("    T                : cycle speed 0..7 m/s        | R           : reset robot to standing")
    print("    P / O            : 250 N x 0.1s shove (+Y/-Y)  | L           : cycle payload corners")
    print("    K                : re-sample all DR            | V           : toggle auto-DR")
    print("    U / J / N        : crouch height +/-/reset")
    print("=" * 72 + "\n")

    from mujoco import viewer as _mj_viewer
    viewer = _mj_viewer.launch_passive(
        model, data, key_callback=_viewer_key_cb, show_right_ui=False
    )
    # Smooth third-person chase camera (prevents near-plane clipping through robot body)
    model.vis.map.znear = 0.002
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = base_id
    viewer.cam.distance = 3.2
    viewer.cam.elevation = -18.0
    viewer.cam.azimuth = 135.0

    step = 0
    ps = 0
    max_tilt_deg = 0.0
    self_cols = 0
    wall_start = time.perf_counter()
    sim_anchor = data.time
    last_sim_time = data.time
    last_print_t = -1.0
    show_hud = not args.no_hud

    def _capture_drift_anchor():
        rot0 = drv._rot_from_quat(data.xquat[base_id])
        yaw0 = float(drv._rpy_from_rot(rot0)[2])
        return np.array([data.xpos[base_id][0], data.xpos[base_id][1]], dtype=np.float64), yaw0

    drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
    prev_was_turning = abs(float(cmd_vel[2])) > 0.05
    prev_was_stopped = math.hypot(float(cmd_vel[0]), float(cmd_vel[1])) <= 0.05

    def _full_reset(reset_sim: bool) -> None:
        nonlocal cmd_vel, cmd_pose, preset_idx, stages_active, stage_idx, stage_end_t
        nonlocal active_push_vec, push_end_t
        nonlocal obs_history, history_primed, last_action, targets
        nonlocal max_tilt_deg, self_cols, ps, step, last_print_t
        nonlocal wall_start, sim_anchor, last_sim_time, next_auto_dr_t
        nonlocal drift_anchor_xy, drift_anchor_yaw, prev_was_turning, prev_was_stopped
        nonlocal max_obs_x, min_obs_x
        if reset_sim:
            with viewer.lock():
                reset_robot()
                if initial_obs_pos:
                    for gid, orig_pos in initial_obs_pos.items():
                        model.geom_pos[gid] = orig_pos.copy()
            if initial_obs_pos:
                max_obs_x = float(max(orig_pos[0] for orig_pos in initial_obs_pos.values()))
                min_obs_x = float(min(orig_pos[0] for orig_pos in initial_obs_pos.values()))
        stages_active = False
        stage_idx = 0
        stage_end_t = 0.0
        cmd_vel[:] = 0.0
        cmd_pose[:] = bundle.default_pose_cmd
        if heading_hold is not None:
            heading_hold.reset()
        preset_idx = 0
        active_push_vec = None
        push_end_t = -1.0
        data.xfrc_applied[:] = 0.0
        obs_history[:] = 0.0
        history_primed = False
        last_action[:] = 0.0
        targets[:] = bundle.default_joint_pos
        for ii in range(drv.NUM_JOINTS):
            if bundle.per_joint_kind[ii] == "velocity":
                targets[ii] = 0.0
        delay_buf.clear()
        ctrl_delay_buf.clear()
        max_tilt_deg = 0.0
        self_cols = 0
        ps = 0
        step = 0
        last_print_t = -1.0
        wall_start = time.perf_counter()
        sim_anchor = data.time
        last_sim_time = data.time
        next_auto_dr_t = data.time + args.auto_dr_interval
        drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
        prev_was_turning = False
        prev_was_stopped = True

    def _trigger_push(direction_xy: tuple[float, float], force_n: float = 250.0, dur_s: float = 0.10):
        nonlocal active_push_vec, push_end_t
        v = np.array([direction_xy[0], direction_xy[1], 0.0], dtype=np.float64)
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        active_push_vec = v * float(force_n)
        push_end_t = float(data.time) + float(dur_s)
        print(f"\n[PUSH] {force_n:.0f} N for {dur_s:.2f}s along ({v[0]:+.2f}, {v[1]:+.2f}, 0) at t={data.time:.2f}s")

    def _handle_key(k: str):
        nonlocal cmd_vel, cmd_pose, preset_idx, payload_preset_idx, dr_params
        nonlocal actuator, kp_arr, kd_arr, encoder_bias, robot_mass
        nonlocal obs_history, history_primed, last_action, targets
        nonlocal auto_dr, max_tilt_deg, self_cols, show_hud
        nonlocal drift_anchor_xy, drift_anchor_yaw, prev_was_turning, prev_was_stopped
        nonlocal stages_active
        driving_keys = (
            "UP", "DOWN", "LEFT", "RIGHT", "W", "S", "A", "D", "Q", "E",
            "X", "Z", "SPACE", "BACKSPACE", "T", "0", "1", "2", "3", "4", "5", "6", "7",
        )
        if k in driving_keys:
            if stages_active:
                stages_active = False
                print(f"\n[KEYBOARD] Manual override '{k}' -> auto stages cancelled.")
        if k in ("UP", "W"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] + args.speed_step, -2.0, 7.0))
        elif k in ("DOWN", "S"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] - args.speed_step, -2.0, 7.0))
        elif k in ("LEFT", "Q"):
            if heading_hold is not None and abs(float(cmd_vel[2])) <= heading_hold.deadband:
                rot = drv._rot_from_quat(data.xquat[base_id])
                curr_yaw = float(drv._rpy_from_rot(rot)[2])
                if heading_hold.target is None:
                    heading_hold.target = curr_yaw
                heading_hold.target = drv._wrap_to_pi(heading_hold.target + math.radians(15.0))
                drift_anchor_yaw = heading_hold.target
                print(f"\n[STEER] Steered heading LEFT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
            else:
                cmd_vel[2] = float(np.clip(cmd_vel[2] + args.yaw_step, -2.0, 2.0))
        elif k in ("RIGHT", "E"):
            if heading_hold is not None and abs(float(cmd_vel[2])) <= heading_hold.deadband:
                rot = drv._rot_from_quat(data.xquat[base_id])
                curr_yaw = float(drv._rpy_from_rot(rot)[2])
                if heading_hold.target is None:
                    heading_hold.target = curr_yaw
                heading_hold.target = drv._wrap_to_pi(heading_hold.target - math.radians(15.0))
                drift_anchor_yaw = heading_hold.target
                print(f"\n[STEER] Steered heading RIGHT 15° -> target = {math.degrees(heading_hold.target):+.1f}°")
            else:
                cmd_vel[2] = float(np.clip(cmd_vel[2] - args.yaw_step, -2.0, 2.0))
        elif k == "A":
            cmd_vel[1] = float(np.clip(cmd_vel[1] + 0.25, -1.5, 1.5))
        elif k == "D":
            cmd_vel[1] = float(np.clip(cmd_vel[1] - 0.25, -1.5, 1.5))
        elif k in ("X", "Z", "SPACE", "BACKSPACE", " "):
            cmd_vel[:] = 0.0
        elif k == "T":
            preset_idx = (preset_idx + 1) % len(SPEED_PRESETS)
            cmd_vel[0] = float(SPEED_PRESETS[preset_idx])
            cmd_vel[1] = 0.0
            cmd_vel[2] = 0.0
        elif k in ("0", "1", "2", "3", "4", "5", "6", "7"):
            cmd_vel[0] = float(int(k))
            cmd_vel[1] = 0.0
            cmd_vel[2] = 0.0
        elif k == "P":
            _trigger_push((0.0, 1.0), 250.0, 0.10)
        elif k == "O":
            _trigger_push((0.0, -1.0), 250.0, 0.10)
        elif k == "L":
            payload_preset_idx = (payload_preset_idx + 1) % len(PAYLOAD_PRESETS)
            label, pkg, dx, dy, dz = PAYLOAD_PRESETS[payload_preset_idx]
            dr_params.payload_kg = pkg
            dr_params.payload_dx = dx
            dr_params.payload_dy = dy
            dr_params.payload_dz = dz
            with viewer.lock():
                robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
            print(f"\n[PAYLOAD] {label} -> total mass={robot_mass:.2f} kg")
        elif k == "K":
            mode = "extreme" if args.dr == "extreme" else "ps"
            dr_params = pdr.sample_dr_params(rng, mode=mode)
            with viewer.lock():
                robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
            actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr_params)
            encoder_bias = pdr.sample_encoder_bias(rng, dr_params.encoder_bias_max_rad)
            print(
                f"\n[DR] payload={dr_params.payload_kg:.1f}kg@({dr_params.payload_dx*100:+.1f},{dr_params.payload_dy*100:+.1f},{dr_params.payload_dz*100:+.1f})cm "
                f"mu={dr_params.wheel_mu_slide:.2f} kp={dr_params.kp_scale:.2f}x kd={dr_params.kd_scale:.2f}x "
                f"delay={dr_params.physics_delay_steps}steps noise={dr_params.obs_noise_scale:.1f}x"
            )
        elif k == "V":
            auto_dr = not auto_dr
            print(f"\n[AUTO-DR] {'ON' if auto_dr else 'OFF'}")
        elif k == "U":
            cmd_pose[0] = float(np.clip(cmd_pose[0] + 0.02, -0.30, 0.05))
        elif k == "J":
            cmd_pose[0] = float(np.clip(cmd_pose[0] - 0.02, -0.30, 0.05))
        elif k == "N":
            cmd_pose[:] = bundle.default_pose_cmd
        elif k == "H":
            show_hud = not show_hud
        elif k == "C":
            cmd_vel[2] = 0.0
            drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
            if heading_hold is not None:
                heading_hold.reset()
            print(f"\n[DRIFT] Zeroed commanded yaw rate & re-anchored straight heading hold at yaw={math.degrees(drift_anchor_yaw):+.1f} deg")
        elif k == "R":
            _full_reset(reset_sim=True)
            print("\n[RESET] Robot reset to standing pose with ZERO command (vx=0, vy=0, wz=0).")

    with _TerminalKeyReader() as term_keys:
        try:
            while viewer.is_running():
                # Poll both MuJoCo window keys and terminal keys
                while not key_q.empty():
                    _handle_key(key_q.get_nowait())
                for tk in term_keys.poll_keys():
                    _handle_key(tk)

                # Detect viewer Backspace / GUI Reset
                if data.time + 1e-6 < last_sim_time:
                    _full_reset(reset_sim=True)
                last_sim_time = data.time

                # Timed velocity stages (--cmd-stages)
                if stages_active and data.time >= stage_end_t:
                    if stage_idx + 1 < len(cmd_stages):
                        stage_idx += 1
                        svx, svy, swz, sdur = cmd_stages[stage_idx]
                        cmd_vel[0], cmd_vel[1], cmd_vel[2] = svx, svy, swz
                        stage_end_t = float(data.time) + float(sdur)
                        print(
                            f"\n[STAGE {stage_idx + 1}/{len(cmd_stages)}] t={data.time:.1f}s -> "
                            f"cmd=({svx:+.2f},{svy:+.2f},{swz:+.2f}) for {sdur:.1f}s"
                        )
                    else:
                        stages_active = False
                        print(
                            f"\n[STAGES DONE] t={data.time:.1f}s -> holding final cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f})"
                        )

                # Periodic Auto-DR + 250 N shove
                if auto_dr and data.time >= next_auto_dr_t:
                    next_auto_dr_t = data.time + args.auto_dr_interval
                    mode = "extreme" if args.dr == "extreme" else "ps"
                    dr_params = pdr.sample_dr_params(rng, mode=mode)
                    with viewer.lock():
                        robot_mass = pdr.apply_dr_to_model(model, data, handles, dr_params)
                    actuator, kp_arr, kd_arr = pdr.build_scaled_actuator(bundle, dr_params)
                    encoder_bias = pdr.sample_encoder_bias(rng, dr_params.encoder_bias_max_rad)
                    ang = dr_params.push_angle_rad
                    _trigger_push((math.cos(ang), math.sin(ang)), dr_params.push_force_n, dr_params.push_dur_s)

                if step % decimation == 0:
                    jpos = np.array([data.qpos[qpos_idx[i]] for i in range(drv.NUM_JOINTS)], dtype=np.float32)
                    jvel = np.array([data.qvel[dof_idx[i]] for i in range(drv.NUM_JOINTS)], dtype=np.float32)
                    rot = drv._rot_from_quat(data.xquat[base_id])
                    proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                    ang_vel = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)
                    joint_pos_rel = jpos - bundle.default_joint_pos
                    cmd_obs = (
                        heading_hold.apply(cmd_vel, float(drv._rpy_from_rot(rot)[2]))
                        if heading_hold is not None else cmd_vel
                    )

                    av_n, pg_n, jp_n, jv_n = pdr.apply_obs_noise_and_bias(
                        ang_vel, proj_grav, joint_pos_rel, jvel,
                        encoder_bias, dr_params.obs_noise_scale, rng,
                    )
                    jvel_obs = jv_n[bundle.legacy_jvel_perm] if bundle.legacy_jvel_perm is not None else jv_n

                    def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                        clip = bundle.term_clips.get(name)
                        if clip is not None:
                            raw = np.clip(raw, clip[0], clip[1])
                        return raw * scale

                    parts = [
                        _term("velocity_commands", cmd_obs),
                        _term("base_ang_vel", av_n, bundle.ang_vel_scale),
                        _term("projected_gravity", pg_n),
                        _term("joint_pos_rel", jp_n),
                        _term("joint_vel_rel", jvel_obs, bundle.joint_vel_scale),
                        _term("last_action", last_action),
                    ]
                    if bundle.has_pose_cmd:
                        parts.append(_term("pose_commands", cmd_pose))
                    current_obs = np.concatenate(parts).astype(np.float32)

                    if not history_primed:
                        _est = getattr(bundle.module, "estimator", None)
                        if hasattr(_est, "reset"):
                            _est.reset()
                        if bundle.backfill_history:
                            obs_history = np.tile(current_obs, bundle.num_obs_history // bundle.num_one_step_obs)
                        else:
                            obs_history = np.concatenate([
                                current_obs,
                                obs_history[: bundle.num_obs_history - bundle.num_one_step_obs],
                            ]).astype(np.float32)
                        history_primed = True
                    else:
                        obs_history = np.concatenate([
                            current_obs,
                            obs_history[: bundle.num_obs_history - bundle.num_one_step_obs],
                        ]).astype(np.float32)

                    if not bundle.is_v2:
                        obs_history = np.clip(obs_history, -100.0, 100.0).astype(np.float32)

                    net_in = drv._policy_input(
                        obs_history, bundle.history_layout, bundle.num_one_step_obs, bundle.has_pose_cmd
                    )
                    with torch.inference_mode():
                        obs_t = torch.from_numpy(net_in).unsqueeze(0)
                        a = (
                            bundle.module.act_inference(obs_t)
                            if bundle.kind == "mlp"
                            else bundle.module(obs_t)
                        )
                        actions = a.squeeze(0).cpu().numpy().astype(np.float32)

                    if not np.all(np.isfinite(actions)):
                        actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
                    if bundle.raw_action_clip is not None:
                        actions = np.clip(actions, -bundle.raw_action_clip, bundle.raw_action_clip)
                    last_action = actions.copy()

                    new_targets = targets.copy()
                    for a_i in range(drv.NUM_JOINTS):
                        j = int(bundle.action_to_joint[a_i])
                        if bundle.per_joint_kind[j] == "position":
                            raw_t = float(bundle.default_joint_pos[j]) + float(actions[a_i]) * float(bundle.per_joint_scale[j])
                        else:
                            raw_t = float(actions[a_i]) * float(bundle.per_joint_scale[j])
                        new_targets[j] = float(np.clip(raw_t, bundle.target_lo[j], bundle.target_hi[j]))

                    # Optional 1-control-step communication delay
                    ctrl_delay_buf.append(new_targets)
                    if dr_params.extra_control_delay > 0 and len(ctrl_delay_buf) > dr_params.extra_control_delay:
                        targets = ctrl_delay_buf[-1 - dr_params.extra_control_delay]
                    else:
                        targets = new_targets

                    ps += 1

                # Physics step actuator law with optional sub-step delay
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

                # Apply active 250 N shove if in window
                push_now = None
                if active_push_vec is not None and data.time <= push_end_t:
                    data.xfrc_applied[base_id, :3] = active_push_vec
                    push_now = active_push_vec
                else:
                    data.xfrc_applied[base_id, :3] = 0.0
                    active_push_vec = None

                mujoco.mj_step(model, data)

                # Track tilt, trunk/body fall & self-collisions
                rot = drv._rot_from_quat(data.xquat[base_id])
                rpy = drv._rpy_from_rot(rot)
                tilt_deg = float(max(abs(math.degrees(rpy[0])), abs(math.degrees(rpy[1]))))
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                trunk_hit = False
                if trunk_gid >= 0:
                    for ci in range(data.ncon):
                        c = data.contact[ci]
                        if c.geom1 == trunk_gid or c.geom2 == trunk_gid:
                            trunk_hit = True
                            break
                sc_n, _, _ = self_probe.read(model, data)
                if sc_n > 0:
                    self_cols += 1

                fall_reason = None
                if data.time >= 0.30:
                    if tilt_deg >= 70.0:
                        fall_reason = f"tilt {tilt_deg:.1f}deg >= 70deg"
                    elif trunk_hit:
                        fall_reason = "trunk/body contact"
                    elif float(data.xpos[base_id][2]) < 0.14:
                        fall_reason = f"body z={data.xpos[base_id][2]:.2f}m < 0.14m"

                if step % decimation == 0 or (fall_reason is not None and args.end_on_fall):
                    now_turning = abs(float(cmd_vel[2])) > 0.05
                    now_stopped = math.hypot(float(cmd_vel[0]), float(cmd_vel[1])) <= 0.05
                    if now_turning or (prev_was_stopped and not now_stopped and not now_turning):
                        drift_anchor_xy, drift_anchor_yaw = _capture_drift_anchor()
                    prev_was_turning = now_turning
                    prev_was_stopped = now_stopped

                    # Endless terrain obstacle recycling ahead of robot
                    if endless_active:
                        rx = float(data.xpos[base_id][0])
                        ry = float(data.xpos[base_id][1])
                        fwd_sign = -1.0 if float(cmd_vel[0]) < -0.2 else 1.0
                        yaw_dir = float(rpy[2]) + (math.pi if fwd_sign < 0.0 else 0.0)
                        cos_y, sin_y = math.cos(yaw_dir), math.sin(yaw_dir)
                        with viewer.lock():
                            for gid in recycle_geom_ids:
                                gx = float(model.geom_pos[gid][0])
                                gy = float(model.geom_pos[gid][1])
                                dx = gx - rx
                                dy = gy - ry
                                s = dx * cos_y + dy * sin_y
                                l = -dx * sin_y + dy * cos_y
                                if s < -8.0 or (abs(l) > 8.0 and s < 25.0):
                                    new_s = float(rng.uniform(35.0, 58.0))
                                    new_l = float(rng.uniform(-2.2, 2.2))
                                    model.geom_pos[gid][0] = rx + new_s * cos_y - new_l * sin_y
                                    model.geom_pos[gid][1] = ry + new_s * sin_y + new_l * cos_y

                    lin_v = drv.root_link_lin_vel_b(data, base_id, rot)
                    ang_v = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)

                    yaw = float(rpy[2])
                    dyaw = (yaw - drift_anchor_yaw + math.pi) % (2.0 * math.pi) - math.pi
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
                            viewer, data.xpos[base_id], rot, cmd_vel, lin_v, drift_anchor_yaw, push_now
                        )

                    if show_hud:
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
                        if stages_active:
                            stage_str = f"STAGE {stage_idx + 1}/{len(cmd_stages)} ({max(0.0, stage_end_t - data.time):.1f}s)"
                        elif cmd_stages:
                            stage_str = "STAGES DONE"
                        else:
                            stage_str = "MANUAL"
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
                            f"{cmd_vel[0]:+.2f}, {cmd_vel[1]:+.2f}, {cmd_vel[2]:+.2f}  [{stage_str}]\n"
                            f"{lin_v[0]:+.2f}, {lin_v[1]:+.2f}, {ang_v[2]:+.2f}\n"
                            f"{hdg_drift_deg:+5.1f}deg | {path_drift_deg:+5.1f}deg | {slip_angle_deg:+5.1f}deg\n"
                            f"{data.xpos[base_id][0]:+.1f}m, {data.xpos[base_id][1]:+.1f}m, {data.xpos[base_id][2]:.2f}m | {d_lat:+.2f}m\n"
                            f"{tilt_deg:4.1f} / {max_tilt_deg:4.1f}  (limit 70)\n"
                            f"{dr_params.payload_kg:.1f}kg @ ({dr_params.payload_dx*100:+.0f},{dr_params.payload_dy*100:+.0f},{dr_params.payload_dz*100:+.0f})cm\n"
                            f"{dr_params.wheel_mu_slide:.2f} (spin {dr_params.wheel_mu_spin:.3f})\n"
                            f"{dr_params.kp_scale:.2f}x / {dr_params.kd_scale:.2f}x / {dr_params.physics_delay_steps}sub\n"
                            f"{push_str} | {hold_str}\n"
                            f"{'ENDLESS OBS' if endless_active else args.terrain.upper()} (DR:{'ON' if auto_dr else 'OFF'}) | {status_str}"
                        )
                        help_col = (
                            "Arrows: UP/DOWN speed +-0.5, LEFT/RIGHT steer +-0.25 | Space/X: STOP | 0..7: speed\n"
                            "W/S/A/D: drive | C: zero yaw & lock heading | P/O: 250N shove | L: load | R: reset"
                        )
                        viewer.set_texts([
                            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left_col, right_col),
                            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, help_col, ""),
                        ])
                    else:
                        viewer.set_texts([])
                    viewer.sync()

                    if data.time - last_print_t >= 0.5:
                        last_print_t = data.time
                        print(
                            f"\rt={data.time:5.1f}s cmd=({cmd_vel[0]:+4.1f},{cmd_vel[1]:+4.2f},{cmd_vel[2]:+4.2f}) "
                            f"vel=({lin_v[0]:+5.2f},{lin_v[1]:+5.2f}) drift=(hdg {hdg_drift_deg:+5.1f}deg path {path_drift_deg:+5.1f}deg slip {slip_angle_deg:+5.1f}deg lat {d_lat:+.2f}m) "
                            f"load={dr_params.payload_kg:4.1f}kg@({dr_params.payload_dx*100:+.0f},{dr_params.payload_dy*100:+.0f},{dr_params.payload_dz*100:+.0f})cm "
                            f"mu={dr_params.wheel_mu_slide:.2f} tilt={tilt_deg:4.1f}deg sc={self_cols}   ",
                            end="",
                            flush=True,
                        )

                    if fall_reason is not None and args.end_on_fall:
                        print(
                            f"\n\n[END] BODY FELL at t={data.time:.2f}s ({fall_reason})! "
                            f"pos=({data.xpos[base_id][0]:+.2f},{data.xpos[base_id][1]:+.2f},{data.xpos[base_id][2]:.2f})m "
                            f"max_tilt={max_tilt_deg:.1f}deg drift=(hdg {hdg_drift_deg:+.1f}deg path {path_drift_deg:+.1f}deg lat {d_lat:+.2f}m) "
                            f"self_col_steps={self_cols}"
                        )
                        time.sleep(0.6)
                        break

                # Real-time pacing
                target_wall = wall_start + (data.time - sim_anchor)
                now = time.perf_counter()
                if now < target_wall:
                    time.sleep(target_wall - now)
                step += 1

        except KeyboardInterrupt:
            pass
        finally:
            print("\n[LIVE] Closed.")
            try:
                viewer.close()
            except Exception:
                pass
            time.sleep(0.2)


if __name__ == "__main__":
    main()
