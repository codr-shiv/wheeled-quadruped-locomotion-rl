#!/usr/bin/env python3
"""Live MuJoCo tester with PS domain randomisation, PS terrains, payload corner
offsets, 250 N shoves and keyboard driving -- plus a headless Monte-Carlo mode.

Keys work in the MuJoCo window AND in the terminal (terminal is cleaner: some
letters also toggle MuJoCo's own render flags when pressed in the window):
  W / S  (Up / Down)     vx  +-0.5 m/s  (-2 .. 7)
  A / D  (Left / Right)  vy  +-0.25 m/s (+-1.5)
  Q / E                  wz  +-0.25 rad/s (+-2.0)
  X or Z                 stop (vx = vy = wz = 0)
  T                      cycle vx preset 0,1,..,7 m/s
  P / O                  250 N x 0.1 s shove to robot's left / right, now
  C                      re-anchor the straight-line drift reference (and heading hold)
  L                      cycle payload presets (10 kg corners +-7/+-7/+14 cm, 12 kg, none)
  K                      re-sample ALL DR now
  V                      toggle auto-DR (periodic re-sample + random lateral shove)
  U / J / N              body height command +2 cm / -2 cm / nominal
  H                      toggle text HUD (with --overlay)
  R                      reset robot (zero command)

Examples:
  python live_mujoco_dr.py                                  # newest models/*/model_*.pt, ps_gauntlet
  python live_mujoco_dr.py --terrain obstacles --cmd-stages 1:3 2.5:4 4:4 5.5:5 6:7 --heading-hold
  python live_mujoco_dr.py --dr extreme --payload-kg 12 --payload-offset 0.07 -0.07 0.14
  python live_mujoco_dr.py --headless --episodes 24 --workers 8 --terrain ps_gauntlet
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import queue
import select
import sys
import termios
import time
import tty
from pathlib import Path

if os.environ.get("MUJOCO_LIVE_FORCE_X11") == "1":
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    os.environ.pop("WAYLAND_DISPLAY", None)

import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*TorchScript archive.*")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ps_dr as pdr  # noqa: E402

PAYLOAD_PRESETS = [
    ("10kg corner FL (+7,+7,+14)", 10.0, 0.07, 0.07, 0.14),
    ("10kg corner FR (+7,-7,+14)", 10.0, 0.07, -0.07, 0.14),
    ("10kg corner RL (-7,+7,+14)", 10.0, -0.07, 0.07, 0.14),
    ("10kg corner RR (-7,-7,+14)", 10.0, -0.07, -0.07, 0.14),
    ("10kg centred (0,0,+14)", 10.0, 0.0, 0.0, 0.14),
    ("12kg corner FL (+7,+7,+14)", 12.0, 0.07, 0.07, 0.14),
    ("5kg corner RR (-7,-7,+14)", 5.0, -0.07, -0.07, 0.14),
    ("no payload", 0.0, 0.0, 0.0, 0.10),
]
SPEED_PRESETS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
TERRAINS = ["ps_gauntlet", "obstacles", "steps", "uneven", "uneven_long", "stairs", "flat", "drop"]


# --------------------------------------------------------------------------- #
class _TerminalKeys:
    def __enter__(self):
        self.fd = self.old = None
        if sys.stdin.isatty():
            try:
                self.fd = sys.stdin.fileno()
                self.old = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
            except Exception:
                self.fd = None
        return self

    def __exit__(self, *_):
        if self.fd is not None and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self) -> list[str]:
        keys = []
        while self.fd is not None and select.select([sys.stdin], [], [], 0.0)[0]:
            ch = os.read(self.fd, 1).decode("latin-1", errors="ignore")
            if ch == "\x1b":
                seq = ch
                for _ in range(2):
                    if select.select([sys.stdin], [], [], 0.002)[0]:
                        seq += os.read(self.fd, 1).decode("latin-1", errors="ignore")
                keys.append({"\x1b[A": "UP", "\x1b[B": "DOWN", "\x1b[C": "RIGHT", "\x1b[D": "LEFT"}.get(seq, ""))
            elif ch:
                keys.append(ch.upper())
        return [k for k in keys if k]


def _glfw_key(code: int) -> str | None:
    return {265: "UP", 264: "DOWN", 262: "RIGHT", 263: "LEFT"}.get(code) or (
        chr(code).upper() if 32 <= code <= 126 else None)


def _arrow(scn, rgba, width, a, b):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, a, b)
    scn.ngeom += 1


def _draw(viewer, base, rot, cmd, vel, anchor_yaw, push):
    """yellow = straight-line anchor, green = command, cyan = actual, red = shove."""
    scn = viewer.user_scn
    scn.ngeom = 0
    o = base + np.array([0.0, 0.0, 0.28])
    _arrow(scn, [1, 0.85, 0.15, 0.7], 0.015, o + [0, 0, 0.05],
           o + [0, 0, 0.05] + np.array([math.cos(anchor_yaw), math.sin(anchor_yaw), 0.0]) * 1.15)
    for v, rgba, w, dz in ((cmd, [0.15, 0.95, 0.35, 0.9], 0.028, 0.0), (vel, [0.1, 0.85, 1.0, 0.9], 0.02, -0.03)):
        sp = float(np.hypot(v[0], v[1]))
        if sp > 0.1:
            vw = rot @ np.array([v[0], v[1], 0.0])
            vw[2] = 0.0
            vw /= max(np.linalg.norm(vw), 1e-6)
            s = o + [0, 0, dz]
            _arrow(scn, rgba, w, s, s + vw * min(max(sp * 0.25, 0.25), 1.6))
    if push is not None:
        pn = float(np.linalg.norm(push))
        pd = push / pn
        e = base + [0, 0, 0.08]
        _arrow(scn, [1, 0.15, 0.15, 0.95], 0.036, e - pd * min(max(pn / 250 * 0.7, 0.35), 1.3), e)


class DriftRef:
    """Straight-line reference: re-latched whenever the pilot turns or starts."""

    def __init__(self, sim):
        self.sim = sim
        self.capture()
        self.prev_turn, self.prev_stop = False, True

    def capture(self):
        self.xy = self.sim.data.xpos[self.sim.base_id][:2].copy()
        self.yaw = self.sim.yaw()

    def update(self, cmd):
        turn = abs(float(cmd[2])) > 0.05
        stop = math.hypot(float(cmd[0]), float(cmd[1])) <= 0.05
        if turn or (self.prev_stop and not stop):
            self.capture()
        self.prev_turn, self.prev_stop = turn, stop

    def read(self, vel_b, cmd):
        d = self.sim.data.xpos[self.sim.base_id][:2] - self.xy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        fwd, lat = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        hdg = math.degrees((self.sim.yaw() - self.yaw + math.pi) % (2 * math.pi) - math.pi)
        path = math.degrees(math.atan2(lat, abs(fwd))) if abs(fwd) > 0.2 else 0.0
        slip = 0.0
        if math.hypot(cmd[0], cmd[1]) > 0.15 and math.hypot(vel_b[0], vel_b[1]) > 0.15:
            slip = math.degrees((math.atan2(vel_b[1], vel_b[0]) - math.atan2(cmd[1], cmd[0]) + math.pi)
                                % (2 * math.pi) - math.pi)
        return hdg, path, slip, fwd, lat


# --------------------------------------------------------------------------- #
def run_live(args, policy, deploy):
    rng = np.random.default_rng(args.seed)
    scene = pdr.resolve_ps_scene(args.terrain, seed=args.seed)
    print(f"[LIVE] scene: {scene}")
    sim = pdr.DRSim(policy, deploy, scene, rng, dr_mode=args.dr)
    dr = sim.dr
    if args.payload_kg is not None:
        dr.payload_kg = args.payload_kg
    if args.payload_offset is not None:
        dr.payload_dx, dr.payload_dy, dr.payload_dz = args.payload_offset
    mass = sim.apply_dr(dr)
    sim.reset()
    if args.heading_hold:
        sim.heading_hold = pdr.HeadingHold.from_deploy_cfg(sim.deploy_cfg, args.heading_gain)
        print(f"[LIVE] heading hold ON  k={sim.heading_hold.k:.1f}  wz clip "
              f"[{sim.heading_hold.lo:+.2f}, {sim.heading_hold.hi:+.2f}]  (diagnostic only: the PS dash has no assists)")

    stages = pdr.parse_cmd_stages(args.cmd_stages, args.stage_dur)
    st = {"on": bool(stages), "i": 0, "end": stages[0][3] if stages else 0.0}
    sim.cmd_vel[:] = stages[0][:3] if stages else args.cmd_vel
    if stages:
        print("[STAGES] " + " -> ".join(f"({a:+.1f},{b:+.1f},{c:+.1f})x{d:.0f}s" for a, b, c, d in stages))
    auto = args.auto_dr and args.dr != "off"
    next_auto = args.auto_dr_interval
    preset_i, payload_i = 0, -1
    show_hud = args.overlay
    log = None
    if args.log_csv:
        log_f = open(args.log_csv, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "x", "y", "h", "yaw_deg",
                      "hdg_drift_deg", "lat_m", "tilt_deg", "payload_kg", "mu", "self_col", "event"])

    print("=" * 76)
    print(f"  policy  : {policy}\n  terrain : {args.terrain}   DR: {args.dr}   auto-DR: {auto} "
          f"every {args.auto_dr_interval:.0f}s")
    print(f"  DR now  : {sim.dr.short()}   robot mass {mass:.1f} kg")
    print("  keys    : W/S vx  A/D vy  Q/E wz  X stop  T preset  P/O shove  L payload  K new DR")
    print("            V auto-DR  C re-anchor  U/J/N height  H hud  R reset")
    print("=" * 76)

    keys: "queue.SimpleQueue[str]" = queue.SimpleQueue()
    from mujoco import viewer as mjv
    viewer = mjv.launch_passive(sim.model, sim.data, key_callback=lambda c: (k := _glfw_key(c)) and keys.put(k),
                                show_left_ui=args.ui, show_right_ui=args.ui)
    # Stock free camera, just following the base: mouse orbit / zoom / pan all
    # work (double-click a body or Esc in the window to change it as usual).
    viewer.cam.type, viewer.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, sim.base_id
    viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20.0, 135.0

    drift = DriftRef(sim)
    wall0, sim0, last_t, last_print = time.perf_counter(), sim.data.time, sim.data.time, -1.0
    rtf_wall, rtf_sim = time.perf_counter(), sim.data.time
    rtf = 1.0
    event = ""

    def note(msg):
        nonlocal event
        event = msg
        print("\n" + msg)

    def full_reset():
        nonlocal wall0, sim0, last_t, next_auto
        with viewer.lock():
            sim.reset()
        sim.cmd_vel[:] = 0.0
        sim.cmd_pose[:] = sim.default_pose
        st["on"] = False
        drift.capture()
        wall0, sim0, last_t = time.perf_counter(), sim.data.time, sim.data.time
        next_auto = sim.data.time + args.auto_dr_interval

    def resample():
        nonlocal mass
        d = pdr.sample_dr_params(rng, args.dr if args.dr != "off" else "ps")
        if not args.auto_dr_payload:
            d.payload_kg, d.payload_dx, d.payload_dy, d.payload_dz = (
                sim.dr.payload_kg, sim.dr.payload_dx, sim.dr.payload_dy, sim.dr.payload_dz)
        with viewer.lock():
            mass = sim.apply_dr(d)

    def handle(k):
        nonlocal preset_i, payload_i, auto, show_hud, mass
        c = sim.cmd_vel
        if st["on"] and k in ("W", "UP", "S", "DOWN", "A", "LEFT", "D", "RIGHT", "Q", "E", "X", "Z", "T"):
            st["on"] = False
            note("[STAGES] manual override, stages stopped")
        if k in ("W", "UP"):
            c[0] = np.clip(c[0] + 0.5, -2.0, 7.0)
        elif k in ("S", "DOWN"):
            c[0] = np.clip(c[0] - 0.5, -2.0, 7.0)
        elif k in ("A", "LEFT"):
            c[1] = np.clip(c[1] + 0.25, -1.5, 1.5)
        elif k in ("D", "RIGHT"):
            c[1] = np.clip(c[1] - 0.25, -1.5, 1.5)
        elif k == "Q":
            c[2] = np.clip(c[2] + 0.25, -2.0, 2.0)
        elif k == "E":
            c[2] = np.clip(c[2] - 0.25, -2.0, 2.0)
        elif k in ("X", "Z"):
            c[:] = 0.0
        elif k == "T":
            preset_i = (preset_i + 1) % len(SPEED_PRESETS)
            c[:] = [SPEED_PRESETS[preset_i], 0.0, 0.0]
        elif k in ("P", "O"):
            sim.trigger_push(side=1.0 if k == "P" else -1.0, force=250.0, dur=0.10)
            note(f"[PUSH] 250 N x 0.10 s to the robot's {'left' if k == 'P' else 'right'} at t={sim.data.time:.2f}s")
        elif k == "L":
            payload_i = (payload_i + 1) % len(PAYLOAD_PRESETS)
            lab, kg, dx, dy, dz = PAYLOAD_PRESETS[payload_i]
            d = sim.dr
            d.payload_kg, d.payload_dx, d.payload_dy, d.payload_dz = kg, dx, dy, dz
            with viewer.lock():
                mass = sim.apply_dr(d)
            note(f"[PAYLOAD] {lab}  robot mass {mass:.1f} kg")
        elif k == "K":
            resample()
            note(f"[DR] {sim.dr.short()}")
        elif k == "V":
            auto = not auto
            note(f"[AUTO-DR] {'ON' if auto else 'OFF'}")
        elif k == "U":
            sim.cmd_pose[0] = np.clip(sim.cmd_pose[0] + 0.02, *sim.height_range)
        elif k == "J":
            sim.cmd_pose[0] = np.clip(sim.cmd_pose[0] - 0.02, *sim.height_range)
        elif k == "N":
            sim.cmd_pose[:] = sim.default_pose
        elif k == "H":
            show_hud = not show_hud
        elif k == "C":
            drift.capture()
            if sim.heading_hold is not None:
                sim.heading_hold.reset()
            note(f"[DRIFT] re-anchored at yaw {math.degrees(drift.yaw):+.1f} deg")
        elif k == "R":
            full_reset()
            note("[RESET] standing, zero command")

    hud_texts = None
    with _TerminalKeys() as tkeys:
        try:
            while viewer.is_running():
                while not keys.empty():
                    handle(keys.get_nowait())
                for k in tkeys.poll():
                    handle(k)
                if sim.data.time + 1e-6 < last_t:          # viewer Backspace reset
                    full_reset()
                last_t = sim.data.time

                if st["on"] and sim.data.time >= st["end"]:
                    if st["i"] + 1 < len(stages):
                        st["i"] += 1
                        vx, vy, wz, du = stages[st["i"]]
                        sim.cmd_vel[:] = [vx, vy, wz]
                        st["end"] = sim.data.time + du
                        note(f"[STAGE {st['i'] + 1}/{len(stages)}] t={sim.data.time:.1f}s cmd=({vx:+.1f},{vy:+.1f},{wz:+.1f}) for {du:.0f}s")
                    else:
                        st["on"] = False
                        note(f"[STAGES DONE] t={sim.data.time:.1f}s holding final command")

                if auto and sim.data.time >= next_auto:
                    next_auto = sim.data.time + args.auto_dr_interval
                    resample()
                    pv = sim.trigger_push()
                    note(f"[AUTO-DR] {sim.dr.short()}\n[PUSH] {np.linalg.norm(pv):.0f} N x {sim.dr.push_dur_s:.2f}s at t={sim.data.time:.2f}s")

                # one policy period of physics under the viewer lock
                fall, info = None, None
                with viewer.lock():
                    for _ in range(sim.decimation):
                        info = sim.step()
                        if info.fall_reason:
                            fall = info.fall_reason
                            break

                rot = sim.rot()
                vel = sim.lin_vel_b()
                wz = float((rot.T @ sim.data.cvel[sim.base_id][:3])[2])
                drift.update(sim.cmd_vel)
                hdg, path, slip, fwd, lat = drift.read(vel, sim.cmd_vel)
                rpy = pdr.drv._rpy_from_rot(rot)
                tilt = max(abs(math.degrees(rpy[0])), abs(math.degrees(rpy[1])))
                mt = sim.metrics
                base = sim.data.xpos[sim.base_id]

                if args.overlay:
                    with viewer.lock():
                        _draw(viewer, base, rot, getattr(sim, "cmd_obs", sim.cmd_vel), vel, drift.yaw, info.push_vec)
                if show_hud:
                    if st["on"]:
                        sstr = f"STAGE {st['i'] + 1}/{len(stages)} ({max(0.0, st['end'] - sim.data.time):.1f}s)"
                    else:
                        sstr = "STAGES DONE" if stages else "MANUAL"
                    status = (f"FELL: {fall}" if fall else
                              ("OK" if mt.self_col_steps == 0 else f"SELF-COLLISION ({mt.self_col_steps} steps)"))
                    hold = f"HOLD k={sim.heading_hold.k:.1f} wz*={sim.cmd_obs[2]:+.2f}" if sim.heading_hold else "FREE YAW"
                    d = sim.dr
                    left = ("CMD vx vy wz\nMEAS vx vy wz\nDRIFT hdg|path|slip\nPOS x y h | lat\nTILT now/max\n"
                            "PAYLOAD\nWHEEL mu\nkp kd eff lag\nYAW MODE\nAUTO-DR | RTF\nSTATUS")
                    right = (f"{sim.cmd_vel[0]:+.2f} {sim.cmd_vel[1]:+.2f} {sim.cmd_vel[2]:+.2f}  [{sstr}]\n"
                             f"{vel[0]:+.2f} {vel[1]:+.2f} {wz:+.2f}\n"
                             f"{hdg:+5.1f} | {path:+5.1f} | {slip:+5.1f} deg\n"
                             f"{base[0]:+.1f} {base[1]:+.1f} {base[2]:.2f} | {lat:+.2f} m\n"
                             f"{tilt:4.1f} / {mt.max_tilt_deg:4.1f} deg (limit 70)\n"
                             f"{d.payload_kg:.1f} kg @ ({d.payload_dx*100:+.0f},{d.payload_dy*100:+.0f},{d.payload_dz*100:+.0f}) cm  [{mass:.1f} kg]\n"
                             f"{d.wheel_mu_slide:.2f} (spin {d.wheel_mu_spin:.3f} roll {d.wheel_mu_roll:.3f})\n"
                             f"{d.kp_scale:.2f} {d.kd_scale:.2f} {d.effort_scale:.2f} {d.leg_lag_train_steps*5}+{d.extra_control_delay*20} ms\n"
                             f"{hold}\n{'ON' if auto else 'OFF'} | {rtf:.2f}x real time\n{status}")
                    hud_texts = [
                        (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right),
                        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                         "W/S vx  A/D vy  Q/E yaw  T preset  X stop  C re-anchor  P/O shove  L payload  K DR  V auto  R reset", ""),
                    ]
                    viewer.set_texts(hud_texts)
                elif hud_texts is not None:
                    viewer.set_texts([])
                    hud_texts = None
                viewer.sync()

                if log is not None:
                    log.writerow([f"{sim.data.time:.3f}", *map(lambda v: f"{v:.3f}", sim.cmd_vel), f"{vel[0]:.3f}",
                                  f"{vel[1]:.3f}", f"{wz:.3f}", f"{base[0]:.3f}", f"{base[1]:.3f}", f"{base[2]:.3f}",
                                  f"{math.degrees(sim.yaw()):.2f}", f"{hdg:.2f}", f"{lat:.3f}", f"{tilt:.2f}",
                                  f"{sim.dr.payload_kg:.1f}", f"{sim.dr.wheel_mu_slide:.2f}", mt.self_col_steps, event])
                    event = ""

                if sim.data.time - last_print >= 0.5:
                    last_print = sim.data.time
                    now = time.perf_counter()
                    rtf = (sim.data.time - rtf_sim) / max(now - rtf_wall, 1e-6)
                    rtf_wall, rtf_sim = now, sim.data.time
                    print(f"\rt={sim.data.time:5.1f}s cmd=({sim.cmd_vel[0]:+.1f},{sim.cmd_vel[1]:+.2f},{sim.cmd_vel[2]:+.2f}) "
                          f"vel=({vel[0]:+5.2f},{vel[1]:+5.2f},{wz:+5.2f}) hdg {hdg:+5.1f} lat {lat:+5.2f}m "
                          f"x {base[0]:6.1f}m tilt {tilt:4.1f} sc {mt.self_col_steps} rtf {rtf:.2f}   ", end="", flush=True)

                if fall:
                    print(f"\n\n[FELL] t={sim.data.time:.2f}s  {fall}  pos=({base[0]:+.2f},{base[1]:+.2f},{base[2]:.2f})"
                          f"  max tilt {mt.max_tilt_deg:.1f}  self-col steps {mt.self_col_steps}")
                    if args.end_on_fall:
                        time.sleep(1.0)
                        break
                    full_reset()
                    note("[RESET] after fall")

                # real-time pacing (no-op when the machine is slower than real time)
                lag = wall0 + (sim.data.time - sim0) - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
        except KeyboardInterrupt:
            pass
        finally:
            mt = sim.metrics
            if mt.self_pairs:
                top = sorted(mt.self_pairs.items(), key=lambda kv: -kv[1])[:5]
                print("\n[SELF-COLLISION pairs] " + "; ".join(f"{k} x{v}" for k, v in top))
            print("\n[LIVE] closed.")
            if log is not None:
                log_f.close()
                print(f"[LIVE] log -> {args.log_csv}")
            try:
                viewer.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Headless Monte Carlo
# --------------------------------------------------------------------------- #
def _episode(job):
    """One headless episode in a worker process. Returns a result dict."""
    import torch
    torch.set_num_threads(1)
    (policy, deploy, terrain, ep, seed, dr_mode, stages, push_every, payload_kg, payload_off,
     heading_hold, heading_gain) = job
    rng = np.random.default_rng(seed)
    scene = pdr.resolve_ps_scene(terrain, seed=0)
    sim = pdr.DRSim(policy, deploy, scene, rng, dr_mode=dr_mode, quiet=True)
    d = sim.dr
    if payload_kg is not None:
        d.payload_kg = payload_kg
    if payload_off is not None:
        d.payload_dx, d.payload_dy, d.payload_dz = payload_off
    sim.apply_dr(d)
    sim.reset()
    if heading_hold:
        sim.heading_hold = pdr.HeadingHold.from_deploy_cfg(sim.deploy_cfg, heading_gain)

    total = sum(s[3] for s in stages)
    t_edges = np.cumsum([0.0] + [s[3] for s in stages])
    next_push = push_every if push_every > 0 else float("inf")
    samples = []          # (t, stage, vx, vy, wz)
    fall, fall_t, pushes = None, None, 0
    yaw0 = sim.yaw()
    t0 = time.perf_counter()
    while sim.data.time < total:
        si = int(np.searchsorted(t_edges, sim.data.time, side="right") - 1)
        sim.cmd_vel[:] = stages[min(si, len(stages) - 1)][:3]
        if sim.data.time >= next_push:
            sim.trigger_push()
            pushes += 1
            next_push += push_every
        for _ in range(sim.decimation):
            info = sim.step()
            if info.fall_reason:
                fall, fall_t = info.fall_reason, float(sim.data.time)
                break
        if fall:
            break
        rot = sim.rot()
        v = sim.lin_vel_b()
        wz = float((rot.T @ sim.data.cvel[sim.base_id][:3])[2])
        samples.append((sim.data.time, si, float(v[0]), float(v[1]), wz))
    wall = time.perf_counter() - t0

    arr = np.array(samples) if samples else np.zeros((0, 5))
    per_stage = []
    for i, (vx, vy, wzc, du) in enumerate(stages):
        lo = t_edges[i] + 0.5 * du         # settled half of the stage
        m = (arr[:, 1] == i) & (arr[:, 0] >= lo) if len(arr) else np.zeros(0, bool)
        per_stage.append((float(arr[m, 2].mean()) if m.any() else float("nan"),
                          float(np.abs(arr[m, 3]).mean()) if m.any() else float("nan"),
                          float(arr[m, 4].mean()) if m.any() else float("nan")))
    pos = sim.data.xpos[sim.base_id]
    c, s = math.cos(yaw0), math.sin(yaw0)
    fwd = c * pos[0] + s * pos[1]
    lat = -s * pos[0] + c * pos[1]
    mt = sim.metrics
    return {
        "ep": ep, "seed": seed, "dr": d.short(), "payload_kg": d.payload_kg, "mu": d.wheel_mu_slide,
        "fell": fall is not None, "fall_reason": fall or "", "fall_t": fall_t,
        "self_col_steps": mt.self_col_steps, "first_self_col_t": mt.first_self_col_t,
        "self_pairs": "; ".join(f"{k} x{v}" for k, v in sorted(mt.self_pairs.items(), key=lambda kv: -kv[1])[:3]),
        "max_tilt": mt.max_tilt_deg, "dist_fwd": fwd, "lat_drift": lat,
        "hdg_drift_deg": math.degrees((sim.yaw() - yaw0 + math.pi) % (2 * math.pi) - math.pi),
        "pushes": pushes, "per_stage": per_stage, "sim_s": float(sim.data.time), "wall_s": wall,
    }


def run_headless(args, policy, deploy):
    stages = pdr.parse_cmd_stages(args.cmd_stages or ["1:3", "2.5:4", "4:4", "5.5:5", "6:7"], args.stage_dur)
    pdr.resolve_ps_scene(args.terrain, seed=0)        # write the scene once, before the pool
    jobs = [(policy, deploy, args.terrain, ep, args.seed + ep, args.dr, stages, args.push_every,
             args.payload_kg, args.payload_offset, args.heading_hold, args.heading_gain)
            for ep in range(args.episodes)]
    print(f"[MC] {args.episodes} episodes  terrain={args.terrain}  DR={args.dr}  push every {args.push_every:.0f}s  "
          f"workers={args.workers}")
    print("[MC] stages: " + " -> ".join(f"{a:+.1f},{b:+.1f},{c:+.1f}x{d:.0f}s" for a, b, c, d in stages))
    results = []
    t0 = time.perf_counter()
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for r in pool.imap_unordered(_episode, jobs):
                results.append(r)
                _print_row(r, stages)
    else:
        for j in jobs:
            r = _episode(j)
            results.append(r)
            _print_row(r, stages)
    results.sort(key=lambda r: r["ep"])
    n = len(results)
    fell = sum(r["fell"] for r in results)
    sc = sum(r["self_col_steps"] > 0 for r in results)
    clean = sum((not r["fell"]) and r["self_col_steps"] == 0 for r in results)
    print("\n" + "=" * 76)
    print(f"[MC] {n} episodes in {time.perf_counter() - t0:.0f}s wall")
    print(f"     PS-clean (no fall, no self-collision): {clean}/{n}   falls {fell}/{n}   self-collision {sc}/{n}")
    for i, (vx, vy, wz, du) in enumerate(stages):
        vals = np.array([r["per_stage"][i] for r in results], dtype=float)
        ok = np.isfinite(vals[:, 0])
        if ok.any():
            print(f"     stage {i + 1} cmd {vx:+.1f},{vy:+.1f},{wz:+.1f}: vx {np.nanmean(vals[:, 0]):5.2f} "
                  f"(min {np.nanmin(vals[:, 0]):5.2f})  |vy| {np.nanmean(vals[:, 1]):.3f}  wz {np.nanmean(vals[:, 2]):+.3f}  "
                  f"[{ok.sum()}/{n} reached]")
    alive = [r for r in results if not r["fell"]]
    if alive:
        print(f"     end-of-run lateral drift |lat| mean {np.mean([abs(r['lat_drift']) for r in alive]):.2f} m "
              f"(max {max(abs(r['lat_drift']) for r in alive):.2f})  heading drift |hdg| mean "
              f"{np.mean([abs(r['hdg_drift_deg']) for r in alive]):.1f} deg")
    reasons = {}
    for r in results:
        if r["fell"]:
            reasons[r["fall_reason"].split(" ")[0]] = reasons.get(r["fall_reason"].split(" ")[0], 0) + 1
    if reasons:
        print(f"     fall reasons: {reasons}")
    print("=" * 76)
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ep", "seed", "fell", "fall_reason", "fall_t", "self_col_steps", "first_self_col_t",
                        "self_pairs", "max_tilt", "dist_fwd", "lat_drift", "hdg_drift_deg", "pushes", "dr"]
                       + [f"s{i + 1}_vx" for i in range(len(stages))])
            for r in results:
                w.writerow([r["ep"], r["seed"], r["fell"], r["fall_reason"], r["fall_t"], r["self_col_steps"],
                            r["first_self_col_t"], r["self_pairs"], f"{r['max_tilt']:.1f}", f"{r['dist_fwd']:.1f}",
                            f"{r['lat_drift']:.2f}", f"{r['hdg_drift_deg']:.1f}", r["pushes"], r["dr"]]
                           + [f"{p[0]:.2f}" for p in r["per_stage"]])
        print(f"[MC] per-episode CSV -> {args.out_csv}")


def _print_row(r, stages):
    st = " ".join(f"{p[0]:4.2f}" if math.isfinite(p[0]) else "  - " for p in r["per_stage"])
    flag = f"FELL@{r['fall_t']:.1f}s {r['fall_reason']}" if r["fell"] else "ok"
    sc = f" SELF-COL {r['self_col_steps']} ({r['self_pairs']})" if r["self_col_steps"] else ""
    print(f"  ep {r['ep']:3d}  vx/stage [{st}]  lat {r['lat_drift']:+5.2f}m hdg {r['hdg_drift_deg']:+5.1f}  "
          f"tilt {r['max_tilt']:4.1f}  {flag}{sc}   | {r['dr']}  ({r['wall_s']:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
def main():
    default_pol = pdr.find_default_policy()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", "--policy", "-m", "-p", dest="policy",
                    default=str(default_pol) if default_pol else None, required=default_pol is None,
                    help="raw MUJICA model_N.pt, TorchScript final.pt, or stock MLP checkpoint "
                         f"(default: newest models/*/model_*.pt = {default_pol})")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--skill", type=int, default=0, help="MUJICA skill index (0 = locomotion)")
    ap.add_argument("--selector", action="store_true", help="MUJICA: use the learned skill selector")
    ap.add_argument("--terrain", default="ps_gauntlet", choices=TERRAINS)
    ap.add_argument("--dr", choices=["off", "train", "ps", "extreme"], default="ps")
    ap.add_argument("--auto-dr", action=argparse.BooleanOptionalAction, default=True,
                    help="live: re-sample DR + random lateral shove every --auto-dr-interval s (key V)")
    ap.add_argument("--auto-dr-interval", type=float, default=6.0)
    ap.add_argument("--auto-dr-payload", action=argparse.BooleanOptionalAction, default=True,
                    help="live: auto-DR also re-samples the payload (a step change in mass/COM)")
    ap.add_argument("--payload-kg", type=float, default=None, help="override the sampled payload mass")
    ap.add_argument("--payload-offset", type=float, nargs=3, default=None, metavar=("DX", "DY", "DZ"),
                    help="override the payload COM offset in the base frame [m]")
    ap.add_argument("--cmd-vel", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    ap.add_argument("--cmd-stages", "--stages", nargs="+", default=None,
                    help="timed commands: '1 2 3', '1.5:3 5.5:5' or 'vx,vy,wz:dur'")
    ap.add_argument("--stage-dur", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heading-hold", action=argparse.BooleanOptionalAction, default=False,
                    help="close wz around the held heading (training's heading command). Diagnostic only")
    ap.add_argument("--heading-gain", type=float, default=2.0)
    ap.add_argument("--end-on-fall", action=argparse.BooleanOptionalAction, default=True,
                    help="live: close on a fall (--no-end-on-fall resets and keeps going)")
    ap.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=False,
                    help="live: draw the text HUD + command/velocity/push arrows over the scene (key H toggles the HUD)")
    ap.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True,
                    help="live: MuJoCo's own left/right panels (--no-ui hides them)")
    ap.add_argument("--log-csv", default=None, help="live: per-policy-step CSV log")
    ap.add_argument("--headless", action="store_true", help="Monte-Carlo batch, no viewer")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--push-every", type=float, default=6.0, help="headless: lateral PS shove period [s], 0 = none")
    ap.add_argument("--out-csv", default=None, help="headless: per-episode CSV")
    args = ap.parse_args()

    policy, deploy = pdr.prepare_policy(args.policy, args.deploy_cfg, args.skill, args.selector)
    if args.headless:
        run_headless(args, policy, deploy)
    else:
        run_live(args, policy, deploy)


if __name__ == "__main__":
    main()
