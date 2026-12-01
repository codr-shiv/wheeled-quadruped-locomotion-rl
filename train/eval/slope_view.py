"""Drive a policy on a single ramp in the MuJoCo GUI with the keyboard (slope test, 2026-12-01).

Scene: the flat DHAV-1W scene + one straight ramp of --slope-deg (default 25) starting --ramp-start m in front of
the spawn, --ramp-len m long and --ramp-width m wide, with a flat plateau on top. The robot spawns facing the ramp
(+x). Same policy runtime as the audit / slope battery (scripts/eval_policy_dhav1w.build_runtime: obs builder from
deploy.yaml, official leg curve with flipped braking via --actuator-model), so what you see is what the probes measure.

Keys (MuJoCo window focused):
  UP / DOWN       forward speed +- 0.5 m/s
  A / D           sideways speed +- 0.5 m/s (left / right)
  LEFT / RIGHT    yaw rate +- 0.5 rad/s
  SPACE           stop (all commands 0) -> the "hold on the slope" test
  R               reset the robot to the spawn (ramp unchanged)
  close window    quit

usage:
  python train/eval/slope_view.py --policy final.pt --slope-deg 30
  python train/eval/slope_view.py --policy <export>/final.pt --slope-deg 25 --payload 10 --mu 0.8
"""
from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE = 265, 264, 263, 262, 32
KEY_A, KEY_D, KEY_R = 65, 68, 82


def build_ramp_model(slope_deg: float, start: float, length: float, width: float, plateau: float,
                     payload_kg: float, mu: float | None) -> mujoco.MjModel:
    """Flat scene + a straight ramp rising along +x from x = start, plus a flat plateau on top."""
    spec = mujoco.MjSpec.from_file(str(scenebuild.resolve_scene("flat")))
    th = math.radians(slope_deg)
    hz = 0.1                                       # ramp slab half thickness
    world = spec.worldbody
    if slope_deg > 0:
        # Slab whose TOP face is the plane through (start, 0, 0) at angle th: centre = start point
        # + half length along the ramp - half thickness along the ramp's normal.
        cx = start + 0.5 * length * math.cos(th) + hz * math.sin(th)
        cz = 0.5 * length * math.sin(th) - hz * math.cos(th)
        q = [math.cos(-th / 2), 0.0, math.sin(-th / 2), 0.0]   # pitch the slab up about y
        g = world.add_geom(name="ramp", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * length, 0.5 * width, hz],
                           pos=[cx, 0.0, cz], quat=q, rgba=[0.38, 0.62, 0.40, 1.0])
        g.friction = [1.0, 0.005, 0.0001]
        top = length * math.sin(th)
        x_end = start + length * math.cos(th)
        p = world.add_geom(name="plateau", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * plateau, 0.5 * width, 0.5 * top],
                           pos=[x_end + 0.5 * plateau, 0.0, 0.5 * top], rgba=[0.45, 0.55, 0.45, 1.0])
        p.friction = [1.0, 0.005, 0.0001]
    if payload_kg:
        b = spec.body("base").add_body(name="view_payload", pos=[0.07, 0.07, 0.14])   # PS corner payload
        pg = b.add_geom(name="view_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.08, 0.04],
                        contype=0, conaffinity=0, rgba=[0.8, 0.5, 0.2, 1.0])
        pg.mass = float(payload_kg)
    model = spec.compile()
    if mu is not None:   # wheel geoms carry priority 1 in the MJCF, so their friction is the one used
        for n in drv.FOOT_GEOM_NAMES:
            model.geom_friction[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n), 0] = mu
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", default=str(REPO / "final.pt"), help="exported final.pt")
    ap.add_argument("--slope-deg", type=float, default=25.0, help="ramp angle in degrees (0 = flat only)")
    ap.add_argument("--ramp-start", type=float, default=3.0, help="distance from spawn to the ramp foot (m)")
    ap.add_argument("--ramp-len", type=float, default=15.0, help="ramp length along the incline (m)")
    ap.add_argument("--ramp-width", type=float, default=6.0, help="ramp width (m)")
    ap.add_argument("--plateau", type=float, default=6.0, help="flat top length (m)")
    ap.add_argument("--payload", type=float, default=0.0, help="corner payload in kg (0 = none)")
    ap.add_argument("--mu", type=float, default=None, help="wheel friction (default: MJCF 0.8)")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--duration", type=float, default=3600.0, help="seconds per run before an automatic reset")
    add_actuator_args(ap)
    a = ap.parse_args()
    if a.actuator_model == "auto":   # default to the training law (flipped braking), like the slope battery
        a.actuator_model = "xterra2026"

    model = build_ramp_model(a.slope_deg, a.ramp_start, a.ramp_len, a.ramp_width, a.plateau, a.payload, a.mu)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    rt = ev.build_runtime(Path(a.policy).stem, a.policy, a.deploy_cfg, False, None, actuator_args=a)
    rt.spawn_yaw = 0.0

    cmd = [0.0, 0.0, 0.0]
    lock = threading.Lock()
    keys: queue.Queue = queue.Queue()
    state = {"reset": False}

    def on_key(k: int) -> None:
        keys.put(k)

    def apply_keys() -> None:
        while not keys.empty():
            k = keys.get()
            with lock:
                if k == KEY_UP:
                    cmd[0] = min(cmd[0] + 0.5, 7.0)
                elif k == KEY_DOWN:
                    cmd[0] = max(cmd[0] - 0.5, -1.5)
                elif k == KEY_A:
                    cmd[1] = min(cmd[1] + 0.5, 1.0)
                elif k == KEY_D:
                    cmd[1] = max(cmd[1] - 0.5, -1.0)
                elif k == KEY_LEFT:
                    cmd[2] = min(cmd[2] + 0.5, 1.5)
                elif k == KEY_RIGHT:
                    cmd[2] = max(cmd[2] - 0.5, -1.5)
                elif k == KEY_SPACE:
                    cmd[:] = [0.0, 0.0, 0.0]
                elif k == KEY_R:
                    state["reset"] = True
                    cmd[:] = [0.0, 0.0, 0.0]
                else:
                    continue
            print(f"[cmd] vx {cmd[0]:+.1f} m/s  vy {cmd[1]:+.1f} m/s  wz {cmd[2]:+.1f} rad/s"
                  + ("  (reset)" if state["reset"] else ""), flush=True)

    def cmd_fn(t: float):
        apply_keys()
        with lock:
            return tuple(cmd)

    base = idx.base_id
    last = {"t": 0.0}

    def tick_hook(d, info) -> bool:
        if not viewer.is_running():
            return True
        if d.time - last["t"] >= 1.0:   # 1 Hz status line: speed along the ramp, height, tilt
            last["t"] = d.time
            g = info["proj_grav"]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
            v = d.qvel[:3]
            print(f"t {d.time:6.1f}s  x {d.xpos[base][0]:6.2f} m  z {d.xpos[base][2]:5.2f} m  "
                  f"v_x(world) {v[0]:+.2f} m/s  tilt {tilt:4.1f} deg  cmd {tuple(round(c, 1) for c in cmd)}", flush=True)
        if state["reset"]:
            state["reset"] = False
            return True
        return False

    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(model, data, key_callback=on_key, show_right_ui=False)
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = base
    viewer.cam.distance = 4.0
    viewer.cam.elevation = -15.0
    viewer.cam.azimuth = 90.0
    print(f"ramp {a.slope_deg:g} deg, foot at x = {a.ramp_start:g} m, length {a.ramp_len:g} m; payload {a.payload:g} kg; "
          f"wheel mu {a.mu if a.mu is not None else 'MJCF'}; law {a.actuator_model}. Keys: UP/DOWN vx, A/D vy, "
          "LEFT/RIGHT yaw, SPACE stop, R reset.", flush=True)
    while viewer.is_running():
        mujoco.mj_resetData(model, data)
        ev.rollout(model, data, rt, idx, (0.0, 0.0, 0.0), a.duration, viewer=viewer, cmd_fn=cmd_fn, tick_hook=tick_hook)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
