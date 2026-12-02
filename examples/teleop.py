"""Drive any DHAV policy (.pt) yourself on any scene of this branch: FlySky transmitter or keyboard.

Same physics and policy adapter as examples/dhav1w_policy.py (official XTerra leg curve, heading hold while wz = 0,
--gamma robot randomisation). The viewer follows the robot; the HUD shows the command source, the command, the measured
speed, distance and falls.

    python examples/teleop.py --policy policies/example/final.pt                 # endless lane, transmitter
    python examples/teleop.py --policy my.pt --scene ramps                       # ramp course
    python examples/teleop.py --policy my.pt --scene myo_dense --gamma 0.5
    python examples/teleop.py --policy my.pt --keyboard                          # no transmitter

Transmitter (Mode 2, rc/_rc_input.py): right stick up/down = vx (+-6 m/s, clipped by the policy to its range),
right stick left/right = vy (+-1), left stick left/right = wz (+-1.5). Let go of all sticks to start.
Run  python rc/rc_check.py  first if it does not respond. Whenever the transmitter is not driving (off, unplugged,
sticks not yet centred) the keyboard drives:
    Up / Down      vx +-0.5 m/s           Left / Right   wz +-0.25 rad/s
    Page Up / Dn   vy +-0.25 m/s          End            stop (all zero)
    Home           reset the robot to the start (also after a fall, automatically after 2 s)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import gym_quadruped
from gym_quadruped.quadruped_env import QuadrupedEnv
from dhav1w_policy import (DEFAULT_POLICY, FALL_TILT_DEG, Dhav1wPolicyDriver, GammaDR, HeadingHold, base_yaw,
                           ground_height, spawn)

ROOT = Path(__file__).resolve().parents[1]
KEY = dict(UP=265, DOWN=264, LEFT=263, RIGHT=262, PGUP=266, PGDN=267, HOME=268, END=269)


class Keyboard:
    def __init__(self, lo, hi):
        self.cmd = np.zeros(3, np.float32)
        self.lo, self.hi = lo, hi
        self.reset_req = False

    def __call__(self, key):
        step = {KEY['UP']: (0, 0.5), KEY['DOWN']: (0, -0.5), KEY['PGUP']: (1, 0.25), KEY['PGDN']: (1, -0.25),
                KEY['LEFT']: (2, 0.25), KEY['RIGHT']: (2, -0.25)}
        if key in step:
            i, dv = step[key]
            self.cmd[i] = float(np.clip(round((self.cmd[i] + dv) * 4) / 4, self.lo[i], self.hi[i]))
        elif key == KEY['END']:
            self.cmd[:] = 0.0
        elif key == KEY['HOME']:
            self.cmd[:] = 0.0
            self.reset_req = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    ap.add_argument('--deploy', type=Path, default=None)
    ap.add_argument('--scene', default='dash_endless')
    ap.add_argument('--gamma', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--density', type=float, default=1.0, help='dash_endless obstacle density 0..1')
    ap.add_argument('--friction', type=float, default=0.8)
    ap.add_argument('--actuator', choices=('measured', 'trained'), default='measured')
    ap.add_argument('--port', default=None, help='transmitter serial port (default: auto)')
    ap.add_argument('--keyboard', action='store_true', help='keyboard only, do not look for the transmitter')
    ap.add_argument('--rk4', action='store_true',
                    help="keep the MJCF's RK4 integrator (3-4x slower: slow motion on most laptops). Default: "
                         'semi-implicit Euler, as Terrain.py does for its viewer')
    args = ap.parse_args()

    env = QuadrupedEnv(robot='dhav1w', scene=args.scene, sim_dt=0.0005, base_vel_command_type='forward',
                       ground_friction_coeff=args.friction)
    dr = GammaDR(args.gamma, args.seed, args.friction)
    dr.add_payload(env, Path(gym_quadruped.__file__).parent / 'utils' / 'mujoco' / 'assets' / f'dhav1w-{args.scene}.xml')
    m, d = env.mjModel, env.mjData
    drv = Dhav1wPolicyDriver(env, args.policy, args.deploy, args.actuator, dr)
    if not args.rk4:  # Terrain.py: "Semi-implicit Euler gives 3.3x speedup over RK4 ... maintaining contact stability"
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    tc = drv.cfg.get('twist_command') or {}
    lo = np.array([tc.get(k, [-1, 1])[0] for k in ('lin_vel_x', 'lin_vel_y', 'ang_vel_z')], np.float32)
    hi = np.array([tc.get(k, [-1, 1])[1] for k in ('lin_vel_x', 'lin_vel_y', 'ang_vel_z')], np.float32)
    kb = Keyboard(lo, hi)

    rc_in = None
    if not args.keyboard:
        sys.path.insert(0, str(ROOT / 'rc'))
        try:
            import _rc_input as rc
            import rc_check
            port = args.port or (rc_check.find_ports() or [(rc.DEFAULT_PORT, '')])[0][0]
            rc_in = rc.RCInput(port)
            print(f'[teleop] transmitter on {port} (keyboard drives whenever it is not DRIVING)')
        except Exception as e:  # noqa: BLE001
            print(f'[teleop] transmitter not available ({e}); keyboard only. Check it with: python rc/rc_check.py')

    lane = None

    def reset():
        nonlocal lane
        spawn(env, drv, args.friction)
        dr.apply_model(env)
        if args.scene == 'dash_endless':
            import endless_lane
            if lane is None:
                lane = endless_lane.EndlessLane(m, d, seed=args.seed, verbose=True, density=args.density)
            else:
                lane.reset()
            mujoco.mj_forward(m, d)
            d.qpos[2] = ground_height(m, d, d.qpos[0], d.qpos[1]) + float(drv.cfg['init_pos_z'])
            d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        return HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)

    hold = reset()
    print(f'[teleop] {args.policy}  scene {args.scene}  gamma {args.gamma}  history {drv.hist} frames ({drv.policy_kind})')
    print('[teleop] ' + dr.describe())
    pdt = float(drv.cfg['policy_dt'])
    falls, fell_at, x_start, t_start = 0, None, float(d.qpos[0]), float(d.time)
    last_src = None
    with mujoco.viewer.launch_passive(m, d, key_callback=kb, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = drv.base
        v.cam.distance, v.cam.elevation = 3.5, -18.0
        v.cam.azimuth = float(np.degrees(base_yaw(d, drv.base)))  # behind the robot, looking where it drives
        wall0, sim0 = time.perf_counter(), float(d.time)
        while v.is_running():
            if kb.reset_req or (fell_at is not None and d.time - fell_at > 2.0):
                kb.reset_req, fell_at = False, None
                with v.lock():
                    hold = reset()
                wall0, sim0, x_start, t_start = time.perf_counter(), float(d.time), float(d.qpos[0]), float(d.time)
            src, cmd = 'KEYBOARD', kb.cmd.copy()
            if rc_in is not None:
                c = rc_in.command()
                if c.active:
                    src, cmd = 'TRANSMITTER', np.array([c.vx, c.vy, c.wz], np.float32)
                else:
                    src = f'KEYBOARD (transmitter: {c.reason})'
            if src != last_src:  # log every change of input source / transmitter state (diagnosis)
                print(f'[teleop] t={d.time:6.1f} s  input: {src}', flush=True)
                last_src = src
            cmd = np.clip(cmd, lo, hi)
            with v.lock():
                if lane is not None:
                    lane.update()
                    lane.cull()
                drv.policy_step(hold.apply(cmd, base_yaw(d, drv.base)))
                for _ in range(drv.decimation):  # env.step() = this mj_step + Python bookkeeping we do not need here
                    ctrl, *_ = drv.torques()
                    dr.step_events(m, d, drv.base)
                    d.ctrl[:] = ctrl
                    mujoco.mj_step(m, d)
                # chase camera: follow the robot's heading smoothly (the camera turns with the robot)
                yaw = float(np.degrees(base_yaw(d, drv.base)))
                v.cam.azimuth += ((yaw - v.cam.azimuth + 180.0) % 360.0 - 180.0) * 0.08
                rot = d.xmat[drv.base].reshape(3, 3)
                tilt = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1))))
                vb = rot.T @ d.qvel[0:3]
                wz = float((rot.T @ d.cvel[drv.base][:3])[2])
            if tilt > FALL_TILT_DEG and fell_at is None:
                falls += 1
                fell_at = float(d.time)
                print(f'[teleop] FELL at x = {d.qpos[0]:.1f} m (tilt {tilt:.0f} deg); reset in 2 s')
            lag = (d.time - sim0) - (time.perf_counter() - wall0)
            if lag > 0:
                time.sleep(lag)
            speed = (d.time - sim0) / max(time.perf_counter() - wall0, 1e-6)
            try:
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              'source\ncommand\nmeasured\ndistance\nfalls\nsim speed',
                              f'{src}\nvx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}\n'
                              f'vx {vb[0]:+.2f}  vy {vb[1]:+.2f}  wz {wz:+.2f}\n'
                              f'{d.qpos[0] - x_start:.1f} m in {d.time - t_start:.1f} s\n{falls}'
                              f'{"  FELL" if fell_at is not None else ""}\nx{speed:.2f} real time')])
            except Exception:  # noqa: BLE001 (older MuJoCo: no HUD text)
                pass
            v.sync()
    if rc_in is not None:
        rc_in.close()
    sys.stdout.flush()
    os._exit(0)  # the passive viewer can crash during interpreter teardown


if __name__ == '__main__':
    main()
