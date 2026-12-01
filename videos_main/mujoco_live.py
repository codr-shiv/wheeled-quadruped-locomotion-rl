"""Two videos of the main-branch submission (best_s2) in the stock MuJoCo viewer, recorded from the window.

    python mujoco_live.py flat      # stock MuJoCo flat floor -> live/flat.mp4
    python mujoco_live.py lane      # our endless practice lane (RC terrain) -> live/lane.mp4

Policy loop = gym-quadruped examples/dhav1w_policy.py (official XTerra leg curve, heading hold). No payload, no
pushes. On the lane the heading command follows the lane's free path (as a driver with the transmitter would).
"""
import glfw
glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)  # X11 (XWayland) window, so ffmpeg x11grab can record it

import math
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from gym_quadruped.quadruped_env import QuadrupedEnv
from dhav1w_policy import FALL_TILT_DEG, Dhav1wPolicyDriver, GammaDR, HeadingHold, base_yaw, spawn

HERE = Path(__file__).resolve().parent
POLICY = Path.home() / 'Desktop/code/xterra/xterra_high_speed_challenge/submission/final.pt'

FLAT = [  # (t_end, vx, vy, wz, label)
    (10, 5.5, 0.0, 0.0, 'Sprint 5.5 m/s'),
    (13, 4.5, 0.0, 0.65, 'Turn left at 4.5 m/s'),
    (16, 4.5, 0.0, -0.65, 'Turn right at 4.5 m/s'),
    (19, 3.0, 0.0, 0.98, 'Turn left at 3 m/s'),
    (22, 3.0, 0.0, -0.98, 'Turn right at 3 m/s'),
    (25, 0.0, 1.0, 0.0, 'Sideways left 1 m/s'),
    (28, 0.0, -1.0, 0.0, 'Sideways right 1 m/s'),
    (31, 0.0, 0.0, 1.5, 'Spin left 1.5 rad/s'),
    (34, 0.0, 0.0, -1.5, 'Spin right 1.5 rad/s'),
    (37, 2.0, 0.7, 0.0, 'Diagonal'),
    (40, -1.5, 0.0, 0.0, 'Reverse 1.5 m/s'),
    (43, 0.0, 0.0, 0.0, 'Stop'),
]
LANE = [(55, 4.0, 0.0, 0.0, 'Cruise 4 m/s')]
RUNS = {'flat': dict(scene='mjflat', sched=FLAT, title='best_s2, flat ground'),
        'lane': dict(scene='dash_endless', sched=LANE, title='best_s2, endless practice lane', stop_x=175.0)}


def window_geometry(tries=50):
    for _ in range(tries):
        ids = subprocess.run(['xdotool', 'search', '--onlyvisible', '--name', 'MuJoCo'], capture_output=True, text=True).stdout.split()
        if ids:
            g = subprocess.run(['xdotool', 'getwindowgeometry', '--shell', ids[-1]], capture_output=True, text=True).stdout
            kv = dict(line.split('=') for line in g.split())
            return int(kv['X']), int(kv['Y']), int(kv['WIDTH']) // 2 * 2, int(kv['HEIGHT']) // 2 * 2
        time.sleep(0.2)
    raise RuntimeError('MuJoCo viewer window not found')


def run(name):
    c = RUNS[name]
    env = QuadrupedEnv(robot='dhav1w', scene=c['scene'], sim_dt=0.0005, base_vel_command_type='forward')
    m, d = env.mjModel, env.mjData
    dr = GammaDR(0.0, 0, 0.8)
    drv = Dhav1wPolicyDriver(env, POLICY, POLICY.with_name('deploy.yaml'), 'measured', dr)
    spawn(env, drv, 0.8)
    dr.apply_model(env)
    mujoco.mj_forward(m, d)
    lane = None
    if c['scene'] == 'dash_endless':
        import endless_lane
        lane = endless_lane.EndlessLane(m, d, seed=5, verbose=False, density=1.0)
    hold = HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)
    pdt = float(drv.cfg['policy_dt'])
    sched = c['sched']
    out = HERE / 'live' / f'{name}.mp4'
    out.parent.mkdir(exist_ok=True)

    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = drv.base
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.0, -18.0, 30.0
        time.sleep(1.0)
        x, y, w, h = window_geometry()
        rec = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'x11grab', '-framerate', '50',
                                '-video_size', f'{w}x{h}', '-i', f':0+{x},{y}', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                '-crf', '18', '-preset', 'veryfast', str(out)], stdin=subprocess.PIPE)
        x0, wall0, cam_yaw = float(d.qpos[0]), time.perf_counter(), None
        for k in range(int(round(sched[-1][0] / pdt))):
            if not v.is_running():
                break
            t = k * pdt
            seg = next((s for s in sched if t < s[0]), sched[-1])
            cmd = np.array(seg[1:4], np.float32)
            px, py, yaw = float(d.qpos[0]), float(d.qpos[1]), base_yaw(d, drv.base)
            if lane is not None:
                L = max(1.5, 0.5 * float(cmd[0]))
                hold.target = float(np.clip(math.atan2(lane.path_y(px + L) - py, L), -0.6, 0.6))
            drv.policy_step(hold.apply(cmd, yaw))
            with v.lock():
                for _ in range(drv.decimation):
                    ctrl, _, _, _ = drv.torques()
                    env.step(ctrl)
                if lane is not None:
                    lane.update()
                rot = d.xmat[drv.base].reshape(3, 3)
                vb = rot.T @ d.qvel[0:3]
                wz = float((rot.T @ d.cvel[drv.base][:3])[2])
                cam_yaw = yaw if cam_yaw is None else cam_yaw + ((yaw - cam_yaw + math.pi) % (2 * math.pi) - math.pi) * min(1, pdt / 1.2)
                v.cam.azimuth = math.degrees(cam_yaw) + 30.0
                if lane is not None:
                    lane.draw_labels(v)
                v.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, c['title'], seg[4]),
                             (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, 'Time\nCommand\nVelocity',
                              f'{t + pdt:.1f} s\nvx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}\n'
                              f'vx {vb[0]:+.2f}  vy {vb[1]:+.2f}  wz {wz:+.2f}')])
            v.sync()
            lag = (t + pdt) - (time.perf_counter() - wall0)
            if lag > 0:
                time.sleep(lag)
            if math.degrees(math.acos(float(np.clip(d.xmat[drv.base][8], -1, 1)))) > FALL_TILT_DEG:
                print('fell at', round(t, 1), 's')
                break
            if c.get('stop_x') and px - x0 >= c['stop_x']:
                break
        time.sleep(0.5)
        rec.stdin.write(b'q')
        rec.stdin.flush()
        rec.wait()
    print('recorded', out)


if __name__ == '__main__':
    for n in sys.argv[1:] or list(RUNS):
        run(n)
