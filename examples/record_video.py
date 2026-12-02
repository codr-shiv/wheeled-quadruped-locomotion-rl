"""Record a video of any DHAV policy (.pt) on a gym-quadruped scene with a time-varying command.

The physics / policy loop is dhav1w_policy.run_episode's (same driver, actuator law, heading hold, fall and
termination rules); this file only adds a command schedule, an offscreen chase camera and an MP4 writer.

    python examples/record_video.py --scene flat --schedule straight --out clips/flat_straight.mp4
    python examples/record_video.py --policy /any/final.pt --scene myo_dense --schedule mixed --out clips/dense.mp4
Needs ffmpeg on PATH; MUJOCO_GL=egl renders without a display.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

import gym_quadruped
from gym_quadruped.quadruped_env import QuadrupedEnv
from dhav1w_policy import (DEFAULT_POLICY, FALL_TILT_DEG, Dhav1wPolicyDriver, GammaDR, HeadingHold, base_yaw, ground_height,
                           spawn)

FPS = 50  # one frame per policy step (policy_dt 0.02 s)

# (t_end_s, vx, vy, wz, label). Every value is inside deploy.yaml's declared ranges.
MIXED = [
    (3, 3.0, 0.0, 0.0, 'forward'),
    (6, 0.0, 1.0, 0.0, 'sideways left'),
    (9, 0.0, -1.0, 0.0, 'sideways right'),
    (12, 0.0, 0.0, 1.5, 'spin left'),
    (15, 0.0, 0.0, -1.5, 'spin right'),
    (17, 2.0, 0.0, 1.0, 'arc left: forward + yaw'),
    (19, 2.0, 0.0, -1.0, 'arc right: forward + yaw'),
    (22, 2.0, 0.7, 0.0, 'diagonal left'),
    (24.5, 2.0, -0.7, -0.8, 'forward + sideways right + yaw right'),
    (27, 2.0, 0.7, 0.8, 'forward + sideways left + yaw left'),
    (29, -1.5, 0.0, 0.0, 'reverse'),
    (31, 0.0, 0.0, 0.0, 'stop'),
]


def schedule(name, vx, duration):
    if name == 'mixed':
        return MIXED
    return [(duration, vx, 0.0, 0.0, f'straight {vx:g} m/s')]


def command_at(sched, t):
    for seg in sched:
        if t < seg[0]:
            return seg
    return sched[-1]


class Cam:
    """Tracking camera behind-right of the robot; azimuth follows the heading slowly (smooth through spins)."""

    def __init__(self, base, dist=3.2, elev=-18.0, offset=25.0, tau=1.5):
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = base
        self.cam.distance, self.cam.elevation = dist, elev
        self.base, self.offset, self.tau, self.yaw = base, offset, tau, None

    def update(self, d, dt):
        y = base_yaw(d, self.base)
        if self.yaw is None:
            self.yaw = y
        err = (y - self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.yaw += err * min(1.0, dt / self.tau)
        self.cam.azimuth = np.degrees(self.yaw) + self.offset  # azimuth = viewing direction: behind the robot
        return self.cam


def overlay(img, lines, big=None):
    if lines:
        h = 18 + 26 * len(lines)
        img[:h, :620] = (img[:h, :620] * 0.35).astype(img.dtype)
    for i, s in enumerate(lines):
        y = 30 + 26 * i
        cv2.putText(img, s, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    if big:
        (w, h), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        x, y = (img.shape[1] - w) // 2, img.shape[0] // 2
        img[y - h - 20:y + 20, x - 20:x + w + 20] = (img[y - h - 20:y + 20, x - 20:x + w + 20] * 0.3).astype(img.dtype)
        cv2.putText(img, big, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--schedule', choices=('straight', 'mixed'), required=True)
    ap.add_argument('--vx', type=float, default=5.5, help='straight schedule speed')
    ap.add_argument('--duration', type=float, default=None)
    ap.add_argument('--stop-x', type=float, default=None)
    ap.add_argument('--spawn-x', type=float, default=0.0)
    ap.add_argument('--spawn-y', type=float, default=0.0)
    ap.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    ap.add_argument('--deploy', type=Path, default=None, help='deploy.yaml (default: found next to the policy)')
    ap.add_argument('--friction', type=float, default=0.8)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    sched = schedule(args.schedule, args.vx, args.duration or 18.0)
    duration = args.duration or sched[-1][0]
    deploy = args.deploy
    sha = hashlib.sha256(args.policy.read_bytes()).hexdigest()

    # --- identical setup to dhav1w_policy.run_episode (gamma 0, official curve = 'measured') ---
    env = QuadrupedEnv(robot='dhav1w', scene=args.scene, sim_dt=0.0005, base_vel_command_type='forward',
                       ground_friction_coeff=args.friction)
    dr = GammaDR(0.0, 0, args.friction)
    dr.add_payload(env, Path(gym_quadruped.__file__).parent / 'utils' / 'mujoco' / 'assets'
                   / f'dhav1w-{args.scene}.xml')
    m, d = env.mjModel, env.mjData
    drv = Dhav1wPolicyDriver(env, args.policy, deploy, 'measured', dr)
    spawn(env, drv, args.friction, args.spawn_x, args.spawn_y)
    dr.apply_model(env)
    lane = None
    if args.scene == 'dash_endless':
        import endless_lane
        lane = endless_lane.EndlessLane(m, d, seed=0, verbose=False)
        mujoco.mj_forward(m, d)
        d.qpos[2] = ground_height(m, d, d.qpos[0], d.qpos[1]) + float(drv.cfg['init_pos_z'])
    mujoco.mj_forward(m, d)
    hold = HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)
    policy_dt = float(drv.cfg['policy_dt'])

    m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
    m.vis.global_.fovy = 50.0
    renderer = mujoco.Renderer(m, height=args.height, width=args.width)
    cam = Cam(drv.base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{args.width}x{args.height}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                           '-pix_fmt', 'yuv420p', '-crf', '20', str(args.out)], stdin=subprocess.PIPE)

    x0 = d.qpos[0:2].copy()
    fell, reason = False, 'time limit'
    rows = []  # per policy step: t, seg label, cmd, measured body vx vy wz
    frame = None
    for k in range(int(round(duration / policy_dt))):
        t = k * policy_dt
        seg = command_at(sched, t)
        cmd = np.array(seg[1:4], dtype=np.float32)
        if lane is not None:
            lane.update()
        drv.policy_step(hold.apply(cmd, base_yaw(d, drv.base)))
        terminated = False
        for _ in range(drv.decimation):
            ctrl, _, _, _ = drv.torques()
            dr.step_events(m, d, drv.base)
            _, _, terminated, _, info = env.step(ctrl)
            if terminated:
                break
        rot = d.xmat[drv.base].reshape(3, 3)
        tilt = np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
        v = rot.T @ d.qvel[0:3]
        wz = float((rot.T @ d.cvel[drv.base][:3])[2])
        rows.append((t, seg[4], *seg[1:4], float(v[0]), float(v[1]), wz, float(d.qpos[0]), float(d.qpos[1])))

        renderer.update_scene(d, camera=cam.update(d, policy_dt))
        frame = renderer.render().copy()
        overlay(frame, [f'{args.policy.name} | scene: {args.scene} | official XTerra leg curve',
                        f't {t:5.1f} s   {seg[4]}',
                        f'command  vx {seg[1]:+.1f}  vy {seg[2]:+.1f}  wz {seg[3]:+.1f}',
                        f'measured vx {v[0]:+.2f}  vy {v[1]:+.2f}  wz {wz:+.2f}'])
        ff.stdin.write(frame.tobytes())

        if tilt > FALL_TILT_DEG:
            fell, reason = True, f'tilt {tilt:.0f} deg'
            break
        if args.stop_x is not None and d.qpos[0] - x0[0] >= args.stop_x:
            reason = f'reached x = {args.stop_x:g} m'
            break
        if terminated:
            if info.get('invalid_contacts'):
                fell = True
                reason = 'body contact: ' + ', '.join(sorted({c.split('_')[0] for c in info['invalid_contacts']}))
            else:
                reason = 'left the terrain'
            break

    # per-segment tracking (skip the first 1 s of each segment: the transient)
    segs = []
    starts = [0.0] + [s[0] for s in sched[:-1]]
    for start, (end, vx, vy, wz, label) in zip(starts, sched):
        r = [x for x in rows if start + 1.0 <= x[0] < end]
        if r:
            a = np.array([x[5:8] for x in r])
            segs.append({'segment': label, 'cmd': [vx, vy, wz], 'mean': [round(float(c), 2) for c in a.mean(0)]})
    t_end = rows[-1][0] + policy_dt
    disp = d.qpos[0:2] - x0
    after = [x[5] for x in rows if x[0] >= 2.0]
    res = {'scene': args.scene, 'schedule': args.schedule, 'fell': fell, 'end': reason, 't': round(t_end, 2),
           'dist_x': round(float(disp[0]), 2), 'vx_after_2s': round(float(np.mean(after)), 2) if after else None,
           'segments': segs, 'xy_min': [round(min(x[8] for x in rows), 2), round(min(x[9] for x in rows), 2)],
           'xy_max': [round(max(x[8] for x in rows), 2), round(max(x[9] for x in rows), 2)], 'policy_sha256': sha, 'video': str(args.out)}
    card = f'{"FELL" if fell else "OK"}  ({reason})'
    if frame is not None:
        for _ in range(FPS * 2):
            ff.stdin.write(overlay(frame.copy(), [], big=card).tobytes())
    ff.stdin.close()
    ff.wait()
    args.out.with_suffix('.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
