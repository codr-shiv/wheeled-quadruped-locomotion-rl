"""Video gallery of the main-branch submission, made to SHOW WEAKNESSES for feedback.

Physics / policy loop = gym-quadruped examples/dhav1w_policy.py (same driver, official XTerra leg curve
'measured', heading hold, fall rule: 70 deg tilt or a body contact). Added here: command schedules, an autopilot
for the endless practice lane (examples/endless_lane.py, the RC-practice terrain), single disturbances
(payload / friction / pushes) instead of the bundled gamma, an overlay with live errors, title + verdict cards.

    python gallery.py clip <name>        # one clip -> clips/<name>.mp4 + .json
    python gallery.py reel               # title card + clip + verdict, all clips -> reel.mp4, INDEX.md
    python gallery.py list
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

import gym_quadruped
from gym_quadruped.quadruped_env import QuadrupedEnv
from dhav1w_policy import (FALL_TILT_DEG, Dhav1wPolicyDriver, GammaDR, HeadingHold, base_yaw, spawn)

HERE = Path(__file__).resolve().parent
REPO = Path.home() / 'Desktop/code/xterra/xterra_high_speed_challenge'
POLICY = REPO / 'submission/final.pt'
W, H, FPS = 1280, 720, 50

# schedules: (t_end, vx, vy, wz, label); 'auto' = lane autopilot steers (wz), vx from the entry
AGILITY = [
    (3, 3.0, 0.0, 0.0, 'forward 3 m/s'),
    (6, 0.0, 1.0, 0.0, 'Sideways left  ·  1 m/s'),
    (9, 0.0, -1.0, 0.0, 'Sideways right  ·  1 m/s'),
    (12, 0.0, 0.0, 1.5, 'spin left 1.5 rad/s'),
    (15, 0.0, 0.0, -1.5, 'spin right 1.5 rad/s'),
    (18, 3.0, 0.0, 1.0, 'arc: 3 m/s + yaw 1 rad/s'),
    (21, 4.5, 0.0, 0.0, 'fast straight 4.5 m/s'),
    (24, 4.5, 0.0, -1.0, 'fast arc: 4.5 m/s + yaw -1'),
    (27, 2.0, -0.7, 0.8, 'forward + sideways + yaw'),
    (29, -1.5, 0.0, 0.0, 'reverse 1.5 m/s'),
    (31, 0.0, 0.0, 0.0, 'stop'),
]
STRESS = [  # payload / friction: sprint, then hard manoeuvres at speed
    (6, 5.5, 0.0, 0.0, 'sprint 5.5 m/s'),
    (9, 3.0, 0.0, 1.5, 'hard turn: 3 m/s + yaw 1.5'),
    (12, 3.0, 0.0, -1.5, 'hard turn other way'),
    (15, 2.0, 1.0, 0.0, 'diagonal 2 m/s + sideways 1'),
    (17, 0.0, 0.0, 0.0, 'stop'),
]
PUSHES = [
    (4, 0.0, 0.0, 0.0, 'standing still'),
    (12, 4.0, 0.0, 0.0, 'running 4 m/s'),
    (14, 0.0, 0.0, 0.0, 'stop'),
]

def random_sched(seed, duration, seg=2.0, vx=(1.5, 5.0), lane=False):
    """Random vx / vy / yaw every `seg` s inside the declared ranges. vy / yaw signs alternate against the
    running total so the robot wanders but stays roughly on its line. lane=True (4 m wide lane): turns last
    1 s and are followed by straight driving, during which the heading hold brings the robot back to the
    lane direction; sideways speed <= 0.6 m/s."""
    rng = np.random.default_rng(seed)
    out, head, lat, t, i = [], 0.0, 0.0, 0.0, 0
    while t < duration - 1e-9:
        turn = (i % 2 == 0) if lane else (rng.random() > 0.4)
        t1 = min(duration, t + (1.0 if lane and turn else seg))
        v = float(rng.uniform(*vx))
        vmax = 0.6 if lane else 1.0
        vy = 0.0 if rng.random() < 0.4 else -math.copysign(float(rng.uniform(0.3, vmax)), lat or rng.uniform(-1, 1))
        wz = -math.copysign(float(rng.uniform(0.5, 1.2)), head or rng.uniform(-1, 1)) if turn else 0.0
        if not lane:
            head += wz * (t1 - t)
        else:
            head = -wz or head
        lat += vy * (t1 - t)
        out.append((round(t1, 2), round(v, 1), round(vy, 1), round(wz, 1), 'random command'))
        t, i = t1, i + 1
    return out


# What the PS asks for: forward sprint, yaw at high speed, sideways movement. Yaw stays inside the export's
# own limit (|wz| <= 2.943 / vx: 0.65 rad/s at 4.5 m/s); turns are short S-weaves so the robot stays on the lane.
# Everything at the declared maximum: vx 5.5, vy 1.0; yaw at 5.5 m/s = the export's own limit 2.943 / 5.5 = 0.53.
MAX_FLAT = [
    (5, 5.5, 0.0, 0.0, 'Sprint  ·  5.5 m/s'),
    (7, 5.5, 0.0, 0.5, 'Turn left at 5.5 m/s'),
    (9, 5.5, 0.0, -0.5, 'Turn right at 5.5 m/s'),
    (11, 0.0, 1.0, 0.0, 'Sideways left  ·  1 m/s'),
    (13, 0.0, -1.0, 0.0, 'Sideways right  ·  1 m/s'),
]
MAX_LANE = [  # turns are 1 s each so the robot stays on the 4 m lane; lane keeping re-centres it in between
    (4, 5.5, 0.0, 0.0, 'Sprint  ·  5.5 m/s'),
    (5, 5.5, 0.0, 0.5, 'Turn left at 5.5 m/s'),
    (6.5, 5.5, 0.0, 0.0, 'Straight  ·  5.5 m/s'),
    (7.5, 5.5, 0.0, -0.5, 'Turn right at 5.5 m/s'),
    (9, 5.5, 0.0, 0.0, 'Straight  ·  5.5 m/s'),
    (10.5, 0.0, 1.0, 0.0, 'Sideways left  ·  1 m/s'),
    (12, 0.0, -1.0, 0.0, 'Sideways right  ·  1 m/s'),
]
ALWAYS = 'Always on: 10 kg payload at a random spot, random 250 N pushes.'


def random_payload(seed):
    """10 kg anywhere inside the PS envelope: COM offset +-7 cm in x / y, up to +14 cm in z."""
    r = np.random.default_rng(seed)
    return 10.0, (round(float(r.uniform(-0.07, 0.07)), 3), round(float(r.uniform(-0.07, 0.07)), 3),
                  round(float(r.uniform(0.07, 0.14)), 3))


def random_pushes(seed, duration):
    """250 N x 0.1 s from a random horizontal direction every 2-3.5 s."""
    r = np.random.default_rng(seed + 100)
    t, out = 1.5, []
    while t < duration - 0.5:
        out.append((round(t, 2), float(r.uniform(-math.pi, math.pi))))
        t += float(r.uniform(2.0, 3.5))
    return out


CLIPS = {
    '1_flat': dict(scene='flat', sched=MAX_FLAT, seed=11, title='Flat ground',
                   what=['Sprint at 5.5 m/s, turns at 5.5 m/s, sideways at 1 m/s.', ALWAYS]),
    '2_lane': dict(scene='dash_endless', lane=1.0, lane_seed=5, sched=MAX_LANE, seed=12, title='Practice lane',
                   what=['The same moves at full speed over dense obstacles up to 10 cm.', ALWAYS,
                         'A lane-keeping loop re-centres it between moves.']),
    '3_grip': dict(scene='dash_endless', lane=1.0, lane_seed=0, sched=MAX_LANE, seed=13, friction=0.4,
                   title='Practice lane  ·  low grip',
                   what=['Wheel-ground friction 0.4 instead of 0.8.', ALWAYS]),
}
for _c in CLIPS.values():
    _c['payload'] = random_payload(_c['seed'])
    _c['pushes'] = random_pushes(_c['seed'], _c['sched'][-1][0])


# --------------------------------------------------------------------------------------------- helpers
def cmd_at(sched, t):
    for s in sched:
        if t < s[0]:
            return s
    return sched[-1]


class Cam:
    def __init__(self, base, dist=3.0, elev=-17.0, offset=25.0, tau=1.2):
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = base
        self.cam.distance, self.cam.elevation = dist, elev
        self.base, self.offset, self.tau, self.yaw = base, offset, tau, None

    def update(self, d, dt):
        y = base_yaw(d, self.base)
        self.yaw = y if self.yaw is None else self.yaw + ((y - self.yaw + math.pi) % (2 * math.pi) - math.pi) * min(1, dt / self.tau)
        self.cam.azimuth = math.degrees(self.yaw) + self.offset
        return self.cam


def text(img, lines, x=14, y0=30, scale=0.62, dy=26, color=(255, 255, 255), band=True):
    if band and lines:
        w = max(cv2.getTextSize(s if isinstance(s, str) else s[0], cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for s in lines) + 28
        h = y0 - 12 + dy * len(lines)
        img[:h, :w] = (img[:h, :w] * 0.35).astype(np.uint8)
    for i, s in enumerate(lines):
        s, c = (s, color) if isinstance(s, str) else s
        cv2.putText(img, s, (x, y0 + dy * i), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)
    return img


from PIL import Image, ImageDraw, ImageFont

FD = '/usr/share/fonts/open-sans/'
F = {k: ImageFont.truetype(FD + f, z) for k, (f, z) in dict(
    title=('OpenSans-Bold.ttf', 60), sub=('OpenSans-Regular.ttf', 28), idx=('OpenSans-Semibold.ttf', 22),
    hk=('OpenSans-Semibold.ttf', 17), hm=('OpenSans-Bold.ttf', 30), hl=('OpenSans-Regular.ttf', 18),
    hn=('OpenSans-Semibold.ttf', 20), badge=('OpenSans-Bold.ttf', 18)).items()}
ACCENT = (255, 176, 59)


def compass(a):
    """Where the push comes FROM, in the robot's frame (a = direction the force points)."""
    d = math.degrees(a) % 360
    return ['from behind', 'from the right', 'from the front', 'from the left'][int(((d + 45) % 360) // 90)]


def hud(img, clip_title, seg, cmd, meas, surface=None, push=None, payload=False):
    """Rounded translucent panel, bottom left: clip name, current manoeuvre, command vs measured."""
    im = Image.fromarray(img)
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    x0, w, h = 28, 430, 168 + (24 if surface else 0) + (24 if payload else 0)
    y0 = H - 28 - h
    dr.rounded_rectangle([x0, y0, x0 + w, y0 + h], 16, fill=(14, 16, 22, 175))
    dr.rounded_rectangle([x0, y0 + 16, x0 + 5, y0 + 58], 2, fill=ACCENT + (255,))
    dr.text((x0 + 22, y0 + 12), clip_title.upper(), font=F['hk'], fill=(185, 190, 200, 255))
    dr.text((x0 + 22, y0 + 32), seg, font=F['hm'], fill=(255, 255, 255, 255))
    cols = [x0 + 140, x0 + 230, x0 + 320]
    yh = y0 + 82
    for cx, k in zip(cols, ('forward', 'sideways', 'turn')):
        dr.text((cx, yh), k, font=F['hl'], fill=(150, 156, 168, 255))
    for i, (lab, vals, col) in enumerate((('command', cmd, (200, 205, 215, 255)), ('measured', meas, (255, 255, 255, 255)))):
        yy = yh + 26 + 28 * i
        dr.text((x0 + 22, yy), lab, font=F['hl'], fill=(150, 156, 168, 255))
        for cx, v, u in zip(cols, vals, ('m/s', 'm/s', 'rad/s')):
            dr.text((cx, yy - 1), f'{v:+.1f}', font=F['hn'], fill=col)
    extra = [t for t in (payload, f'surface: {surface}' if surface else None) if t]
    for i, t in enumerate(extra):
        dr.text((x0 + 22, y0 + 160 + 24 * i), t, font=F['hl'], fill=(150, 156, 168, 255))
    if push:
        tw = dr.textlength(push, font=F['badge'])
        dr.rounded_rectangle([x0, y0 - 46, x0 + tw + 32, y0 - 10], 12, fill=(220, 50, 40, 235))
        dr.text((x0 + 16, y0 - 43), push, font=F['badge'], fill=(255, 255, 255, 255))
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
    return np.asarray(im)


def card(title, sub=None, seconds=3.0, idx=None, n=None):
    """Title card: dark gradient, accent rule, step counter, title, short description; fades in and out."""
    g = np.linspace(0, 1, H)[:, None, None]
    base = ((1 - g) * np.array([24, 27, 34]) + g * np.array([12, 13, 17])).astype(np.uint8)
    im = Image.fromarray(np.repeat(base, W, axis=1))
    dr = ImageDraw.Draw(im)
    x, y = 120, 250
    if idx is not None:
        dr.text((x, y - 58), f'{idx} / {n}', font=F['idx'], fill=ACCENT)
    dr.rectangle([x, y - 18, x + 64, y - 14], fill=ACCENT)
    dr.text((x, y), title, font=F['title'], fill=(255, 255, 255))
    for i, line in enumerate(sub or []):
        dr.text((x, y + 100 + 42 * i), line, font=F['sub'], fill=(190, 195, 205))
    img = np.asarray(im)
    nf, fade = int(seconds * FPS), int(0.4 * FPS)
    out = []
    for k in range(nf):
        a = min(1.0, k / fade, (nf - 1 - k) / fade)
        out.append((img * max(a, 0.0)).astype(np.uint8))
    return out


def _old_card(lines, sub=None, seconds=4.0, bg=(28, 30, 36)):
    img = np.full((H, W, 3), bg, np.uint8)
    y = 250 if sub is None else 220
    cv2.putText(img, lines, (80, y), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2, cv2.LINE_AA)
    for i, s in enumerate(sub or []):
        s, c = (s, (215, 215, 215)) if isinstance(s, str) else s
        cv2.putText(img, s, (80, y + 70 + 42 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, c, 1, cv2.LINE_AA)
    return [img] * int(seconds * FPS)


def writer(path):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                             '-crf', '21', '-preset', 'veryfast', str(path)], stdin=subprocess.PIPE)


RED, YEL, GRN = (255, 90, 80), (255, 210, 80), (130, 230, 130)


def err_color(e, ref):
    r = abs(e) / max(abs(ref), 0.5)
    return RED if r > 0.2 else (YEL if r > 0.1 else GRN)


LAT_ACC = 2.943  # deploy.yaml command_clamp.lat_acc_max: the export limits |wz| to LAT_ACC / |vx|


def payload_inplace(m, base, kg, pos):
    """Rigidly add a point-like 10 kg crate to the base body without recompiling (scenes with mocap lane
    bodies cannot be recompiled with a new child body: body ids would shift). Mass, COM and inertia
    (parallel axis, crate box inertia) are combined into the base body."""
    M, c0, I0 = float(m.body_mass[base]), m.body_ipos[base].copy(), m.body_inertia[base].copy()
    p = np.asarray(pos, float)
    c = (M * c0 + kg * p) / (M + kg)
    sx, sy, sz = 0.18, 0.14, 0.09
    box = kg / 12 * np.array([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy])
    def par(mass, r):
        d = r - c
        return mass * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    m.body_mass[base] = M + kg
    m.body_ipos[base] = c
    m.body_inertia[base] = I0 + par(M, c0) + box + par(kg, p)
    mujoco.mj_setConst(m, mujoco.MjData(m))


_FORCE_EMA = {}


def draw_contact_forces(scn, m, d, base, scale=0.005, alpha=0.25):
    """Blue arrow per wheel: its ground contact force (normal + friction), smoothed over a few frames so impact
    spikes do not flash; 100 N -> 0.5 m. Drawn just outside the wheel so the wheel does not hide it."""
    f6, per = np.zeros(6), {}
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        rb = b2 if m.body_rootid[b1] != m.body_rootid[base] else b1
        if m.body_rootid[b1] == m.body_rootid[b2] or m.body_rootid[rb] != m.body_rootid[base]:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fw = c.frame.reshape(3, 3).T @ f6[:3]
        if fw[2] < 0:
            fw = -fw
        f, p = per.get(rb, (np.zeros(3), c.pos.copy()))
        per[rb] = (f + fw, c.pos.copy())
    for rb in set(_FORCE_EMA) | set(per):
        f, p = per.get(rb, (np.zeros(3), _FORCE_EMA.get(rb, (None, None))[1]))
        old = _FORCE_EMA.get(rb, (np.zeros(3), p))[0]
        _FORCE_EMA[rb] = (old + alpha * (f - old), p)
    for rb, (f, p) in _FORCE_EMA.items():
        if p is None or np.linalg.norm(f) < 10 or scn.ngeom >= scn.maxgeom:
            continue
        p = d.xpos[rb] - np.array([0.0, 0.0, 0.086])  # follow the wheel: contact point under its hub
        side = p - d.xpos[base]
        side[2] = 0.0
        p0 = p + 0.09 * side / max(np.linalg.norm(side), 1e-6)
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.03, p0, p0 + scale * f)
        scn.geoms[scn.ngeom].rgba[:] = [0.1, 0.45, 1.0, 1.0]
        scn.ngeom += 1


def draw_crate(scn, d, base, pos):
    if scn.ngeom >= scn.maxgeom:
        return
    rot = d.xmat[base].reshape(3, 3)
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.09, 0.07, 0.045]),
                        d.xpos[base] + rot @ np.asarray(pos), rot.flatten(), np.array([1.0, 0.42, 0.05, 0.92], np.float32))
    scn.ngeom += 1


# --------------------------------------------------------------------------------------------- one clip
def run_clip(name):
    c = CLIPS[name]
    scene, friction = c['scene'], c.get('friction', 0.8)
    env = QuadrupedEnv(robot='dhav1w', scene=scene, sim_dt=0.0005, base_vel_command_type='forward',
                       ground_friction_coeff=friction)
    dr = GammaDR(c.get('gamma', 0.0), 7, friction)
    if 'payload' in c:
        dr.payload_kg, dr.payload_pos = c['payload'][0], c['payload'][1]
    crate = None
    if dr.payload_kg > 0:  # in place for every scene, so the crate is drawn the same way  # lane scene: in-place payload (see payload_inplace)
        crate, dr.payload_kg = (dr.payload_kg, dr.payload_pos), 0.0
    dr.add_payload(env, Path(gym_quadruped.__file__).parent / 'utils/mujoco/assets' / f'dhav1w-{scene}.xml')
    m, d = env.mjModel, env.mjData
    drv = Dhav1wPolicyDriver(env, POLICY, POLICY.with_name('deploy.yaml'), 'measured', dr)
    spawn(env, drv, friction)
    dr.apply_model(env)
    if crate is not None:
        payload_inplace(m, drv.base, *crate)
    if 'friction' in c:  # lane surfaces have their own (higher-priority) friction: cap them too
        robot_root = m.body_rootid[drv.base]
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != robot_root:
                m.geom_friction[g, 0] = min(float(m.geom_friction[g, 0]), friction)
    mujoco.mj_forward(m, d)
    lane = None
    if 'lane' in c:
        sys.path.insert(0, str(Path(gym_quadruped.__file__).parents[1] / 'examples'))
        import endless_lane
        lane = endless_lane.EndlessLane(m, d, seed=c.get('lane_seed', 5), verbose=False, density=c['lane'])
    hold = HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)
    pdt = float(drv.cfg['policy_dt'])
    sched = c['sched']
    duration = sched[-1][0]

    m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight), 50.0
    ren = mujoco.Renderer(m, height=H, width=W)
    vopt = mujoco.MjvOption()
    vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    m.vis.map.force = 0.004          # 250 N -> 1 m arrow
    m.vis.scale.forcewidth = 0.03
    m.vis.rgba.contactforce[:] = [0.2, 0.6, 1.0, 0.9]
    cam = Cam(drv.base)
    out = HERE / 'clips' / f'{name}.mp4'
    out.parent.mkdir(exist_ok=True)
    ff = writer(out)

    x0 = d.qpos[0:2].copy()
    fell, reason, push_until, push_dir = False, None, -1.0, 0
    pushes = list(c.get('pushes', []))
    rows, max_tilt, last, push_log = [], 0.0, None, []
    for k in range(int(round(duration / pdt))):
        t = k * pdt
        seg = cmd_at(sched, t)
        cmd = np.array(seg[1:4], np.float32)
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), base_yaw(d, drv.base)
        if lane is not None and abs(cmd[2]) < 1e-6:
            hold.target = float(np.clip(math.atan2(-y, 3.0), -0.35, 0.35))  # lane keeping: head back to y = 0
        policy_cmd = hold.apply(cmd, yaw)
        drv.policy_step(policy_cmd)
        if pushes and t >= pushes[0][0]:
            push_until, push_dir = d.time + 0.1, pushes.pop(0)[1]
            push_log.append(dict(t=round(t, 1), dir=compass(push_dir), y0=y, yaw0=yaw, cmd_vx=float(cmd[0])))
        for pl in push_log:
            if 'dy' not in pl and t >= pl['t'] + 1.5:
                pl['dy'] = round(y - pl.pop('y0'), 2)
                pl['dyaw_deg'] = round(math.degrees((yaw - pl.pop('yaw0') + math.pi) % (2 * math.pi) - math.pi), 1)
        term, info = False, {}
        for _ in range(drv.decimation):
            ctrl, _, _, _ = drv.torques()
            dr.step_events(m, d, drv.base)
            if d.time <= push_until:
                rot = d.xmat[drv.base].reshape(3, 3)
                d.xfrc_applied[drv.base, :3] = rot @ (250.0 * np.array([math.cos(push_dir), math.sin(push_dir), 0.0]))
            elif 'pushes' in c:
                d.xfrc_applied[drv.base, :3] = 0.0
            _, _, term, _, info = env.step(ctrl)
            if term and (info.get('invalid_contacts') or lane is None):
                break
            term = False
        if lane is not None:
            lane.update()
        rot = d.xmat[drv.base].reshape(3, 3)
        tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
        max_tilt = max(max_tilt, tilt)
        v = rot.T @ d.qvel[0:3]
        wz = float((rot.T @ d.cvel[drv.base][:3])[2])
        rows.append(dict(t=t, seg=seg[4], cmd=[float(a) for a in cmd], v=[float(v[0]), float(v[1]), wz], x=x, y=y,
                         tilt=tilt))

        ren.update_scene(d, camera=cam.update(d, pdt), scene_option=vopt)
        if crate is not None:
            draw_crate(ren.scene, d, drv.base, crate[1])
        if 'pushes' in c and d.time <= push_until + 0.3 and ren.scene.ngeom < ren.scene.maxgeom:
            rot = d.xmat[drv.base].reshape(3, 3)
            fdir = rot @ np.array([math.cos(push_dir), math.sin(push_dir), 0.0])
            tip = d.xpos[drv.base] + np.array([0, 0, 0.05])
            mujoco.mjv_connector(ren.scene.geoms[ren.scene.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.04,
                                 tip - 1.0 * fdir, tip)
            ren.scene.geoms[ren.scene.ngeom].rgba[:] = [1.0, 0.15, 0.1, 1.0]
            ren.scene.ngeom += 1
        img = ren.render().copy()
        surface = None
        if lane is not None:
            surface = next((tt['name'].split(' ', 1)[1] for tt in lane.tiles if tt['x0'] <= x < tt['x0'] + 25), 'start pad')
        push = f'PUSH  250 N  {compass(push_dir).upper()}' if 'pushes' in c and d.time <= push_until + 0.5 else None
        last = hud(img, c['title'], seg[4], cmd, (v[0], v[1], wz), surface, push,
                   'payload 10 kg at ({:+.0f}, {:+.0f}, {:+.0f}) cm'.format(*(100 * np.array(c['payload'][1]))))
        ff.stdin.write(last.tobytes())

        if tilt > FALL_TILT_DEG:
            fell, reason = True, f'tilt {tilt:.0f} deg at t = {t:.1f} s'
            break
        if term:
            fell, reason = True, 'body contact (' + ', '.join(sorted({s.split("_")[0] for s in info['invalid_contacts']})) + f') at t = {t:.1f} s'
            break
        if c.get('stop_x') and x - x0[0] >= c['stop_x']:
            break
    ff.stdin.close()
    ff.wait()

    # ---- findings: per segment (after 1 s settle) + overall ----
    segs, starts = [], [0.0] + [s[0] for s in sched[:-1]]
    for st, s in zip(starts, sched):
        settle = 3.0 if len(sched) == 1 else 0.7  # sprint from standstill: skip the acceleration
        r = [q for q in rows if st + settle <= q['t'] < s[0]]
        if not r:
            continue
        cm, me = np.mean([q['cmd'] for q in r], 0), np.mean([q['v'] for q in r], 0)
        segs.append(dict(segment=s[4], cmd=[round(float(a), 2) for a in cm], measured=[round(float(a), 2) for a in me],
                         max_tilt=round(max(q['tilt'] for q in r), 1)))
    res = dict(clip=name, title=c['title'], fell=fell, reason=reason, t=round(rows[-1]['t'] + pdt, 1),
               distance=round(float(d.qpos[0] - x0[0]), 1), max_tilt=round(max_tilt, 1), segments=segs,
               touched=len(lane.touch) if lane else None, policy=str(POLICY),
               pushes=[p for p in push_log if 'dy' in p], max_abs_y=round(max(abs(q['y']) for q in rows), 2))
    if lane is not None:
        r = [q for q in rows if q['t'] >= 2]
        res['mean_vx'] = round(float(np.mean([q['v'][0] for q in r])), 2)
        res['max_lateral_off_path'] = round(max(abs(q['y'] - lane.path_y(q['x'])) for q in rows), 2)
    (HERE / 'clips' / f'{name}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------------------------- reel
def findings(r):
    """Plain-language weaknesses from the measured numbers (the verdict card)."""
    out = []
    for s in r['segments']:
        names = ('vx', 'vy', 'wz')
        for i, (cm, me) in enumerate(zip(s['cmd'], s['measured'])):
            if i == 2 and abs(cm) >= 0.3 and abs(s['cmd'][0]) > 0.5:
                allowed = min(abs(cm), LAT_ACC / abs(s['cmd'][0]))
                if abs(me) < 0.9 * allowed:
                    out.append((f"{s['segment']}: yaw {me:+.2f} vs cmd {cm:+.2f}; governor allows {allowed:.2f} "
                                f"-> policy gives {100 * abs(me) / allowed:.0f} % of it", YEL))
                elif abs(me) < 0.9 * abs(cm):
                    out.append((f"{s['segment']}: yaw {me:+.2f} vs {cm:+.2f} (governor cap {allowed:.2f}, by design)", (200, 200, 200)))
                continue
            if abs(cm) >= 0.3 and abs(me - cm) / abs(cm) > 0.1:
                out.append((f"{s['segment']}: {names[i]} {me:+.2f} vs {cm:+.2f} ({100 * (me - cm) / cm:+.0f} %)", YEL))
            if abs(cm) < 0.05 and abs(me) > 0.15:
                out.append((f"{s['segment']}: unwanted {names[i]} {me:+.2f}", YEL))
        if s['max_tilt'] > 20:
            out.append((f"{s['segment']}: tilt up to {s['max_tilt']} deg", YEL))
    for p in r.get('pushes') or []:
        out.append((f"push {p['dir']} at t {p['t']} s ({'running ' + str(p['cmd_vx']) + ' m/s' if p['cmd_vx'] else 'standing'}): "
                    f"moved {p['dy']:+.2f} m sideways, heading {p['dyaw_deg']:+.1f} deg after 1.5 s",
                    YEL if abs(p['dy']) > 0.3 or abs(p['dyaw_deg']) > 10 else (200, 200, 200)))
    if r.get('touched'):
        out.append((f"touched {r['touched']} obstacles; up to {r['max_lateral_off_path']} m off the corridor line", YEL))
    return out


def reel():
    tmp = HERE / 'logs' / 'cards'
    tmp.mkdir(parents=True, exist_ok=True)

    def save(frames, path):
        ff = writer(path)
        for f in frames:
            ff.stdin.write(f.tobytes())
        ff.stdin.close(); ff.wait()
        return path

    parts, md = [], ['# Main-branch submission: videos\n']
    n = len(CLIPS)
    for i, (name, c) in enumerate(CLIPS.items(), 1):
        r = json.loads((HERE / 'clips' / f'{name}.json').read_text())
        src = HERE / 'clips' / f'{name}.mp4'
        dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(src)],
                                   capture_output=True, text=True).stdout)
        faded = tmp / f'{name}_faded.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-vf',
                        f'fade=t=in:st=0:d=0.3,fade=t=out:st={dur - 0.4:.2f}:d=0.4', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '19', '-preset', 'veryfast', '-r', str(FPS), str(faded)], check=True)
        parts += [save(card(c['title'], c['what'], 3.2, i, n), tmp / f'{name}_card.mp4'), faded]
        md += [f"## {i}. {c['title']}", f"{' '.join(c['what'])} `clips/{name}.mp4`: {'FELL (' + r['reason'] + ')' if r['fell'] else 'no fall'}, "
               f"max tilt {r['max_tilt']} deg\n", '| manoeuvre | command vx vy wz | measured vx vy wz |', '|---|---|---|']
        md += [f"| {s['segment']} | {s['cmd']} | {s['measured']} |" for s in r['segments']] + ['']
    lst = tmp / 'list.txt'
    lst.write_text(''.join(f"file '{p}'\n" for p in parts))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy',
                    str(HERE / 'reel.mp4')], check=True)
    (HERE / 'INDEX.md').write_text('\n'.join(md))


if __name__ == '__main__':
    if sys.argv[1] == 'clip':
        run_clip(sys.argv[2])
    elif sys.argv[1] == 'reel':
        reel()
    else:
        print('\n'.join(CLIPS))
