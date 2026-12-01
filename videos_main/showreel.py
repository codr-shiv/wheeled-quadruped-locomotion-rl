"""Capability showreel of the main-branch submission (official XTerra leg curve, gym-quadruped / MuJoCo).

The policy loop is gym-quadruped examples/dhav1w_policy.py (same driver, actuator law, heading hold, fall
rule). Added here: command schedules at the declared limits, an always-on 10 kg payload at a random offset,
random 250 N pushes (side of the body, side of a wheel, down on the front), a lane-keeping loop on the
4 m practice lane, a live panel and title cards.

    python showreel.py clip <name>     # clips/<name>.mp4 + .json
    python showreel.py reel            # cards + clips -> showreel.mp4, SHOWREEL.md
    python showreel.py list
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gym_quadruped
from gym_quadruped.quadruped_env import QuadrupedEnv
from dhav1w_policy import FALL_TILT_DEG, Dhav1wPolicyDriver, GammaDR, HeadingHold, base_yaw, spawn

HERE = Path(__file__).resolve().parent
POLICY = Path.home() / 'Desktop/code/xterra/xterra_high_speed_challenge/submission/final.pt'
W, H, FPS = 1280, 720, 50
PUSH_N, PUSH_S = 250.0, 0.1   # PS push: 250 N for 0.1 s (body and front of the hull)
WHEEL_PUSH_N = 100.0          # a knock on one wheel; training never pushed the wheels
PAYLOAD_KG = 10.0              # PS payload
LAT_ACC = 2.943  # deploy.yaml command_clamp.lat_acc_max: the export caps |yaw rate| at 2.943 / forward speed

# ------------------------------------------------------------------------------------------- the clips
# (t_end s, vx, vy, wz, label). Forward commands at the declared max 5.5 m/s; at 5.5 m/s the export allows
# |yaw| <= 2.943 / 5.5 = 0.53 rad/s.
DASH = [(30, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s')]
TURNS = [
    (3, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s'),
    (6, 5.5, 0.0, 0.5, 'Turn left at 5.5 m/s'),
    (9, 5.5, 0.0, -0.5, 'Turn right at 5.5 m/s'),
    (11, 3.0, 0.0, 0.0, 'Slow to 3 m/s'),
    (14, 3.0, 0.0, 0.98, 'Turn left at 3 m/s'),
    (17, 3.0, 0.0, -0.98, 'Turn right at 3 m/s'),
]
OMNI = [
    (3, 0.0, 1.0, 0.0, 'Sideways left, 1 m/s'),
    (6, 0.0, -1.0, 0.0, 'Sideways right, 1 m/s'),
    (9, 0.0, 0.0, 1.5, 'Spin left, 1.5 rad/s'),
    (12, 0.0, 0.0, -1.5, 'Spin right, 1.5 rad/s'),
    (15, 3.0, 1.0, 0.0, 'Diagonal, 3 m/s forward + 1 m/s left'),
    (18, -1.5, 0.0, 0.0, 'Reverse, 1.5 m/s'),
    (20, 0.0, 0.0, 0.0, 'Stop and hold'),
]
OBST = [(18, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s')]
OBST_MOVES = [
    (4, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s'),
    (5, 5.5, 0.0, 0.5, 'Turn left at 5.5 m/s'),
    (6.5, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s'),
    (7.5, 5.5, 0.0, -0.5, 'Turn right at 5.5 m/s'),
    (10, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s'),
    (12, 0.0, 1.0, 0.0, 'Sideways left, 1 m/s'),
    (14, 0.0, -1.0, 0.0, 'Sideways right, 1 m/s'),
    (16, 0.0, 0.0, 1.5, 'Spin left, 1.5 rad/s'),
    (18, 0.0, 0.0, -1.5, 'Spin right, 1.5 rad/s'),
    (21, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s'),
]
RAMP = [(16, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s')]

ALWAYS = ['All clips: 10 kg payload at a random offset, pushes up to 250 N,',
          'robot parameters randomised within best_s2 training ranges.']
STANCE = [(15, 0.0, 0.0, 0.0, 'Standing still, zero command')]
SURFACES = [(70, 5.5, 0.0, 0.0, 'Full speed, 5.5 m/s')]
CLIPS = {
    '1_dash': dict(scene='mjflat', sched=DASH, seed=41, stop_x=100.0, dash=True, title='100 m dash',
                   what=['The scored event: top speed held over 100 m', 'from a standing start, command 5.5 m/s.']),
    '2_turns': dict(scene='mjflat', sched=TURNS, seed=42, title='Turning at speed',
                    what=['Turns at 5.5 m/s and 3 m/s, each at the highest', 'yaw rate the controller allows at that speed.']),
    '3_omni': dict(scene='mjflat', sched=OMNI, seed=43, title='Omnidirectional control',
                   what=['Sideways +/-1 m/s, spin +/-1.5 rad/s, forward and', 'sideways together, reverse, and holding still.']),
    '4_stance': dict(scene='mjflat', sched=STANCE, seed=47, title='Standing still under pushes',
                     what=['Zero command: pushed down on the front of the hull,', 'sideways on the body and on a wheel.']),
    '5_surfaces': dict(scene='dash_endless', lane_seed=1, sched=SURFACES, seed=44, stop_x=175.0, title='Every surface, full speed',
                       what=['All 175 m of the practice lane: soil, mud, marble, sand,', 'grass, road, a 10 cm ramp and drop, obstacles up to 10 cm.',
                             'No steering around obstacles: it drives straight through.']),
    '6_obstacle_moves': dict(scene='dash_endless', lane_seed=0, sched=OBST_MOVES, seed=45, title='Manoeuvres among obstacles',
                             what=['Turns at full speed, sideways moves and spins', 'on the dense obstacle field.']),
}


def random_payload(seed):
    """10 kg anywhere in the PS envelope: COM offset within +-7 cm in x and y, +7 to +14 cm above the base."""
    r = np.random.default_rng(seed)
    return PAYLOAD_KG, np.array([r.uniform(-0.07, 0.07), r.uniform(-0.07, 0.07), r.uniform(0.07, 0.14)])


def random_robot(seed):
    """Robot randomisation drawn from best_s2's training ranges (s2_v1 params/env.yaml): kp, kd +-25 %,
    torque limit +-15 %, link mass +-8 %, joint damping +-15 %, encoder bias +-0.015 rad, observation noise
    x1-1.5, actuation delay 1-4 steps of 5 ms. Surface friction stays nominal."""
    r = np.random.default_rng(seed + 500)
    return dict(kp_s=r.uniform(0.75, 1.25), kd_s=r.uniform(0.75, 1.25), eff_s=r.uniform(0.85, 1.15),
                mass_s=r.uniform(0.92, 1.08), damp_s=r.uniform(0.85, 1.15), enc_bias_max=0.015,
                noise=r.uniform(1.0, 1.5), delay=int(r.integers(1, 5)) * 10)  # 10 physics steps of 0.5 ms = 5 ms


WHEELS = ('FL', 'FR', 'RL', 'RR')
WHEEL_NAME = dict(FL='front-left', FR='front-right', RL='rear-left', RR='rear-right')


def random_pushes(seed, duration):
    """250 N x 0.1 s every 3.5-5.5 s, cycling: down on the front of the hull, sideways on the body,
    sideways on one wheel. Side and wheel are random."""
    r = np.random.default_rng(seed + 1000)
    t, out = 2.0, []
    while t < duration - 1.0:
        out.append(dict(t=round(t, 2), kind=['top', 'body', 'wheel'][len(out) % 3], side=float(r.choice([-1.0, 1.0])),
                        wheel=WHEELS[int(r.integers(4))]))
        t += float(r.uniform(3.5, 5.5))
    return out


def push_label(p):
    s = 'from the left' if p['side'] < 0 else 'from the right'
    if p['kind'] == 'body':
        return f'{PUSH_N:.0f} N, side of the body, {s}'
    if p['kind'] == 'wheel':
        return f"{WHEEL_PUSH_N:.0f} N, {WHEEL_NAME[p['wheel']]} wheel, {s}"
    return f'{PUSH_N:.0f} N, down on the front of the hull'


# ------------------------------------------------------------------------------------------- physics helpers
def lane_surface(lane, x):
    """Surface under the robot on the endless lane (tile names; tile F is split as endless_lane.py lays it out)."""
    t = next((tt for tt in lane.tiles if tt['x0'] <= x < tt['x0'] + 25), None)
    if t is None:
        return 'start area (grass)'
    name, lx = t['name'].split(' ', 1)[1], x - t['x0']
    if t['name'].startswith('F'):
        return 'soil' if lx < 6 else 'mud' if lx < 12 else 'marble (ice)' if lx < 19 else 'marble left / grass right'
    if t['name'].startswith('G'):
        return 'concrete ramp, 10 cm drop' if lx < 6.5 else 'concrete'
    return name


def payload_inplace(m, base, kg, pos):
    """Rigidly add the 10 kg crate to the base body (mass, COM, parallel-axis inertia). Done in place because
    the lane scene's moving obstacle bodies do not allow recompiling with a new child body."""
    M, c0, I0 = float(m.body_mass[base]), m.body_ipos[base].copy(), m.body_inertia[base].copy()
    c = (M * c0 + kg * pos) / (M + kg)
    sx, sy, sz = 0.18, 0.14, 0.09
    box = kg / 12 * np.array([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy])

    def par(mass, r):
        d = r - c
        return mass * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    m.body_mass[base], m.body_ipos[base] = M + kg, c
    m.body_inertia[base] = I0 + par(M, c0) + box + par(kg, pos)
    mujoco.mj_setConst(m, mujoco.MjData(m))


def push_geometry(m, d, base, p):
    """(body id, world point, world unit force direction) for a push."""
    rot = d.xmat[base].reshape(3, 3)
    if p['kind'] == 'body':
        return base, d.xpos[base].copy(), rot @ np.array([0.0, -p['side'], 0.0])
    if p['kind'] == 'wheel':
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{p['wheel']}_wheel")
        return b, d.xpos[b].copy(), rot @ np.array([0.0, -p['side'], 0.0])
    return base, d.xpos[base] + rot @ np.array([0.16, 0.0, 0.057]), np.array([0.0, 0.0, -1.0])


class Cam:
    def __init__(self, base, dist=3.1, elev=-16.0, offset=28.0, tau=1.2):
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


def add_geom(scn, kind, size, pos, mat, rgba):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, np.asarray(size, float), np.asarray(pos, float),
                            np.asarray(mat, float).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def add_arrow(scn, a, b, rgba, width=0.035):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, width, a, b)
        scn.geoms[scn.ngeom].rgba[:] = rgba
        scn.ngeom += 1


# ------------------------------------------------------------------------------------------- graphics
FD = '/usr/share/fonts/open-sans/'
F = {k: ImageFont.truetype(FD + f, z) for k, (f, z) in dict(
    title=('OpenSans-Bold.ttf', 58), sub=('OpenSans-Regular.ttf', 27), idx=('OpenSans-Semibold.ttf', 22),
    foot=('OpenSans-Regular.ttf', 21), hk=('OpenSans-Semibold.ttf', 16), hm=('OpenSans-Bold.ttf', 27),
    hl=('OpenSans-Regular.ttf', 17), hn=('OpenSans-Semibold.ttf', 19), badge=('OpenSans-Semibold.ttf', 18),
    big=('OpenSans-Bold.ttf', 44), bigs=('OpenSans-Regular.ttf', 24)).items()}
ACCENT = (255, 176, 59)
GREY = (150, 156, 168, 255)


def hud(img, title, seg, cmd, meas, info, push=None):
    im = Image.fromarray(img).convert('RGBA')
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    x0, w = 28, 470
    h = 150 + 23 * len(info)
    y0 = H - 28 - h
    dr.rounded_rectangle([x0, y0, x0 + w, y0 + h], 16, fill=(14, 16, 22, 180))
    dr.rounded_rectangle([x0, y0 + 16, x0 + 5, y0 + 56], 2, fill=ACCENT + (255,))
    dr.text((x0 + 22, y0 + 11), title.upper(), font=F['hk'], fill=(185, 190, 200, 255))
    dr.text((x0 + 22, y0 + 30), seg, font=F['hm'], fill=(255, 255, 255, 255))
    cols = [x0 + 130, x0 + 240, x0 + 350]
    yh = y0 + 72
    for cx, k in zip(cols, ('forward m/s', 'sideways m/s', 'turn rad/s')):
        dr.text((cx, yh), k, font=F['hl'], fill=GREY)
    for i, (lab, vals, col) in enumerate((('command', cmd, (200, 205, 215, 255)), ('robot', meas, (255, 255, 255, 255)))):
        yy = yh + 24 + 25 * i
        dr.text((x0 + 22, yy), lab, font=F['hl'], fill=GREY)
        for cx, v in zip(cols, vals):
            dr.text((cx, yy - 1), f'{v:+.2f}', font=F['hn'], fill=col)
    for i, t in enumerate(info):
        dr.text((x0 + 22, y0 + 146 + 23 * i), t, font=F['hl'], fill=GREY)
    if push:
        tw = dr.textlength(push, font=F['badge'])
        dr.rounded_rectangle([x0, y0 - 46, x0 + tw + 32, y0 - 10], 12, fill=(215, 48, 38, 240))
        dr.text((x0 + 16, y0 - 43), push, font=F['badge'], fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(im, ov).convert('RGB'))


def banner(img, big, small):
    im = Image.fromarray(img).convert('RGBA')
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    bw = max(dr.textlength(big, font=F['big']), dr.textlength(small, font=F['bigs'])) + 80
    x, y = (W - bw) / 2, 70
    dr.rounded_rectangle([x, y, x + bw, y + 120], 20, fill=(14, 16, 22, 205))
    dr.text((x + 40, y + 14), big, font=F['big'], fill=(255, 255, 255, 255))
    dr.text((x + 40, y + 76), small, font=F['bigs'], fill=(200, 205, 215, 255))
    return np.asarray(Image.alpha_composite(im, ov).convert('RGB'))


def card(title, sub, foot, idx, n, seconds=3.6):
    g = np.linspace(0, 1, H)[:, None, None]
    base = ((1 - g) * np.array([24, 27, 34]) + g * np.array([11, 12, 16])).astype(np.uint8)
    im = Image.fromarray(np.repeat(base, W, axis=1))
    dr = ImageDraw.Draw(im)
    x, y = 120, 240
    dr.text((x, y - 58), f'{idx} / {n}', font=F['idx'], fill=ACCENT)
    dr.rectangle([x, y - 18, x + 64, y - 14], fill=ACCENT)
    dr.text((x, y), title, font=F['title'], fill=(255, 255, 255))
    for i, line in enumerate(sub):
        dr.text((x, y + 98 + 40 * i), line, font=F['sub'], fill=(195, 200, 210))
    dr.text((x, H - 90), foot, font=F['foot'], fill=(130, 136, 148))
    img = np.asarray(im)
    nf, fade = int(seconds * FPS), int(0.4 * FPS)
    return [(img * max(0.0, min(1.0, k / fade, (nf - 1 - k) / fade))).astype(np.uint8) for k in range(nf)]


class MjView:
    """Plain MuJoCo offscreen rendering (mjv_updateScene + mjr_render) with MuJoCo's own text overlay
    (mjr_overlay / mjr_text, the fonts and layout of the MuJoCo viewer). Pushes are applied through
    d.xfrc_applied, so MuJoCo draws its standard perturbation-force arrow (mjVIS_PERTFORCE)."""

    def __init__(self, m, fontscale=mujoco.mjtFontScale.mjFONTSCALE_150):
        m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
        self.m = m
        self.gl = mujoco.GLContext(W, H)
        self.gl.make_current()
        self.scn = mujoco.MjvScene(m, maxgeom=20000)
        self.con = mujoco.MjrContext(m, fontscale)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False  # drawn at the real application point instead
        self.rect = mujoco.MjrRect(0, 0, W, H)
        self.rgb = np.zeros((H, W, 3), np.uint8)

    def frame(self, d, cam, extra=None, overlays=()):
        mujoco.mjv_updateScene(self.m, d, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        if extra:
            extra(self.scn)
        mujoco.mjr_render(self.rect, self.scn, self.con)
        for font, grid, a, b in overlays:
            mujoco.mjr_overlay(font, grid, self.rect, a, b, self.con)
        mujoco.mjr_readPixels(self.rgb, None, self.rect, self.con)
        return np.flipud(self.rgb).copy()

    def card(self, title, lines, foot, idx, n, seconds=3.2):
        """Black title card in MuJoCo's fonts; fades in and out."""
        mujoco.mjr_rectangle(self.rect, 0.06, 0.07, 0.09, 1.0)
        mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, f'{idx} / {n}', self.con, 0.08, 0.74, 0.95, 0.70, 0.25)
        mujoco.mjr_text(mujoco.mjtFont.mjFONT_BIG, title, self.con, 0.08, 0.60, 1, 1, 1)
        for i, line in enumerate(lines):
            mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, line, self.con, 0.08, 0.48 - 0.07 * i, 0.82, 0.84, 0.88)
        for j, fl in enumerate(foot):
            mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, fl, self.con, 0.08, 0.14 - 0.06 * j, 0.55, 0.57, 0.62)
        mujoco.mjr_readPixels(self.rgb, None, self.rect, self.con)
        img = np.flipud(self.rgb).copy()
        nf, fade = int(seconds * FPS), int(0.4 * FPS)
        return [(img * max(0.0, min(1.0, k / fade, (nf - 1 - k) / fade))).astype(np.uint8) for k in range(nf)]


def writer(path):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                             '-crf', '19', '-preset', 'medium', str(path)], stdin=subprocess.PIPE)


def cmd_at(sched, t):
    return next((s for s in sched if t < s[0]), sched[-1])


# ------------------------------------------------------------------------------------------- one clip
def run_clip(name):
    c = CLIPS[name]
    scene, friction = c['scene'], c.get('friction', 0.8)
    env = QuadrupedEnv(robot='dhav1w', scene=scene, sim_dt=0.0005, base_vel_command_type='forward',
                       ground_friction_coeff=friction)
    dr = GammaDR(0.0, c['seed'], friction)
    rr = random_robot(c['seed'])
    for k_, v_ in rr.items():
        setattr(dr, k_, v_)
    delay_steps, dr.delay = min(int(rr['delay']), 39), 0  # applied below (the driver's own buffer stops at 8 ms)
    m, d = env.mjModel, env.mjData
    drv = Dhav1wPolicyDriver(env, POLICY, POLICY.with_name('deploy.yaml'), 'measured', dr)
    spawn(env, drv, friction)
    dr.apply_model(env)
    kg, ppos = random_payload(c['seed'])
    payload_inplace(m, drv.base, kg, ppos)
    if 'friction' in c:  # lane surfaces carry their own higher-priority friction: cap them too
        root = m.body_rootid[drv.base]
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != root:
                m.geom_friction[g, 0] = min(float(m.geom_friction[g, 0]), friction)
    mujoco.mj_forward(m, d)
    lane = None
    if scene == 'dash_endless':
        import endless_lane
        lane = endless_lane.EndlessLane(m, d, seed=c['lane_seed'], verbose=False, density=1.0)
    hold = HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)
    pdt = float(drv.cfg['policy_dt'])
    sched = c['sched']
    pushes = random_pushes(c['seed'], sched[-1][0])

    m.vis.global_.fovy = 48.0
    m.vis.map.force = 0.02  # perturbation arrow length per (N / mean body mass)
    view = MjView(m)
    cam = Cam(drv.base)
    out = HERE / 'clips' / f'{name}.mp4'
    out.parent.mkdir(exist_ok=True)
    ff = writer(out)

    x0 = d.qpos[0:2].copy()
    fell, reason, active, shown = False, None, None, None
    rows, frame, t_cross = [], None, None
    pinfo = f'payload {kg:g} kg, offset' + '  {:+.0f} / {:+.0f} / {:+.0f} cm (x / y / z)'.format(*(100 * ppos))
    for k in range(int(round(sched[-1][0] / pdt))):
        t = k * pdt
        seg = cmd_at(sched, t)
        cmd = np.array(seg[1:4], np.float32)
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), base_yaw(d, drv.base)
        if lane is not None and abs(cmd[2]) < 1e-6:
            hold.target = float(np.clip(math.atan2(-y, 8.0), -0.12, 0.12))  # straight on, gentle drift back to the centre
        prev_tgt = drv.targets.copy()
        drv.policy_step(hold.apply(cmd, yaw))
        new_tgt, drv.targets = drv.targets.copy(), prev_tgt  # actuation delay: new targets act after delay_steps
        if pushes and t >= pushes[0]['t']:
            active = dict(pushes.pop(0), until=d.time + PUSH_S)
            shown = dict(active, show_until=d.time + 0.8)
        term, info = False, {}
        for i_ in range(drv.decimation):
            if i_ == delay_steps:
                drv.targets = new_tgt
            ctrl, _, _, _ = drv.torques()
            d.xfrc_applied[:] = 0.0
            if active is not None and d.time <= active['until']:
                b, pt, u = push_geometry(m, d, drv.base, active)
                f = (WHEEL_PUSH_N if active['kind'] == 'wheel' else PUSH_N) * u
                d.xfrc_applied[b, :3] = f
                d.xfrc_applied[b, 3:] = np.cross(pt - d.xipos[b], f)  # force acts at pt, not at the COM
            _, _, term, _, info = env.step(ctrl)
            if term and (info.get('invalid_contacts') or lane is None):
                break
            term = False
        if lane is not None:
            lane.update()
        rot = d.xmat[drv.base].reshape(3, 3)
        tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
        v = rot.T @ d.qvel[0:3]
        wz = float((rot.T @ d.cvel[drv.base][:3])[2])
        dist = float(d.qpos[0] - x0[0])
        rows.append(dict(t=t, seg=seg[4], cmd=[float(a) for a in cmd], v=[float(v[0]), float(v[1]), wz], tilt=tilt, y=y))

        crate_pos = d.xpos[drv.base] + rot @ ppos

        show_push = active is not None and d.time <= active['until'] + 0.6
        arrow = push_geometry(m, d, drv.base, active) if show_push else None

        def extra(scn, crate_pos=crate_pos, rot=rot, arrow=arrow):
            add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.09, 0.07, 0.045], crate_pos, rot, [0.85, 0.55, 0.25, 1.0])
            if arrow is not None:  # red arrow ending where the force acts, pointing along the force
                _, pt, u = arrow
                add_arrow(scn, pt - 0.75 * u, pt - 0.02 * u, [1.0, 0.1, 0.05, 1.0], width=0.05)
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], pt, np.eye(3), [1.0, 0.1, 0.05, 1.0])
            if lane is not None:
                lane._labels_at = None
                lane.draw_labels(SimpleNamespace(user_scn=scn))
        pushing = active is not None and d.time <= active['until'] + 0.6
        keys = ['Time', 'Command', 'Velocity', 'Payload']
        vals = [f'{t + pdt:.2f} s',
                f'vx {cmd[0]:+.2f}   vy {cmd[1]:+.2f}   wz {cmd[2]:+.2f}',
                f'vx {v[0]:+.2f}   vy {v[1]:+.2f}   wz {wz:+.2f}',
                f'{kg:g} kg at ({ppos[0]*100:+.0f}, {ppos[1]*100:+.0f}, {ppos[2]*100:+.0f}) cm']
        keys.append('Robot DR')
        vals.append(f"kp x{rr['kp_s']:.2f}  kd x{rr['kd_s']:.2f}  torque x{rr['eff_s']:.2f}  mass x{rr['mass_s']:.2f}  "
                    f"delay {rr['delay'] // 2} ms")
        if lane is not None:
            keys.append('Surface')
            vals.append(lane_surface(lane, x))
        if c.get('dash'):
            keys.append('Distance')
            vals.append(f'{min(dist, 100):.1f} m')
        if pushing:
            keys.append('Push')
            vals.append(push_label(active))
        ov = [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, c['title'], seg[4]),
              (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, '\n'.join(keys), '\n'.join(vals))]
        frame = view.frame(d, cam.update(d, pdt), extra, ov)
        last_state = (d, extra, ov)
        ff.stdin.write(frame.tobytes())

        if tilt > FALL_TILT_DEG or term:
            fell, reason = True, f'tilt {tilt:.0f} deg' if tilt > FALL_TILT_DEG else 'body contact'
            break
        if c.get('stop_x') and dist >= c['stop_x']:
            t_cross = t + pdt
            break
    if c.get('dash') and t_cross:
        dd, extra, ov = last_state
        ov = [o for o in ov if o[1] != mujoco.mjtGridPos.mjGRID_TOPLEFT] + [
            (mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, '100 m', f'{t_cross:.2f} s\n{100 / t_cross:.2f} m/s avg')]
        end = view.frame(dd, cam.cam, extra, ov)
        for _ in range(int(2.5 * FPS)):
            ff.stdin.write(end.tobytes())
    ff.stdin.close()
    ff.wait()

    starts = [0.0] + [s[0] for s in sched[:-1]]
    segs = []
    for st, s in zip(starts, sched):
        r = [q for q in rows if st + 0.7 <= q['t'] < s[0]]
        if r:
            segs.append(dict(segment=s[4], cmd=[round(float(a), 2) for a in np.mean([q['cmd'] for q in r], 0)],
                             robot=[round(float(a), 2) for a in np.mean([q['v'] for q in r], 0)],
                             max_tilt=round(max(q['tilt'] for q in r), 1)))
    res = dict(clip=name, fell=fell, reason=reason, seconds=round(rows[-1]['t'] + pdt, 2),
               distance=round(float(d.qpos[0] - x0[0]), 1), max_tilt=round(max(q['tilt'] for q in rows), 1),
               max_abs_y=round(max(abs(q['y']) for q in rows), 2), payload_cm=[round(100 * float(a), 1) for a in ppos],
               t_100m=t_cross if c.get('dash') else None, segments=segs)
    (HERE / 'clips' / f'{name}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------- reel
def reel():
    tmp = HERE / 'logs' / 'showreel'
    tmp.mkdir(parents=True, exist_ok=True)
    parts, md = [], ['# Showreel: main-branch submission (official XTerra leg curve)\n',
                     ' '.join(ALWAYS) + ' Pushes: 250 N down on the front of the hull or sideways on the body, 100 N on a wheel.\n']
    n = len(CLIPS)
    cardview = MjView(mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>'), mujoco.mjtFontScale.mjFONTSCALE_250)
    for i, (name, c) in enumerate(CLIPS.items(), 1):
        r = json.loads((HERE / 'clips' / f'{name}.json').read_text())
        cp = tmp / f'{name}_card.mp4'
        ff = writer(cp)
        for f in cardview.card(c['title'], c['what'], ALWAYS, i, n):
            ff.stdin.write(f.tobytes())
        ff.stdin.close(); ff.wait()
        src = HERE / 'clips' / f'{name}.mp4'
        dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                                    str(src)], capture_output=True, text=True).stdout)
        faded = tmp / f'{name}_faded.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-vf',
                        f'fade=t=in:st=0:d=0.3,fade=t=out:st={dur - 0.4:.2f}:d=0.4', '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'medium', '-r', str(FPS), str(faded)], check=True)
        parts += [cp, faded]
        md += [f'## {i}. {c["title"]}', ' '.join(c['what']), '',
               f"Result: {'FELL (' + r['reason'] + ')' if r['fell'] else 'no fall'}, {r['distance']} m in {r['seconds']} s, "
               f"max tilt {r['max_tilt']} deg, payload offset {r['payload_cm']} cm"
               + (f", **100 m in {r['t_100m']:.2f} s**" if r.get('t_100m') else '') + '\n',
               '| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |', '|---|---|---|---|']
        md += [f"| {s['segment']} | {s['cmd']} | {s['robot']} | {s['max_tilt']} |" for s in r['segments']] + ['']
    (tmp / 'list.txt').write_text(''.join(f"file '{p}'\n" for p in parts))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(tmp / 'list.txt'),
                    '-c', 'copy', str(HERE / 'showreel.mp4')], check=True)
    (HERE / 'SHOWREEL.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    {'clip': lambda: run_clip(sys.argv[2]), 'reel': reel, 'list': lambda: print('\n'.join(CLIPS))}[sys.argv[1]]()
