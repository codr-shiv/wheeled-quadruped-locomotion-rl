"""dev: record an mjlab (training simulator) rollout of one robot to mp4, with a caption.

Same play-mode env as scripts/mjlab/eval_drift.py (pushes off, straight command lanes),
launch from standing to ``--speed`` through the trained command ramp, flat or play terrain.
Env 0 is rendered on the CPU MuJoCo model from the GPU state every 0.04 s of sim time
(real-time at 25 fps). Caption: command vs actual body-forward speed, best 1 s average,
sideways drift, fall.

  python scripts/dev/mjlab_record.py <task> <checkpoint.pt> --speed 7 --seconds 20 --flat --out videos/x.mp4
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "mjlab"))
sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_drift import build_eval_env  # noqa: E402
from sim2sim_mujoco_dhav1w import _draw_caption  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("checkpoint")
ap.add_argument("--speed", type=float, default=7.0)
ap.add_argument("--seconds", type=float, default=20.0)
ap.add_argument("--flat", action="store_true")
ap.add_argument("--payload-kg", type=float, default=0.0)
ap.add_argument("--num-envs", type=int, default=4)
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=960); ap.add_argument("--height", type=int, default=540)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--heading-hold", type=float, nargs=2, default=None, metavar=("KP", "KI"),
                help="the final.pt heading-hold wrapper's loop (export_final.py --heading-hold): "
                     "heading = integral of the body gyro yaw rate, yaw cmd = clip(-KP*h + KI*int(-h dt), +-1)")
a = ap.parse_args()

steps = int(a.seconds / 0.01) + 10
env, runner = build_eval_env(a.task, a.num_envs, steps, a.flat, a.device, a.payload_kg or None)
runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
policy = runner.get_inference_policy(device=a.device)
uw = env.unwrapped
dt = uw.step_dt
robot = uw.scene["robot"]
cmd = uw.command_manager.get_term("twist")
c = cmd.cfg
c.ranges.lin_vel_x = (a.speed, a.speed); c.ranges.lin_vel_y = (0.0, 0.0); c.ranges.ang_vel_z = (0.0, 0.0)
uw.reset()
cmd.is_standing_env[:] = False
ramped = hasattr(cmd, "target_b")
if ramped:
    cmd.target_b[:] = torch.tensor([a.speed, 0.0, 0.0], device=uw.device)
    cmd.yaw_hold[:] = 0.0

m = uw.sim.mj_model
m.vis.global_.offwidth, m.vis.global_.offheight = max(a.width, 640), max(a.height, 480)
d = mujoco.MjData(m)
rend = mujoco.Renderer(m, width=a.width, height=a.height)
base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/base")
if base_id < 0:
    base_id = [i for i in range(m.nbody) if m.body(i).name.endswith("base")][0]
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = base_id
cam.distance, cam.elevation, cam.azimuth = 3.0, -18.0, 155.0

frames, every = [], max(1, int(round(0.04 / dt)))
p0 = robot.data.root_link_pos_w[0, :2].clone()
h0 = float(robot.data.heading_w[0])  # spawn yaw is random: measure along/across THIS heading
fwd0 = torch.tensor([np.cos(h0), np.sin(h0)], device=uw.device)
vx_hist, fell_t, best = [], None, 0.0
obs = env.get_observations()
hh_h = torch.zeros(uw.num_envs, device=uw.device); hh_i = torch.zeros_like(hh_h); hh_u = 0.0
for t in range(steps):
    if not ramped:
        cmd.vel_command_b[:] = torch.tensor([a.speed, 0.0, 0.0], device=uw.device)
    if a.heading_hold is not None:
        kp, ki = a.heading_hold
        wz = robot.data.root_link_ang_vel_b[:, 2]          # what the IMU gyro reads
        moving = (cmd.vel_command_b if hasattr(cmd, "vel_command_b") else cmd.command)[:, 0].abs() >= 0.1
        hh_h = torch.where(moving, hh_h + wz * dt, torch.zeros_like(hh_h))
        hh_i = torch.where(moving, (hh_i - hh_h * dt).clamp(-1.0 / ki, 1.0 / ki), torch.zeros_like(hh_i))
        u = torch.where(moving, (-kp * hh_h + ki * hh_i).clamp(-1.0, 1.0), torch.zeros_like(hh_h))
        (cmd.target_b if ramped else cmd.vel_command_b)[:, 2] = u
        hh_u = float(u[0])
    with torch.no_grad():
        obs, _, dones, _ = env.step(policy(obs))
    vx = float(robot.data.root_link_lin_vel_b[0, 0])
    vx_hist.append(vx)
    if len(vx_hist) >= int(1.0 / dt):
        best = max(best, float(np.mean(vx_hist[-int(1.0 / dt):])))
    if fell_t is None and bool(uw.termination_manager.terminated[0]):
        fell_t = (t + 1) * dt
    if fell_t is not None:
        break
    if t % every == 0:
        d.qpos[:] = uw.sim.data.qpos[0].cpu().numpy()
        d.qvel[:] = uw.sim.data.qvel[0].cpu().numpy()
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera=cam)
        img = rend.render().copy()
        dp = robot.data.root_link_pos_w[0, :2] - p0
        along = float((dp * fwd0).sum()); side = float(dp[1] * fwd0[0] - dp[0] * fwd0[1])
        dh = float(robot.data.heading_w[0]) - h0
        dh = float(np.degrees(np.arctan2(np.sin(dh), np.cos(dh))))
        cmd_now = float((cmd.vel_command_b if hasattr(cmd, "vel_command_b") else cmd.command)[0, 0])
        lab = ("time\ncmd vx (target)\ncmd vx (ramped)\nactual vx\nbest 1 s avg vx\n"
               "heading change\nsideways drift\ndistance\nheading hold\npayload\nsimulator\nfell")
        val = (f"{(t + 1) * dt:5.1f} s\n{a.speed:5.2f} m/s\n{cmd_now:5.2f} m/s\n{vx:5.2f} m/s\n"
               f"{best:5.2f} m/s\n{dh:+6.1f} deg\n{side:+6.2f} m\n{along:6.1f} m\n"
               f"{'ON (gyro), yaw cmd %+.2f rad/s' % hh_u if a.heading_hold else 'OFF'}\n"
               f"{a.payload_kg:g} kg\nmjlab (training), {'flat' if a.flat else 'rough'}\n"
               f"{'YES' if fell_t else 'no'}")
        frames.append(_draw_caption(img, lab, val))

pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
imageio.mimwrite(a.out, frames, fps=25)
steady = vx_hist[int(5.0 / dt):] or vx_hist
print(f"[rec] {a.out}: {len(frames)} frames, best 1 s avg vx {best:.2f}, mean vx after 5 s "
      f"{np.mean(steady):.2f}, max instantaneous {max(vx_hist):.2f}, fell {fell_t}")
