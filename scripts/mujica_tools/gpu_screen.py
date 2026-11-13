"""GPU screening of a MUJICA checkpoint in the training simulator (mjlab / mujoco_warp).

usage: python gpu_screen.py <model.pt> <tag> [--kp 2.0]

Part A, training distribution (all terrains, random commands, all levels):
  per terrain type: fall rate, stepping_needed fraction split by reason
  (lateral / stalled / uneven-terrain), airborne wheels while slow.
Part B, flat plane, fixed straight commands: steady vx, yaw rate, heading error,
  cross-track, falls. --kp sets the in-env PID gain (0 = no heading hold).
"""
import argparse
import math
from dataclasses import asdict

import torch

import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj

TASK = "xTerra-Mjlab-Velocity-Mujica-Dhav1w"
ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("tag")
ap.add_argument("--kp", type=float, default=2.0)
ap.add_argument("--envs", type=int, default=2048)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--part", default="AB")
a = ap.parse_args()


def make(cfg):
    cfg.commands["twist"].hh_kp = a.kp
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    agent = load_rl_cfg(TASK)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(venv, asdict(agent), None, "cuda:0")
    runner.load(a.ckpt, load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
    return env, venv, runner.get_inference_policy("cuda:0")


print(f"=== {a.tag}  ({a.ckpt})  PID kp={a.kp}")
if "A" in a.part:
    cfg = load_env_cfg(TASK); cfg.scene.num_envs = a.envs
    env, venv, pol = make(cfg)
    tg = env.scene.terrain
    names = list(cfg.scene.terrain.terrain_generator.sub_terrains.keys())
    nT = len(names)
    tg.terrain_levels[:] = torch.randint_like(tg.terrain_levels, 0, tg.max_terrain_level)
    env.reset()
    obs = venv.get_observations()
    term = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    S = {k: torch.zeros(nT, device="cuda:0") for k in
         ("steps", "falls", "dones", "need", "lat", "stall", "uneven", "air_slow", "slow", "vx_err", "moving")}
    wheels = env.scene["wheels_ground_contact"]
    for t in range(a.steps):
        with torch.no_grad():
            obs, r, d, ex = venv.step(pol(obs))
        tt = tg.terrain_types
        cmd = env.command_manager.get_command("twist")
        v = robot.data.root_link_lin_vel_b
        lat = cmd[:, 1].abs() > 0.1
        along = v[:, 0] * torch.sign(cmd[:, 0])
        held = float(term.cfg.resampling_time_range[0]) - term.time_left
        stall = (cmd[:, 0].abs() > 0.3) & (along < 0.4 * cmd[:, 0].abs()) & (held > 1.5)
        uneven = mj.terrain_smooth_mask(env, "terrain_scan", 0.04) < 0.5
        need = lat | stall | uneven
        slow = torch.norm(cmd[:, :2], dim=1) < 3.0
        air = (wheels.data.found.reshape(env.num_envs, -1) <= 0).float().sum(1)
        to = ex.get("time_outs", torch.zeros_like(d)).bool()
        fall = d.bool() & ~to
        mov = cmd[:, 0].abs() > 0.3
        for k, x in (("steps", torch.ones_like(r)), ("falls", fall.float()), ("dones", d.float()),
                     ("need", need.float()), ("lat", lat.float()), ("stall", stall.float()),
                     ("uneven", uneven.float()), ("air_slow", air * slow), ("slow", slow.float()),
                     ("vx_err", (cmd[:, 0] - v[:, 0]).abs() * mov), ("moving", mov.float())):
            S[k].index_add_(0, tt, x.float())
    dt = env.step_dt
    print(f"\n[A] training distribution, {a.envs} envs x {a.steps} steps, all levels")
    print(f"{'terrain':22s} {'falls/min':>9s} {'need%':>6s} {'lat%':>5s} {'stall%':>6s} {'unev%':>6s} {'air/slow':>8s} {'|vx err|':>8s}")
    tot = {k: float(v.sum()) for k, v in S.items()}
    for i, n in enumerate(names):
        st = float(S["steps"][i]) or 1.0
        print(f"{n:22s} {float(S['falls'][i]) / (st * dt / 60):9.2f} {100 * float(S['need'][i]) / st:6.1f} "
              f"{100 * float(S['lat'][i]) / st:5.1f} {100 * float(S['stall'][i]) / st:6.1f} {100 * float(S['uneven'][i]) / st:6.1f} "
              f"{float(S['air_slow'][i]) / max(float(S['slow'][i]), 1):8.2f} {float(S['vx_err'][i]) / max(float(S['moving'][i]), 1):8.2f}")
    st = tot["steps"]
    print(f"{'ALL':22s} {tot['falls'] / (st * dt / 60):9.2f} {100 * tot['need'] / st:6.1f} {100 * tot['lat'] / st:5.1f} "
          f"{100 * tot['stall'] / st:6.1f} {100 * tot['uneven'] / st:6.1f} {tot['air_slow'] / max(tot['slow'], 1):8.2f} "
          f"{tot['vx_err'] / max(tot['moving'], 1):8.2f}")
    env.close()

if "B" in a.part:
    speeds = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    per = 32
    cfg = load_env_cfg(TASK); cfg.scene.num_envs = per * len(speeds)
    for k in ("push_robot", "base_shove"):
        cfg.events.pop(k, None)
    cfg.scene.terrain.terrain_type = "plane"; cfg.scene.terrain.terrain_generator = None
    cfg.curriculum = {}
    cfg.episode_length_s = 30.0
    env, venv, pol = make(cfg)
    term = env.command_manager.get_term("twist"); robot = env.scene["robot"]
    vx_cmd = torch.tensor(speeds, device="cuda:0").repeat_interleave(per)
    obs = venv.get_observations()
    T = 750  # 15 s
    acc = {k: torch.zeros(cfg.scene.num_envs, device="cuda:0") for k in ("vx", "wz", "n")}
    fell = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device="cuda:0")
    for t in range(T):
        term.vel_command_b[:, 0] = vx_cmd; term.vel_command_b[:, 1] = 0.0
        term.wz_raw[:] = 0.0; term.time_left[:] = 100.0
        with torch.no_grad():
            obs, r, d, ex = venv.step(pol(obs))
        to = ex.get("time_outs", torch.zeros_like(d)).bool()
        fell |= d.bool() & ~to
        if t >= 150:
            ok = (~fell).float()
            acc["vx"] += robot.data.root_link_lin_vel_b[:, 0] * ok
            acc["wz"] += robot.data.root_link_ang_vel_b[:, 2] * ok
            acc["n"] += ok
    he = term.heading_err; ct = term.cross_track
    print(f"\n[B] flat, straight command, 15 s (steady from 3 s), {per} envs per speed, PID kp={a.kp}")
    print(f"{'cmd vx':>6s} {'vx':>6s} {'wz':>7s} {'|head err| deg':>14s} {'|cross| m':>9s} {'falls':>5s}")
    for i, s in enumerate(speeds):
        sl = slice(i * per, (i + 1) * per)
        n = acc["n"][sl].clamp(min=1)
        ok = ~fell[sl]
        vx = float((acc["vx"][sl] / n)[ok].mean()) if ok.any() else float("nan")
        wz = float((acc["wz"][sl] / n)[ok].mean()) if ok.any() else float("nan")
        h = float(he[sl][ok].abs().mean() * 180 / math.pi) if ok.any() else float("nan")
        c = float(ct[sl][ok].abs().mean()) if ok.any() else float("nan")
        print(f"{s:6.1f} {vx:6.2f} {wz:+7.3f} {h:14.2f} {c:9.2f} {int(fell[sl].sum()):5d}")
    env.close()
