"""Feasibility of tilted gravity per robot as an "infinite incline" (SLOPE_ROOT_CAUSE.md section 8; no training).

Flat ground, 8 robots, gravity tilted per robot by 0/0/15/15/25/25/30/30 deg (downhill along world +x), zero command,
S4's policy. Checks:
  1. physics: each robot rolls back at its own angle's rate (mujoco_warp reads opt.gravity[worldid]);
  2. observation: the policy's projected gravity shows the tilt (mjlab EntityData.gravity_vec_w per env);
  3. agreement with the slope probe (tilted gravity on CPU MuJoCo): S4 rolls back ~0.40 m/s at 25 deg, ~0.5 at 30.
usage: XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CAP=4.19 XT_E2E_CARRIED=logs/pipeline/S4/carried_ranges.json \
       tilted_gravity_feasibility.py --ckpt logs/pipeline/S4/selected/model_1500.pt
"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse
import json
import math
from dataclasses import asdict

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S4S")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--out", default=None)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401,E402
import warp as wp  # noqa: E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

import os
ANG = [float(x) for x in os.environ.get("XT_TILTS", "0,0,15,15,25,25,30,30").split(",")]
N = len(ANG)
cfg = load_env_cfg(a.task)
agent = load_rl_cfg(a.task)
cfg.scene.num_envs = N
for k in ("command_levels", "terrain_levels", "xt_adr"):
    cfg.curriculum.pop(k, None)
for k in ("omni_forces", "base_inertia", "incline_spawn", "wheel_friction"):   # MJCF friction 0.8, as the probe
    cfg.events.pop(k, None)
cfg.events["reset_base"].params["pose_range"] = {**cfg.events["reset_base"].params["pose_range"], "yaw": (math.pi, math.pi)}
# (downhill is +x, so yaw pi faces uphill, as the probe's hold scenario)
tw = cfg.commands["twist"]
tw.rel_standing_envs = 1.0
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)

# per-world gravity: tile opt.gravity, fill, re-capture the CUDA graph
sim = env.sim
wm = sim.wp_model
g0 = float(np.linalg.norm(wm.opt.gravity.numpy()[0]))
G = np.array([[g0 * math.sin(math.radians(t)), 0.0, -g0 * math.cos(math.radians(t))] for t in ANG], dtype=np.float32)
wm.opt.gravity = wp.array(G, dtype=wp.vec3, device=wm.opt.gravity.device)
sim._model_bridge.clear_cache()
sim.create_graph()
robot = env.scene["robot"]
robot.data.gravity_vec_w[:] = torch.tensor(G / g0, device="cuda:0")
t = env.scene.terrain   # every robot on the flat column, row 0 (flat ground; only gravity differs)
flat = list(t.cfg.terrain_generator.sub_terrains).index("flat")
t.terrain_types[:] = flat; t.terrain_levels[:] = 0
t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
obs, _ = env.reset()

runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device="cuda:0")
runner.load(a.ckpt, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")
obs = venv.get_observations()
vx, tilt, fell = [], [], torch.zeros(N, dtype=torch.bool, device="cuda:0")
tm = env.termination_manager
for s in range(a.steps):
    with torch.inference_mode():
        obs, _, done, _ = venv.step(pol(obs))
        for x in ("fell_over", "base_contact", "bad_root_state"):
            if x in tm.active_terms:
                fell |= tm.get_term(x).bool()
        if s >= 100:
            vx.append(robot.data.root_link_lin_vel_w[:, 0].clone())   # +x = downhill
            g = robot.data.projected_gravity_b
            tilt.append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))).clone())
V = torch.stack(vx).mean(0).cpu().tolist(); T = torch.stack(tilt).mean(0).cpu().tolist()
res = {"angles": ANG, "downhill_speed_mps": V, "gravity_obs_tilt_deg": T, "fell": fell.cpu().tolist(),
       "per_world_gravity": wm.opt.gravity.numpy().tolist()}
for i in range(N):
    print(f"robot {i}: incline {ANG[i]:4.1f} deg | roll-back (downhill speed) {V[i]:+.3f} m/s | "
          f"policy's gravity input tilt {T[i]:5.1f} deg | fell {res['fell'][i]}")
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
