"""What happens on slopes INSIDE training (analysis, 2026-11-30 23:10; no training, mean policy, GPU).

Replays a checkpoint in a training environment (default: curriculum v2 S1, long ramps) with the checkpoint's own terrain
state (levels and column per robot; with a smaller --num-envs each robot draws its level from the checkpoint's robots on
the same column), curricula frozen, one 20 s episode (1000 control steps). Plan 8: run at every gate. Per
robot-step: local slope angle from the terrain-scan plane fit (theta, uphill direction u), the command and the base
velocity resolved along u, falls, and every reward term's rate (weight x value, per second). Binned by slope angle and
by what the command asks relative to the slope (uphill / downhill / across-or-still).

Answers: how much training data is on steep slopes (exposure), whether commanded uphill motion is achieved, which
reward terms pay or charge on slopes vs flat, and whether falls concentrate there.

usage: XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CAP=4.19 XT_E2E_CARRIED=logs/pipeline/S4/carried_ranges.json \
       slope_train_probe.py --ckpt A.pt --out a.json [--steps 1000]
"""
import argparse
import json
import math
import os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S1")
ap.add_argument("--num-envs", type=int, default=0, help="0 = the checkpoint's fleet size")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401,E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402

torch.manual_seed(a.seed)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
terr = ck.get("xt_terrain")
cfg = load_env_cfg(a.task)
agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs or (int(terr["levels"].shape[0]) if terr else 4096)
cfg.seed = a.seed
for k in ("command_levels", "terrain_levels"):
    cfg.curriculum.pop(k, None)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
t = env.scene.terrain
if terr is not None and tuple(t.terrain_origins.shape[:2]) == tuple(terr["grid"]):
    if int(terr["levels"].shape[0]) == env.num_envs:
        t.terrain_levels[:] = terr["levels"].to(t.terrain_levels.device, t.terrain_levels.dtype)
        t.terrain_types[:] = terr["types"].to(t.terrain_types.device, t.terrain_types.dtype)
    else:   # smaller fleet: columns by index (this cfg), levels drawn per column from the checkpoint's robots
        from xterra_loco.mjlab.rl.runner import carry_levels_appended
        lv = carry_levels_appended(terr["levels"].cpu(), terr["types"].cpu(), t.terrain_types.cpu(), int(terr["grid"][1]))
        t.terrain_levels[:] = lv.to(t.terrain_levels.device, t.terrain_levels.dtype)
    t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
    env.reset()
    state = "checkpoint terrain state"
else:
    state = "cfg terrain state (checkpoint grid differs)"
runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device="cuda:0")
runner.load(a.ckpt, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")
obs = venv.get_observations()

robot = env.scene["robot"]
tm = env.termination_manager
fall_terms = [x for x in ("fell_over", "base_contact", "bad_root_state") if x in tm.active_terms]
rm = env.reward_manager
names = list(rm.active_terms)
N = env.num_envs
dev = "cuda:0"
TH = [0, 4, 10, 15, 20, 25, 30, 36]
CLS = ("uphill", "downhill", "across_or_still")
nb, nc, nt = len(TH) - 1, len(CLS), len(names)
cnt = torch.zeros(nb, nc, device=dev)
cmd_u = torch.zeros(nb, nc, device=dev); v_u = torch.zeros(nb, nc, device=dev); v_cmd_ratio = torch.zeros(nb, nc, device=dev)
falls = torch.zeros(nb, nc, device=dev)
rew = torch.zeros(nb, nc, nt, device=dev)
col_cnt = torch.zeros(int(t.terrain_origins.shape[1]), nb, device=dev)
age = torch.zeros(N, device=dev)
for s in range(a.steps):
    with torch.inference_mode():
        obs, _, done, _ = venv.step(pol(obs))
        c = dt.terrain_slope(env)
        th = torch.rad2deg(c["theta"])
        flat_fit = c["rms"] <= 0.02
        g = c["grad"]
        u = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp_min(1e-6)
        q = robot.data.root_link_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        cmd = env.command_manager.get_command("twist")
        cw = torch.stack([cmd[:, 0] * torch.cos(yaw) - cmd[:, 1] * torch.sin(yaw),
                          cmd[:, 0] * torch.sin(yaw) + cmd[:, 1] * torch.cos(yaw)], dim=-1)
        vw = robot.data.root_link_lin_vel_w[:, :2]
        cu = (cw * u).sum(-1); vu = (vw * u).sum(-1)
        fell = torch.zeros(N, dtype=torch.bool, device=dev)
        for x in fall_terms:
            fell |= tm.get_term(x).bool()
        ok = (age >= 25) & flat_fit
        b = torch.bucketize(th, torch.tensor(TH[1:-1], device=dev, dtype=th.dtype))
        k = torch.where(cu > 0.3, 0, torch.where(cu < -0.3, 1, 2))
        R = rm._step_reward
        for bi in range(nb):
            for ci in range(nc):
                m = ok & (b == bi) & (k == ci)
                if not bool(m.any()):
                    continue
                cnt[bi, ci] += m.sum(); cmd_u[bi, ci] += cu[m].sum(); v_u[bi, ci] += vu[m].sum()
                falls[bi, ci] += fell[m].sum(); rew[bi, ci] += R[m].sum(0)
        for col in range(col_cnt.shape[0]):
            m = ok & (t.terrain_types == col)
            if bool(m.any()):
                col_cnt[col] += torch.bincount(b[m], minlength=nb)[:nb].float()
        age = torch.where(done.bool(), torch.zeros_like(age), age + 1)

tot = float(cnt.sum())
res = {"ckpt": a.ckpt, "terrain": state, "num_envs": N, "steps": a.steps, "terms": names, "bins_deg": TH, "classes": CLS,
       "exposure_frac_by_bin": (cnt.sum(1) / max(tot, 1)).tolist(),
       "column_names": list(cfg.scene.terrain.terrain_generator.sub_terrains),
       "column_bin_counts": col_cnt.tolist(), "rows": []}
for bi in range(nb):
    for ci in range(nc):
        n = float(cnt[bi, ci])
        if n == 0:
            continue
        r = {"deg": [TH[bi], TH[bi + 1]], "cls": CLS[ci], "n": n, "frac_all": n / tot,
             "cmd_along_uphill": float(cmd_u[bi, ci] / n), "v_along_uphill": float(v_u[bi, ci] / n),
             "falls_per_1000": 1e3 * float(falls[bi, ci]) / n,
             "reward_rates": {nm: float(rew[bi, ci, j] / n) for j, nm in enumerate(names)}}
        res["rows"].append(r)
json.dump(res, open(a.out, "w"), indent=1)
print(f"{a.ckpt} ({state}); robot-steps {tot:.0f}")
print("exposure by slope bin:", {f"{TH[i]}-{TH[i+1]}": round(x, 4) for i, x in enumerate(res["exposure_frac_by_bin"])})
for r in res["rows"]:
    top = sorted(r["reward_rates"].items(), key=lambda kv: kv[1])
    print(f"  {r['deg'][0]:2d}-{r['deg'][1]:2d} deg {r['cls']:16s} n {r['n']:9.0f} ({100*r['frac_all']:5.2f} %)  cmd_u {r['cmd_along_uphill']:+.2f} "
          f"v_u {r['v_along_uphill']:+.2f}  falls/1000 {r['falls_per_1000']:.2f}  total {sum(r['reward_rates'].values()):+.2f}/s  "
          f"worst {top[0][0]} {top[0][1]:+.2f}, {top[1][0]} {top[1][1]:+.2f}")
