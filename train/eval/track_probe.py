"""Velocity tracking of one checkpoint in ONE fixed training environment (no training; mean policy; GPU, small fleet).

Why (2026-11-29 23:40): TensorBoard's Train/* and Metrics/twist/* curves are measured in each stage's own environment
(S1 adds the -250 fall penalty, wider vy / yaw commands, a higher speed cap, lower friction; S3 adds motor / sensor
ADR), so a jump at a stage boundary cannot tell whether the POLICY got worse. Run every stage winner through this probe
with the same task, seed, fleet and command ranges, one process per checkpoint (fresh env each time), and compare.

Per checkpoint: mean |v_xy - cmd_xy| and |w_z - cmd_wz| over moving robots (skipping the first 1 s and 0.5 s after
each command resample), binned by commanded forward speed; falls per 1000 robot-steps. Commands: vx U(-1.5, CAP), vy U(-1, 1), wz U(-1.5, 1.5) (the S1+ ranges), resampled as in training.

usage: XT_E2E_CONFIG=configs/pipeline.yaml track_probe.py --ckpt A.pt --out a.json
       [--task xTerra-Mjlab-Velocity-Dhav1w-E2E-S2 --num-envs 1024 --steps 1500 --seed 7]
"""
from pathlib import Path
import argparse, json, os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S2")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401,E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

torch.manual_seed(a.seed)
def _cfg_cap() -> float:   # curriculum v2: the forward range is the config's speed_cap from S1 on (no freeze)
    import yaml
    path = os.environ.get("XT_E2E_CONFIG") or str(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")
    return float(yaml.safe_load(open(path))["command"]["speed_cap"])


CAP = float(os.environ.get("XT_E2E_CAP") or _cfg_cap())
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT as WL  # noqa: E402
BANDS = [(-1.5, 0.0), (0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, WL), (WL, CAP + 1e-6)]   # last band: above the wheel limit

cfg = load_env_cfg(a.task)
agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs
cfg.seed = a.seed
tw = cfg.commands["twist"]
tw.ranges.lin_vel_x = (-1.5, CAP)
tw.ranges.lin_vel_y = (-1.0, 1.0)
tw.ranges.ang_vel_z = (-1.5, 1.5)
cfg.curriculum.pop("command_levels", None)
cfg.curriculum.pop("terrain_levels", None)
g = cfg.scene.terrain.terrain_generator
cfg.scene.terrain.max_init_terrain_level = g.num_rows - 1          # levels spread 0..9 (training mean ~5.8)

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
robot = env.scene["robot"]
tm = env.termination_manager
fall_terms = [t for t in ("fell_over", "base_contact", "bad_root_state") if t in tm.active_terms]

runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device="cuda:0")
runner.load(a.ckpt, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")
obs = venv.get_observations()

N = a.num_envs
age = torch.zeros(N, device="cuda:0")                 # steps since episode start
prev_cmd = env.command_manager.get_command("twist")[:, :3].clone()
since_cmd = torch.zeros(N, device="cuda:0")           # steps since the command last changed
nb = len(BANDS)
exy = torch.zeros(nb, device="cuda:0"); eyaw = torch.zeros(nb, device="cuda:0"); cnt = torch.zeros(nb, device="cuda:0")
vx_sum = torch.zeros(nb, device="cuda:0")
falls = 0
for s in range(a.steps):
    with torch.inference_mode():
        obs, rew, done, extras = venv.step(pol(obs))
        cmd = env.command_manager.get_command("twist")[:, :3]
        changed = (cmd - prev_cmd).abs().sum(-1) > 1e-6
        since_cmd = torch.where(changed, torch.zeros_like(since_cmd), since_cmd + 1)
        prev_cmd = cmd.clone()
        fell = torch.zeros(N, dtype=torch.bool, device="cuda:0")
        for t in fall_terms:
            fell |= tm.get_term(t).bool()
        if s >= 50:
            falls += int(fell.sum())
        vb = robot.data.root_link_lin_vel_b
        wb = robot.data.root_link_ang_vel_b
        ok = (age >= 50) & (since_cmd >= 25) & ~done.bool()
        e1 = (vb[:, :2] - cmd[:, :2]).norm(dim=-1)
        e2 = (wb[:, 2] - cmd[:, 2]).abs()
        for k, (lo, hi) in enumerate(BANDS):
            m = ok & (cmd[:, 0] >= lo) & (cmd[:, 0] < hi)
            exy[k] += e1[m].sum(); eyaw[k] += e2[m].sum(); cnt[k] += m.sum(); vx_sum[k] += vb[m, 0].sum()
        age = torch.where(done.bool(), torch.zeros_like(age), age + 1)

c = cnt.clamp(min=1)
moving = N * (a.steps - 50)
res = {"ckpt": a.ckpt, "task": a.task, "cap": CAP, "seed": a.seed, "num_envs": N, "steps": a.steps,
       "falls_per_1000": 1e3 * falls / moving,
       "err_xy_all": float(exy.sum() / cnt.sum().clamp(min=1)), "err_yaw_all": float(eyaw.sum() / cnt.sum().clamp(min=1)),
       "bands": [{"vx_cmd": [lo, round(hi, 2)], "n": int(cnt[k]), "err_xy": float(exy[k] / c[k]),
                  "err_yaw": float(eyaw[k] / c[k]), "vx_mean": float(vx_sum[k] / c[k])} for k, (lo, hi) in enumerate(BANDS)]}
json.dump(res, open(a.out, "w"), indent=1)
print(f"{a.ckpt}\n  err_xy {res['err_xy_all']:.3f}  err_yaw {res['err_yaw_all']:.3f}  falls/1000 {res['falls_per_1000']:.2f}")
for b in res["bands"]:
    print(f"  vx {b['vx_cmd'][0]:+.2f}..{b['vx_cmd'][1]:+.2f}: n {b['n']:7d}  err_xy {b['err_xy']:.3f}  err_yaw {b['err_yaw']:.3f}"
          f"  vx {b['vx_mean']:.2f}")
