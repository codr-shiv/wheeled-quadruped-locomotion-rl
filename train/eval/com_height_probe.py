"""COM (CG) height of one checkpoint in ONE fixed training environment (no training; mean policy; GPU, small fleet).

Why (user 2026-11-30, stage S4Z): before choosing the weights of the vertical CG bound (reward.cg_height), measure how
often a policy leaves the 25-48 cm band and how fast its COM moves vertically; after training, measure the same on each
candidate. Built on track_probe.py (same env set-up: S1+ command ranges, terrain levels 0..9, curricula off).

Per checkpoint: fraction of robot-steps with COM height above the ground (terrain scan) outside [lo, hi] and outside
[lo_quad, hi_quad]; min / p0.1 / p1 / p50 / p99 / p99.9 / max height; mean and p99 |dh/dt| (m/s); mean penalty values;
falls per 1000 robot-steps; tracking error (as track_probe). Robots are counted from 50 steps after a reset.

usage: XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CARRIED=logs/pipeline/S4/carried_ranges.json \
       com_height_probe.py --ckpt A.pt --out a.json [--task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4Z --num-envs 1024
       --steps 1500 --seed 7]
"""
from pathlib import Path
import argparse, json, os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S4Z")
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
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import load_pipeline_cfg  # noqa: E402
CH = load_pipeline_cfg()["reward"]["cg_height"]
LO, LOQ, HI, HIQ = float(CH["lo"]), float(CH["lo_quad"]), float(CH["hi"]), float(CH["hi_quad"])
hs, rates, pens = [], [], []
h_prev = None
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
        h = dt.com_height_above_ground(env)
        if h_prev is not None:
            okh = (age >= 50) & ~done.bool()
            hs.append(h[okh].float().cpu())
            rates.append(((h - h_prev).abs() / env.step_dt)[okh].float().cpu())
            pens.append(dt.com_height_bound_value(h[okh], LO, LOQ, HI, HIQ).float().cpu())
        h_prev = h.clone()
        age = torch.where(done.bool(), torch.zeros_like(age), age + 1)

c = cnt.clamp(min=1)
moving = N * (a.steps - 50)
res = {"ckpt": a.ckpt, "task": a.task, "cap": CAP, "seed": a.seed, "num_envs": N, "steps": a.steps,
       "falls_per_1000": 1e3 * falls / moving,
       "err_xy_all": float(exy.sum() / cnt.sum().clamp(min=1)), "err_yaw_all": float(eyaw.sum() / cnt.sum().clamp(min=1)),
       "bands": [{"vx_cmd": [lo, round(hi, 2)], "n": int(cnt[k]), "err_xy": float(exy[k] / c[k]),
                  "err_yaw": float(eyaw[k] / c[k]), "vx_mean": float(vx_sum[k] / c[k])} for k, (lo, hi) in enumerate(BANDS)]}
H = torch.cat(hs); R = torch.cat(rates); Pn = torch.cat(pens)
q = lambda x, p: float(torch.quantile(x[torch.randperm(len(x))[:2_000_000]], p))  # noqa: E731
res["com"] = {"band": [LO, HI], "quad": [LOQ, HIQ], "n": int(len(H)),
              "frac_below_lo": float((H < LO).float().mean()), "frac_above_hi": float((H > HI).float().mean()),
              "frac_below_lo_quad": float((H < LOQ).float().mean()), "frac_above_hi_quad": float((H > HIQ).float().mean()),
              "h_min": float(H.min()), "h_p001": q(H, 0.001), "h_p01": q(H, 0.01), "h_p50": q(H, 0.5), "h_p99": q(H, 0.99),
              "h_p999": q(H, 0.999), "h_max": float(H.max()), "rate_mean": float(R.mean()), "rate_p99": q(R, 0.99),
              "bound_mean": float(Pn.mean()), "bound_max": float(Pn.max())}
json.dump(res, open(a.out, "w"), indent=1)
c_ = res["com"]
print(f"  COM h: min {c_['h_min']:.3f} p0.1 {c_['h_p001']:.3f} p1 {c_['h_p01']:.3f} p50 {c_['h_p50']:.3f} p99 {c_['h_p99']:.3f}"
      f" max {c_['h_max']:.3f}; outside band {c_['frac_below_lo'] + c_['frac_above_hi']:.5f}"
      f" (below {c_['frac_below_lo']:.5f}, above {c_['frac_above_hi']:.5f}); beyond quad edges"
      f" {c_['frac_below_lo_quad'] + c_['frac_above_hi_quad']:.6f}; |dh/dt| mean {c_['rate_mean']:.3f} p99 {c_['rate_p99']:.3f};"
      f" bound mean {c_['bound_mean']:.5f}")
print(f"{a.ckpt}\n  err_xy {res['err_xy_all']:.3f}  err_yaw {res['err_yaw_all']:.3f}  falls/1000 {res['falls_per_1000']:.2f}")
for b in res["bands"]:
    print(f"  vx {b['vx_cmd'][0]:+.2f}..{b['vx_cmd'][1]:+.2f}: n {b['n']:7d}  err_xy {b['err_xy']:.3f}  err_yaw {b['err_yaw']:.3f}"
          f"  vx {b['vx_mean']:.2f}")
