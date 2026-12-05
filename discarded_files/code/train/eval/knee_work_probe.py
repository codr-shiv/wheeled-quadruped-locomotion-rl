"""Knee work near the speed limit: propulsion (positive power) or absorption (negative)? (no training; GPU, small fleet)

Speed-push plan B3 (2026-11-30, docs/handover/e2e_live/SPEED_PUSH_PLAN.md). A knee-SPEED penalty also hits the knee's
suspension role on rough ground (branch B gave up speed). The proposal is to penalise only POSITIVE knee mechanical
power (P = tau * dq > 0, the motor driving the motion: push-off) near the speed limit and leave NEGATIVE power (the
motor resisting motion imposed by the ground: absorption) free. This probe measures whether that split is clean.

Rolls one checkpoint in the E2E-S6 env (training DR, terrain levels 0-9, commands vx up to XT_E2E_CAP), self-collision
termination removed, deterministic policy. Reports, for knee samples above `frac` of the knee's zero-torque speed:
share with P > 0 and energy split, by commanded speed (below / above the wheel limit) and by terrain (levels 0-2 vs 5-9),
front vs rear knees; and in the 4 control steps before each same-side front-rear wheel contact, the front knee's power.

usage: XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CAP=4.44 XT_E2E_CARRIED=logs/pipeline/S5/carried_ranges.json \
       knee_work_probe.py --ckpt A.pt --out a.json [--num-envs 1024 --steps 1000 --frac 0.8]
"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse, json, os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S6")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--frac", type=float, default=0.8)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401,E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
import warp as wp  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT as WL  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402

torch.manual_seed(a.seed)
dev = "cuda:0"
CAP = float(os.environ.get("XT_E2E_CAP", "4.44"))
cfg = load_env_cfg(a.task)
agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs
cfg.seed = a.seed
tw = cfg.commands["twist"]
tw.ranges.lin_vel_x = (-1.5, CAP)
for k in ("command_levels", "terrain_levels"):
    cfg.curriculum.pop(k, None)
cfg.scene.terrain.max_init_terrain_level = cfg.scene.terrain.terrain_generator.num_rows - 1
cfg.terminations.pop("self_collision")
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
robot = env.scene["robot"]
N = a.num_envs
knees = ["FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]
kid = [list(robot.joint_names).index(k) for k in knees]
mjm = env.sim.mj_model
body_name = [mjm.body(i).name.split("/")[-1] for i in range(mjm.nbody)]
geom_body = torch.tensor(mjm.geom_bodyid, device=dev)
wb = {w: body_name.index(f"{w}_wheel") for w in ("FL", "FR", "RL", "RR")}
SIDES = {"L": ("FL", "RL", 0), "R": ("FR", "RR", 1)}     # (front, rear, index of the front knee in `knees`)
lev = env.scene.terrain.terrain_levels


def ww_contacts() -> dict[int, int]:
    """env -> index of the front knee on the side with a same-side front-rear wheel contact now."""
    d = env.sim.wp_data
    n = int(wp.to_torch(d.nacon)[0].item())
    if n == 0:
        return {}
    G = wp.to_torch(d.contact.geom)[:n].long(); W = wp.to_torch(d.contact.worldid)[:n].long()
    D = wp.to_torch(d.contact.dist)[:n]
    b0, b1 = geom_body[G[:, 0]], geom_body[G[:, 1]]
    out = {}
    for f, r, ki in SIDES.values():
        m = (((b0 == wb[f]) & (b1 == wb[r])) | ((b0 == wb[r]) & (b1 == wb[f]))) & (D <= 0.0)
        for w in W[m].tolist():
            out[w] = ki
    return out


runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device=dev)
runner.load(a.ckpt, load_cfg={"actor": True}, strict=False, map_location=dev)
pol = runner.get_inference_policy(device=dev)
obs = venv.get_observations()
# bins: (command regime, terrain group, front/rear) -> [n_hi, n_hi_pos, E_pos, E_neg]
bins: dict[str, list[float]] = {}
hist = []
pre_contact = []                 # front-knee power and |dq| / w0 in the 4 steps before each first contact
touched = torch.zeros(N, dtype=torch.bool, device=dev)
age = torch.zeros(N, device=dev)
for s in range(a.steps):
    with torch.inference_mode():
        obs, rew, done, extras = venv.step(pol(obs))
    dq = robot.data.joint_vel[:, kid]
    tau = robot.data.qfrc_actuator[:, kid]
    P = tau * dq
    hi = dq.abs() / dt.KNEE_ZERO_SPEED > a.frac
    cmd = env.command_manager.get_command("twist")[:, 0]
    ok = (age >= 50) & ~done.bool()
    hist.append((P.clone(), (dq.abs() / dt.KNEE_ZERO_SPEED).clone()))
    if len(hist) > 5:
        hist.pop(0)
    for rg, mr in (("cmd<=wheel_limit", cmd <= WL), ("cmd>wheel_limit", cmd > WL)):
        for tg, mt in (("levels0-2", lev <= 2), ("levels5-9", lev >= 5)):
            for fr, cols in (("front", [0, 1]), ("rear", [2, 3])):
                m = (ok & mr & mt).unsqueeze(1) & hi[:, cols]
                p = P[:, cols][m]
                b = bins.setdefault(f"{rg}|{tg}|{fr}", [0.0, 0.0, 0.0, 0.0])
                b[0] += float(m.sum()); b[1] += float((p > 0).sum())
                b[2] += float(p.clamp(min=0).sum()); b[3] += float((-p).clamp(min=0).sum())
    if s > 50:
        for i, ki in ww_contacts().items():
            if touched[i] or bool(done[i]):
                continue
            touched[i] = True
            pre_contact.append({"cmd": round(float(cmd[i]), 2),
                                "front_knee_P": [round(float(h[0][i, ki]), 1) for h in hist[-5:-1]],
                                "front_knee_speed_frac": [round(float(h[1][i, ki]), 2) for h in hist[-5:-1]]})
    touched &= ~done.bool()
    age = torch.where(done.bool(), torch.zeros_like(age), age + 1)
res = {"ckpt": a.ckpt, "frac": a.frac, "bins": {}, "pre_contact": pre_contact}
print(f"{a.ckpt}  (knee samples above {a.frac:.0%} of {dt.KNEE_ZERO_SPEED:.2f} rad/s)")
for k, (n, npos, ep, en) in sorted(bins.items()):
    r = {"n_hi": int(n), "share_positive": npos / max(1, n), "energy_positive_share": ep / max(1e-9, ep + en)}
    res["bins"][k] = r
    print(f"  {k:34s} n {int(n):8d}   P>0 {r['share_positive']:6.1%}   positive share of |work| {r['energy_positive_share']:6.1%}")
if pre_contact:
    pos = sum(1 for e in pre_contact for p, f in zip(e["front_knee_P"], e["front_knee_speed_frac"]) if p > 0 and f > a.frac)
    hi_n = sum(1 for e in pre_contact for f in e["front_knee_speed_frac"] if f > a.frac)
    print(f"  before {len(pre_contact)} wheel-wheel contacts: front knee above {a.frac:.0%} in {hi_n} of {4 * len(pre_contact)} "
          f"steps, of which P>0 in {pos}")
json.dump(res, open(a.out, "w"), indent=1)
