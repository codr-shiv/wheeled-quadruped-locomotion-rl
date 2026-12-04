"""Front-rear wheel contacts at speed: what closes the gap (no training; mean policy; GPU, small fleet).

Phase 0 of docs/handover/e2e_live/SPEED_PUSH_PLAN.md (2026-11-30). S6_4.44 was rejected for same-side front-rear
wheel self-contacts (15 vs 4 in selfcol_probe), upright at 4.0-4.4 m/s commands; in Terrain.py 3 of 12 cruise runs had
one, and 2 of those fell. This probe rolls one checkpoint in the E2E-S6 env (training DR, terrain levels 0-9, commands
vx up to XT_E2E_CAP) with the self-collision termination removed and records:
  * every step: the same-side front-rear wheel-centre distance (FL-RL, FR-RR), histogrammed by commanded vx band;
  * at each episode's first same-side wheel-wheel contact: the last `--hist` control steps of that side's front and
    rear hip / thigh / calf angles and rates, wheel rates, the wheel-centre distance and its x component in the base
    frame, body speed, tilt and command; and whether a fall follows within 1 s.

usage: XT_E2E_CONFIG=configs/pipeline.yaml XT_E2E_CAP=4.44 XT_E2E_CARRIED=logs/pipeline/S5/carried_ranges.json \
       ww_probe.py --ckpt A.pt --out a.json [--task xTerra-Mjlab-Velocity-Dhav1w-E2E-S6 --num-envs 1024 --steps 1500]
"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse, json, math, os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S6")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--hist", type=int, default=15)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401,E402
import xterra_loco.mjlab.tasks  # noqa: F401,E402
import warp as wp  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

torch.manual_seed(a.seed)
CAP = float(os.environ.get("XT_E2E_CAP", "4.44"))
dev = "cuda:0"
cfg = load_env_cfg(a.task)
agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs
cfg.seed = a.seed
tw = cfg.commands["twist"]
tw.ranges.lin_vel_x = (-1.5, CAP)
tw.ranges.lin_vel_y = (-1.0, 1.0)
tw.ranges.ang_vel_z = (-1.5, 1.5)
for k in ("command_levels", "terrain_levels", "xt_adr"):   # xt_adr counts self_collision as failure; ranges stay at the carried ones
    cfg.curriculum.pop(k, None)
cfg.scene.terrain.max_init_terrain_level = cfg.scene.terrain.terrain_generator.num_rows - 1
cfg.terminations.pop("self_collision")
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
mjm = env.sim.mj_model
robot = env.scene["robot"]
N = a.num_envs
jn = list(robot.joint_names)
J = {n: jn.index(n) for n in jn}
SIDES = {"L": ("FL", "RL"), "R": ("FR", "RR")}
wid = {w: robot.find_bodies(f"{w}_wheel")[0][0] for w in ("FL", "FR", "RL", "RR")}
body_name = [mjm.body(i).name.split("/")[-1] for i in range(mjm.nbody)]
geom_body = torch.tensor(mjm.geom_bodyid, device=dev)
wheel_mj = {w: body_name.index(f"{w}_wheel") for w in ("FL", "FR", "RL", "RR")}
tm = env.termination_manager
fall_terms = [t for t in ("fell_over", "base_contact", "bad_root_state") if t in tm.active_terms]
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_RADIUS as _WR, WHEEL_ROLL_LIMIT as _WL_DEFAULT  # noqa: E402
_w_env = os.environ.get("XT_EVAL_WHEEL_WMAX", "").strip()
WL = float(_w_env) * _WR if _w_env else _WL_DEFAULT
BANDS = [(-1.5, 2.0), (2.0, WL), (WL, 4.0), (4.0, CAP + 1e-6)]
EDGES = [0.18, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40, 0.50, 9.0]


def ww_contacts() -> dict[int, str]:
    """env -> side ('L' / 'R') with a same-side front-rear wheel contact now (MuJoCo-warp contact list)."""
    d = env.sim.wp_data
    n = int(wp.to_torch(d.nacon)[0].item())
    if n == 0:
        return {}
    G = wp.to_torch(d.contact.geom)[:n].long()
    W = wp.to_torch(d.contact.worldid)[:n].long()
    D = wp.to_torch(d.contact.dist)[:n]
    b0, b1 = geom_body[G[:, 0]], geom_body[G[:, 1]]
    out = {}
    for s, (f, r) in SIDES.items():
        m = (((b0 == wheel_mj[f]) & (b1 == wheel_mj[r])) | ((b0 == wheel_mj[r]) & (b1 == wheel_mj[f]))) & (D <= 0.0)
        for w in W[m].tolist():
            out[w] = s
    return out


def quat_rotate_inverse(q, v):   # q (w, x, y, z)
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    qv = torch.cat([x, y, z], 1)
    t = 2.0 * torch.cross(qv, v, dim=1)
    return v - w * t + torch.cross(qv, t, dim=1)


runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device=dev)
runner.load(a.ckpt, load_cfg={"actor": True}, strict=False, map_location=dev)
pol = runner.get_inference_policy(device=dev)
obs = venv.get_observations()
H = a.hist
hist = []                                  # ring of per-step snapshots (dict of tensors)
hcount = {b: torch.zeros(len(EDGES), device=dev) for b in range(len(BANDS))}
touched = torch.zeros(N, dtype=torch.bool, device=dev)
pending, events = {}, []
age = torch.zeros(N, device=dev)
for step in range(a.steps):
    with torch.inference_mode():
        obs, rew, done, extras = venv.step(pol(obs))
    q, dq = robot.data.joint_pos, robot.data.joint_vel
    pw = robot.data.body_link_pos_w
    quat = robot.data.root_link_quat_w
    vb = robot.data.root_link_lin_vel_b
    g = robot.data.projected_gravity_b
    cmd = env.command_manager.get_command("twist")[:, :3]
    snap = {"cmd_vx": cmd[:, 0].clone(), "vx": vb[:, 0].clone(),
            "tilt": torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))).clone()}
    for s, (f, r) in SIDES.items():
        rel = pw[:, wid[f]] - pw[:, wid[r]]
        snap[f"dist_{s}"] = rel.norm(dim=-1)
        snap[f"dx_{s}"] = quat_rotate_inverse(quat, rel)[:, 0]
        for leg in (f, r):
            for jt in ("hip", "thigh", "calf", "wheel"):
                i = J[f"{leg}_{jt}_joint"]
                if jt != "wheel":
                    snap[f"{leg}_{jt}"] = q[:, i].clone()
                snap[f"{leg}_{jt}_v"] = dq[:, i].clone()
    hist.append(snap)
    if len(hist) > H:
        hist.pop(0)
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    for t in fall_terms:
        fell |= tm.get_term(t).bool()
    ok = (age >= 50) & ~done.bool()
    dmin = torch.minimum(snap["dist_L"], snap["dist_R"])
    for b, (lo, hi) in enumerate(BANDS):
        m = ok & (snap["cmd_vx"] >= lo) & (snap["cmd_vx"] < hi)
        for e, edge in enumerate(EDGES):
            hcount[b][e] += (m & (dmin < edge)).sum()
    for i in list(pending):            # fall within 1 s after the contact?
        ev, k = pending[i]
        if bool(fell[i]):
            ev["fell_within_s"] = round(k * 0.02, 2); events.append(ev); del pending[i]
        elif bool(done[i]) or k >= 50:
            ev["fell_within_s"] = None; events.append(ev); del pending[i]
        else:
            pending[i] = (ev, k + 1)
    if step > 50:
        for i, s in ww_contacts().items():
            if touched[i] or i in pending or bool(done[i]):
                continue
            touched[i] = True
            f, r = SIDES[s]
            keys = ["cmd_vx", "vx", "tilt", f"dist_{s}", f"dx_{s}"] + [f"{leg}_{jt}{v}" for leg in (f, r)
                                                                        for jt in ("hip", "thigh", "calf", "wheel")
                                                                        for v in ("", "_v") if not (jt == "wheel" and v == "")]
            ev = {"side": s, "step": step, "series": {k.replace(f, "F").replace(r, "R").replace(f"_{s}", ""):
                                                      [round(float(h[k][i]), 4) for h in hist] for k in keys}}
            pending[i] = (ev, 0)
    touched &= ~done.bool()
    age = torch.where(done.bool(), torch.zeros_like(age), age + 1)
for ev, _ in pending.values():
    ev["fell_within_s"] = None; events.append(ev)
moving = {f"{lo}..{round(hi, 2)}": {f"<{e}": int(c) for e, c in zip(EDGES, hcount[b].tolist())}
          for b, (lo, hi) in enumerate(BANDS)}
json.dump({"ckpt": a.ckpt, "cap": CAP, "num_envs": N, "steps": a.steps, "events": events, "gap_hist": moving},
          open(a.out, "w"), indent=1)
print(f"{a.ckpt}: {len(events)} first same-side wheel-wheel contacts, "
      f"{sum(1 for e in events if e['fell_within_s'] is not None)} followed by a fall within 1 s")
for band, h in moving.items():
    tot = h["<9.0"]
    print(f"  cmd vx {band}: robot-steps {tot}, wheel-centre distance <0.20 m {h['<0.2'] / max(1, tot):.4%}, "
          f"<0.25 m {h['<0.25'] / max(1, tot):.4%}, <0.30 m {h['<0.3'] / max(1, tot):.4%}")
