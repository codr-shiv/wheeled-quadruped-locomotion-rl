"""Self-collision anatomy in the E2E training env (no training; mean policy; GPU, small fleet).

For each checkpoint, rolls the E2E-S2 env (training DR, corner lane, terrain levels spread 0-9, commands at the S2
ranges) with the self_collision TERMINATION REMOVED, so a robot keeps going after it first touches itself. At the
first self-contact of each episode it records:
  * the colliding body pair(s), read from MuJoCo-warp's contact list (robot geom vs robot geom);
  * tilt, roll / pitch, roll / pitch rate, forward speed, commands, terrain level, base height, payload flag;
  * whether the robot then FALLS (fell_over / base_contact) within 1 s.
"Self-collision is the start of a fall" vs "self-collision in normal driving" is the split this measures.

usage: selfcol_probe.py --ckpt A.pt [B.pt ...] --out res.json [--task T --num-envs 1024 --steps 1000]
env:   XT_E2E_CONFIG, XT_E2E_CAP (commands vx up to this), XT_E2E_CARRIED as in the stage (run_pipeline.stage_env)
Output per checkpoint: the events, plus "summary" = counts per kind (calf_hip, wheel_wheel_same_side, thigh_trunk,
other) and robot_steps. Used by run_pipeline.run_s6 (S6 step acceptance, user decision 2026-11-29 22:40).
Diagnosis it came from: docs/handover/e2e_live/SELFCOL_DIAGNOSIS.md.
"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse, collections, dataclasses as dc, json, math, os
from dataclasses import asdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S2")
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--num-envs", type=int, default=512)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--horizon", type=int, default=50, help="steps after the contact in which a fall counts (50 = 1 s)")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

CAP = float(os.environ.get("XT_E2E_CAP", "4.19"))


def build():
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
    cfg.terminations.pop("self_collision")                             # keep driving after the first touch
    import inspect
    for t in cfg.curriculum.values():   # ADR curricula (S3+) count it as a failure term: drop it there too (2026-12-03)
        sig = inspect.signature(t.func).parameters if callable(t.func) else {}
        ft = (t.params or {}).get("fail_terms", sig["fail_terms"].default if "fail_terms" in sig else None)
        if ft and "self_collision" in ft:
            t.params = {**(t.params or {}), "fail_terms": tuple(x for x in ft if x != "self_collision")}
    return cfg, agent


cfg, agent = build()
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
mjm = env.sim.mj_model
robot = env.scene["robot"]
sc = env.scene["self_contact"]
body_name = [mjm.body(i).name for i in range(mjm.nbody)]
geom_body = torch.tensor(mjm.geom_bodyid, device="cuda:0")
robot_bodies = {i for i, n in enumerate(body_name) if n.split("/")[-1] in
                {"base"} | {f"{l}_{p}" for l in ("FL", "FR", "RL", "RR")
                            for p in ("hip_link", "thigh_link", "calf_link", "wheel")}}
is_robot_body = torch.zeros(mjm.nbody, dtype=torch.bool, device="cuda:0")
is_robot_body[list(robot_bodies)] = True
short = lambda i: body_name[i].split("/")[-1].replace("_link", "")  # noqa: E731
tm = env.termination_manager
fall_terms = [t for t in ("fell_over", "base_contact", "bad_root_state") if t in tm.active_terms]
lev = env.scene.terrain.terrain_levels
base_id = robot.find_bodies("base")[0][0]


def pairs_now() -> dict[int, list[tuple[str, str]]]:
    d = env.sim.wp_data
    n = int(wp.to_torch(d.nacon)[0].item())
    if n == 0:
        return {}
    G = wp.to_torch(d.contact.geom)[:n].long()
    W = wp.to_torch(d.contact.worldid)[:n].long()
    D = wp.to_torch(d.contact.dist)[:n]
    b0, b1 = geom_body[G[:, 0]], geom_body[G[:, 1]]
    m = is_robot_body[b0] & is_robot_body[b1] & (D <= 0.0)
    out = collections.defaultdict(list)
    for w, x, y in zip(W[m].tolist(), b0[m].tolist(), b1[m].tolist()):
        out[w].append(tuple(sorted((short(x), short(y)))))
    return out


def kind(e: dict) -> str:
    """calf_hip (stumble collapse), wheel_wheel_same_side (stroke reach), thigh_trunk (turns), other."""
    for x, y in e["pairs"]:
        if x[:2] == y[:2] and {x[3:], y[3:]} == {"calf", "hip"}:
            return "calf_hip"
    for x, y in e["pairs"]:
        if x.endswith("wheel") and y.endswith("wheel") and x[1] == y[1] and x[0] != y[0]:
            return "wheel_wheel_same_side"
    for x, y in e["pairs"]:
        if "base" in (x, y):
            return "thigh_trunk"
    return "other"


results = {}
for ck in a.ckpt:
    runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device="cuda:0")
    runner.load(ck, load_cfg={"actor": True}, strict=False, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")
    obs = venv.get_observations()
    pending = torch.full((a.num_envs,), -1, dtype=torch.long, device="cuda:0")   # steps since first touch, -1 none
    touched = torch.zeros(a.num_envs, dtype=torch.bool, device="cuda:0")          # first touch this episode seen
    ev = {}                                                                       # env -> record of open event
    events, falls_total, steps_moving = [], 0, 0
    for s in range(a.steps):
        with torch.inference_mode():
            obs, rew, done, extras = venv.step(pol(obs))
        fell = torch.zeros(a.num_envs, dtype=torch.bool, device="cuda:0")
        for t in fall_terms:
            fell |= tm.get_term(t).bool()
        falls_total += int(fell.sum()) if s > 50 else 0
        # close open events
        if (pending >= 0).any():
            for i in (pending >= 0).nonzero().squeeze(-1).tolist():
                r = ev[i]
                if fell[i]:
                    r["fell_within_s"] = round(int(pending[i]) * 0.02, 2); pending[i] = -1; events.append(r); ev.pop(i)
                elif bool(done[i]) or int(pending[i]) >= a.horizon:
                    r["fell_within_s"] = None; pending[i] = -1; events.append(r); ev.pop(i)
            pending[pending >= 0] += 1
        touched &= ~done.bool()
        found = (sc.data.found.reshape(a.num_envs, -1) > 0).any(-1)
        new = found & ~touched & ~done.bool()
        touched |= found
        if s <= 50 or not new.any():
            continue
        P = pairs_now()
        g = robot.data.projected_gravity_b
        wb = robot.data.root_link_ang_vel_b
        vb = robot.data.root_link_lin_vel_b
        cmd = env.command_manager.get_command("twist")
        z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        for i in new.nonzero().squeeze(-1).tolist():
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[i, 2])))))
            ev[i] = {"pairs": sorted(set(P.get(i, []))), "tilt_deg": round(tilt, 1),
                     "roll": round(math.degrees(math.atan2(float(g[i, 1]), -float(g[i, 2]))), 1),
                     "pitch": round(math.degrees(math.atan2(-float(g[i, 0]), -float(g[i, 2]))), 1),
                     "roll_rate": round(float(wb[i, 0]), 2), "pitch_rate": round(float(wb[i, 1]), 2),
                     "vx": round(float(vb[i, 0]), 2), "vy": round(float(vb[i, 1]), 2),
                     "cmd": [round(float(x), 2) for x in cmd[i, :3]], "level": int(lev[i]),
                     "z_rel": round(float(z[i]), 3)}
            pending[i] = 0
    for i, r in ev.items():
        r["fell_within_s"] = None; events.append(r)
    moving = a.num_envs * (a.steps - 50)
    results[ck] = {"events": events, "falls_total": falls_total, "robot_steps": moving,
                   "summary": {"robot_steps": moving, **collections.Counter(kind(e) for e in events)}}
    del runner

json.dump(results, open(a.out, "w"), indent=1)
for ck, R in results.items():
    E = R["events"]
    n = len(E); f = sum(1 for e in E if e["fell_within_s"] is not None)
    pc = collections.Counter(p for e in E for p in e["pairs"])
    print(f"\n== {ck}\n  first self-contacts {n} ({1e3 * n / R['robot_steps']:.2f} per 1000 robot-steps); "
          f"followed by a fall within 1 s: {f} ({100 * f / max(1, n):.0f} %); all falls {R['falls_total']}")
    print("  top pairs:", pc.most_common(8))
