"""Counterfactual training-reward test for the high-command give-up (section 12, stage 4 diagnosis).

The ENV command (what the training reward scores) is fixed at --cmd; the POLICY sees min(cmd, --obs-max) on its
command input, exactly like the export clamp. With the same env command, --obs-max <= the stroke limit makes the
policy STROKE, a high --obs-max makes it ROLL (give-up mode); comparing the two answers "is give-up reward-optimal
under the training reward?". Mean policy, terrain / DR / payload selectable.
  per-term reward per second of robots alive at that step; 'return_rate' = mean over ALL robots of their reward
  accumulated until their first termination / window (a fall forfeits the rest: the real cost of falling).
usage: reward_breakdown.py --ckpt C --cmd 6.5 --obs-max 6.0 [--kg 10|0|train] [--dr nominal|train]
       [--terrain flat|train] [--num-envs 512] [--steps 1000] --out J"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse, dataclasses as dc, json, os
from dataclasses import asdict
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S5")
ap.add_argument("--ckpt", required=True); ap.add_argument("--cmd", type=float, required=True)
ap.add_argument("--obs-max", type=float, default=99.0)
ap.add_argument("--obs-x", type=float, default=None, help="policy sees this forward command whatever the env command (forces ROLL mode)")
ap.add_argument("--kg", default="10"); ap.add_argument("--dr", default="nominal"); ap.add_argument("--terrain", default="flat")
ap.add_argument("--num-envs", type=int, default=512); ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--warm", type=int, default=150); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import mjlab.tasks  # noqa
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
cfg = load_env_cfg(a.task); agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs; cfg.seed = a.seed
cfg.episode_length_s = 1e4                                  # no time-outs inside the window
bi = cfg.events["base_inertia"]
if a.kg == "10":
    p = {**bi.params, "alpha_range": (0.431, 0.431), "t1_range": (0.0405, 0.0405), "t2_range": (0.0405, 0.0405),
         "t3_range": (0.081, 0.081), "zero_frac": 0.0, "corner_frac": 0.0}
elif a.kg == "0":
    p = {**bi.params, "zero_frac": 1.0, "corner_frac": 0.0}
else:
    p = dict(bi.params)                                     # training payload distribution
cfg.events["base_inertia"] = dc.replace(bi, mode="startup", interval_range_s=None, params=p)
tw = cfg.commands["twist"]
tw.ranges.lin_vel_x = (a.cmd, a.cmd); tw.ranges.lin_vel_y = (0.0, 0.0); tw.ranges.ang_vel_z = (0.0, 0.0)
tw.resampling_time_range = (1e4, 1e4)
for k in ("rel_standing_envs", "rel_atcap_envs", "rel_turn_envs", "rel_step_envs", "rel_probe_envs"):
    if hasattr(tw, k): setattr(tw, k, 0.0)
if getattr(tw.ranges, "heading", None) is not None: tw.ranges.heading = (0.0, 0.0)
cfg.curriculum.pop("command_levels", None)
g = cfg.scene.terrain.terrain_generator
if a.terrain == "flat":                                     # infinite plane: no off-grid resets at 6 m/s
    cfg.scene.terrain.terrain_type = "plane"; cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.pop("terrain_levels", None); cfg.terminations.pop("off_grid", None)
elif a.terrain != "train":
    keep = [k for k in g.sub_terrains if a.terrain in k]
    g.sub_terrains = {k: dc.replace(g.sub_terrains[k], proportion=1.0 / len(keep)) for k in keep}
    cfg.scene.terrain.max_init_terrain_level = g.num_rows - 1
    cfg.curriculum.pop("terrain_levels", None)
ev = cfg.events["xt_adr_sample"]
if a.dr == "nominal":
    ev.params = {**ev.params, "p_ref": 1.0, "ref_all_nominal": True, "p_b": 0.0}
    for k in ("encoder_bias", "wheel_friction"):
        cfg.events.pop(k, None)
else:
    ev.params = {**ev.params, "p_ref": 0.0, "p_b": 0.0}     # every robot on the full frozen DR
cfg.events.pop("omni_forces", None)
ot = cfg.observations["actor"].terms["command"]
_f, OM, OX = ot.func, a.obs_max, a.obs_x
def _clamped(env, **kw):
    c = _f(env, **kw).clone()
    c[:, 0] = c[:, 0].clamp(max=OM) if OX is None else torch.full_like(c[:, 0], OX)
    return c
cfg.observations["actor"].terms["command"] = dc.replace(ot, func=_clamped)
dev = "cuda:0"
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device=dev)
runner.load(a.ckpt, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
rm = env.reward_manager; robot = env.scene["robot"]; n = a.num_envs
names = list(rm._term_names); tot = torch.zeros(len(names), device=dev); cnt = 0; vx = 0.0
alive = torch.ones(n, dtype=torch.bool, device=dev); ret = torch.zeros(n, device=dev)
SH = ("prog_abs", "kx_s10", "kx_s15", "kx_s20", "v_hist")          # shadow (unscored) candidate terms
sh = {k: 0.0 for k in SH[:-1]}; vh = torch.zeros(40, device=dev)
why = {}
obs = venv.get_observations()
for s in range(a.steps):
    with torch.inference_mode():
        obs, rew, dones, _ = venv.step(policy(obs))
        d = dones.bool()
        if s < a.warm:
            alive[:] = True; continue
        m = alive & ~d
        tot += rm._step_reward[m].sum(0) * env.step_dt; cnt += int(m.sum())
        ret += torch.where(m, rew, torch.zeros_like(rew))
        vx += float(robot.data.root_link_lin_vel_b[m, 0].sum())
        cx = env.command_manager.get_command("twist")[m, 0]; vb = robot.data.root_link_lin_vel_b[m, 0]
        e2 = torch.square(cx - vb)
        sh["prog_abs"] += float(torch.minimum(vb.clamp_min(0.0), cx).sum())
        for k, sg in (("kx_s10", 1.0), ("kx_s15", 1.5), ("kx_s20", 2.0)):
            sh[k] += float(torch.exp(-e2 / sg ** 2).sum())
        vh += torch.histc(vb, bins=40, min=0.0, max=8.0)
        if "off_grid" in env.termination_manager.active_terms:   # leaving the tile grid is not a failure
            og = env.termination_manager.get_term("off_grid") & alive
            alive &= ~og; m &= ~og
        for t in env.termination_manager.active_terms:
            k = int((env.termination_manager.get_term(t) & alive).sum())
            if k: why[t] = why.get(t, 0) + k
        alive &= ~d
W = (a.steps - a.warm) * env.step_dt
per = {nm: float(t) / max(cnt, 1) / env.step_dt for nm, t in zip(names, tot)}    # reward per second while alive
res = {"ckpt": a.ckpt, "cmd": a.cmd, "obs_max": a.obs_max, "obs_x": a.obs_x, "kg": a.kg, "dr": a.dr, "terrain": a.terrain,
       "vx_mean": vx / max(cnt, 1), "window_s": W, "terminated_frac": float((~alive).float().mean()), "terminations": why,
       "alive_rate": sum(per.values()), "shadow": {k: v / max(cnt, 1) for k, v in sh.items()},
       "v_hist": vh.tolist(), "return_rate": float(ret.mean()) / W, "terms": per}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "terms"}))
for nm, v in sorted(per.items(), key=lambda x: -abs(x[1]))[:16]: print(f"  {nm:28s} {v:+.3f}")
