"""Controlled physics test of the Terrain.py fall mode: a 250 N, 0.1 s lateral shove on the base (Terrain.py's
gamma-1 shove), applied once per robot at a random time while driving straight at speed with the 10 kg corner
payload (+7, +7, +14 cm), flat plane, nominal DR. Records, at the shove onset, how many wheels touch the ground,
the speed and the shove side (toward / away from the payload corner), and whether the robot fails within 2 s.
--obs-x forces the policy's forward command (e.g. 3.5 = roll on wheels, 5.5 = stroke).
usage: shove_test.py --ckpt C --obs-x 5.5 [--force 250] [--kg 10] [--num-envs 1024] --out J"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import argparse, dataclasses as dc, json, os
from dataclasses import asdict
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-Dhav1w-E2E-S5")
ap.add_argument("--ckpt", required=True); ap.add_argument("--obs-x", type=float, required=True)
ap.add_argument("--force", type=float, default=250.0); ap.add_argument("--kg", default="10")
ap.add_argument("--num-envs", type=int, default=1024); ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--terrain", default="flat", help="flat | boxes | random_rough (all difficulty rows)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
import mjlab.tasks  # noqa
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
cfg = load_env_cfg(a.task); agent = load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs; cfg.seed = a.seed; cfg.episode_length_s = 1e4
bi = cfg.events["base_inertia"]
p = ({**bi.params, "alpha_range": (0.431, 0.431), "t1_range": (0.0405, 0.0405), "t2_range": (0.0405, 0.0405),
      "t3_range": (0.081, 0.081), "zero_frac": 0.0, "corner_frac": 0.0} if a.kg == "10" else
     {**bi.params, "zero_frac": 1.0, "corner_frac": 0.0})
cfg.events["base_inertia"] = dc.replace(bi, mode="startup", interval_range_s=None, params=p)
tw = cfg.commands["twist"]
tw.ranges.lin_vel_x = (a.obs_x, a.obs_x); tw.ranges.lin_vel_y = (0.0, 0.0); tw.ranges.ang_vel_z = (0.0, 0.0)
tw.resampling_time_range = (1e4, 1e4)
for k in ("rel_standing_envs", "rel_atcap_envs", "rel_turn_envs", "rel_step_envs", "rel_probe_envs"):
    if hasattr(tw, k): setattr(tw, k, 0.0)
if getattr(tw.ranges, "heading", None) is not None: tw.ranges.heading = (0.0, 0.0)
cfg.curriculum.pop("command_levels", None)
if a.terrain == "flat":
    cfg.scene.terrain.terrain_type = "plane"; cfg.scene.terrain.terrain_generator = None
else:
    g = cfg.scene.terrain.terrain_generator
    keep = [k for k in g.sub_terrains if k.startswith(a.terrain)]
    g.sub_terrains = {k: dc.replace(g.sub_terrains[k], proportion=1.0 / len(keep)) for k in keep}
    cfg.scene.terrain.max_init_terrain_level = g.num_rows - 1
cfg.curriculum.pop("terrain_levels", None); cfg.terminations.pop("off_grid", None)
ev = cfg.events["xt_adr_sample"]; ev.params = {**ev.params, "p_ref": 1.0, "ref_all_nominal": True, "p_b": 0.0}
for k in ("encoder_bias", "wheel_friction", "omni_forces"): cfg.events.pop(k, None)
dev = "cuda:0"
env = ManagerBasedRlEnv(cfg=cfg, device=dev); venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(a.task)(venv, asdict(agent), log_dir=None, device=dev)
runner.load(a.ckpt, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
robot = env.scene["robot"]; sens = env.scene["wheels_ground_contact"]; n = a.num_envs
bid = robot.find_bodies("base")[0]
dt_ = env.step_dt
t_shove = 3.0 + 2.0 * torch.rand(n, device=dev)                      # once per robot, 3-5 s after start
side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)      # +1 = +Y = toward the payload corner (+7 cm)
F = torch.zeros(n, len(bid), 3, device=dev); T = torch.zeros_like(F)
alive = torch.ones(n, dtype=torch.bool, device=dev); fail_t = torch.full((n,), 1e9, device=dev)
fail_kind = torch.full((n,), -1, dtype=torch.long, device=dev); KINDS = ("fell_over", "self_collision", "base_contact", "bad_root_state")
c_on = torch.full((n,), -1.0, device=dev); v_on = torch.zeros(n, device=dev); rec = torch.zeros(n, dtype=torch.bool, device=dev)
obs = venv.get_observations()
for s in range(int(7.5 / dt_)):
    t = s * dt_
    on = (t >= t_shove) & (t < t_shove + 0.10)
    F.zero_(); F[:, 0, 1] = torch.where(on, side * a.force, 0.0)
    robot.write_external_wrench_to_sim(F, T, env_ids=None, body_ids=bid)
    new = on & ~rec
    if new.any():
        found = sens.data.found.reshape(n, -1)[:, :4] > 0
        c_on[new] = found[new].float().sum(-1); v_on[new] = robot.data.root_link_lin_vel_b[new, 0]; rec |= new
    with torch.inference_mode():
        obs, rew, dones, ext = venv.step(pol(obs))
    tm = env.termination_manager
    failed = torch.zeros(n, dtype=torch.bool, device=dev)
    for k in ("fell_over", "self_collision", "base_contact", "bad_root_state"):
        if k in tm.active_terms: failed |= tm.get_term(k)
    newf = failed & alive & rec
    fail_t[newf] = t
    for j, k in enumerate(KINDS):
        if k in tm.active_terms: fail_kind[newf & tm.get_term(k).bool() & (fail_kind < 0)] = j
    alive &= ~dones.bool()
ok = rec
fail = (fail_t <= t_shove + 2.0) & ok
pre = (~rec) | (fail_t < t_shove)                                    # failed before the shove: excluded
use = ok & ~pre
res = {"ckpt": a.ckpt, "obs_x": a.obs_x, "force": a.force, "kg": a.kg, "terrain": a.terrain, "n": int(use.sum()),
       "vx_at_shove": float(v_on[use].mean()), "fail_rate": float(fail[use].float().mean()), "by_contacts": {}, "by_side": {}}
nos = use & ~rec  # placeholder
base = torch.zeros(n, dtype=torch.bool, device=dev)
res["fail_rate_any_2s_window_noshove_ref"] = None
for c in range(5):
    m = use & (c_on == c)
    if m.sum() > 0: res["by_contacts"][c] = [int(m.sum()), float(fail[m].float().mean())]
for nm, sg in (("toward_payload", 1.0), ("away", -1.0)):
    m = use & (side == sg); res["by_side"][nm] = [int(m.sum()), float(fail[m].float().mean())]
res["fail_by_kind"] = {k: float((fail & (fail_kind == j))[use].float().mean()) for j, k in enumerate(KINDS)}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res))
