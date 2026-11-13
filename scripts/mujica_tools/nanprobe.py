"""Find which observation term produces NaN: roll the policy and check each term per step."""
import sys, torch
from dataclasses import asdict
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
task = "xTerra-Mjlab-Velocity-Mujica-Dhav1w"
cfg = load_env_cfg(task); cfg.scene.num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
env = ManagerBasedRlEnv(cfg, device="cuda:0"); agent = load_rl_cfg(task)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(task)(venv, asdict(agent), None, "cuda:0")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
pol = runner.get_inference_policy("cuda:0")
# max out the terrain curriculum so the hardest tiles are present
tg = env.scene.terrain
if getattr(tg, "terrain_levels", None) is not None and hasattr(tg, "max_terrain_level"):
    tg.terrain_levels[:] = torch.randint_like(tg.terrain_levels, 0, tg.max_terrain_level)
obs = venv.get_observations(); om = env.observation_manager; robot = env.scene["robot"]
found = 0
for t in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3000):
    with torch.no_grad():
        obs, r, d, ex = venv.step(pol(obs))
    bad_q = ~torch.isfinite(robot.data.root_link_pos_w).all(1)
    for g in ("critic", "actor", "estimator"):
        x = obs[g] if g in obs.keys() else None
        if x is None: continue
        bad = ~torch.isfinite(x.reshape(x.shape[0], -1)).all(1)
        if bad.any():
            ids = bad.nonzero().flatten()[:5]
            names = om.active_terms[g]
            comp = om.compute_group(g, update_history=False) if hasattr(om, "compute_group") else None
            print(f"step {t} group {g}: {int(bad.sum())} envs NaN, root nonfinite {int(bad_q.sum())}, ids {ids.tolist()}")
            for nm in names:
                v = om._group_obs_term_cfgs[g][names.index(nm)].func(env, **om._group_obs_term_cfgs[g][names.index(nm)].params)
                nb = (~torch.isfinite(v.reshape(v.shape[0], -1))).any(1)
                if nb.any(): print("   term", nm, "NaN envs", int(nb.sum()))
            tt = getattr(tg, "terrain_types", None)
            if tt is not None: print("   terrain types", tt[ids].tolist(), "levels", tg.terrain_levels[ids].tolist())
            print("   root z", robot.data.root_link_pos_w[ids, 2].tolist(), "rew", r[ids].tolist())
            found += 1
    if found >= 3: break
    if not torch.isfinite(r).all(): print(f"step {t}: reward NaN in {int((~torch.isfinite(r)).sum())} envs")
print("done at step", t, "found", found)
