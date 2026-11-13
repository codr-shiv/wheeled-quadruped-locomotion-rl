"""Sanity probe of the training-side heading-hold PID + stepping gates (zero actions)."""
import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 256
env = ManagerBasedRlEnv(cfg, device="cuda:0"); env.reset()
term = env.command_manager.get_term("twist")
a = torch.zeros(256, 16, device="cuda:0")
for t in range(120):
    env.step(a)
rm = env.reward_manager
print("wz_raw  |mean|", float(term.wz_raw.abs().mean()), " cmd wz |mean|", float(term.vel_command_b[:, 2].abs().mean()))
print("heading_err |mean|", float(term.heading_err.abs().mean()), "max", float(term.heading_err.abs().max()))
print("cross_track |mean|", float(term.cross_track.abs().mean()))
e = term.heading_err; wz = term.vel_command_b[:, 2]; raw = term.wz_raw
sel = (raw.abs() < 0.05) & (e.abs() > 0.05) & (term.vel_command_b[:, 0].abs() < 0.3)
print("standing-ish envs with error:", int(sel.sum()), " corr(sign): wz*e mean", float((wz[sel] * e[sel]).mean()) if sel.any() else None, "(must be negative)")
for i, n in enumerate(rm.active_terms):
    if n in ("heading_drift", "cross_track", "low_speed_step", "wheel_air_low_speed", "rolling_stance"):
        print(f"  {n:22s} {float(rm._step_reward[:, i].mean()):+.5f}")
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj
print("stepping_needed frac", float(mj.stepping_needed(env, "twist", "terrain_scan").mean()))
