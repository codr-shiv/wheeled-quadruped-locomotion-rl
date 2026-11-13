import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.mujica_env_cfg import _TERRAIN_SUBS, STAIR_COLUMNS
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 96
cfg.scene.terrain.max_init_terrain_level = 19
env = ManagerBasedRlEnv(cfg, device="cpu"); env.reset()
for _ in range(3): env.step(torch.zeros(96, 16, device="cpu"))
t = env.scene.terrain
r = env.scene["robot"]
st = r.data.root_link_state_w.clone() if hasattr(r.data, "root_link_state_w") else None
pos = env.scene.env_origins.clone(); pos[:, 0] += 2.5; pos[:, 2] += 1.2
quat = torch.zeros(96, 4); quat[:, 0] = 1.0
state = torch.cat([pos, quat, torch.zeros(96, 6)], dim=1)
r.write_root_state_to_sim(state)
env.sim.forward(); env.scene.update(dt=env.physics_dt); env.sim.sense(); env.scene.update(dt=env.physics_dt)
env._mujica_smooth_cache = None
sm = mj.terrain_smooth_mask(env)
cmd = env.command_manager.get_command("twist")
names = list(_TERRAIN_SUBS)
print("stair columns:", STAIR_COLUMNS, [names[i] for i in STAIR_COLUMNS])
for c, n in enumerate(names):
    m = t.terrain_types == c
    if m.any():
        lv = t.terrain_levels[m].float()
        hi = m & (t.terrain_levels >= 5)
        print(f"col {c} {n:22s} envs {int(m.sum()):3d}  smooth {float(sm[m].mean()):.2f}  (levels>=5: {float(sm[hi].mean()) if hi.any() else float('nan'):.2f})  max|cmd vx| {float(cmd[m,0].abs().max()):.2f}")
