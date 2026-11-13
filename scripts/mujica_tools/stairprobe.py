import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.mujica_env_cfg import _TERRAIN_SUBS, STAIR_COLUMNS
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 256
cfg.scene.terrain.max_init_terrain_level = 19
env = ManagerBasedRlEnv(cfg, device="cuda:0"); env.reset()
for _ in range(3): env.step(torch.zeros(256, 16, device="cuda:0"))
t = env.scene.terrain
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
