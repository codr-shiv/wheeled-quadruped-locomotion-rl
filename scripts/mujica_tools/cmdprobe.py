import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 512
env = ManagerBasedRlEnv(cfg, device="cuda:0"); env.reset()
a = torch.zeros(512, env.action_manager.total_action_dim, device="cuda:0")
for _ in range(5): obs, *_ = env.step(a)
c = env.command_manager.get_command("twist")
print("cmd ranges:", env.command_manager.get_term("twist").cfg.ranges)
print("|wz| mean", float(c[:,2].abs().mean()), " frac |wz|>0.3:", float((c[:,2].abs()>0.3).float().mean()))
print("|vx| mean", float(c[:,0].abs().mean()))
H=6; act = obs["actor"]
print("actor obs command block (first env, 6 frames x 3):", act[0, :18].view(6,3).tolist()[-1], "vs cmd", c[0].tolist())
