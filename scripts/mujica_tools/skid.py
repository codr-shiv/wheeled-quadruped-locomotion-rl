import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 4
for k in ("push_robot", "base_shove"): cfg.events.pop(k, None)
env = ManagerBasedRlEnv(cfg, device="cuda:0"); env.reset()
# per env: differential wheel speed target (rad/s) = 5 * action
diffs = torch.tensor([0.0, 1.0, 3.0, 6.0], device="cuda:0")
a = torch.zeros(4, 16, device="cuda:0")
for i, d in enumerate(diffs):
    a[i, [3, 11]] = -d   # FL, RL wheels
    a[i, [7, 15]] = +d   # FR, RR wheels
wz = []
for t in range(150):
    env.step(a)
    if t > 50: wz.append(env.scene["robot"].data.root_link_ang_vel_b[:, 2].clone())
w = torch.stack(wz).mean(0)
wv = env.scene["robot"].data.joint_vel[:, [3, 7, 11, 15]]
for i in range(4):
    print(f"wheel diff action ±{float(diffs[i]):.0f} (target ±{5*float(diffs[i]):.0f} rad/s) -> yaw rate {float(w[i]):+.3f} rad/s ; wheel speeds {[round(float(x),1) for x in wv[i]]}")
