import torch
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Mujica-Dhav1w"); cfg.scene.num_envs = 2
for k in ("push_robot", "base_shove"): cfg.events.pop(k, None)
env = ManagerBasedRlEnv(cfg, device="cuda:0"); env.reset()
sites = SceneEntityCfg("robot", site_names=("FL_axle", "FR_axle", "RL_axle", "RR_axle")); sites.resolve(env.scene)
a = torch.zeros(2, 16, device="cuda:0")
def run(sign, n=25):
    out = []
    for t in range(n):
        a[:, [1, 5, 9, 13]] = sign * 2.0 * (t + 1) / n   # thigh actions ramp (x0.25 rad)
        env.step(a)
        out.append(float(mj.stance_sweep_propulsion(env, "wheels_ground_contact", "twist", sites, speed_gate=-1e9, min_speed=-1e9).mean()))
    return sum(out) / n
for _ in range(30): env.step(a)
print(f"thigh ramp + (axle backward, wheels down): mean stance_sweep {run(+1):+.3f}")
for _ in range(30): a[:] = 0; env.step(a)
print(f"thigh ramp - (axle forward,  wheels down): mean stance_sweep {run(-1):+.3f}")
a[:] = 0
for _ in range(30): env.step(a)
r = [float(mj.stance_sweep_propulsion(env, "wheels_ground_contact", "twist", sites, speed_gate=-1e9, min_speed=-1e9).mean()) for _ in range(5) if env.step(a) is not None]
print(f"legs still: stance_sweep {sum(r)/len(r):+.4f}")
