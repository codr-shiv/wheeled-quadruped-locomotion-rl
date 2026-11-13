import sys, torch
from dataclasses import asdict
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
task = "xTerra-Mjlab-Velocity-Mujica-Dhav1w"
cfg = load_env_cfg(task, play=True) if "play" in load_env_cfg.__code__.co_varnames else load_env_cfg(task)
cfg.scene.num_envs = 6
for k in ("push_robot","base_shove","base_inertia","motor_gains"): cfg.events.pop(k, None)
cfg.scene.terrain.terrain_type = "plane"; cfg.scene.terrain.terrain_generator = None
cfg.curriculum.pop("terrain_levels", None)
cmds = torch.tensor([[2.0,0,0],[3.0,0,0],[3.5,0,0],[4.0,0,0],[5.0,0,0],[7.0,0,0]], device="cuda:0")
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(task)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(task)(venv, asdict(agent), None, "cuda:0")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
pol = runner.get_inference_policy("cuda:0")
term = env.command_manager.get_term("twist")
obs = venv.get_observations()
wz, vx = [], []
for t in range(400):
    term.vel_command_b[:] = cmds
    obs = venv.get_observations()
    with torch.no_grad():
        obs, *_ = venv.step(pol(obs))
    if t > 75:
        d = env.scene["robot"].data
        wz.append(d.root_link_ang_vel_b[:, 2].clone()); vx.append(d.root_link_lin_vel_b[:, 0].clone())
wz = torch.stack(wz).mean(0); vx = torch.stack(vx).mean(0)
for c, a, b in zip(cmds.tolist(), vx.tolist(), wz.tolist()):
    print(f"cmd vx {c[0]:+.1f} wz {c[2]:+.1f}  ->  vx {a:+.2f}  wz {b:+.2f}")
