"""Training-env check of the PID with a trained policy: straight commands, yaw kick at step 150."""
import sys, torch
from dataclasses import asdict
import xterra_loco.mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
task = "xTerra-Mjlab-Velocity-Mujica-Dhav1w"
cfg = load_env_cfg(task); cfg.scene.num_envs = 8
for k in ("push_robot", "base_shove"): cfg.events.pop(k, None)
cfg.scene.terrain.terrain_type = "plane"; cfg.scene.terrain.terrain_generator = None
cfg.curriculum = {}
env = ManagerBasedRlEnv(cfg, device="cuda:0"); agent = load_rl_cfg(task)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(task)(venv, asdict(agent), None, "cuda:0")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
pol = runner.get_inference_policy("cuda:0"); term = env.command_manager.get_term("twist")
vx = torch.tensor([1., 2., 3., 3., 4., 5., 5.5, 5.5], device="cuda:0")
obs = venv.get_observations(); robot = env.scene["robot"]
for t in range(450):
    term.vel_command_b[:, 0] = vx; term.vel_command_b[:, 1] = 0; term.wz_raw[:] = 0; term.time_left[:] = 5.0
    with torch.no_grad(): obs, *_ = venv.step(pol(obs))
    if t == 150:
        v = robot.data.root_link_vel_w.clone(); v[:, 5] += 2.5; robot.write_root_link_velocity_to_sim(v)
    if t in (149, 165, 200, 300, 449):
        print(f"step {t}: heading_err(deg)", [round(float(x) * 57.3, 1) for x in term.heading_err], "| cross_track(m)", [round(float(x), 2) for x in term.cross_track])
print("episode steps", env.episode_length_buf.tolist())
