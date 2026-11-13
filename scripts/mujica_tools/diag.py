"""Per-loss-term gradient diagnosis for the MUJICA trainer.

usage: python diag.py [checkpoint|none] [num_envs]
"""
import sys
from dataclasses import asdict

import torch
import torch.nn.functional as F

import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

ckpt = sys.argv[1] if len(sys.argv) > 1 else "none"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
task = "xTerra-Mjlab-Velocity-Mujica-Dhav1w"
cfg = load_env_cfg(task)
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = load_rl_cfg(task)
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(task)(venv, asdict(agent), None, "cuda:0")
alg = runner.alg
if ckpt != "none":
    runner.load(ckpt, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    import torch as _t
    alg.cost_kappa = _t.tensor(_t.load(ckpt, weights_only=False)["mujica"]["cost_kappa"], device="cuda:0")

# rollout (2 x 24 steps, keep the second)
obs = venv.get_observations().to("cuda:0")
alg.train_mode()
rew_terms = {}
for rep in range(2):
    with torch.inference_mode():
        for _ in range(agent.num_steps_per_env):
            a = alg.act(obs)
            obs, r, d, ex = venv.step(a)
            alg.process_env_step(obs, r, d, ex)
            if rep == 1:
                rm = env.reward_manager
                for i, name in enumerate(rm.active_terms):
                    rew_terms[name] = rew_terms.get(name, 0.0) + float(rm._step_reward[:, i].mean())
        alg.compute_returns(obs)
    if rep == 0:
        alg.storage.clear(); alg._cost_sum.zero_(); alg._cost_count = 0

st = alg.storage
print("\n=== per-step reward terms (mean over envs, summed over 24 steps, already x weight x dt) ===")
for k, v in sorted(rew_terms.items(), key=lambda kv: kv[1]):
    print(f"  {k:24s} {v:+.4f}")
mean_cost = alg._cost_sum / alg._cost_count
viol = mean_cost - alg.cost_limits
print("\n=== constraints ===")
for i, nme in enumerate(alg.cost_names):
    print(f"  {nme:22s} rate {float(mean_cost[i]):.4f}  limit {float(alg.cost_limits[i]):.4f}  viol {float(viol[i]):+.4f}  kappa {float(alg.cost_kappa[i]):.2f}")

# one big minibatch
T, N = st.num_transitions_per_env, st.num_envs
idx = torch.randperm(T * N, device="cuda:0")[: min(T * N, 8192)]
ob = st.observations.flatten(0, 1)[idx]
act = st.actions.flatten(0, 1)[idx]
oldlp = st.actions_log_prob.flatten(0, 1)[idx].squeeze(-1)
adv = st.advantages.flatten(0, 1)[idx].squeeze(-1)
cadv = st.cost_advantages.flatten(0, 1)[idx]
actor = alg.actor
params = [p for p in actor.mlp.parameters()] + [actor.distribution.std_param]

def gnorm(loss):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))

_, est = actor.forward_with_estimates(ob, stochastic_output=True)
logp = actor.get_output_log_prob(act)
ent = actor.output_entropy.mean()
ratio = torch.exp(logp - oldlp)
rc = ratio.clamp(0.8, 1.2)
surr = torch.max(-adv * ratio, -adv * rc).mean()
print("\n=== gradient norms on the policy (actor MLP + std) ===")
print(f"  reward surrogate          {gnorm(surr):.4f}")
print(f"  entropy x coef            {gnorm(-alg.entropy_coef * ent):.4f}")
for i, nme in enumerate(alg.cost_names):
    cs = torch.max(cadv[:, i] * ratio, cadv[:, i] * rc).mean()
    on = float(mean_cost[i] > 0) * float((cs + viol[i]) > 0)
    pen = alg.cost_kappa[i] * F.relu(cs + viol[i]) * float(mean_cost[i] > 0)
    print(f"  p3o {nme:21s} {gnorm(pen) if on else 0.0:.4f}   (gate {'ON' if on else 'off'})")
if alg.mirror is not None:
    mu = actor.output_mean
    ob_m = ob.clone(); ob_m["actor"] = alg.mirror.obs(ob["actor"])
    ml = F.mse_loss(actor.action_mean(ob_m), alg.mirror.actions(mu).detach())
    print(f"  mirror x {alg.mirror_loss_coef}            {gnorm(alg.mirror_loss_coef * ml):.4f}   (loss {float(ml):.4f})")
cmd = env.command_manager.get_command("twist")
v = env.scene["robot"].data.root_link_lin_vel_b
print(f"\ncommand |vx| mean {float(cmd[:,0].abs().mean()):.2f}  achieved vx mean {float(v[:,0].mean()):.3f}  std(action)={actor.output_std.mean().item():.2f}")
mu_all = st.actions.flatten(0, 1)
with torch.no_grad():
    m = actor.action_mean(st.observations.flatten(0, 1)[idx])
print("action mean |mu| per dim:", [round(float(x), 2) for x in m.abs().mean(0)])
print("sampled |a| per dim     :", [round(float(x), 2) for x in act.abs().mean(0)])
