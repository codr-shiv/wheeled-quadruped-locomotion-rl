"""MUJICA trainer: PPO reward objective + P3O constraint penalty + state estimation.

Implements, on top of rsl_rl 5.4's runner contract (``act`` /
``process_env_step`` / ``compute_returns`` / ``update`` / ``save`` / ``load``):

* **Asymmetric actor-critic** (paper Sec. IV-B): the actor sees only the
  deployed proprioceptive history (+ skill indicator); the reward critic and the
  constraint critic see the privileged ``critic`` group.
* **P3O** (Zhang et al. 2022, paper Eq. 8-10)::

      L = L^CLIP_R + kappa * sum_i max(0, L^CLIP_Ci + (1 - gamma)(J_Ci - delta_i))
      L^CLIP_Ci = E[ max(r * A_Ci, clip(r, 1-eps, 1+eps) * A_Ci) ]

  Costs are per-step indicator/rate signals read from the env's metrics manager
  (computed after rewards and BEFORE resets, so they belong to the transition).
  ``cost_limits`` are per-step rates ``d_i``; with ``delta_i = d_i / (1-gamma)``
  the gate ``(1-gamma)(J_Ci - delta_i)`` equals ``mean_cost_i - d_i``, estimated
  on the current rollout. Cost advantages get their own GAE and are normalized
  per constraint; the constraint critic has one head per constraint.
* **State estimator** (Sec. IV-A, Eq. 6-7)::

      L_Estimate = MSE(v, v_hat) + BCE(c, c_hat) + MSE(u, u_hat) + L_SwAV(e, e_hat)

  ``e`` comes from the reference encoder applied to the SUCCESSOR observation
  ``o_{t+1}`` (rollout step t+1; the bootstrap observation for the last step);
  transitions that ended an episode are masked out of the SwAV term because
  their stored successor belongs to the next episode (mjlab auto-reset).
  The estimator has its own optimizer; by default its features enter the actor
  detached (HIM / DreamWaQ practice), so the RL gradient never corrupts it.
* **Mirror loss** (optional): sagittal-plane equivariance of the action mean,
  the anti-drift regularizer (see ``symmetry.py``).
"""

from __future__ import annotations

from collections.abc import Generator
from itertools import chain
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.utils import resolve_obs_groups, resolve_optimizer

from .networks import MujicaActor, ReferenceEncoder, SwAVLoss
from .symmetry import MirrorOperator


# --------------------------------------------------------------------------- #
# Env plumbing helpers
# --------------------------------------------------------------------------- #
def _unwrapped(env):
    return getattr(env, "unwrapped", env)


def group_term_layout(env, group: str) -> tuple[list[str], list[int]]:
    """(term names, flat widths) of an observation group, in concatenation order."""
    om = _unwrapped(env).observation_manager
    names = list(om.active_terms[group])
    dims = []
    for d in om.group_obs_term_dim[group]:
        n = 1
        for x in d if isinstance(d, (tuple, list)) else (d,):
            n *= int(x)
        dims.append(n)
    return names, dims


def group_history_length(env, group: str) -> int:
    cfg = _unwrapped(env).cfg.observations[group]
    return int(getattr(cfg, "history_length", None) or 1)


class MetricsCostReader:
    """Reads per-step constraint costs from the env's metrics manager.

    mjlab's ``ManagerBasedRlEnv.step`` computes metrics right after rewards and
    before auto-reset, so ``_step_values`` holds the values of the transition
    that just happened even for envs that terminated in it.
    """

    def __init__(self, env, names: list[str]) -> None:
        uenv = _unwrapped(env)
        mm = uenv.metrics_manager
        active = list(getattr(mm, "active_terms", []))
        missing = [n for n in names if n not in active]
        if missing:
            raise KeyError(
                f"constraint cost terms {missing} are not metrics terms of the env "
                f"(active metrics: {active}). Declare them in env_cfg.metrics."
            )
        if not hasattr(mm, "_step_values"):
            raise RuntimeError("this mjlab MetricsManager has no _step_values buffer")
        self._mm = mm
        self._idx = torch.tensor([active.index(n) for n in names], dtype=torch.long, device=uenv.device)
        self.names = list(names)

    def read(self) -> torch.Tensor:
        return self._mm._step_values.index_select(1, self._idx)


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
class MujicaTransition:
    def __init__(self) -> None:
        self.observations: TensorDict | None = None
        self.actions: torch.Tensor | None = None
        self.rewards: torch.Tensor | None = None
        self.costs: torch.Tensor | None = None
        self.dones: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.cost_values: torch.Tensor | None = None
        self.actions_log_prob: torch.Tensor | None = None
        self.distribution_params: tuple[torch.Tensor, ...] | None = None

    def clear(self) -> None:
        self.__init__()


class MujicaRolloutStorage:
    """rsl_rl RolloutStorage + per-constraint cost channels."""

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        num_costs: int,
        device: str = "cpu",
    ) -> None:
        T, N, K = int(num_transitions_per_env), int(num_envs), int(num_costs)
        self.device = device
        self.num_transitions_per_env = T
        self.num_envs = N
        self.num_costs = K
        self.observations = TensorDict(
            {k: torch.zeros(T, *v.shape, dtype=v.dtype, device=device) for k, v in obs.items()},
            batch_size=[T, N],
            device=device,
        )
        z = lambda *s: torch.zeros(T, N, *s, device=device)  # noqa: E731
        self.actions = z(*actions_shape)
        self.rewards = z(1)
        self.dones = z(1).byte()
        self.values = z(1)
        self.returns = z(1)
        self.advantages = z(1)
        self.actions_log_prob = z(1)
        self.costs = z(K)
        self.cost_values = z(K)
        self.cost_returns = z(K)
        self.cost_advantages = z(K)
        self.distribution_params: tuple[torch.Tensor, ...] | None = None
        self.step = 0

    def add_transition(self, t: MujicaTransition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding new transitions.")
        s = self.step
        self.observations[s].copy_(t.observations)
        self.actions[s].copy_(t.actions)
        self.rewards[s].copy_(t.rewards.view(-1, 1))
        self.dones[s].copy_(t.dones.view(-1, 1))
        self.values[s].copy_(t.values)
        self.actions_log_prob[s].copy_(t.actions_log_prob.view(-1, 1))
        if self.num_costs:
            self.costs[s].copy_(t.costs)
            self.cost_values[s].copy_(t.cost_values)
        if self.distribution_params is None:
            self.distribution_params = tuple(
                torch.zeros(self.num_transitions_per_env, *p.shape, device=self.device)
                for p in t.distribution_params  # type: ignore[union-attr]
            )
        for i, p in enumerate(t.distribution_params):  # type: ignore[arg-type]
            self.distribution_params[i][s].copy_(p)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def mini_batch_indices(self, num_mini_batches: int, num_epochs: int) -> Generator[torch.Tensor, None, None]:
        batch_size = self.num_envs * self.num_transitions_per_env
        mini = batch_size // num_mini_batches
        for _ in range(num_epochs):
            perm = torch.randperm(num_mini_batches * mini, device=self.device)
            for i in range(num_mini_batches):
                yield perm[i * mini : (i + 1) * mini]


# --------------------------------------------------------------------------- #
# Algorithm
# --------------------------------------------------------------------------- #
_EST_TERM_DEFAULTS = {
    "vel": "est_lin_vel",
    "contact": "est_contact",
    "clearance": "est_clearance",
    "reference": "est_reference",
}


class MujicaP3O:
    """PPO + P3O + MUJICA state estimator (see module docstring)."""

    actor: MujicaActor
    critic: MLPModel

    def __init__(
        self,
        actor: MujicaActor,
        critic: MLPModel,
        cost_critic: MLPModel | None,
        storage: MujicaRolloutStorage,
        *,
        env=None,
        # --- PPO ---
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        # --- P3O constraints ---
        cost_names: tuple[str, ...] | list[str] = (),
        cost_limits: tuple[float, ...] | list[float] = (),
        cost_kappa: float | tuple[float, ...] | list[float] = 1.0,
        cost_kappa_max: float | None = None,
        cost_kappa_growth: float = 1.0,
        cost_gamma: float | None = None,
        cost_lam: float | None = None,
        cost_value_loss_coef: float = 1.0,
        # --- estimator ---
        estimator_group: str = "estimator",
        estimator_terms: dict[str, str] | None = None,
        estimator_learning_rate: float = 1e-3,
        estimator_max_grad_norm: float = 10.0,
        estimator_loss_weights: dict[str, float] | None = None,
        reference_encoder_cfg: dict[str, Any] | None = None,
        swav_cfg: dict[str, Any] | None = None,
        # --- symmetry ---
        mirror_loss_coef: float = 0.0,
        # --- rsl_rl plumbing (accepted, must be off) ---
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        device: str = "cpu",
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        if rnd_cfg:
            raise ValueError("MujicaP3O does not support RND.")
        if symmetry_cfg:
            raise ValueError("Use mirror_loss_coef (MUJICA mirror loss), not rsl_rl symmetry_cfg.")
        if multi_gpu_cfg is not None:
            raise ValueError("MujicaP3O is single-GPU.")
        self.device = device
        self.is_multi_gpu = False
        self.rnd = None
        self.symmetry = None
        self.intrinsic_rewards = None

        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.cost_critic = cost_critic.to(device) if cost_critic is not None else None
        self._raw_actor = self.actor
        self._raw_critic = self.critic
        self.storage = storage
        self.transition = MujicaTransition()
        self._env = env

        # PPO hyper-parameters
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.learning_rate = float(learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.schedule = schedule
        self.desired_kl = desired_kl
        self.normalize_advantage_per_mini_batch = bool(normalize_advantage_per_mini_batch)

        # Constraints
        self.cost_names = list(cost_names)
        self.num_costs = len(self.cost_names)
        if len(cost_limits) != self.num_costs:
            raise ValueError(f"cost_limits {list(cost_limits)} must match cost_names {self.cost_names}")
        if self.num_costs and self.cost_critic is None:
            raise ValueError("constraints configured but no cost critic")
        self.cost_limits = torch.tensor(list(cost_limits), dtype=torch.float32, device=device)
        kappa = (
            [float(cost_kappa)] * self.num_costs
            if isinstance(cost_kappa, (int, float))
            else [float(k) for k in cost_kappa]
        )
        if len(kappa) != self.num_costs:
            raise ValueError("cost_kappa must be a scalar or one value per constraint")
        self.cost_kappa = torch.tensor(kappa, dtype=torch.float32, device=device)
        self.cost_kappa_max = cost_kappa_max
        self.cost_kappa_growth = float(cost_kappa_growth)
        self.cost_gamma = float(cost_gamma if cost_gamma is not None else gamma)
        self.cost_lam = float(cost_lam if cost_lam is not None else lam)
        self.cost_value_loss_coef = float(cost_value_loss_coef)
        self.cost_reader = MetricsCostReader(env, self.cost_names) if (self.num_costs and env is not None) else None
        self._cost_sum = torch.zeros(self.num_costs, device=device)
        self._cost_count = 0

        # Estimator targets: slices of the estimator obs group
        self.estimator_group = estimator_group
        terms = {**_EST_TERM_DEFAULTS, **(estimator_terms or {})}
        self.est_slices: dict[str, slice] = {}
        if env is not None and estimator_group in _unwrapped(env).observation_manager.active_terms:
            names, dims = group_term_layout(env, estimator_group)
            off = 0
            layout = {}
            for n, d in zip(names, dims):
                layout[n] = slice(off, off + d)
                off += d
            for key, term in terms.items():
                if term not in layout:
                    raise KeyError(f"estimator target term '{term}' ({key}) not in group '{estimator_group}': {names}")
                self.est_slices[key] = layout[term]
        w = {"vel": 1.0, "contact": 1.0, "clearance": 1.0, "swav": 1.0}
        w.update(estimator_loss_weights or {})
        self.est_w = w

        ref_dim = (
            self.est_slices["reference"].stop - self.est_slices["reference"].start
            if "reference" in self.est_slices
            else None
        )
        latent_dim = actor.estimator.latent_dim
        self.reference_encoder = (
            ReferenceEncoder(ref_dim, latent_dim=latent_dim, **(reference_encoder_cfg or {})).to(device)
            if ref_dim
            else None
        )
        self.swav = SwAVLoss(latent_dim=latent_dim, **(swav_cfg or {})).to(device) if ref_dim else None
        self._last_obs: TensorDict | None = None

        # Optimizers: RL params vs estimator params
        rl_params = list(self.actor.policy_parameters()) + list(self.critic.parameters())
        if self.cost_critic is not None:
            rl_params += list(self.cost_critic.parameters())
        self.optimizer = resolve_optimizer(optimizer)(rl_params, lr=learning_rate)  # type: ignore[operator]
        self._rl_params = rl_params
        est_params = list(self.actor.estimator.parameters())
        if self.reference_encoder is not None:
            est_params += list(self.reference_encoder.parameters()) + list(self.swav.parameters())  # type: ignore[union-attr]
        self.estimator_optimizer = torch.optim.Adam(est_params, lr=estimator_learning_rate)
        self._est_params = est_params
        self.estimator_max_grad_norm = float(estimator_max_grad_norm)

        # Mirror loss
        self.mirror_loss_coef = float(mirror_loss_coef)
        self.mirror: MirrorOperator | None = None
        if self.mirror_loss_coef > 0.0:
            if env is None:
                raise ValueError("mirror loss needs the env to resolve the actor obs layout")
            names, dims = group_term_layout(env, actor.history_group)
            h = group_history_length(env, actor.history_group)
            self.mirror = MirrorOperator(
                names, [d // h for d in dims], h, num_actions=actor.output_dim, device=device
            )

    # ------------------------------------------------------------- rollout
    def act(self, obs: TensorDict) -> torch.Tensor:
        t = self.transition
        t.actions = self.actor(obs, stochastic_output=True).detach()
        t.values = self.critic(obs).detach()
        if self.cost_critic is not None:
            t.cost_values = self.cost_critic(obs).detach()
        t.actions_log_prob = self.actor.get_output_log_prob(t.actions).detach()
        t.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        t.observations = obs
        return t.actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ) -> None:
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.cost_critic is not None:
            self.cost_critic.update_normalization(obs)
        t = self.transition
        t.rewards = rewards.clone()
        t.dones = dones
        if self.num_costs:
            costs = (
                self.cost_reader.read().to(self.device).clone()
                if self.cost_reader is not None
                else torch.zeros(rewards.shape[0], self.num_costs, device=self.device)
            )
            costs = torch.nan_to_num(costs, nan=0.0, posinf=1.0, neginf=0.0)
            self._cost_sum += costs.mean(dim=0)
            self._cost_count += 1
            t.costs = costs
        if "time_outs" in extras:
            to = extras["time_outs"].to(self.device).float()
            t.rewards = t.rewards + self.gamma * t.values.squeeze(1) * to  # type: ignore[union-attr]
            if self.num_costs:
                t.costs = t.costs + self.cost_gamma * t.cost_values * to.unsqueeze(1)  # type: ignore[operator]
        self.storage.add_transition(t)
        t.clear()

    @torch.no_grad()
    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        self._last_obs = obs.clone() if self.reference_encoder is not None else None
        last_values = self.critic(obs).detach()
        adv = torch.zeros_like(last_values)
        for step in reversed(range(st.num_transitions_per_env)):
            nv = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            nt = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + nt * self.gamma * nv - st.values[step]
            adv = delta + nt * self.gamma * self.lam * adv
            st.returns[step] = adv + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

        if self.num_costs:
            last_cv = self.cost_critic(obs).detach()  # type: ignore[misc]
            cadv = torch.zeros_like(last_cv)
            for step in reversed(range(st.num_transitions_per_env)):
                ncv = last_cv if step == st.num_transitions_per_env - 1 else st.cost_values[step + 1]
                nt = 1.0 - st.dones[step].float()
                delta = st.costs[step] + nt * self.cost_gamma * ncv - st.cost_values[step]
                cadv = delta + nt * self.cost_gamma * self.cost_lam * cadv
                st.cost_returns[step] = cadv + st.cost_values[step]
            ca = st.cost_returns - st.cost_values
            flat = ca.reshape(-1, self.num_costs)
            st.cost_advantages = (ca - flat.mean(dim=0)) / (flat.std(dim=0) + 1e-8)

    # -------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901
        st = self.storage
        T, N = st.num_transitions_per_env, st.num_envs
        obs_flat = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        values_old = st.values.flatten(0, 1)
        returns = st.returns.flatten(0, 1)
        advantages = st.advantages.flatten(0, 1)
        old_logp = st.actions_log_prob.flatten(0, 1)
        old_params = tuple(p.flatten(0, 1) for p in st.distribution_params)  # type: ignore[union-attr]
        if self.num_costs:
            cost_values_old = st.cost_values.flatten(0, 1)
            cost_returns = st.cost_returns.flatten(0, 1)
            cost_adv = st.cost_advantages.flatten(0, 1)
            mean_cost = self._cost_sum / max(self._cost_count, 1)
            violation = mean_cost - self.cost_limits  # (1-gamma)(J_C - delta)

        # Successor reference inputs for SwAV: o_{t+1}
        next_ref = next_valid = None
        if self.reference_encoder is not None and self._last_obs is not None:
            rs = self.est_slices["reference"]
            ref_now = st.observations[self.estimator_group][..., rs]  # (T, N, R)
            last_ref = self._last_obs[self.estimator_group][..., rs].unsqueeze(0)
            next_ref = torch.cat([ref_now[1:], last_ref], dim=0).flatten(0, 1)
            next_valid = (st.dones.squeeze(-1) == 0).flatten(0, 1)

        stats = {
            k: 0.0
            for k in (
                "value", "surrogate", "entropy", "p3o/cost_value", "p3o/penalty",
                "estimator/vel", "estimator/contact", "estimator/clearance", "estimator/swav",
                "mirror", "diag/kl", "diag/est_vel_rmse", "diag/est_contact_acc",
            )
        }
        n_updates = 0
        for idx in st.mini_batch_indices(self.num_mini_batches, self.num_learning_epochs):
            ob = obs_flat[idx]
            adv_b = advantages[idx]
            if self.normalize_advantage_per_mini_batch:
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            _, est = self.actor.forward_with_estimates(ob, stochastic_output=True)
            logp = self.actor.get_output_log_prob(actions[idx])
            entropy = self.actor.output_entropy
            new_params = self.actor.output_distribution_params
            mu = self.actor.output_mean

            # Adaptive learning rate on KL
            with torch.no_grad():
                kl_mean = self.actor.get_kl_divergence(tuple(p[idx] for p in old_params), new_params).mean()
            if self.desired_kl is not None and self.schedule == "adaptive":
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif 0.0 < kl_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                for g in self.optimizer.param_groups:
                    g["lr"] = self.learning_rate

            ratio = torch.exp(logp - old_logp[idx].squeeze(-1))
            ratio_c = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            a = adv_b.squeeze(-1)
            surrogate = torch.max(-a * ratio, -a * ratio_c).mean()

            values = self.critic(ob)
            if self.use_clipped_value_loss:
                vo = values_old[idx]
                v_clip = vo + (values - vo).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.max((values - returns[idx]).pow(2), (v_clip - returns[idx]).pow(2)).mean()
            else:
                value_loss = (returns[idx] - values).pow(2).mean()

            loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            penalty = torch.zeros((), device=self.device)
            cost_value_loss = torch.zeros((), device=self.device)
            if self.num_costs:
                cv = self.cost_critic(ob)  # type: ignore[misc]
                cost_value_loss = (cv - cost_returns[idx]).pow(2).mean()
                ca = cost_adv[idx]
                c_surr = torch.max(ca * ratio.unsqueeze(-1), ca * ratio_c.unsqueeze(-1)).mean(dim=0)
                # A constraint with no cost in this rollout has no signal: its
                # normalized advantage is pure critic noise, so it must not push.
                active = (mean_cost > 0).float()
                penalty = (self.cost_kappa * F.relu(c_surr + violation) * active).sum()
                loss = loss + penalty + self.cost_value_loss_coef * cost_value_loss

            mirror_loss = torch.zeros((), device=self.device)
            if self.mirror is not None:
                ob_m = ob.clone()
                hg = self.actor.history_group
                ob_m[hg] = self.mirror.obs(ob[hg])
                mu_m = self.actor.action_mean(ob_m)
                mirror_loss = F.mse_loss(mu_m, self.mirror.actions(mu).detach())
                loss = loss + self.mirror_loss_coef * mirror_loss

            # Estimation loss (own optimizer)
            est_loss = torch.zeros((), device=self.device)
            l_vel = l_con = l_clr = l_swav = torch.zeros((), device=self.device)
            if self.est_slices:
                tgt = ob[self.estimator_group]
                vel_hat, c_logit, u_hat, z_hat = est
                vel_t = tgt[:, self.est_slices["vel"]]
                l_vel = F.mse_loss(vel_hat, vel_t)
                l_con = F.binary_cross_entropy_with_logits(c_logit, tgt[:, self.est_slices["contact"]].clamp(0.0, 1.0))
                l_clr = F.mse_loss(u_hat, tgt[:, self.est_slices["clearance"]])
                if next_ref is not None:
                    valid = next_valid[idx]  # type: ignore[index]
                    z_t = self.reference_encoder(next_ref[idx][valid])  # type: ignore[misc,index]
                    l_swav = self.swav(z_hat[valid], z_t)  # type: ignore[misc]
                w = self.est_w
                est_loss = w["vel"] * l_vel + w["contact"] * l_con + w["clearance"] * l_clr + w["swav"] * l_swav
                with torch.no_grad():
                    stats["diag/est_vel_rmse"] += float(torch.sqrt(((vel_hat - vel_t) ** 2).sum(-1).mean()))
                    pred = (c_logit > 0).float()
                    stats["diag/est_contact_acc"] += float((pred == (tgt[:, self.est_slices["contact"]] > 0.5).float()).float().mean())

            self.optimizer.zero_grad(set_to_none=True)
            self.estimator_optimizer.zero_grad(set_to_none=True)
            (loss + est_loss).backward()
            nn.utils.clip_grad_norm_(self._rl_params, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self._est_params, self.estimator_max_grad_norm)
            self.optimizer.step()
            self.estimator_optimizer.step()

            stats["value"] += float(value_loss)
            stats["surrogate"] += float(surrogate)
            stats["entropy"] += float(entropy.mean())
            stats["p3o/cost_value"] += float(cost_value_loss)
            stats["p3o/penalty"] += float(penalty)
            stats["estimator/vel"] += float(l_vel)
            stats["estimator/contact"] += float(l_con)
            stats["estimator/clearance"] += float(l_clr)
            stats["estimator/swav"] += float(l_swav)
            stats["mirror"] += float(mirror_loss)
            stats["diag/kl"] += float(kl_mean)
            n_updates += 1

        out = {k: v / max(n_updates, 1) for k, v in stats.items()}
        if self.num_costs:
            for i, name in enumerate(self.cost_names):
                out[f"p3o/rate_{name}"] = float(mean_cost[i])
                out[f"p3o/violation_{name}"] = float(violation[i])
                out[f"p3o/kappa_{name}"] = float(self.cost_kappa[i])
            if self.cost_kappa_growth != 1.0:
                # Exact-penalty ramp only for constraints that are actually violated.
                grow = torch.where(violation > 0, self.cost_kappa_growth, 1.0)
                self.cost_kappa = self.cost_kappa * grow
                if self.cost_kappa_max is not None:
                    self.cost_kappa = self.cost_kappa.clamp(max=float(self.cost_kappa_max))
        self._cost_sum.zero_()
        self._cost_count = 0
        self._last_obs = None
        self.storage.clear()
        return out

    # ------------------------------------------------------------ modes/io
    def train_mode(self) -> None:
        self.actor.train()
        self.critic.train()
        if self.cost_critic is not None:
            self.cost_critic.train()
        if self.reference_encoder is not None:
            self.reference_encoder.train()

    def eval_mode(self) -> None:
        self.actor.eval()
        self.critic.eval()
        if self.cost_critic is not None:
            self.cost_critic.eval()
        if self.reference_encoder is not None:
            self.reference_encoder.eval()

    def get_policy(self) -> MujicaActor:
        return self._raw_actor

    def save(self) -> dict:
        d = {
            "actor_state_dict": self._raw_actor.state_dict(),
            "critic_state_dict": self._raw_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "estimator_optimizer_state_dict": self.estimator_optimizer.state_dict(),
            "mujica_actor_meta": self._raw_actor.export_meta,
            "mujica": {
                "cost_names": self.cost_names,
                "cost_limits": self.cost_limits.tolist(),
                "cost_kappa": self.cost_kappa.tolist(),
                "learning_rate": self.learning_rate,
            },
        }
        if self.cost_critic is not None:
            d["cost_critic_state_dict"] = self.cost_critic.state_dict()
        if self.reference_encoder is not None:
            d["reference_encoder_state_dict"] = self.reference_encoder.state_dict()
            d["swav_state_dict"] = self.swav.state_dict()  # type: ignore[union-attr]
        return d

    def load(self, loaded: dict, load_cfg: dict | None, strict: bool) -> bool:
        if load_cfg is None:
            load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": True}
        if load_cfg.get("actor"):
            self._raw_actor.load_state_dict(loaded["actor_state_dict"], strict=strict)
            if self.reference_encoder is not None and "reference_encoder_state_dict" in loaded:
                self.reference_encoder.load_state_dict(loaded["reference_encoder_state_dict"], strict=strict)
                self.swav.load_state_dict(loaded["swav_state_dict"], strict=strict)  # type: ignore[union-attr]
        if load_cfg.get("critic"):
            self._raw_critic.load_state_dict(loaded["critic_state_dict"], strict=strict)
            if self.cost_critic is not None and "cost_critic_state_dict" in loaded:
                self.cost_critic.load_state_dict(loaded["cost_critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.optimizer.load_state_dict(loaded["optimizer_state_dict"])
            if "estimator_optimizer_state_dict" in loaded:
                self.estimator_optimizer.load_state_dict(loaded["estimator_optimizer_state_dict"])
            meta = loaded.get("mujica") or {}
            if "cost_kappa" in meta and len(meta["cost_kappa"]) == self.num_costs:
                self.cost_kappa = torch.tensor(meta["cost_kappa"], dtype=torch.float32, device=self.device)
            if "learning_rate" in meta:
                self.learning_rate = float(meta["learning_rate"])
        return bool(load_cfg.get("iteration", False))

    def compile(self, mode: str | None = None) -> None:  # parity no-op
        return None

    def broadcast_parameters(self) -> None:  # single-GPU
        return None

    def reduce_parameters(self) -> None:
        return None

    # ---------------------------------------------------------- construction
    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> "MujicaP3O":
        alg_cfg = dict(cfg["algorithm"])
        alg_cfg.pop("class_name", None)
        actor_cfg = {k: v for k, v in dict(cfg["actor"]).items() if v is not None}
        actor_cfg.pop("class_name", None)
        for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            actor_cfg.pop(k, None)
        critic_cfg = {k: v for k, v in dict(cfg["critic"]).items() if v is not None}
        critic_cfg.pop("class_name", None)
        for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers", "distribution_cfg"):
            critic_cfg.pop(k, None)
        cost_critic_cfg = dict(cfg.get("cost_critic") or critic_cfg)
        cost_critic_cfg = {k: v for k, v in cost_critic_cfg.items() if v is not None}
        cost_critic_cfg.pop("class_name", None)
        for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers", "distribution_cfg"):
            cost_critic_cfg.pop(k, None)

        history_group = actor_cfg.pop("history_group", "actor")
        skill_group = actor_cfg.pop("skill_group", None)
        if skill_group is not None and skill_group not in obs.keys():
            skill_group = None
        num_skills = int(obs[skill_group].shape[-1]) if skill_group is not None else 1

        default_obs_groups = {"actor": [history_group], "critic": ["critic"]}
        if skill_group is not None:
            default_obs_groups["actor"].append(skill_group)
            default_obs_groups["critic"] = ["critic", skill_group]
        obs_groups = cfg.get("obs_groups") or default_obs_groups
        obs_groups = {k: list(v) for k, v in obs_groups.items()}
        cfg["obs_groups"] = resolve_obs_groups(obs, obs_groups, ["actor", "critic"])
        cfg["algorithm"]["rnd_cfg"] = None  # OnPolicyRunner.learn reads this key

        names, dims = group_term_layout(env, history_group)
        hist_len = group_history_length(env, history_group)
        if any(d % hist_len for d in dims):
            raise ValueError(f"actor term widths {dims} not divisible by history {hist_len}")
        term_dims = [d // hist_len for d in dims]

        est_group = alg_cfg.get("estimator_group", "estimator")
        est_terms = {**_EST_TERM_DEFAULTS, **(alg_cfg.get("estimator_terms") or {})}
        contact_dim, clearance_dim = 17, 4
        if est_group in obs.keys():
            en, ed = group_term_layout(env, est_group)
            lay = dict(zip(en, ed))
            contact_dim = int(lay.get(est_terms["contact"], contact_dim))
            clearance_dim = int(lay.get(est_terms["clearance"], clearance_dim))

        actor = MujicaActor(
            obs,
            env.num_actions,
            term_dims=term_dims,
            history_length=hist_len,
            history_group=history_group,
            skill_group=skill_group,
            num_skills=num_skills,
            contact_dim=contact_dim,
            clearance_dim=clearance_dim,
            **actor_cfg,
        ).to(device)
        print(f"[MUJICA] actor obs terms {names} x H={hist_len} (frame {sum(term_dims)}), skills={num_skills}")
        print(f"Actor Model: {actor}")
        critic = MLPModel(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")
        cost_names = list(alg_cfg.get("cost_names") or [])
        cost_critic = None
        if cost_names:
            cost_critic = MLPModel(obs, cfg["obs_groups"], "critic", len(cost_names), **cost_critic_cfg).to(device)
            print(f"Constraint Critic Model ({len(cost_names)} heads: {cost_names}): {cost_critic}")
        storage = MujicaRolloutStorage(
            env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], len(cost_names), device
        )
        alg_cfg.pop("rnd_cfg", None)
        alg_cfg.pop("symmetry_cfg", None)
        alg_cfg.pop("share_cnn_encoders", None)
        return MujicaP3O(
            actor, critic, cost_critic, storage, env=env, device=device,
            multi_gpu_cfg=cfg.get("multi_gpu"), **alg_cfg,
        )


def all_parameters(alg: MujicaP3O):  # pragma: no cover - convenience
    mods = [alg.actor, alg.critic] + ([alg.cost_critic] if alg.cost_critic is not None else [])
    return chain(*(m.parameters() for m in mods))
