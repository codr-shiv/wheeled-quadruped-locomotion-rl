"""MUJICA Training S2: the proprioceptive skill selector (paper Sec. IV-D).

A high-level categorical policy picks ``zeta`` from the observation history
``o_{t-H:t}`` (no skill input); the frozen S1 low-level policy turns
``(o, zeta)`` into joint actions. Trained with PPO on the unified,
upright-gated velocity-tracking reward of the ``...-Mujica-Selector-...`` task.

The runner's rollout loop is unchanged: :meth:`SkillSelectorPPO.act` samples a
skill, stores it as the PPO "action", and returns the low-level JOINT action to
the env. Checkpoints carry the low-level actor too, so
``scripts/export_final.py <ckpt> --selector`` exports selector + policy as one
stateless TorchScript module.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_obs_groups

from .networks import MujicaActor, SkillSelectorNet

LOWLEVEL_ENV = "XTERRA_MUJICA_LOWLEVEL"


class SkillSelectorPPO:
    def __init__(
        self,
        selector: SkillSelectorNet,
        lowlevel: MujicaActor,
        critic: MLPModel,
        storage: RolloutStorage,
        *,
        history_group: str = "actor",
        lowlevel_meta: dict | None = None,
        lowlevel_state: dict | None = None,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 3e-4,
        max_grad_norm: float = 1.0,
        device: str = "cpu",
        **_ignored,
    ) -> None:
        self.device = device
        self.selector = selector.to(device)
        self.lowlevel = lowlevel.to(device).eval()
        for p in self.lowlevel.parameters():
            p.requires_grad_(False)
        self.critic = critic.to(device)
        self.storage = storage
        self.transition = RolloutStorage.Transition()
        self.history_group = history_group
        self.lowlevel_meta = lowlevel_meta
        self.lowlevel_state = lowlevel_state
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.clip_param = clip_param
        self.gamma, self.lam = gamma, lam
        self.value_loss_coef, self.entropy_coef = value_loss_coef, entropy_coef
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.Adam(list(self.selector.parameters()) + list(self.critic.parameters()), lr=learning_rate)
        self.rnd = None
        self.intrinsic_rewards = None
        self._probs: torch.Tensor | None = None

    # rsl_rl logger reads get_policy().output_std
    class _StdView:
        def __init__(self, alg: "SkillSelectorPPO") -> None:
            self.alg = alg

        @property
        def output_std(self) -> torch.Tensor:
            p = self.alg._probs
            return p.std(dim=0) if p is not None else torch.zeros(1)

    def get_policy(self):
        return SkillSelectorPPO._StdView(self)

    def _dist(self, obs: TensorDict) -> torch.distributions.Categorical:
        logits = self.selector(obs[self.history_group])
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs: TensorDict) -> torch.Tensor:
        dist = self._dist(obs)
        skill = dist.sample()
        self._probs = dist.probs.detach()
        t = self.transition
        t.actions = skill.float().unsqueeze(-1)
        t.actions_log_prob = dist.log_prob(skill).detach()
        t.distribution_params = (dist.logits.detach(),)
        t.values = self.critic(obs).detach()
        t.observations = obs
        onehot = F.one_hot(skill, self.selector.num_skills).float()
        with torch.no_grad():
            return self.lowlevel.action_mean(obs, skill=onehot)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self.critic.update_normalization(obs)
        t = self.transition
        t.rewards = rewards.clone()
        t.dones = dones
        if "time_outs" in extras:
            t.rewards += self.gamma * t.values.squeeze(1) * extras["time_outs"].to(self.device).float()
        self.storage.add_transition(t)
        t.clear()

    @torch.no_grad()
    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        last = self.critic(obs)
        adv = torch.zeros_like(last)
        for s in reversed(range(st.num_transitions_per_env)):
            nv = last if s == st.num_transitions_per_env - 1 else st.values[s + 1]
            nt = 1.0 - st.dones[s].float()
            delta = st.rewards[s] + nt * self.gamma * nv - st.values[s]
            adv = delta + nt * self.gamma * self.lam * adv
            st.returns[s] = adv + st.values[s]
        st.advantages = st.returns - st.values
        st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        vl = sl = en = 0.0
        n = 0
        for b in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            dist = self._dist(b.observations)
            skill = b.actions.squeeze(-1).long()
            logp = dist.log_prob(skill)
            ratio = torch.exp(logp - b.old_actions_log_prob.squeeze(-1))
            a = b.advantages.squeeze(-1)
            surr = torch.max(-a * ratio, -a * ratio.clamp(1 - self.clip_param, 1 + self.clip_param)).mean()
            v = self.critic(b.observations)
            v_loss = (b.returns - v).pow(2).mean()
            ent = dist.entropy().mean()
            loss = surr + self.value_loss_coef * v_loss - self.entropy_coef * ent
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.selector.parameters()) + list(self.critic.parameters()), self.max_grad_norm)
            self.optimizer.step()
            vl += float(v_loss); sl += float(surr); en += float(ent); n += 1
        self.storage.clear()
        out = {"value": vl / max(n, 1), "surrogate": sl / max(n, 1), "entropy": en / max(n, 1)}
        if self._probs is not None:
            for k in range(self._probs.shape[-1]):
                out[f"diag/skill_{k}_prob"] = float(self._probs[:, k].mean())
        return out

    def train_mode(self) -> None:
        self.selector.train(); self.critic.train()

    def eval_mode(self) -> None:
        self.selector.eval(); self.critic.eval()

    def save(self) -> dict:
        return {
            "selector_state_dict": self.selector.state_dict(),
            "selector_meta": {
                "input_dim": self.selector.input_dim,
                "num_skills": self.selector.num_skills,
                "hidden_dims": [m.out_features for m in self.selector.net if isinstance(m, nn.Linear)][:-1],
                "activation": "elu",
            },
            "critic_state_dict": self.critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            # the frozen low level travels with the selector for export
            "actor_state_dict": self.lowlevel_state,
            "mujica_actor_meta": self.lowlevel_meta,
        }

    def load(self, loaded: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_cfg = load_cfg or {"actor": True, "critic": True, "optimizer": True, "iteration": True}
        if load_cfg.get("actor") and "selector_state_dict" in loaded:
            self.selector.load_state_dict(loaded["selector_state_dict"], strict=strict)
        if load_cfg.get("critic") and "selector_state_dict" in loaded:
            self.critic.load_state_dict(loaded["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer") and "selector_state_dict" in loaded:
            self.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        return bool(load_cfg.get("iteration", False))

    def broadcast_parameters(self) -> None:
        return None

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> "SkillSelectorPPO":
        path = os.environ.get(LOWLEVEL_ENV)
        if not path or not os.path.isfile(path):
            raise SystemExit(f"[ERROR] set {LOWLEVEL_ENV}=<S1 MUJICA checkpoint> (or --lowlevel in the train script)")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck.get("mujica_actor_meta")
        if meta is None or meta["num_skills"] < 2:
            raise SystemExit("[ERROR] the low-level checkpoint must be a multi-skill MUJICA S1 policy")
        lowlevel = MujicaActor.from_meta(meta)
        lowlevel.load_state_dict(ck["actor_state_dict"])
        alg_cfg = {k: v for k, v in dict(cfg["algorithm"]).items() if k != "class_name"}
        cfg["obs_groups"] = resolve_obs_groups(obs, {"actor": ["actor"], "critic": ["critic"]}, ["actor", "critic"])
        cfg["algorithm"]["rnd_cfg"] = None
        sel_cfg = dict(cfg.get("actor") or {})
        selector = SkillSelectorNet(
            obs["actor"].shape[-1], meta["num_skills"],
            tuple(sel_cfg.get("hidden_dims", (256, 128))), sel_cfg.get("activation", "elu"),
        )
        critic_cfg = {k: v for k, v in dict(cfg["critic"]).items()
                      if k in ("hidden_dims", "activation", "obs_normalization")}
        critic = MLPModel(obs, cfg["obs_groups"], "critic", 1, **critic_cfg)
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [1], device)
        print(f"[MUJICA-S2] frozen low level from {path}; selector over {meta['num_skills']} skills")
        return SkillSelectorPPO(
            selector, lowlevel, critic, storage, lowlevel_meta=meta, lowlevel_state=ck["actor_state_dict"],
            device=device, **{k: v for k, v in alg_cfg.items() if k in (
                "num_learning_epochs", "num_mini_batches", "clip_param", "gamma", "lam",
                "value_loss_coef", "entropy_coef", "learning_rate", "max_grad_norm")},
        )
