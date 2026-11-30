"""PPO with a reference-policy anchor (section 12, fix 4 in handover/AUTONOMOUS_RUN_REPORT.md).

Fine-tuning B 500 on the new plant adapts it within ~100 iterations, after which every run drifts into a faster,
riskier optimum of our training reward that does not survive the evaluation (Terrain.py with its 10 kg corner
payload). The anchor keeps the policy's action distribution close to a frozen reference policy on the states the
current policy visits, so the reward can still change behaviour where it pays enough, but not drift for free:

    loss = PPO loss + beta * mean_over_batch( mean_over_actions( ((mu - mu_ref) / sigma_ref)^2 ) )

i.e. twice the KL(pi_ref || pi) of two Gaussians with the reference's std (the KL-to-reference penalty used to
fine-tune a pretrained policy without forgetting). Reference: ``XT_ANCHOR_CKPT`` (default submission/final_weights.pt,
B 500), strength ``XT_ANCHOR_BETA``.

The update loop is rsl_rl's own ``PPO.update`` source with ONE inserted block (built at import time from the
installed rsl_rl, so nothing else in PPO can drift from upstream); the inserted block is marked ``# [anchor]``.
"""

from __future__ import annotations

import copy
import inspect
import os
import textwrap

import torch
from rsl_rl.algorithms import ppo as _ppo_mod
from rsl_rl.algorithms.ppo import PPO

_SRC = textwrap.dedent(inspect.getsource(PPO.update))
_HOOK = "            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()\n"
_INSERT = _HOOK + (
    "            # [anchor] KL-to-reference penalty\n"
    "            _anc = self._anchor_loss(batch, original_batch_size)\n"
    "            if _anc is not None:\n"
    "                loss = loss + self.anchor_beta * _anc\n"
    "                self._anchor_sum += float(_anc.detach())\n"
    "                self._anchor_n += 1\n"
    "            # [critic warm-up] value function only (actor frozen, see AnchoredPPO.update)\n"
    "            if self._critic_only:\n"
    "                loss = self.value_loss_coef * value_loss\n"
)
assert textwrap.indent(_HOOK.strip(), " " * 12) + "\n" in textwrap.indent(_SRC, " " * 4), "rsl_rl PPO.update changed"
_SRC = textwrap.indent(_SRC, " " * 4).replace(_HOOK, _INSERT)
_SRC = textwrap.dedent(_SRC)
_ns = dict(vars(_ppo_mod))
exec(compile(_SRC, "<anchored_ppo.update>", "exec"), _ns)   # defines `update` with rsl_rl's own globals
_anchored_update = _ns["update"]


class AnchoredPPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.anchor_beta = float(os.environ.get("XT_ANCHOR_BETA", "0"))
        # No default: the reference must be named explicitly (train/run_pipeline.py sets the previous stage's
        # selected checkpoint). A silent default once pointed at whatever submission/ held at the time.
        self._anchor_ckpt = os.environ.get("XT_ANCHOR_CKPT", "")
        if self.anchor_beta > 0 and not (self._anchor_ckpt and os.path.isfile(self._anchor_ckpt)):
            raise SystemExit(f"[ERROR] AnchoredPPO: XT_ANCHOR_BETA={self.anchor_beta} needs XT_ANCHOR_CKPT set to an "
                             f"existing checkpoint (got {self._anchor_ckpt!r})")
        self._ref = None
        self._anchor_sum, self._anchor_n = 0.0, 0
        # Critic warm-up (plan section 4.9): while True, update() trains the value function only. Set per iteration by
        # the runner's reward schedule (xterra_loco/mjlab/rl/runner.py, `xt_hooks`).
        self._critic_only = False
        self.xt_hooks = None
        # Convergence v2 (docs/handover/e2e_live/STD_CONVERGENCE.md). All default OFF = the behaviour every earlier run
        # used. XT_ANCHOR_SCALE: "ref" (default) divides the mean gap by the REFERENCE std; "current" by the actor's
        # CURRENT std (the anchor then keeps pace with PPO's ~1/sigma^2 pull on the mean while the std is annealed;
        # with "ref" it became ~40x weaker at std 0.25 and the mean drifted: 82/288 falls); a number = fixed scale.
        self.anchor_scale = os.environ.get("XT_ANCHOR_SCALE", "ref").strip() or "ref"
        if self.anchor_scale not in ("ref", "current"):
            float(self.anchor_scale)   # fail early on a typo
        # XT_STD_TIMING: "before" (default, as run) applies the anneal at the start of update(), after the rollout was
        # sampled with the previous std; "after" applies it at the end of update() so the next rollout uses it.
        self.std_timing = os.environ.get("XT_STD_TIMING", "before").strip() or "before"
        assert self.std_timing in ("before", "after"), self.std_timing
        # XT_ACT_PERTURB: off (default) or k > 0: the ENVIRONMENT receives actions + N(0, (k * sqrt(s0^2 - s^2))^2)
        # per dimension, s0 = std at the anneal start, s = current std. With k = 1 the total action noise the robot
        # feels stays at the start level while the policy's own std goes down (the old exploration noise was the
        # robustness training). PPO's stored action / log-prob are the policy's own sample: the extra noise is a
        # disturbance of the environment, not part of the policy.
        self.act_perturb = float(os.environ.get("XT_ACT_PERTURB", "0") or 0)
        self._perturb_sigma = None
        if self.anchor_beta > 0:   # before any forward pass: the actor holds no graph tensors yet, so it deep-copies
            self._build_ref()
        print(f"[INFO] AnchoredPPO: beta={self.anchor_beta} reference={self._anchor_ckpt}")

    def _build_ref(self):
        ref = copy.deepcopy(getattr(self, "_raw_actor", self.actor))
        sd = torch.load(self._anchor_ckpt, map_location=self.device, weights_only=False)["actor_state_dict"]
        ref.load_state_dict(sd, strict=True)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        self._ref = ref

    def _anchor_loss(self, batch, n: int):
        if self.anchor_beta <= 0:
            return None
        if self._ref is None:
            self._build_ref()
        recurrent = bool(getattr(self.actor, "is_recurrent", False))
        mu = self.actor.output_mean if recurrent else self.actor.output_mean[:n]
        with torch.no_grad():
            if recurrent:
                # Same trajectories, same masks and the same stored hidden state (h, c at each segment start) as the
                # actor's own forward pass in this mini-batch (plan section 3: "the reference with the same h, c").
                self._ref(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                          stochastic_output=True)
            else:
                self._ref(batch.observations[:n], stochastic_output=True)
            mu_ref = self._ref.output_mean
            if self.anchor_scale == "ref":
                sd = self._ref.output_std.clamp_min(1e-3)
            elif self.anchor_scale == "current":
                sd = (self.actor.output_std if recurrent else self.actor.output_std[:n]).detach().clamp_min(1e-3)
            else:
                sd = torch.full_like(mu_ref, float(self.anchor_scale))
        return torch.mean(torch.square((mu - mu_ref) / sd))

    def _std_schedule_step(self) -> float | None:
        """Convergence stage (organisers' guideline 2026-11-30: mean action std must go under 0.3). With
        XT_STD_ANNEAL="target,iters" every std entry of the actor is set, once per iteration, to
        start * (target / start) ** min(k / iters, 1) (geometric from its value at the first update to `target`, then
        held) and frozen (not learned), so the PPO entropy term cannot push it back up. Entries already below
        `target` are left as they are. Returns the mean std, or None when off."""
        spec = os.environ.get("XT_STD_ANNEAL", "")
        if not spec:
            return None
        target, iters = (float(x) for x in spec.split(","))
        actor = getattr(self, "_raw_actor", self.actor)
        prms = [p for name, p in actor.named_parameters() if name.endswith("std_param")]
        if not prms:
            raise SystemExit("[ERROR] XT_STD_ANNEAL set but the actor has no std_param (scalar std type expected)")
        if getattr(self, "_std0", None) is None:
            self._std0 = [p.detach().clone() for p in prms]
            self._std_k = 0
        f = min(self._std_k / max(1.0, iters), 1.0)
        with torch.no_grad():
            for p, s0 in zip(prms, self._std0):
                val = torch.where(s0 > target, s0 * (target / s0) ** f, s0)
                p.copy_(val)
                p.requires_grad_(False)
        self._std_k += 1
        return float(torch.cat([p.detach().flatten() for p in prms]).mean())

    def _std_params(self):
        actor = getattr(self, "_raw_actor", self.actor)
        return [p for name, p in actor.named_parameters() if name.endswith("std_param")]

    def _update_perturb_sigma(self) -> None:
        """sigma_env = k * sqrt(max(s0^2 - s^2, 0)) per action dimension (XT_ACT_PERTURB = k)."""
        if self.act_perturb <= 0:
            return
        prms = self._std_params()
        if not prms:
            raise SystemExit("[ERROR] XT_ACT_PERTURB set but the actor has no std_param (scalar std type expected)")
        s = torch.cat([p.detach().flatten() for p in prms])
        if getattr(self, "_std0", None) is None:
            self._std0 = [p.detach().clone() for p in prms]
            self._std_k = 0
        s0 = torch.cat([p.flatten() for p in self._std0])
        self._perturb_sigma = self.act_perturb * torch.sqrt(torch.clamp(s0 ** 2 - s ** 2, min=0.0))

    def act(self, obs):
        a = super().act(obs)
        if self.act_perturb > 0:
            if self._perturb_sigma is None:
                self._update_perturb_sigma()
            if float(self._perturb_sigma.max()) > 0:
                return a + torch.randn_like(a) * self._perturb_sigma
        return a

    def process_env_step(self, obs, rewards, dones, extras):
        """Stateful memory: draw ONCE which done environments start from h = c = 0 (zero_frac of the resets) and give
        the same mask to actor and critic; every other done environment keeps its memory (stateful_rnn.py)."""
        frac = getattr(self.actor, "zero_frac", None)
        if frac is not None and getattr(self.actor, "keep_state", False):
            from xterra_loco.mjlab.rl.stateful_rnn import draw_zero_mask

            mask = draw_zero_mask(dones, float(frac))
            for m in (self.actor, self.critic):
                if hasattr(m, "set_zero_mask"):
                    m.set_zero_mask(mask)
        return super().process_env_step(obs, rewards, dones, extras)

    def update(self):
        hooks = self.xt_hooks
        if hooks is not None:
            hooks.pre_update(self)
        if self._critic_only:
            out = self._critic_only_update()
        else:
            out = self._update_inner()
        if hooks is not None:
            hooks.post_update(self, out)
        return out

    def _critic_only_update(self):
        """Critic warm-up: actor parameters frozen (no gradient, so Adam leaves them alone), no learning-rate
        adaptation (the KL is ~0 by construction and would push the rate up), no std schedule step."""
        actor = getattr(self, "_raw_actor", self.actor)
        flags = [(p, p.requires_grad) for p in actor.parameters()]
        kl = self.desired_kl
        try:
            for p, _ in flags:
                p.requires_grad_(False)
            self.desired_kl = None
            self._anchor_sum, self._anchor_n = 0.0, 0
            out = _anchored_update(self)
        finally:
            for p, f in flags:
                p.requires_grad_(f)
            self.desired_kl = kl
        out["critic_warmup"] = 1.0
        return out

    def _update_inner(self):
        self._anchor_sum, self._anchor_n = 0.0, 0
        if self.std_timing == "after" and os.environ.get("XT_STD_ANNEAL", ""):
            if getattr(self, "_std0", None) is None:   # freeze the std for the first update at its start value
                self._std0 = [p.detach().clone() for p in self._std_params()]
                self._std_k = 0
            for p in self._std_params():
                p.requires_grad_(False)
            out = _anchored_update(self)
            self._std_k = max(int(getattr(self, "_std_k", 0)), 1)   # the start value was used by rollout 0
            std_mean = self._std_schedule_step()                     # value for the next rollout
            self._update_perturb_sigma()
            out["std_schedule_mean"] = std_mean
            if self.act_perturb > 0:
                out["act_perturb_sigma"] = float(self._perturb_sigma.mean())
            if self._anchor_n:
                out["anchor"] = self._anchor_sum / self._anchor_n
            return out
        std_mean = self._std_schedule_step()
        self._update_perturb_sigma()
        out = _anchored_update(self)
        if std_mean is not None:
            out["std_schedule_mean"] = std_mean
        if self._anchor_n:
            out["anchor"] = self._anchor_sum / self._anchor_n
        return out
