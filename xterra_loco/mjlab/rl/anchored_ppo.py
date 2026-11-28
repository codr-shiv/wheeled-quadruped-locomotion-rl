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
        mu = self.actor.output_mean[:n]
        with torch.no_grad():
            obs = batch.observations[:n]
            self._ref(obs, stochastic_output=True)
            mu_ref = self._ref.output_mean
            sd_ref = self._ref.output_std.clamp_min(1e-3)
        return torch.mean(torch.square((mu - mu_ref) / sd_ref))

    def update(self):
        self._anchor_sum, self._anchor_n = 0.0, 0
        out = _anchored_update(self)
        if self._anchor_n:
            out["anchor"] = self._anchor_sum / self._anchor_n
        return out
