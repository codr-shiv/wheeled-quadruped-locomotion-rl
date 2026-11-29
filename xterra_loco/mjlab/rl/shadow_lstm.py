"""LSTM actor with persistent memory plus two "shadow" LSTM states (docs/LSTM_HEADING_HOLD.md, item 7).

rsl_rl's recurrent PPO carries the actor's hidden state through each episode, stores it at every rollout step and
replays each trajectory from its stored start state, so memory is never wiped between control steps. Two things the
MLP pipeline uses do not work with a plain recurrent actor:

* symmetry augmentation (rsl_rl raises for recurrent policies): a mirrored observation sequence needs the hidden state
  the SAME policy would have had on the mirrored history, which is not a mirror of the original hidden state;
* the KL-to-reference anchor: the frozen reference LSTM needs ITS OWN hidden state on the same history.

So during rollouts this model also runs, without gradients,
  (m) the same LSTM on the mirrored observation  -> state (h_m, c_m)
  (r) the frozen reference LSTM on the observation -> state (h_r, c_r)   [only when an anchor is configured]
and returns all of them from ``get_hidden_state`` as one tuple (h, c, h_m, c_m, h_r, c_r). rsl_rl's storage saves and
replays tuples of any length, so in the update every trajectory of a mini-batch starts the mirrored and reference
sequences from their true stored memory. ``mirror_dist_params`` / ``ref_dist_params`` then give the per-step
distribution of the mirrored branch (for the symmetric surrogate) and of the reference (for the anchor).

Reset on episode end resets all three states (rsl_rl calls ``reset(dones)``). Export uses only the main branch
(``scripts/export_lstm.py``).
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.utils import unpad_trajectories

from xterra_loco.mjlab.tasks.velocity.mdp.symmetry_dhav1w import mirror_actor_obs


def _zero_done(state, dones):
    if state is None:
        return
    for s in state:
        s[..., dones == 1, :] = 0.0


class ShadowLSTMModel(RNNModel):
    is_recurrent: bool = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mir = None          # (h_m, c_m) in rollout mode
        self._ref_state = None    # (h_r, c_r)
        self._ref = None          # frozen reference (rnn, mlp, obs normalizer, std) or None
        self._batch_shadow = None # stored shadow start states of the current update mini-batch
        self._anchor_ckpt = os.environ.get("XT_ANCHOR_CKPT", "") if float(os.environ.get("XT_ANCHOR_BETA", "0")) > 0 else ""
        self._ensure_ref()        # built once, before any forward pass (no graph / inference tensors to copy)

    # ------------------------------------------------------------ reference
    def _ensure_ref(self):
        if self._ref is not None or not self._anchor_ckpt:
            return
        sd = torch.load(self._anchor_ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
        ckpt, self._anchor_ckpt = self._anchor_ckpt, ""   # the copy must not build its own reference
        ref = copy.deepcopy(self)
        self._anchor_ckpt = ckpt
        ref.load_state_dict(sd, strict=True)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        self._ref = [ref]          # list: keep it out of this module's parameters / state_dict

    def _latent_in(self, obs):
        """Normalised, concatenated actor input (what the RNN consumes), any leading shape."""
        return super(RNNModel, self).get_latent(obs)

    @staticmethod
    def _run(rnn: nn.LSTM, x, state):
        out, new = rnn(x, state)
        return out, new

    # ------------------------------------------------------------ forward
    def get_latent(self, obs, masks=None, hidden_state=None):
        batch_mode = masks is not None
        x = self._latent_in(obs)
        if batch_mode:
            hs = tuple(hidden_state) if isinstance(hidden_state, (list, tuple)) else (hidden_state,)
            main = (hs[0], hs[1])
            self._batch_shadow = {"x": x, "masks": masks, "mir": (hs[2], hs[3]) if len(hs) >= 4 else None,
                                  "ref": (hs[4], hs[5]) if len(hs) >= 6 else None}
            out, _ = self.rnn.rnn(x, main)
            return unpad_trajectories(out, masks).squeeze(0)
        # rollout / inference: advance the main state, then the shadows (no grad)
        out = self.rnn(x, None, None).squeeze(0)
        with torch.no_grad():
            xm = mirror_actor_obs(x).unsqueeze(0)
            _, self._mir = self.rnn.rnn(xm, self._mir)
            self._ensure_ref()
            if self._ref is not None:
                ref = self._ref[0].to(x.device)
                _, self._ref_state = ref.rnn.rnn(ref._latent_in(obs).unsqueeze(0), self._ref_state)
        return out

    # ------------------------------------------------------------ hidden state plumbing
    def get_hidden_state(self):
        main = self.rnn.hidden_state
        if main is None:
            return None
        out = tuple(main)
        if self._mir is not None:
            out += tuple(self._mir)
            if self._ref_state is not None:
                out += tuple(self._ref_state)
        return out

    def reset(self, dones=None, hidden_state=None):
        self.rnn.reset(dones, None if hidden_state is None else tuple(hidden_state)[:2])
        if dones is None:
            self._mir = None if hidden_state is None or len(hidden_state) < 4 else tuple(hidden_state[2:4])
            self._ref_state = None if hidden_state is None or len(hidden_state) < 6 else tuple(hidden_state[4:6])
        else:
            _zero_done(self._mir, dones)
            _zero_done(self._ref_state, dones)

    def detach_hidden_state(self, dones=None):
        self.rnn.detach_hidden_state(dones)
        if dones is None:
            self._mir = None if self._mir is None else tuple(s.detach() for s in self._mir)
            self._ref_state = None if self._ref_state is None else tuple(s.detach() for s in self._ref_state)

    # ------------------------------------------------------------ update-time branches
    def _dist_params_from_latent(self, model, latent):
        out = model.mlp(latent)
        model.distribution.update(out)
        return model.distribution.mean, model.distribution.std

    def mirror_dist_params(self):
        """(mean, std) of THIS policy on the mirrored sequences of the current mini-batch, from the stored mirrored
        start states (with gradients)."""
        b = self._batch_shadow
        if b is None or b["mir"] is None:
            return None
        out, _ = self.rnn.rnn(mirror_actor_obs(b["x"]), b["mir"])
        lat = unpad_trajectories(out, b["masks"]).squeeze(0)
        mu, sd = self._dist_params_from_latent(self, lat)
        return mu, sd

    def ref_dist_params(self):
        """(mean, std) of the frozen reference on the current mini-batch, from its stored start states (no grad)."""
        b = self._batch_shadow
        self._ensure_ref()
        if b is None or b["ref"] is None or self._ref is None:
            return None
        ref = self._ref[0].to(b["x"].device)
        with torch.no_grad():
            out, _ = ref.rnn.rnn(b["x"], b["ref"])
            lat = unpad_trajectories(out, b["masks"]).squeeze(0)
            return self._dist_params_from_latent(ref, lat)
