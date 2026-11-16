"""Velocity + payload estimator in front of the LSTM actor (Skate10).

After the team's ``kachua`` estimator (Go1W wheel-legged paper, IROS 2025,
Sec. II-C1), extended from body velocity to the payload as well, and moved onto
our window-LSTM actor:

* an MLP reads the actor's own 360-d observation and estimates
  ``[v_body (3), payload descriptor (8)]`` (``observations.payload_system_privileged``:
  added mass, system mass, system COM xyz, principal moments). Nothing new is
  needed at deployment: the estimate is computed inside ``final.pt`` from the
  same 360 inputs. This is the legal way to "give the policy the COM";
* the estimate is DETACHED where it enters the actor head (``[LSTM summary,
  newest frame, estimate]``), so PPO cannot bend it into something that is no
  longer a velocity / COM; it is trained only by MSE against the simulator's
  truth (env group ``est_target``) with its own Adam, on the same rollout,
  mirrored too when symmetry augmentation is on;
* loading a checkpoint WITHOUT an estimator (run 14's 10,100) widens the head's
  first layer with ZERO columns for the estimate and zeroes the input weights
  of the wheel slots of ``joint_pos`` (they now carry the heading error,
  ``mdp/finetune10.py``; before they only ever saw zeros plus noise). The
  policy is therefore exactly 10,100 at the first step and learns to use the
  new information from there. The critic (``WideningMLPModel``) does the same
  for the payload columns appended to its input.

Deploy: ``policy(obs360) = head(lstm(obs), newest, estimator(obs))`` exported as
one TorchScript module with a single 360-d input (``as_jit``).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

from .window_rnn import WindowRNNModel, term_major_to_frames

EST_DIM = 11  # body velocity 3 + payload descriptor 8
# Wheel slots of joint_pos inside one 60-d frame: joint_pos starts at 9
# (command 3, ang_vel 3, gravity 3), wheel joints at 3, 7, 11, 15.
FRAME_WHEEL_COLS = (12, 16, 20, 24)


def _zero_cols(w: torch.Tensor, cols) -> torch.Tensor:
    w = w.clone()
    w[:, list(cols)] = 0.0
    return w


class EstimatorWindowRNNModel(WindowRNNModel):
    """Window-LSTM actor whose head also reads a detached velocity+payload estimate."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, estimator_hidden_dims=(256, 128),
                 est_dim: int = EST_DIM, **kwargs) -> None:
        self._est_dim = int(est_dim)
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.estimator = MLP(self.obs_dim, self._est_dim, list(estimator_hidden_dims),
                             kwargs.get("activation", "elu"))
        self.last_est: torch.Tensor | None = None

    def _get_latent_dim(self) -> int:
        return super()._get_latent_dim() + self._est_dim

    def _x(self, obs) -> torch.Tensor:
        return self.obs_normalizer(torch.cat([obs[g] for g in self.obs_groups], dim=-1))

    def estimate(self, obs) -> torch.Tensor:
        """Estimate with gradient, for the supervised update."""
        return self.estimator(self._x(obs))

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        x = self._x(obs)
        seq = term_major_to_frames(x, self._term_dims, self._frames)
        out = self.rnn(seq)[0]
        e = self.estimator(x).detach()
        self.last_est = e
        return torch.cat((out[:, -1], seq[:, -1], e), dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if not any(k.startswith("estimator.") for k in sd):
            own = self.state_dict()
            w = sd["mlp.0.weight"]
            if w.shape[1] == own["mlp.0.weight"].shape[1] - self._est_dim:
                hid = self._rnn_hidden
                head = own["mlp.0.weight"].new_zeros(own["mlp.0.weight"].shape)
                head[:, : w.shape[1]] = w
                head = _zero_cols(head, [hid + c for c in FRAME_WHEEL_COLS])
                sd["mlp.0.weight"] = head
                sd["rnn.weight_ih_l0"] = _zero_cols(sd["rnn.weight_ih_l0"], FRAME_WHEEL_COLS)
                for k, v in own.items():
                    if k.startswith("estimator."):
                        sd[k] = v
                print(f"[INFO] EstimatorWindowRNNModel: donor head {tuple(w.shape)} -> "
                      f"{tuple(head.shape)} (estimate columns = 0), wheel-slot input "
                      "weights zeroed, estimator starts fresh")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        det = self.distribution.as_deterministic_output_module() if self.distribution is not None else nn.Identity()
        return TorchEstWindowRNNActor(copy.deepcopy(self.rnn), copy.deepcopy(self.mlp),
                                      copy.deepcopy(self.estimator), det,
                                      copy.deepcopy(self.obs_normalizer), self._term_dims, self._frames)


class TorchEstWindowRNNActor(nn.Module):
    """TorchScript-ready deterministic actor: (B, 360) -> (B, 16), estimator inside."""

    def __init__(self, rnn, mlp, estimator, deterministic_output=None, obs_normalizer=None,
                 term_dims=(3, 3, 3, 16, 16, 16, 3), frames: int = 6) -> None:
        super().__init__()
        self.obs_normalizer = obs_normalizer if obs_normalizer is not None else nn.Identity()
        self.rnn = rnn
        self.mlp = mlp
        self.estimator = estimator
        self.deterministic_output = deterministic_output if deterministic_output is not None else nn.Identity()
        self.term_dims: list[int] = [int(d) for d in term_dims]
        self.frames: int = int(frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        seq = term_major_to_frames(x, self.term_dims, self.frames)
        out = self.rnn(seq)[0]
        e = self.estimator(x)
        return self.deterministic_output(self.mlp(torch.cat((out[:, -1], seq[:, -1], e), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        pass


class WideningMLPModel(MLPModel):
    """Critic MLP that accepts a donor with a NARROWER input (new columns = 0).

    ``zero_input_cols``: input columns whose donor weights are zeroed on such a
    load (Skate10: the wheel slots of the critic's joint_pos, now carrying the
    heading error).
    """

    def __init__(self, obs, obs_groups, obs_set, output_dim, zero_input_cols=(), **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self._zero_input_cols = tuple(int(c) for c in zero_input_cols)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        own = self.state_dict()["mlp.0.weight"]
        w = sd["mlp.0.weight"]
        if w.shape[1] < own.shape[1]:
            wide = own.new_zeros(own.shape)
            wide[:, : w.shape[1]] = w
            sd["mlp.0.weight"] = _zero_cols(wide, self._zero_input_cols)
            print(f"[INFO] WideningMLPModel: donor critic {tuple(w.shape)} -> {tuple(own.shape)} "
                  f"(new columns = 0; zeroed columns {list(self._zero_input_cols)})")
        return super().load_state_dict(sd, strict=strict, assign=assign)


class EstimatorPPO(PPO):
    """PPO + a supervised estimator update on the same rollout (kachua's, unchanged in spirit)."""

    def __init__(self, actor, critic, storage, estimator_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        cfg = {"target_group": "est_target", "learning_rate": 1e-3,
               "num_epochs": None, "num_mini_batches": None, **(estimator_cfg or {})}
        self.est_target_group = cfg["target_group"]
        self.est_epochs = cfg["num_epochs"] or self.num_learning_epochs
        self.est_mini_batches = cfg["num_mini_batches"] or self.num_mini_batches
        raw = self._raw_actor
        if not hasattr(raw, "estimator"):
            raise TypeError("EstimatorPPO needs an actor with an `estimator` (EstimatorWindowRNNModel)")
        self.est_optimizer = torch.optim.Adam(raw.estimator.parameters(), lr=cfg["learning_rate"])
        # The mirror loss is only LOGGED (use_mirror_loss False), yet rsl_rl
        # recomputes it with an extra actor pass on every mini-batch. Compute
        # it on the first mini-batch of each update and reuse the value.
        if self.symmetry is not None and not self.symmetry.use_mirror_loss:
            real = self.symmetry.compute_loss
            state = {"n": 0, "v": None}
            per_update = self.num_learning_epochs * self.num_mini_batches

            def cached(actor, batch, original_batch_size):
                if state["n"] % per_update == 0 or state["v"] is None:
                    state["v"] = real(actor, batch, original_batch_size)
                state["n"] += 1
                return state["v"]

            self.symmetry.compute_loss = cached

    def update(self) -> dict[str, float]:
        clear = self.storage.clear
        self.storage.clear = lambda: None  # keep the batch for the estimator pass
        try:
            loss_dict = super().update()
        finally:
            self.storage.clear = clear
        loss_dict["estimator"] = self._update_estimator()
        self.storage.clear()
        return loss_dict

    def _update_estimator(self) -> float:
        raw = self._raw_actor
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.est_mini_batches, self.est_epochs):
            obs = batch.observations
            if self.symmetry is not None and self.symmetry.use_data_augmentation:
                obs, _ = self.symmetry.data_augmentation_func(env=self.symmetry.env, obs=obs, actions=None)
            loss = nn.functional.mse_loss(raw.estimate(obs), obs[self.est_target_group])
            self.est_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(raw.estimator.parameters(), self.max_grad_norm)
            self.est_optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)
