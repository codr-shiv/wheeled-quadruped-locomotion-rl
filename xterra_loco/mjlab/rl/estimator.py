"""Body-velocity estimator, after the Go1W wheel-legged paper (IROS 2025, Sec. II-C1).

The actor has no body-velocity observation: its only speed cue is wheel speed,
which is wrong whenever wheels slip or lift. Following the paper:

* a small MLP estimates the body-frame linear velocity ``v_hat`` (3) from the
  actor's own proprioceptive history (the paper uses H = 10 frames; our actor
  obs already carries H = 6 frames, 0.12 s, and is reused verbatim so the
  deploy-side input is unchanged);
* the actor consumes ``[obs, v_hat]``;
* the estimator is trained by supervised MSE against the simulator's true
  body velocity (env obs group ``est_target``) on every PPO update, from the
  same rollout batch -- "trained and updated simultaneously".

Design choices the paper leaves open (documented, not hidden):

* ``v_hat`` is DETACHED where it enters the actor, so PPO gradients cannot
  reshape it into something that is no longer a velocity (deploy and logging
  read it as m/s). The estimator therefore only ever sees its MSE gradient,
  and gets its own Adam optimizer, stepped right after PPO's update on the
  same storage (PPO's importance ratios stay consistent within the update).
* With symmetry augmentation on, the estimator batch is mirrored too.

Warm start from a plain 360-d ``MLPModel`` checkpoint is supported: the first
actor layer is widened with ZERO columns for ``v_hat`` (so the donor policy's
behaviour is reproduced exactly at iteration 0) and the estimator starts
fresh.

Deploy contract: ``policy(obs360) = mlp(cat(obs360, estimator(obs360)))``.
``as_onnx`` / ``as_jit`` export that whole function with the same single
360-d input, so controllers need no change beyond loading the new file.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState

EST_DIM = 3


class EstimatorMLPModel(MLPModel):
    """``MLPModel`` actor with a body-velocity estimator in front of its MLP."""

    def __init__(self, obs, obs_groups, obs_set, output_dim,
                 estimator_hidden_dims=(256, 128), **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.estimator = MLP(self.obs_dim, EST_DIM, list(estimator_hidden_dims),
                             kwargs.get("activation", "elu"))
        self.last_v_est: torch.Tensor | None = None

    # MLP head sees obs + v_hat
    def _get_latent_dim(self) -> int:
        return self.obs_dim + EST_DIM

    def estimate(self, obs: TensorDict) -> torch.Tensor:
        """Estimated body velocity [B, 3] (with gradient), for the MSE update."""
        return self.estimator(super().get_latent(obs))

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None,
                   hidden_state: HiddenState = None) -> torch.Tensor:
        base = super().get_latent(obs, masks, hidden_state)
        v = self.estimator(base).detach()
        self.last_v_est = v
        return torch.cat([base, v], dim=-1)

    # --- warm start from a plain MLPModel actor --------------------------
    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if not any(k.startswith("estimator.") for k in sd):
            w_key = next(k for k in sd if k.startswith("mlp.") and k.endswith("weight"))
            own = self.state_dict()[w_key]
            if sd[w_key].shape[1] == own.shape[1] - EST_DIM:
                widened = own.new_zeros(own.shape)
                widened[:, : sd[w_key].shape[1]] = sd[w_key]  # v_hat columns = 0
                sd[w_key] = widened
                for k, v in self.state_dict().items():
                    if k.startswith("estimator."):
                        sd[k] = v  # keep the fresh estimator
                print("[INFO] EstimatorMLPModel: widened donor actor "
                      f"{tuple(state_dict[w_key].shape)} -> {tuple(own.shape)}; "
                      "estimator starts fresh, v_hat weights start at 0")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    # --- export: one 360-d input, estimator included -----------------------
    def as_jit(self) -> nn.Module:
        return _ExportEstimatorModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        m = _ExportEstimatorModel(self)
        m.verbose = verbose
        return m


class _ExportEstimatorModel(nn.Module):
    is_recurrent: bool = False

    def __init__(self, model: EstimatorMLPModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.estimator = copy.deepcopy(model.estimator)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (model.distribution.as_deterministic_output_module()
                                     if model.distribution is not None else nn.Identity())
        self.input_size = model.obs_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        v = self.estimator(x)
        return self.deterministic_output(self.mlp(torch.cat([x, v], dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class EstimatorPPO(PPO):
    """PPO + supervised velocity-estimator update on the same rollout."""

    def __init__(self, actor, critic, storage, estimator_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        cfg = {"target_group": "est_target", "learning_rate": 1e-3,
               "num_epochs": None, "num_mini_batches": None, **(estimator_cfg or {})}
        self.est_target_group = cfg["target_group"]
        self.est_epochs = cfg["num_epochs"] or self.num_learning_epochs
        self.est_mini_batches = cfg["num_mini_batches"] or self.num_mini_batches
        raw = getattr(self, "_raw_actor", None) or actor
        if not hasattr(raw, "estimator"):
            raise TypeError("EstimatorPPO needs an EstimatorMLPModel actor")
        self.est_optimizer = torch.optim.Adam(raw.estimator.parameters(), lr=cfg["learning_rate"])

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
        raw = getattr(self, "_raw_actor", None) or self.actor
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
            total += loss.item(); n += 1
        return total / max(n, 1)
