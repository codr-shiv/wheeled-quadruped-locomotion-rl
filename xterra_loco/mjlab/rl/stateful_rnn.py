"""Stateful LSTM actor / critic for curriculum v2 (docs/handover/e2e_live/CURRICULUM_V2_PLAN.md section 3).

rsl_rl's ``RNNModel`` zeroes the hidden state of every environment that is done. Here the memory is **stateful**:
on an episode end the hidden state is kept (the robot does not know an episode ended, exactly as on hardware, where
the memory is never cleared after power-on), except for a random ``zero_frac`` (7 %) of the resets, which start from
h = c = 0 so the power-on state stays in the training distribution.

The decision of which done environments are zeroed is made ONCE per step by the algorithm
(:meth:`xterra_loco.mjlab.rl.anchored_ppo.AnchoredPPO.process_env_step`) and handed to the actor and the critic
through :meth:`StatefulRNNModel.set_zero_mask`, so the two networks always agree. Called without a mask (rsl_rl's
own ``reset(dones)``), the model keeps the state of every done environment.

Training consistency: rsl_rl stores the hidden state at every rollout step *before* the action
(``PPO.act``) and the recurrent mini-batch generator starts each trajectory segment from the stored state at its
first step. A kept state is therefore exactly what the update replays; a zeroed one is stored as zeros. Nothing else
in rsl_rl's recurrent path changes (truncated BPTT within one rollout of ``num_steps_per_env`` steps).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import HiddenState


class StatefulRNNModel(RNNModel):
    """``RNNModel`` whose hidden state survives episode ends (except the zero-state fraction)."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        rnn_type: str = "lstm",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        keep_state: bool = True,
        zero_frac: float = 0.07,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
                         distribution_cfg, rnn_type, rnn_hidden_dim, rnn_num_layers)
        self.keep_state = bool(keep_state)
        self.zero_frac = float(zero_frac)
        self._zero_mask: torch.Tensor | None = None
        # bookkeeping for logs / tests: resets seen and resets that started from zeros
        self.n_resets = 0
        self.n_zeroed = 0

    def set_zero_mask(self, mask: torch.Tensor | None) -> None:
        """Environments whose state the NEXT ``reset(dones)`` call zeroes (a subset of the done ones)."""
        self._zero_mask = mask

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        if dones is None or not self.keep_state:
            super().reset(dones, hidden_state)
            return
        if hidden_state is not None:
            raise NotImplementedError("custom hidden state with dones is not supported")
        mask, self._zero_mask = self._zero_mask, None
        self.n_resets += int((dones > 0).sum())
        if mask is None or self.rnn.hidden_state is None:
            return
        mask = mask.bool() & (dones > 0)
        n = int(mask.sum())
        if n == 0:
            return
        self.n_zeroed += n
        hs = self.rnn.hidden_state
        for h in hs if isinstance(hs, tuple) else (hs,):
            h[..., mask, :] = 0.0


def draw_zero_mask(dones: torch.Tensor, frac: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Bernoulli(frac) over the done environments: which resets start from h = c = 0."""
    d = dones.reshape(-1) > 0
    if frac <= 0.0:
        return torch.zeros_like(d)
    if frac >= 1.0:
        return d
    u = torch.rand(d.shape, device=d.device, generator=generator)
    return d & (u < frac)


__all__ = ["StatefulRNNModel", "draw_zero_mask"]
