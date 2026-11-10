"""Actor that runs a GRU or LSTM over the 6-frame observation window.

The actor input stays the fixed 360-d vector (6 frames x 60-d, term-major,
oldest first) and the output stays 16-d. This module unpacks the 360-d vector
into a (6, 60) sequence of frames, runs a GRU or LSTM over it from the oldest
frame to the newest, and feeds ``[final RNN output, newest frame]`` into the
same MLP head and Gaussian distribution as the stock ``MLPModel``.

It is **stateless between control steps**: no hidden state is carried from one
call to the next, so it is a pure function of the 360-d input, just like the
MLP. PPO storage, ``final.pt`` (a plain TorchScript ``obs -> action``) and the
evaluator therefore need no recurrent handling.

Select it with ``scripts/mjlab/train.py --actor_arch gru|lstm`` (default
``mlp``, the stock actor).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import MLPModel

# Actor terms in obs order, one-step widths: command, base_ang_vel,
# projected_gravity, joint_pos, joint_vel, actions, pose_commands.
DHAV1W_TERM_DIMS: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
DHAV1W_FRAMES = 6


def term_major_to_frames(x: torch.Tensor, term_dims: list[int], frames: int) -> torch.Tensor:
    """(B, frames * sum(term_dims)) term-major -> (B, frames, sum(term_dims)), oldest first."""
    parts = []
    start = 0
    for d in term_dims:
        n = d * frames
        parts.append(x[:, start:start + n].reshape(x.shape[0], frames, d))
        start += n
    return torch.cat(parts, dim=-1)


def _make_rnn(rnn_type: str, input_size: int, hidden: int, layers: int) -> nn.Module:
    kind = rnn_type.lower()
    if kind == "gru":
        return nn.GRU(input_size, hidden, num_layers=layers, batch_first=True)
    if kind == "lstm":
        return nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True)
    raise ValueError(f"rnn_type must be 'gru' or 'lstm', got {rnn_type!r}")


class WindowRNNModel(MLPModel):
    """``MLPModel`` whose head reads a GRU/LSTM summary of the 6-frame window."""

    is_recurrent: bool = False  # stateless across steps; see module docstring

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 128,
        rnn_num_layers: int = 1,
        term_dims: tuple[int, ...] = DHAV1W_TERM_DIMS,
        frames: int = DHAV1W_FRAMES,
        heading_hold: dict | None = None,
        **kwargs,
    ) -> None:
        # Deploy-only: when set (e.g. in submission/agent.yaml), as_jit() wraps the
        # actor in HeadingHold (heading_hold.py). Training never reads it.
        self._heading_hold = dict(heading_hold) if heading_hold else None
        # Plain attributes may be set before nn.Module.__init__; the parent
        # calls _get_latent_dim() while building the head, so they must exist.
        self._term_dims = [int(d) for d in term_dims]
        self._frames = int(frames)
        self._frame_dim = sum(self._term_dims)
        self._rnn_hidden = int(rnn_hidden_dim)
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if self.obs_dim != self._frames * self._frame_dim:
            raise ValueError(
                f"WindowRNNModel expects {self._frames} x {self._frame_dim} = "
                f"{self._frames * self._frame_dim} inputs, got {self.obs_dim}"
            )
        self.rnn_type = rnn_type.lower()
        self.rnn = _make_rnn(self.rnn_type, self._frame_dim, self._rnn_hidden, int(rnn_num_layers))

    def _get_latent_dim(self) -> int:
        return self._rnn_hidden + self._frame_dim

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        x = self.obs_normalizer(x)
        seq = term_major_to_frames(x, self._term_dims, self._frames)
        out = self.rnn(seq)[0]
        return torch.cat((out[:, -1], seq[:, -1]), dim=-1)

    def as_jit(self) -> nn.Module:
        det = self.distribution.as_deterministic_output_module() if self.distribution is not None else nn.Identity()
        actor = TorchWindowRNNActor(
            copy.deepcopy(self.rnn), copy.deepcopy(self.mlp), det,
            copy.deepcopy(self.obs_normalizer), self._term_dims, self._frames,
        )
        if self._heading_hold is not None:
            from xterra_loco.mjlab.rl.heading_hold import HeadingHold
            return HeadingHold(actor, **self._heading_hold)
        return actor

    def as_onnx(self, verbose: bool) -> nn.Module:  # pragma: no cover
        raise NotImplementedError("Export WindowRNNModel with TorchScript (scripts/export_final.py).")


class TorchWindowRNNActor(nn.Module):
    """TorchScript-ready deterministic actor: (B, 360) -> (B, 16)."""

    def __init__(
        self,
        rnn: nn.Module,
        mlp: nn.Module,
        deterministic_output: nn.Module | None = None,
        obs_normalizer: nn.Module | None = None,
        term_dims: list[int] | tuple[int, ...] = DHAV1W_TERM_DIMS,
        frames: int = DHAV1W_FRAMES,
    ) -> None:
        super().__init__()
        self.obs_normalizer = obs_normalizer if obs_normalizer is not None else nn.Identity()
        self.rnn = rnn
        self.mlp = mlp
        self.deterministic_output = deterministic_output if deterministic_output is not None else nn.Identity()
        self.term_dims: list[int] = [int(d) for d in term_dims]
        self.frames: int = int(frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        seq = term_major_to_frames(x, self.term_dims, self.frames)
        out = self.rnn(seq)[0]
        latent = torch.cat((out[:, -1], seq[:, -1]), dim=-1)
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        pass


def rnn_from_state_dict(sd: dict[str, torch.Tensor]) -> nn.Module:
    """Rebuild the GRU/LSTM from an actor state_dict's ``rnn.*`` weights."""
    rnn_sd = {k[len("rnn."):]: v for k, v in sd.items() if k.startswith("rnn.")}
    w_ih, w_hh = rnn_sd["weight_ih_l0"], rnn_sd["weight_hh_l0"]
    hidden = int(w_hh.shape[1])
    gates = int(w_ih.shape[0]) // hidden
    kind = {3: "gru", 4: "lstm"}.get(gates)
    if kind is None:
        raise ValueError(f"cannot tell GRU from LSTM: {w_ih.shape[0]} rows for hidden {hidden}")
    layers = 1 + max(int(k.rsplit("_l", 1)[1]) for k in rnn_sd if k.startswith("weight_ih_l"))
    rnn = _make_rnn(kind, int(w_ih.shape[1]), hidden, layers)
    rnn.load_state_dict(rnn_sd)
    return rnn
