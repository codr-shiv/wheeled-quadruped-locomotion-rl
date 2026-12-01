"""DHAV-Hy policy architecture and loader (endterm guidelines 1.1: "the policy architecture must be defined in the
runner files so the checkpoint loads without extra code").

Architecture (branch ``lstm_final``: curriculum_till_speed's S0-S4V with the stateful LSTM of ``lstm_scratch``): a **stateful LSTM** policy.

    input   60 = ONE observation frame per 50 Hz step (deploy.yaml ``observations``, ``history_size: 1``):
            velocity_commands 3, base_ang_vel 3 (x 0.25), projected_gravity 3, joint_pos_rel 16 (wheels zeroed),
            joint_vel_rel 16 (x 0.05), last_action 16, pose_commands 3
    memory  LSTM 60 -> 256 (1 layer); hidden state h, c of shape (1, B, 256)
    head    MLP 256 -> 512 -> 256 -> 128 -> 16, ELU between layers, no output activation
    output  16 = FL, FR, RL, RR x (hip, thigh, calf position targets; wheel velocity target)

Memory semantics (trained this way, CURRICULUM_V2_PLAN.md section 3): h = c = 0 at power-on, then the state is
carried across every step and is **never reset**, not even when an episode / run ends (7 % of training resets start
from zeros, the rest keep their memory, so a stale state is in distribution). The module therefore needs nothing
from the caller:

* ``policy(obs)``: (B, 60) -> (B, 16). Keeps h, c inside the module. If B differs from the stored state's batch
  (first call, or a caller that switches batch size), the state is re-created as zeros for that batch, so a hidden
  evaluator that calls ``final.pt`` like a stateless policy works at any batch size and never raises.
* ``policy.reset_state(batch_size)``: zeros for ``batch_size`` robots (power-on). Optional.
* ``policy.step(obs, h, c) -> (action, h, c)``: pure function with an explicit state, for callers that keep it.
* ``policy.get_state() -> (h, c)``.

The command clamp to the trained range and the lateral-acceleration envelope |wz| <= lat_acc / |vx| are part of the
module (``cmd_lo`` / ``cmd_hi`` / ``lat_acc``), applied to the command slots (the first 3 inputs) before the LSTM.
The zero-command wheel lock (``set_wheel_lock``, ``wl_*`` buffers) acts on the output: zero command and all wheels
nearly still -> wheel velocity targets 0. The memory still advances on every step, locked or not.

``final.pt`` at the repository root is this module, TorchScripted. ``load_policy`` accepts that file or a raw
training checkpoint (``model_N.pt``: rsl_rl ``StatefulRNNModel`` with ``rnn.rnn.*`` and ``mlp.*`` keys).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

ONE_STEP_OBS = 60
OBS_DIM = ONE_STEP_OBS
HISTORY = 1
ACTION_DIM = 16
RNN_HIDDEN = 256
RNN_LAYERS = 1
HIDDEN = (512, 256, 128)
CMD_DIM = 3


class StatefulLSTMPolicy(nn.Module):
    """LSTM(60 -> 256) -> MLP(256 -> 512 -> 256 -> 128 -> 16), stateful (see the module docstring)."""

    def __init__(self, obs_dim: int = OBS_DIM, rnn_hidden: int = RNN_HIDDEN, rnn_layers: int = RNN_LAYERS,
                 hidden: tuple[int, ...] = HIDDEN, action_dim: int = ACTION_DIM):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.rnn_hidden = int(rnn_hidden)
        self.rnn_layers = int(rnn_layers)
        self.rnn = nn.LSTM(obs_dim, rnn_hidden, rnn_layers)
        dims = (rnn_hidden, *hidden, action_dim)
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ELU()]
        self.mlp = nn.Sequential(*layers[:-1])
        self.register_buffer("h", torch.zeros(rnn_layers, 1, rnn_hidden))
        self.register_buffer("c", torch.zeros(rnn_layers, 1, rnn_hidden))
        inf = float("inf")
        self.register_buffer("cmd_lo", torch.full((CMD_DIM,), -inf))
        self.register_buffer("cmd_hi", torch.full((CMD_DIM,), inf))
        self.register_buffer("lat_acc", torch.zeros(()))
        # Zero-command wheel lock (branch curriculum_till_speed, user decision 2026-12-01, SLOPE_ROOT_CAUSE.md 16/18):
        # off until ``set_wheel_lock``. On the current frame: all |cmd| < cmd_eps AND every wheel slower than w_eps
        # -> the 4 wheel actions become -brake_k * wheel speed (0 = target 0, the velocity loop brakes the wheel).
        self.register_buffer("wl_on", torch.zeros(()))
        self.register_buffer("wl_cmd_eps", torch.zeros(()))
        self.register_buffer("wl_w_eps_obs", torch.zeros(()))
        self.register_buffer("wl_brake_k", torch.zeros(()))
        self.register_buffer("wl_inv_wvel_scale", torch.ones(()))
        self.register_buffer("wl_inv_act_scale", torch.ones(()))
        self.register_buffer("wl_target_max", torch.zeros(()))
        self.register_buffer("wl_wvel_idx", torch.zeros(4, dtype=torch.long))
        self.register_buffer("wl_wact_idx", torch.zeros(4, dtype=torch.long))

    # ------------------------------------------------------------------ wheel lock
    def set_wheel_lock(self, wvel_idx, wact_idx, wvel_scale: float, cmd_eps: float, w_eps: float,
                       brake_k: float = 0.0, act_scale: float = 5.0, target_max: float = 10.0) -> None:
        """Enable the lock. ``wvel_idx``: wheel joint_vel_rel slots of the 60-d frame; ``wact_idx``: wheel action
        slots; ``wvel_scale``: joint_vel_rel obs scale; ``act_scale``: wheel action scale (target = action x scale)."""
        self.wl_wvel_idx.copy_(torch.as_tensor(list(wvel_idx), dtype=torch.long))
        self.wl_wact_idx.copy_(torch.as_tensor(list(wact_idx), dtype=torch.long))
        self.wl_inv_wvel_scale.fill_(1.0 / float(wvel_scale))
        self.wl_inv_act_scale.fill_(1.0 / float(act_scale))
        self.wl_cmd_eps.fill_(float(cmd_eps))
        self.wl_w_eps_obs.fill_(float(w_eps) * float(wvel_scale))
        self.wl_brake_k.fill_(float(brake_k))
        self.wl_target_max.fill_(float(target_max))
        self.wl_on.fill_(1.0)

    def _wheel_lock(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        zero_cmd = (obs[:, :3].abs() < self.wl_cmd_eps).all(dim=1)
        wv = obs[:, self.wl_wvel_idx]
        stopped = (wv.abs() < self.wl_w_eps_obs).all(dim=1)
        lock = (zero_cmd & stopped).unsqueeze(1)
        tgt = torch.clamp(-self.wl_brake_k * wv * self.wl_inv_wvel_scale, -self.wl_target_max, self.wl_target_max)
        hold = act.clone()
        hold[:, self.wl_wact_idx] = tgt * self.wl_inv_act_scale
        return torch.where(lock, hold, act)

    # ------------------------------------------------------------------ command clamp
    def set_command_clamp(self, lo, hi, lat_acc: float = 0.0) -> None:
        self.cmd_lo.copy_(torch.as_tensor(lo, dtype=torch.float32))
        self.cmd_hi.copy_(torch.as_tensor(hi, dtype=torch.float32))
        self.lat_acc.fill_(float(lat_acc))

    def _clamp_obs(self, obs: torch.Tensor) -> torch.Tensor:
        cmd = torch.maximum(torch.minimum(obs[:, :3], self.cmd_hi), self.cmd_lo)
        if float(self.lat_acc) > 0.0:
            lim = self.lat_acc / cmd[:, 0].abs().clamp_min(1e-3)
            wz = torch.maximum(torch.minimum(cmd[:, 2], lim), -lim)
            cmd = torch.stack([cmd[:, 0], cmd[:, 1], wz], dim=1)
        return torch.cat([cmd, obs[:, 3:]], dim=1)

    # ------------------------------------------------------------------ state
    @torch.jit.export
    def reset_state(self, batch_size: int = 1) -> None:
        """Power-on: h = c = 0 for ``batch_size`` robots."""
        self.h = torch.zeros(self.rnn_layers, batch_size, self.rnn_hidden, dtype=self.h.dtype, device=self.h.device)
        self.c = torch.zeros(self.rnn_layers, batch_size, self.rnn_hidden, dtype=self.c.dtype, device=self.c.device)

    @torch.jit.export
    def get_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.h, self.c

    @torch.jit.export
    def step(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure step: (obs (B, 60), h, c (layers, B, 256)) -> (action (B, 16), h', c')."""
        with torch.no_grad():
            x = self._clamp_obs(obs)
            y, (h2, c2) = self.rnn(x.unsqueeze(0), (h, c))
            a = self.mlp(y.squeeze(0))
            if float(self.wl_on) > 0.0:
                a = self._wheel_lock(obs, a)
            return a, h2, c2

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.h.shape[1] != b or self.h.device != obs.device:
            self.h = torch.zeros(self.rnn_layers, b, self.rnn_hidden, dtype=obs.dtype, device=obs.device)
            self.c = torch.zeros(self.rnn_layers, b, self.rnn_hidden, dtype=obs.dtype, device=obs.device)
        a, h, c = self.step(obs, self.h, self.c)
        self.h = h
        self.c = c
        return a

    # ------------------------------------------------------------------ build from training
    @classmethod
    def from_actor_state_dict(cls, sd: dict) -> "StatefulLSTMPolicy":
        """Rebuild from an rsl_rl ``StatefulRNNModel`` / ``RNNModel`` actor state dict (keys ``rnn.rnn.*``,
        ``mlp.N.*``; ``distribution.*`` ignored: deployment uses the mean)."""
        if "rnn.rnn.weight_ih_l0" not in sd:
            raise ValueError("actor_state_dict has no 'rnn.rnn.weight_ih_l0': not an LSTM actor of this branch")
        if any(k.startswith("obs_normalizer.") for k in sd):
            raise ValueError("actor has an observation normalizer; this branch trains with obs_normalization=False")
        layers = sorted({int(k.split("_l")[-1]) for k in sd if k.startswith("rnn.rnn.weight_ih_l")})
        w_ih = sd["rnn.rnn.weight_ih_l0"]
        rnn_hidden, obs_dim = int(w_ih.shape[0]) // 4, int(w_ih.shape[1])
        lin = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        hidden = tuple(int(sd[f"mlp.{i}.weight"].shape[0]) for i in lin[:-1])
        action_dim = int(sd[f"mlp.{lin[-1]}.weight"].shape[0])
        pol = cls(obs_dim, rnn_hidden, len(layers), hidden, action_dim)
        rnn_sd = {k[len("rnn.rnn."):]: v for k, v in sd.items() if k.startswith("rnn.rnn.")}
        mlp_sd = {k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")}
        pol.rnn.load_state_dict(rnn_sd, strict=True)
        pol.mlp.load_state_dict(mlp_sd, strict=True)
        return pol.eval()


def actor_from_checkpoint(ckpt: dict) -> StatefulLSTMPolicy:
    return StatefulLSTMPolicy.from_actor_state_dict(ckpt["actor_state_dict"])


def is_lstm_checkpoint(ckpt) -> bool:
    return isinstance(ckpt, dict) and "rnn.rnn.weight_ih_l0" in (ckpt.get("actor_state_dict") or {})


def load_policy(path: str | Path = "final.pt", device: str = "cpu") -> torch.nn.Module:
    """TorchScript final.pt or a raw LSTM checkpoint -> a stateful module mapping (B, 60) -> (B, 16), state zeroed."""
    path = Path(path)
    try:
        pol = torch.jit.load(str(path), map_location=device)
    except RuntimeError:
        ck = torch.load(str(path), map_location=device, weights_only=False)
        if not is_lstm_checkpoint(ck):
            raise ValueError(f"{path}: neither TorchScript nor an LSTM training checkpoint of this branch")
        pol = actor_from_checkpoint(ck).to(device)
    pol.eval()
    pol.reset_state(1)
    return pol


if __name__ == "__main__":
    import sys

    p = load_policy(sys.argv[1] if len(sys.argv) > 1 else "final.pt")
    with torch.inference_mode():
        out = p(torch.zeros(1, OBS_DIM))
        h1 = p.get_state()[0].clone()
        out2 = p(torch.zeros(1, OBS_DIM))
        h2 = p.get_state()[0].clone()
        p.reset_state(1)
        out3 = p(torch.zeros(1, OBS_DIM))
        outb = p(torch.zeros(4, OBS_DIM))   # batch change: state re-created, no error
    assert out.shape == (1, ACTION_DIM) and outb.shape == (4, ACTION_DIM), (out.shape, outb.shape)
    assert not torch.equal(h1, h2), "hidden state did not advance"
    assert torch.allclose(out, out3), "reset_state(1) did not restore the power-on state"
    print(f"[OK] {sys.argv[1] if len(sys.argv) > 1 else 'final.pt'}: obs {OBS_DIM} -> action {tuple(out.shape)}, "
          f"stateful (h {tuple(h1.shape)}), reset_state and batch change OK")
