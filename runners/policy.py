"""DHAV-Hy policy architecture and loader (endterm guidelines 1.1: "the policy architecture must be defined in the
runner files so the checkpoint loads without extra code").

Architecture (stock rsl-rl actor, unchanged from the organisers' starter):
    input   360 = 6 history frames x 60, term-major, oldest first (deploy.yaml ``observations``)
    MLP     360 -> 512 -> 256 -> 128 -> 16, ELU between layers, no output activation
    output  16 = FL, FR, RL, RR x (hip, thigh, calf position targets; wheel velocity target), at 50 Hz

``final.pt`` at the repository root is TorchScript: the IMU slow-down governor (deploy.yaml ``slowdown_governor``) and
a command clamp to the trained range (plus a lateral-acceleration envelope |wz| <= lat_acc / |vx|) wrapped around this
actor. The governor is stateful: call ``reset_state(batch)`` at the start of a run (``PolicyRunner.reset`` does).
``final_nogov.pt`` is the same policy without the governor (stateless).
``load_policy`` accepts either that TorchScript file or a raw training checkpoint (``model_N.pt`` with
``actor_state_dict``), which it rebuilds with :class:`DhavActor`.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

OBS_DIM = 360
ONE_STEP_OBS = 60
HISTORY = 6
ACTION_DIM = 16
HIDDEN = (512, 256, 128)


class DhavActor(nn.Module):
    """The deployed actor: the rsl-rl ``mlp`` Sequential, same parameter names (``mlp.0.weight`` ...)."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: tuple[int, ...] = HIDDEN, action_dim: int = ACTION_DIM):
        super().__init__()
        dims = (obs_dim, *hidden, action_dim)
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ELU()]
        self.mlp = nn.Sequential(*layers[:-1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)


def actor_from_checkpoint(ckpt: dict) -> DhavActor:
    sd = {k: v for k, v in ckpt["actor_state_dict"].items() if k.startswith("mlp.")}
    actor = DhavActor()
    actor.load_state_dict(sd, strict=True)
    return actor.eval()


def load_policy(path: str | Path = "final.pt", device: str = "cpu") -> torch.nn.Module:
    """TorchScript final.pt or a raw checkpoint -> a module mapping (B, 360) -> (B, 16)."""
    path = Path(path)
    try:
        pol = torch.jit.load(str(path), map_location=device)
    except RuntimeError:
        ck = torch.load(str(path), map_location=device, weights_only=False)
        pol = actor_from_checkpoint(ck).to(device)
    pol.eval()
    return pol


if __name__ == "__main__":
    import sys

    p = load_policy(sys.argv[1] if len(sys.argv) > 1 else "final.pt")
    with torch.inference_mode():
        out = p(torch.zeros(1, OBS_DIM))
    assert out.shape == (1, ACTION_DIM), out.shape
    print(f"[OK] {sys.argv[1] if len(sys.argv) > 1 else 'final.pt'}: obs {OBS_DIM} -> action {tuple(out.shape)}")
