"""ATRos PRPN (Prediction Policy Network) and Actor architecture for DHAV-Hy.

Paper reference:
    "ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots"
    (arXiv:2510.09980).

Paper fidelity vs. platform adaptation choices:
- Paper specifies:
    * PRPN encodes proprioceptive history to predict body velocity (v_hat)
      and output an implicit latent embedding (z).
    * Actor consumes current observation, predicted velocity, and latent embedding.
    * Actor-critic policy trained via PPO.
- Platform adaptation choices for DHAV-Hy (16-DoF wheeled quadruped):
    * 360-D observation history: 6 frames x 60 dims (term-major oldest-first).
      DHAV-Hy includes 3-D pose_commands term (60-D frame vs. paper's 57-D).
    * PRPN encoder MLP: 360 -> 256 -> 128 with ELU activations.
    * Heads: velocity head (128 -> 3), latent head (128 -> 16).
    * Actor input: 60 (current obs o_t) + 3 (v_hat) + 16 (z) = 79 dims.
    * Actor MLP: 79 -> 512 -> 256 -> 128 -> 16 with ELU activations.
    * Detach rule: v_hat is detached before feeding to the actor, so policy
      exploration noise does not distort velocity estimation.
    * Latent gradient flow: z is NOT detached, so PPO surrogate loss gradients
      backpropagate through z into the PRPN encoder backbone.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState


class PRPNEncoder(nn.Module):
    """PRPN History Encoder: 360 -> 256 -> 128 -> (v_hat[3], z[16])."""

    def __init__(
        self,
        in_dim: int = 360,
        feat_dim: int = 128,
        vel_dim: int = 3,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ELU(),
            nn.Linear(256, feat_dim),
            nn.ELU(),
        )
        self.vel_head = nn.Linear(feat_dim, vel_dim)
        self.latent_head = nn.Linear(feat_dim, latent_dim)

    def forward(self, obs_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(obs_hist)
        v_hat = self.vel_head(feat)
        z = self.latent_head(feat)
        return v_hat, z


class _TorchPRPNActor(nn.Module):
    """Exportable TorchScript wrapper for PRPNActor inference."""

    def __init__(self, model: PRPNActor) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(model.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        self.register_buffer("newest_frame_idx", model.newest_frame_idx.clone())
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run deterministic inference directly on the 360-D observation buffer."""
        v_hat, z = self.encoder(x)
        o_t = x[:, self.newest_frame_idx]
        latent = torch.cat([o_t, v_hat, z], dim=-1)
        out = self.mlp(latent)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        """No-op reset for feedforward export contract."""
        pass


class PRPNActor(MLPModel):
    """ATRos Actor: embeds 360-D history, slices 60-D current obs, and predicts 16-D action.

    Subclasses RSL-RL 5.4.0's MLPModel, preserving all Gaussian distribution, log-prob,
    entropy, and checkpointing interfaces.
    """

    # Pre-computed term-major slice indices for the newest frame across all 7 terms:
    # command(3), base_ang_vel(3), projected_gravity(3), joint_pos(16),
    # joint_vel(16), actions(16), pose_commands(3) = 60 dims.
    NEWEST_FRAME_IDX = torch.tensor(
        list(range(15, 18)) +    # cmd (3)
        list(range(33, 36)) +    # ang_vel (3)
        list(range(51, 54)) +    # gravity (3)
        list(range(134, 150)) +  # joint_pos (16)
        list(range(230, 246)) +  # joint_vel (16)
        list(range(326, 342)) +  # actions (16)
        list(range(357, 360)),   # pose_cmd (3)
        dtype=torch.long,
    )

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
        **kwargs,
    ) -> None:
        # super().__init__ invokes self._get_latent_dim(), creating self.mlp with input 79
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        # Register PRPN encoder and frame slicing buffer
        self.encoder = PRPNEncoder(in_dim=360, feat_dim=128, vel_dim=3, latent_dim=16)
        self.register_buffer("newest_frame_idx", self.NEWEST_FRAME_IDX)

    def _get_latent_dim(self) -> int:
        """MLP input: current obs (60) + velocity (3) + latent (16) = 79 dims."""
        return 60 + 3 + 16

    def get_latent(
        self,
        obs: TensorDict | torch.Tensor,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        """Extract o_t and embed history into the 79-D latent for the actor MLP."""
        if isinstance(obs, TensorDict):
            obs_hist = obs["actor"]
        else:
            obs_hist = obs

        # Ensure index tensor is on matching device
        idx = self.newest_frame_idx.to(obs_hist.device)

        # 1. Encode history -> (v_hat[3], z[16])
        v_hat, z = self.encoder(obs_hist)

        # 2. Extract current observation (newest frame)
        o_t = obs_hist[:, idx]

        # 3. Concatenate: [o_t, detach(v_hat), z] -> 79-D
        latent = torch.cat([o_t, v_hat.detach(), z], dim=-1)
        return latent

    def as_jit(self) -> nn.Module:
        """Return an exportable JIT module compatible with TorchScript."""
        return _TorchPRPNActor(self)
