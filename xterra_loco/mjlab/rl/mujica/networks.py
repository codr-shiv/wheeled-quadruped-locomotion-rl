"""MUJICA networks for DHAV-Hy (Li et al., "MUJICA: Multi-skill Unified Joint
Integration of Control Architecture for Wheeled-Legged Robots", arXiv 2605.13058).

Paper -> code map
-----------------
* **Online encoder / state estimator** (paper Sec. IV-A, Eq. 5):
  ``f_t = GRU(NN(o_{t-H:t}), f_{t-1})`` with ``f_t = [v_hat, c_hat, u_hat, e_hat]``.
  :class:`MujicaEstimator` runs a per-frame MLP ("NN") and a GRU over the H-frame
  observation window and decodes base linear velocity ``v_hat`` (3), per-body
  collision logits ``c_hat``, wheel-ground distances ``u_hat`` (4) and a unit-norm
  latent ``e_hat``.

  Deployment deviation, on purpose: the GRU starts from a zero state at the
  oldest frame of every window instead of carrying ``f_{t-1}`` across control
  steps. ``submission/final.pt`` must be a pure function of the observation
  history (README section 1 / ``scripts/export_final.py`` contract: "no hidden
  state between calls"), and the hidden evaluator never resets a recurrent
  state. The window already contains the recurrence the paper relies on; the
  history length is a config knob (``XT_ACTOR_HISTORY_LEN``).
* **Reference encoder + SwAV** (Eq. 6): :class:`ReferenceEncoder` maps the
  successor observation ``o_{t+1}`` (noise-free, privileged) to the latent target
  ``e_t``; :class:`SwAVLoss` is the swapped-prediction loss over learnable
  prototypes with Sinkhorn-Knopp codes (Caron et al. 2020, as used by HIM).
* **Actor** (Sec. IV-B): ``pi([o_t, f_t, zeta_t])`` - :class:`MujicaActor` consumes the
  newest frame, the (detached) estimates and the skill indicator ``zeta``.
* **Critics**: the reward critic and the (multi-head) constraint critic are
  plain ``rsl_rl`` ``MLPModel`` instances on the privileged ``critic`` group.

All inference paths are TorchScript-scriptable; :class:`MujicaPolicyExport`
is the ``(B, obs_dim) -> (B, 16)`` module written to ``submission/final.pt``.
"""

from __future__ import annotations

import copy
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, resolve_nn_activation

__all__ = [
    "build_mlp",
    "HistoryReshaper",
    "MujicaEstimator",
    "ReferenceEncoder",
    "SwAVLoss",
    "sinkhorn_knopp",
    "MujicaActor",
    "MujicaPolicyExport",
    "SkillSelectorNet",
]


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation: str = "elu",
    last_activation: str | None = None,
) -> nn.Sequential:
    """Linear/activation stack with a fresh activation module per layer."""
    layers: list[nn.Module] = []
    d = int(input_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(d, int(h)))
        layers.append(resolve_nn_activation(activation))
        d = int(h)
    layers.append(nn.Linear(d, int(output_dim)))
    if last_activation is not None:
        layers.append(resolve_nn_activation(last_activation))
    return nn.Sequential(*layers)


class HistoryReshaper(nn.Module):
    """Term-major, oldest-first flat history -> ``(B, H, F)`` frames.

    mjlab flattens every observation term's own history buffer oldest -> newest
    and concatenates per term (README section 8, ``deploy.yaml``
    ``history_layout: term_major_oldest_first``)::

        [cmd_t0..cmd_t5, angvel_t0..angvel_t5, ..., pose_t0..pose_t5]

    This gathers it into frames ``frames[:, h] = [cmd_h, angvel_h, ..., pose_h]``
    (h = 0 oldest, h = H-1 newest) with ONE ``index_select``, so it is cheap,
    exact and scriptable. The index is a persistent buffer so a scripted export
    carries it.
    """

    def __init__(self, term_dims: Sequence[int], history_length: int) -> None:
        super().__init__()
        term_dims = [int(w) for w in term_dims]
        if history_length < 1:
            raise ValueError(f"history_length must be >= 1, got {history_length}")
        if not term_dims or min(term_dims) < 1:
            raise ValueError(f"bad term_dims {term_dims}")
        self.history_length = int(history_length)
        self.frame_dim = int(sum(term_dims))
        self.flat_dim = int(self.frame_dim * self.history_length)
        starts: list[int] = []
        off = 0
        for w in term_dims:
            starts.append(off)
            off += w * self.history_length
        index: list[int] = []
        for h in range(self.history_length):
            for s, w in zip(starts, term_dims):
                index.extend(range(s + h * w, s + (h + 1) * w))
        assert len(index) == self.flat_dim and sorted(index) == list(range(self.flat_dim))
        self.register_buffer("index", torch.tensor(index, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = torch.index_select(x, 1, self.index)
        return frames.view(x.shape[0], self.history_length, self.frame_dim)


class MujicaEstimator(nn.Module):
    """Online encoder: per-frame MLP -> GRU over the window -> estimate heads."""

    def __init__(
        self,
        frame_dim: int,
        *,
        vel_dim: int = 3,
        contact_dim: int = 17,
        clearance_dim: int = 4,
        latent_dim: int = 16,
        embed_hidden_dims: Sequence[int] = (128,),
        embed_dim: int = 64,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        head_hidden_dims: Sequence[int] = (64,),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.frame_dim = int(frame_dim)
        self.vel_dim = int(vel_dim)
        self.contact_dim = int(contact_dim)
        self.clearance_dim = int(clearance_dim)
        self.latent_dim = int(latent_dim)
        self.split_sizes: List[int] = [
            self.vel_dim,
            self.contact_dim,
            self.clearance_dim,
            self.latent_dim,
        ]
        self.output_dim = int(sum(self.split_sizes))
        self.embed = build_mlp(frame_dim, embed_hidden_dims, embed_dim, activation, last_activation=activation)
        self.gru = nn.GRU(
            input_size=int(embed_dim),
            hidden_size=int(gru_hidden_dim),
            num_layers=int(gru_num_layers),
            batch_first=True,
        )
        self.head = build_mlp(gru_hidden_dim, head_hidden_dims, self.output_dim, activation)

    def forward(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``frames`` (B, H, F) -> (v_hat, c_logits, u_hat, e_hat[unit norm])."""
        b = frames.shape[0]
        h = frames.shape[1]
        emb = self.embed(frames.reshape(b * h, self.frame_dim)).reshape(b, h, -1)
        # Zero initial state at the oldest frame: stateless across calls.
        _, hn = self.gru(emb)
        out = self.head(hn[-1])
        parts = torch.split(out, self.split_sizes, dim=-1)
        vel = parts[0]
        contact_logits = parts[1]
        clearance = parts[2]
        latent = F.normalize(parts[3], p=2.0, dim=-1)
        return vel, contact_logits, clearance, latent

    @staticmethod
    def actor_features(
        vel: torch.Tensor,
        contact_logits: torch.Tensor,
        clearance: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        """What the actor consumes: collision logits become probabilities."""
        return torch.cat([vel, torch.sigmoid(contact_logits), clearance, latent], dim=-1)


class ReferenceEncoder(nn.Module):
    """Successor observation ``o_{t+1}`` -> unit-norm latent target ``e_t``."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        hidden_dims: Sequence[int] = (128, 64),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.net = build_mlp(input_dim, hidden_dims, latent_dim, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2.0, dim=-1)


@torch.no_grad()
def sinkhorn_knopp(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """Equipartitioned soft codes for a batch of prototype scores (SwAV Alg. 1).

    ``scores`` (B, K) -> codes (B, K), rows sum to 1, columns balanced. Max is
    subtracted before the exponential for numerical safety (does not change the
    normalized result).
    """
    q = torch.exp((scores - scores.max()) / eps).t()  # (K, B)
    q = q / q.sum().clamp_min(1e-12)
    k, b = q.shape
    for _ in range(iters):
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q = q / k
        q = q / q.sum(dim=0, keepdim=True).clamp_min(1e-12)
        q = q / b
    return (q * b).t()


class SwAVLoss(nn.Module):
    """Swapped-assignment loss between online (``e_hat``) and reference (``e``) latents."""

    def __init__(
        self,
        latent_dim: int = 16,
        num_prototypes: int = 32,
        temperature: float = 0.1,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, latent_dim), dim=-1))

    def forward(self, z_online: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        if z_online.shape[0] == 0:
            return z_online.sum() * 0.0
        with torch.no_grad():
            self.prototypes.data.copy_(F.normalize(self.prototypes.data, p=2.0, dim=-1))
        score_s = z_online @ self.prototypes.t()
        score_t = z_target @ self.prototypes.t()
        q_s = sinkhorn_knopp(score_s.detach(), self.sinkhorn_eps, self.sinkhorn_iters)
        q_t = sinkhorn_knopp(score_t.detach(), self.sinkhorn_eps, self.sinkhorn_iters)
        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)
        return -0.5 * ((q_s * log_p_t).sum(dim=-1) + (q_t * log_p_s).sum(dim=-1)).mean()


# --------------------------------------------------------------------------- #
# Actor
# --------------------------------------------------------------------------- #
class MujicaActor(nn.Module):
    """Stochastic MUJICA actor with an rsl_rl-compatible model interface.

    Input set: the ``history_group`` observation (term-major H-frame history, the
    deploy contract) and, if ``num_skills > 1``, the ``skill_group`` one-hot
    ``zeta``. The skill is internal to the policy network: it never enters the
    deployed observation vector (the export bakes it in, or computes it with
    the learned skill selector).
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        output_dim: int,
        *,
        term_dims: Sequence[int],
        history_length: int,
        history_group: str = "actor",
        skill_group: str | None = None,
        num_skills: int = 1,
        contact_dim: int = 17,
        clearance_dim: int = 4,
        latent_dim: int = 16,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        estimator_cfg: dict | None = None,
        detach_estimator: bool = True,
        distribution_cfg: dict | None = None,
        obs_normalization: bool = False,
    ) -> None:
        super().__init__()
        # Everything needed to rebuild this module without an env (export).
        self.export_meta = {
            "output_dim": int(output_dim),
            "term_dims": [int(w) for w in term_dims],
            "history_length": int(history_length),
            "num_skills": int(num_skills),
            "contact_dim": int(contact_dim),
            "clearance_dim": int(clearance_dim),
            "latent_dim": int(latent_dim),
            "hidden_dims": [int(h) for h in hidden_dims],
            "activation": activation,
            "estimator_cfg": copy.deepcopy(dict(estimator_cfg or {})),
            "detach_estimator": bool(detach_estimator),
            "distribution_cfg": copy.deepcopy(dict(distribution_cfg)) if distribution_cfg else None,
            "obs_normalization": bool(obs_normalization),
        }
        self.history_group = history_group
        self.skill_group = skill_group if num_skills > 1 else None
        self.num_skills = int(num_skills) if num_skills > 1 else 0
        self.detach_estimator = bool(detach_estimator)
        self.output_dim = int(output_dim)

        hist = obs[history_group]
        if hist.dim() != 2:
            raise ValueError(f"'{history_group}' obs must be 2-D, got {tuple(hist.shape)}")
        self.reshaper = HistoryReshaper(term_dims, history_length)
        if hist.shape[-1] != self.reshaper.flat_dim:
            raise ValueError(
                f"'{history_group}' width {hist.shape[-1]} != sum(term_dims) * history "
                f"= {self.reshaper.flat_dim} (term_dims={list(term_dims)}, H={history_length})"
            )
        if self.skill_group is not None:
            sk = obs[self.skill_group]
            if sk.shape[-1] != self.num_skills:
                raise ValueError(f"skill group width {sk.shape[-1]} != num_skills {self.num_skills}")

        frame_dim = self.reshaper.frame_dim
        self.frame_dim = frame_dim
        self.obs_dim = self.reshaper.flat_dim  # deployed input width
        est_kwargs = dict(estimator_cfg or {})
        self.estimator = MujicaEstimator(
            frame_dim,
            contact_dim=contact_dim,
            clearance_dim=clearance_dim,
            latent_dim=latent_dim,
            **est_kwargs,
        )

        # Optional normalizer over the deployed history vector (exported with the policy).
        self.obs_normalization = bool(obs_normalization)
        self.obs_normalizer = (
            EmpiricalNormalization(self.obs_dim) if self.obs_normalization else nn.Identity()
        )

        actor_in = frame_dim + self.estimator.output_dim + self.num_skills
        self.actor_input_dim = actor_in

        if distribution_cfg is not None:
            distribution_cfg = dict(distribution_cfg)
            dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
            mlp_out = self.distribution.input_dim
        else:
            self.distribution = None
            mlp_out = output_dim
        self.mlp = build_mlp(actor_in, hidden_dims, mlp_out, activation)
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    # ------------------------------------------------------------------ core
    def _frames(self, obs: TensorDict) -> torch.Tensor:
        x = self.obs_normalizer(obs[self.history_group])
        return self.reshaper(x)

    def estimate(self, obs: TensorDict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimator outputs WITH gradient (for the estimation loss)."""
        return self.estimator(self._frames(obs))

    def _mlp_input(
        self,
        obs: TensorDict,
        frames: torch.Tensor,
        est: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        skill: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = MujicaEstimator.actor_features(*est)
        if self.detach_estimator:
            feats = feats.detach()
        parts = [frames[:, -1, :], feats]
        if self.num_skills > 0:
            parts.append(skill if skill is not None else obs[self.skill_group])
        return torch.cat(parts, dim=-1)

    def forward_with_estimates(
        self,
        obs: TensorDict,
        stochastic_output: bool = False,
        skill: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """One estimator pass shared by the policy and the estimation loss."""
        frames = self._frames(obs)
        est = self.estimator(frames)
        mlp_out = self.mlp(self._mlp_input(obs, frames, est, skill))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_out)
                return self.distribution.sample(), est
            return self.distribution.deterministic_output(mlp_out), est
        return mlp_out, est

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state=None,
        stochastic_output: bool = False,
        skill: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del masks, hidden_state
        out, _ = self.forward_with_estimates(obs, stochastic_output=stochastic_output, skill=skill)
        return out

    def action_mean(self, obs: TensorDict, skill: torch.Tensor | None = None) -> torch.Tensor:
        """Deterministic action (distribution mean) with gradient, no distribution update."""
        frames = self._frames(obs)
        est = self.estimator(frames)
        mlp_out = self.mlp(self._mlp_input(obs, frames, est, skill))
        if self.distribution is not None:
            return self.distribution.deterministic_output(mlp_out)
        return mlp_out

    # ------------------------------------------------------- rsl_rl model API
    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean  # type: ignore[union-attr]

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std  # type: ignore[union-attr]

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy  # type: ignore[union-attr]

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params  # type: ignore[union-attr]

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)  # type: ignore[union-attr]

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)  # type: ignore[union-attr]

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(obs[self.history_group])  # type: ignore[operator]

    def policy_parameters(self) -> list[nn.Parameter]:
        """Parameters trained by the RL loss (everything except the estimator)."""
        est_ids = {id(p) for p in self.estimator.parameters()}
        return [p for p in self.parameters() if id(p) not in est_ids]

    # ------------------------------------------------------------- export
    @classmethod
    def from_meta(cls, meta: dict) -> "MujicaActor":
        """Rebuild an actor from ``export_meta`` (checkpoint key ``mujica_actor_meta``)."""
        m = copy.deepcopy(meta)
        flat = sum(m["term_dims"]) * m["history_length"]
        groups = {"actor": torch.zeros(1, flat)}
        skill_group = None
        if m["num_skills"] > 1:
            groups["skill"] = torch.zeros(1, m["num_skills"])
            skill_group = "skill"
        obs = TensorDict(groups, batch_size=[1])
        return cls(
            obs,
            m["output_dim"],
            term_dims=m["term_dims"],
            history_length=m["history_length"],
            skill_group=skill_group,
            num_skills=m["num_skills"],
            contact_dim=m["contact_dim"],
            clearance_dim=m["clearance_dim"],
            latent_dim=m["latent_dim"],
            hidden_dims=m["hidden_dims"],
            activation=m["activation"],
            estimator_cfg=m["estimator_cfg"],
            detach_estimator=m["detach_estimator"],
            distribution_cfg=m["distribution_cfg"],
            obs_normalization=m["obs_normalization"],
        )

    def as_jit(self, skill_index: int = 0, selector: nn.Module | None = None) -> nn.Module:
        return MujicaPolicyExport(self, skill_index=skill_index, selector=selector)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return _MujicaOnnxExport(MujicaPolicyExport(self), self.obs_dim)


# --------------------------------------------------------------------------- #
# Skill selector (Training S2)
# --------------------------------------------------------------------------- #
class SkillSelectorNet(nn.Module):
    """High-level selector: o_{t-H:t} (without zeta) -> skill logits (paper Sec. IV-D)."""

    def __init__(
        self,
        input_dim: int,
        num_skills: int,
        hidden_dims: Sequence[int] = (256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_skills = int(num_skills)
        self.net = build_mlp(input_dim, hidden_dims, num_skills, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# Deployment module: (B, obs_dim) -> (B, num_actions), stateless
# --------------------------------------------------------------------------- #
class MujicaPolicyExport(nn.Module):
    """TorchScript-able deterministic MUJICA policy.

    * input  ``(B, H*F)`` term-major oldest-first history (exactly the actor obs)
    * output ``(B, A)`` action mean
    * no state between calls; the skill indicator is either a fixed one-hot
      (``skill_index``) or ``argmax`` of the embedded learned skill selector.
    """

    def __init__(
        self,
        actor: MujicaActor,
        skill_index: int = 0,
        selector: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.reshaper = copy.deepcopy(actor.reshaper).cpu()
        self.normalizer = copy.deepcopy(actor.obs_normalizer).cpu()
        self.estimator = copy.deepcopy(actor.estimator).cpu()
        self.mlp = copy.deepcopy(actor.mlp).cpu()
        self.num_skills = int(actor.num_skills)
        self.history_length = int(actor.reshaper.history_length)
        self.frame_dim = int(actor.reshaper.frame_dim)
        self.input_dim = int(actor.obs_dim)
        self.use_selector = selector is not None and self.num_skills > 0
        self.selector = copy.deepcopy(selector).cpu() if self.use_selector else nn.Identity()
        one_hot = torch.zeros(max(self.num_skills, 1))
        if self.num_skills > 0:
            if not 0 <= skill_index < self.num_skills:
                raise ValueError(f"skill_index {skill_index} outside [0, {self.num_skills})")
            one_hot[skill_index] = 1.0
        self.register_buffer("skill_one_hot", one_hot)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.normalizer(x)
        frames = self.reshaper(xn)
        vel, contact_logits, clearance, latent = self.estimator(frames)
        feats = torch.cat([vel, torch.sigmoid(contact_logits), clearance, latent], dim=-1)
        if self.num_skills > 0:
            if self.use_selector:
                logits = self.selector(x)
                skill = F.one_hot(torch.argmax(logits, dim=-1), self.num_skills).to(x.dtype)
            else:
                skill = self.skill_one_hot.unsqueeze(0).expand(x.shape[0], self.num_skills)
            inp = torch.cat([frames[:, -1, :], feats, skill], dim=-1)
        else:
            inp = torch.cat([frames[:, -1, :], feats], dim=-1)
        return self.mlp(inp)

    @torch.jit.export
    def reset(self) -> None:
        """Stateless policy: nothing to reset (kept for rsl_rl export parity)."""
        pass


class HeadingHoldPolicy(nn.Module):
    """PID-type heading / line-hold controller wrapped around the exported policy.

    Uses ONLY the contract inputs (no extra observation):

    * world-frame yaw rate = -(gyro_b . gravity_b)  (IMU rotated by the gravity
      direction it already reports),
    * heading error  e = integral(world yaw rate - commanded yaw rate) dt,
    * cross-track    y = integral(v_x sin e + v_y cos e - v_y_cmd) dt, with the
      body velocity from the GRU state estimator (IMU + joint states),
    * corrected command  wz' = wz_cmd - kp (e - e_line) - kd (yaw rate error),
      e_line = clamp(-ky * y) steering back onto the commanded line.

    The corrected yaw-rate command replaces the newest command frame (a 6-slot
    buffer keeps the command history consistent). State resets on ``reset()`` or
    when the driver backfills the history (all frames identical = episode start).
    """

    def __init__(self, policy: MujicaPolicyExport, kp: float = 2.0, ki: float = 0.0, kd: float = 0.0,
                 ky: float = 0.0, wz_limit: float = 1.5, line_angle_max: float = 0.35,
                 ang_vel_scale: float = 0.25, dt: float = 0.02, turn_deadband: float = 0.05,
                 max_lateral_accel: float = 4.0) -> None:
        super().__init__()
        self.max_lateral_accel = float(max_lateral_accel)
        self.policy = policy
        self.estimator = policy.estimator  # driver looks for ``.estimator.reset``
        self.H = int(policy.history_length)
        self.kp, self.ki, self.kd, self.ky = float(kp), float(ki), float(kd), float(ky)
        self.wz_limit, self.line_angle_max = float(wz_limit), float(line_angle_max)
        self.ang_vel_scale, self.dt, self.turn_deadband = float(ang_vel_scale), float(dt), float(turn_deadband)
        self.register_buffer("heading_err", torch.zeros(1))
        self.register_buffer("heading_int", torch.zeros(1))
        self.register_buffer("cross_track", torch.zeros(1))
        self.register_buffer("wz_hist", torch.zeros(1, self.H))
        self.eval()

    @torch.jit.export
    def reset(self) -> None:
        self.heading_err.zero_()
        self.heading_int.zero_()
        self.cross_track.zero_()
        self.wz_hist.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self.H
        B = x.shape[0]
        if self.heading_err.shape[0] != B:
            self.heading_err = torch.zeros(B, device=x.device, dtype=x.dtype)
            self.heading_int = torch.zeros(B, device=x.device, dtype=x.dtype)
            self.cross_track = torch.zeros(B, device=x.device, dtype=x.dtype)
            self.wz_hist = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        cmd = x[:, 3 * (H - 1): 3 * H]
        gyro = x[:, 3 * H + 3 * (H - 1): 3 * H + 3 * H] / self.ang_vel_scale
        grav = x[:, 6 * H + 3 * (H - 1): 6 * H + 3 * H]
        # episode start: the driver replicates the first frame into every slot
        frames = self.policy.reshaper(x)
        fresh = (frames - frames[:, -1:, :]).abs().amax(dim=(1, 2)) == 0
        keep = (~fresh).to(x.dtype)
        self.heading_err = self.heading_err * keep
        self.heading_int = self.heading_int * keep
        self.cross_track = self.cross_track * keep
        self.wz_hist = torch.where(fresh.unsqueeze(1), cmd[:, 2:3].expand(B, H), self.wz_hist)

        wz_world = -(gyro * grav).sum(dim=-1)
        rate_err = wz_world - cmd[:, 2]
        e = self.heading_err + rate_err * self.dt
        e = torch.atan2(torch.sin(e), torch.cos(e))
        vel = self.estimator(self.policy.reshaper(self.policy.normalizer(x)))[0]
        straight = (cmd[:, 2].abs() < self.turn_deadband).to(x.dtype)
        y = (self.cross_track + (vel[:, 0] * torch.sin(e) + vel[:, 1] * torch.cos(e) - cmd[:, 1]) * self.dt) * straight
        y = y.clamp(-5.0, 5.0)
        moving = (cmd[:, 0].abs() > 0.3).to(x.dtype) * torch.sign(cmd[:, 0])
        e_line = (-self.ky * y).clamp(-self.line_angle_max, self.line_angle_max) * moving
        integ = (self.heading_int + (e - e_line) * self.dt).clamp(-1.0, 1.0)
        wz = cmd[:, 2] - self.kp * (e - e_line) - self.ki * integ - self.kd * rate_err
        lim = (self.max_lateral_accel / cmd[:, 0].abs().clamp(min=1e-3)).clamp(max=self.wz_limit)
        wz = torch.maximum(torch.minimum(wz, lim), -lim)
        self.heading_err = e.detach()
        self.heading_int = integ.detach()
        self.cross_track = y.detach()
        self.wz_hist = torch.cat([self.wz_hist[:, 1:], wz.unsqueeze(1)], dim=1).detach()

        x2 = x.clone()
        for h in range(H):
            x2[:, 3 * h + 2] = self.wz_hist[:, h]
        return self.policy(x2)


class _MujicaOnnxExport(nn.Module):
    is_recurrent: bool = False

    def __init__(self, policy: MujicaPolicyExport, input_dim: int) -> None:
        super().__init__()
        self.policy = policy
        self.input_size = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy(x)

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
