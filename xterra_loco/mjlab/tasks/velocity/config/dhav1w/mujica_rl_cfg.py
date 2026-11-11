"""Runner/agent configuration for the MUJICA DHAV-Hy task.

The algorithm is :class:`xterra_loco.mjlab.rl.mujica.algorithm.MujicaP3O`
(resolved by rsl_rl from ``algorithm.class_name``); it builds the GRU-estimator
actor, the reward critic and the multi-head constraint critic itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from xterra_loco.mjlab.rl.mujica.runner import MujicaOnPolicyRunner

from .mujica_env_cfg import COST_LIMITS
from .rl_cfg import _assert_dhav1w_deploy_contract


@dataclass
class MujicaActorCfg(RslRlModelCfg):
    """MujicaActor: [o_t, v_hat, sigma(c_hat), u_hat, e_hat, zeta] -> MLP -> mu, Gaussian std."""

    hidden_dims: tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"
    obs_normalization: bool = False
    distribution_cfg: dict[str, Any] | None = field(
        default_factory=lambda: {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
            # Wheel dims saturate the +-45 rad/s clip at |a| = 9; capping std at 4
            # closes the free-entropy channel documented in rl_cfg.py.
            "std_range": (1e-6, 4.0),
        }
    )
    class_name: str = "MujicaActor"
    history_group: str = "actor"
    skill_group: str | None = "skill"
    latent_dim: int = 16
    detach_estimator: bool = True
    estimator_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "embed_hidden_dims": (128,),
            "embed_dim": 64,
            "gru_hidden_dim": 128,
            "gru_num_layers": 1,
            "head_hidden_dims": (64,),
            "activation": "elu",
        }
    )


@dataclass
class MujicaAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.mujica.algorithm:MujicaP3O"
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.005
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    # P3O
    cost_names: tuple[str, ...] = tuple(COST_LIMITS.keys())
    cost_limits: tuple[float, ...] = tuple(COST_LIMITS.values())
    cost_kappa: float = 1.0
    cost_kappa_growth: float = 1.0005  # slow exact-penalty ramp
    cost_kappa_max: float = 5.0
    cost_gamma: float = 0.99
    cost_lam: float = 0.95
    cost_value_loss_coef: float = 1.0
    # State estimator (own optimizer)
    estimator_group: str = "estimator"
    estimator_learning_rate: float = 1e-3
    estimator_max_grad_norm: float = 10.0
    estimator_loss_weights: dict[str, float] = field(
        default_factory=lambda: {"vel": 1.0, "contact": 1.0, "clearance": 1.0, "swav": 1.0}
    )
    reference_encoder_cfg: dict[str, Any] = field(default_factory=lambda: {"hidden_dims": (128, 64)})
    swav_cfg: dict[str, Any] = field(
        default_factory=lambda: {"num_prototypes": 32, "temperature": 0.1, "sinkhorn_eps": 0.05, "sinkhorn_iters": 3}
    )
    # Anti-drift sagittal mirror loss
    mirror_loss_coef: float = 0.5


@dataclass
class MujicaRunnerCfg(RslRlOnPolicyRunnerCfg):
    actor: MujicaActorCfg = field(default_factory=MujicaActorCfg)
    critic: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True)
    )
    cost_critic: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True)
    )
    algorithm: MujicaAlgorithmCfg = field(default_factory=MujicaAlgorithmCfg)
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"actor": ("actor", "skill"), "critic": ("critic", "skill")}
    )


def dhav1w_mujica_runner_cfg() -> MujicaRunnerCfg:
    return MujicaRunnerCfg(
        experiment_name="mjlab/dhav1w/mujica",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=30_000,  # MUJICA trains the low level for 30k iterations
        clip_actions=100.0,
        logger="tensorboard",
    )


class MujicaDhav1wRunner(MujicaOnPolicyRunner):
    """MUJICA runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


@dataclass
class SelectorAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.mujica.selector:SkillSelectorPPO"
    learning_rate: float = 3e-4
    entropy_coef: float = 0.01


def dhav1w_mujica_selector_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """S2: categorical selector over the frozen S1 skills (MUJICA: 10k iterations)."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128), activation="elu", distribution_cfg=None),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=SelectorAlgorithmCfg(),
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        experiment_name="mjlab/dhav1w/mujica_selector",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=10_000,
        clip_actions=100.0,
        logger="tensorboard",
    )
