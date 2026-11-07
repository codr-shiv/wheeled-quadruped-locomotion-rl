"""RL configuration for the ATRos-style PPO policy on DHAV-1W.

Experiment: xTerra-Mjlab-Velocity-ATRos-Dhav1w-E1
"""

from dataclasses import dataclass

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    Dhav1wVelocityRunner,
    _CRITIC_CFG,
)


@dataclass
class ATRosPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO algorithm config with auxiliary velocity loss coefficient."""

    class_name: str = "xterra_loco.mjlab.rl.algorithms.atros_ppo:ATRosPPO"
    alpha_vel: float = 2.0
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    clip_param: float = 0.2
    use_clipped_value_loss: bool = True


def dhav1w_atros_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner configuration for the ATRos-style E1 experiment."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name="xterra_loco.mjlab.rl.networks.prpn:PRPNActor",
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
                "std_range": (1e-6, 4.0),
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=ATRosPpoAlgorithmCfg(),
        experiment_name="mjlab/dhav1w/atros_e1",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=2500,
        clip_actions=100.0,
    )


def dhav1w_atros_e2_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner configuration for the ATRos-style E2 experiment.

    Retains the exact same PRPNActor architecture and PPO hyperparameters
    as E1, directing checkpointing and logging to the atros_e2 bucket.
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name="xterra_loco.mjlab.rl.networks.prpn:PRPNActor",
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
                "std_range": (1e-6, 4.0),
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=ATRosPpoAlgorithmCfg(),
        experiment_name="mjlab/dhav1w/atros_e2",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=6000,
        clip_actions=100.0,
    )
