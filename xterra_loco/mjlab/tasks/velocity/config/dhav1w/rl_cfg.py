"""RL configuration for the xTerra DHAV-1W one-shot task.

The actor obs group is 50 frames of the 60-dim one-step obs (3 command +
3 ang_vel + 3 gravity + 16 joint_pos (wheel slots: heading error) + 16 joint_vel +
16 actions + 3 pose_commands) = 3000 dims, laid out TERM-MAJOR (oldest first).
The actor is the CG model (``rl/cg_model.py``): physics wrapper (Layer A) -> P1 and
P2 predictors (1-D CNNs over the 50 frames, supervised, detached from PPO) -> Layer C
(tip ratios, CG band, support margin) + an LSTM(128) over the newest 6 frames -> MLP
head -> 16 actions. ``CgPPO`` trains P1 / P2 with their own losses and optimizers and
blends P2 + Layer C into the head once P2 passes its accuracy gates.

MJLab instantiates runners as ``runner_cls(env, cfg, log_dir, device)``, so the
deploy-contract assertion below — interleaved per-leg action layout and 16-slot
joint ordering — is forced through a runner subclass. It matters because mjlab
resolves action-term joints in natural model order and the contract depends on
the MJCF joint nesting (see the env_cfg.py docstring).
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.rl import XTerraOnPolicyRunner

# 3 command + 3 base_ang_vel + 3 projected_gravity + 16 joint_pos (wheels
# zeroed) + 16 joint_vel + 16 actions + 3 pose_commands. The runner derives
# this from the env for deploy.yaml; kept here as the documented contract.
DHAV1W_NUM_ONE_STEP_OBS = 60

_LEG_ORDER = ("FL", "FR", "RL", "RR")
_EXPECTED_ACTION_TERMS = [
    f"{kind}_{leg}" for leg in _LEG_ORDER for kind in ("Pos", "Vel")
]
_EXPECTED_JOINT_ORDER = [
    f"{leg}_{j}_joint" for leg in _LEG_ORDER for j in ("hip", "thigh", "calf", "wheel")
]


def _assert_dhav1w_deploy_contract(env) -> None:
    """Fail fast if the built env's action/joint layout drifts from the
    interleaved deploy contract (identity remap in the controller)."""
    base_env = getattr(env, "unwrapped", env)
    am = base_env.action_manager

    assert list(am.active_terms) == _EXPECTED_ACTION_TERMS, (
        f"dhav1w action terms {list(am.active_terms)} != deploy order "
        f"{_EXPECTED_ACTION_TERMS}"
    )
    dims = list(am.action_term_dim)
    assert dims == [3, 1] * 4, f"dhav1w action term dims {dims} != [3,1]*4"
    flat_targets = [n for t in _EXPECTED_ACTION_TERMS for n in am.get_term(t).target_names]
    assert flat_targets == _EXPECTED_JOINT_ORDER, (
        f"dhav1w flat action joint order {flat_targets} != deploy order "
        f"{_EXPECTED_JOINT_ORDER}"
    )

    robot = base_env.scene["robot"]
    assert list(robot.joint_names) == _EXPECTED_JOINT_ORDER, (
        f"dhav1w model joint order {list(robot.joint_names)} != deploy order "
        f"{_EXPECTED_JOINT_ORDER} (obs blocks index joints in model order)"
    )


# --- Runner -----------------------------------------------------------------
class Dhav1wVelocityRunner(XTerraOnPolicyRunner):
    """Stock PPO runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


# --- PPO / model config ------------------------------------------------------
from dataclasses import dataclass  # noqa: E402


@dataclass(kw_only=True)
class _CgPpoCfg(RslRlPpoAlgorithmCfg):
    """mjlab's PPO cfg has none of these fields; ``asdict`` carries them to ``CgPPO`` and rsl_rl
    injects the env into ``symmetry_cfg``."""

    symmetry_cfg: dict | None = None
    predictor_cfg: dict | None = None
    cg_cfg: dict | None = None


@dataclass(kw_only=True)
class _CgActorCfg(RslRlModelCfg):
    frames: int = 50
    lstm_frames: int = 6
    predictor_channels: int = 64
    predictor_hidden: tuple[int, ...] = (256, 128)
    predictor_features: int = 0
    p2_channels: tuple[int, ...] = (96, 96, 64)
    p2_hidden: tuple[int, ...] = (256, 128)
    hip_clip: float = 0.419
    cmd_ff_wz_gain: float = 0.0


@dataclass(kw_only=True)
class _WideningCriticCfg(RslRlModelCfg):
    zero_input_cols: tuple[int, ...] = ()


def dhav1w_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO runner cfg for the one-shot task (values of the gallop_experiment CG scratch run,
    plus the P2 blend). 24 steps per env per update; 4096 envs x 24 = 98k transitions."""
    from .env_cfg import ACTOR_HISTORY_LEN, HIP_CLIP_RAD, LSTM_FRAMES

    actor = _CgActorCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=False,
        rnn_type="lstm",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
        # std 1.0 at start, capped at 2.0: |action| beyond ~3 sigma saturates the wheel clip, and an
        # uncapped std grew without bound on the wheel dims in earlier runs.
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
                          "std_range": (1e-6, 2.0)},
        frames=ACTOR_HISTORY_LEN,
        lstm_frames=LSTM_FRAMES,
        hip_clip=HIP_CLIP_RAD,
        # one-shot v2: learnable command -> wheel path. Gain 4.5 action units per rad/s: wz 0.5 rad/s asks
        # for -/+11 rad/s on the left / right wheels (an untrained actor then turns at ~0.5 rad/s; 8.0 gave ~0.95)
        cmd_ff_wz_gain=4.5,
    )
    actor.class_name = "xterra_loco.mjlab.rl.cg_model:CgPredictorWindowRNNModel"
    critic = _WideningCriticCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False)
    critic.class_name = "xterra_loco.mjlab.rl.estimator:WideningMLPModel"
    algorithm = _CgPpoCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0025,  # a fresh policy explores more than run 14's final 0.0012
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=1.0,
        symmetry_cfg={  # left/right mirror augmentation from the first iteration
            "data_augmentation_func": "xterra_loco.mjlab.tasks.velocity.mdp.symmetry:lr_mirror_augment",
            "use_data_augmentation": True,
            "use_mirror_loss": False,
            "mirror_loss_coeff": 0.0,
        },
        predictor_cfg={"target_group": "est_target", "learning_rate": 1.0e-3, "num_epochs": 2,
                       "num_mini_batches": 4, "warmup_iters": 0, "friction_weight": 0.25},
        cg_cfg={
            "target_group": "cg_target", "learning_rate": 1.0e-3, "num_epochs": 2, "num_mini_batches": 8,
            "mu_weight": 0.25, "p2_min_iters": 300, "p2_max_iters": 1500, "p2_streak": 50, "critic_iters": 150,
            # P2 accuracy gates (monitoring in this run: P2 is fully blended in). Set at 9,600 from the measured errors
            # (speed 0.18-0.21 m/s at 1-5 m/s, 0.48 above 5; contact 0.92-0.94; force 0.15-0.19; friction 0.17-0.21):
            # the old 0.15 / 0.30 / 0.95 / 0.15 / 0.15 were never met, so cg_gates_ok stayed 0 the whole run.
            "gates": {"vel_mps": 0.25, "vel_fast_mps": 0.50, "h_cm": 2.0, "cg_xy_cm": 1.5, "mass_kg": 1.0,
                      "contact_acc": 0.92, "fn_frac": 0.20, "mu": 0.25},
            "start_phase": 2,  # from scratch: everything trains from iteration 0
            # P2 + Layer C reach the head only once P2 is accurate (blend 0 -> 1 over 300 iterations)
            "alpha_start": 0.0, "alpha_gate_streak": 20, "alpha_ramp_iters": 300, "alpha_max_wait": 1500,
        },
    )
    algorithm.class_name = "xterra_loco.mjlab.rl.cg_model:CgPPO"
    return RslRlOnPolicyRunnerCfg(
        actor=actor,
        critic=critic,
        algorithm=algorithm,
        experiment_name="mjlab/dhav1w/oneshot",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=20_000,
        # Raw-action bound at the vecenv wrapper (numerical stability only; the physical wheel
        # bound is the velocity-target clip on the wheel action terms).
        clip_actions=100.0,
    )
