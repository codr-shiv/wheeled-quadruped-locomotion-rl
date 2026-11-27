"""RL configuration for the xTerra DHAV-1W doomsday task (IMPLEMENTATION_GUIDE WP6; CP 3.3, 11).

The actor obs group is 50 frames of the 60-dim one-step obs (3 command +
3 ang_vel + 3 gravity + 16 joint_pos (wheel slots: heading error) + 16 joint_vel +
16 actions + 3 pose_commands) = 3000 dims, laid out TERM-MAJOR (oldest first).
The actor is the CG model (``rl/cg_model.py``): physics wrapper (Layer A) -> P1 and
P2 predictors (1-D CNNs over the 50 frames, supervised, detached from PPO; P2 also
estimates the stance CG height h0, D11) -> Layer C (tip ratios, the robot's place in
the CG band, support margin) + an LSTM(128) over the newest 6 frames -> MLP head (+
command feed-forward, D3) -> 16 actions. ``CgPPO`` trains P1 / P2 with their own losses
and optimizers from iteration 0 and blends P2 + Layer C into the head once P2 passes its
gates (CP 3.3). Every number comes from ``curriculum_cfg``.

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
    band_above_h0: float = 0.04
    band_below_h0: float = 0.05
    zero_init_output: bool = True


@dataclass(kw_only=True)
class _WideningCriticCfg(RslRlModelCfg):
    zero_input_cols: tuple[int, ...] = ()


# D3: command -> wheel feed-forward gain, action units per rad/s of commanded yaw rate (wz 0.5 rad/s asks for
# -/+11 rad/s on the left / right wheels; an untrained actor then turns at ~0.5 rad/s).
CMD_FF_WZ_GAIN = 4.5


def dhav1w_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO runner cfg (CP 11) for the from-scratch doomsday run. 24 steps per env per update."""
    from . import curriculum_cfg as C

    actor = _CgActorCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=False,
        rnn_type="lstm",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
        # std 1.0 at start; capped per group (legs 2.0, wheels 1.0) and floored from S4 (CgPPO, CP 11)
        distribution_cfg={"class_name": "xterra_loco.mjlab.rl.cg_model:GroupGaussianDistribution",
                          "init_std": 1.0, "std_type": "scalar",
                          "std_cap_legs": C.STD_CAP_LEGS, "std_cap_wheels": C.STD_CAP_WHEELS},
        frames=C.ACTOR_HISTORY_LEN,
        lstm_frames=C.LSTM_FRAMES,
        hip_clip=C.HIP_CLIP_RAD,
        cmd_ff_wz_gain=CMD_FF_WZ_GAIN if C.CMD_FF_HEAD else 0.0,
        band_above_h0=C.CG_BAND_ABOVE_H0,
        band_below_h0=C.CG_BAND_BELOW_H0,
    )
    actor.class_name = "xterra_loco.mjlab.rl.cg_model:CgPredictorWindowRNNModel"
    critic = _WideningCriticCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False)
    critic.class_name = "xterra_loco.mjlab.rl.estimator:WideningMLPModel"
    algorithm = _CgPpoCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=C.PPO_CLIP,
        entropy_coef=C.ENTROPY[0],  # CgPPO.set_iteration moves it 0.005 -> 0.0012 by iteration 3,000
        num_learning_epochs=C.PPO_EPOCHS,
        num_mini_batches=C.PPO_MINI_BATCHES,
        learning_rate=C.PPO_LR,
        schedule="adaptive",
        gamma=C.PPO_GAMMA,
        lam=C.PPO_LAMBDA,
        desired_kl=C.PPO_KL,
        max_grad_norm=1.0,
        symmetry_cfg={  # left/right mirror augmentation from the first iteration (CP 11)
            "data_augmentation_func": "xterra_loco.mjlab.tasks.velocity.mdp.symmetry:lr_mirror_augment",
            "use_data_augmentation": True,
            "use_mirror_loss": False,
            "mirror_loss_coeff": 0.0,
        },
        predictor_cfg={"target_group": "est_target", "learning_rate": 1.0e-3, "num_epochs": 2,
                       "num_mini_batches": 4, "warmup_iters": 0, "friction_weight": 0.25},
        cg_cfg={
            "target_group": "cg_target", "learning_rate": 1.0e-3, "num_epochs": 2, "num_mini_batches": 8,
            "mu_weight": 0.25,
            # CP 3.3: gates per speed band, streak, warm-up, blend, stop-and-diagnose
            "gates": dict(C.P2_GATES), "speed_bands": C.P2_SPEED_BANDS, "gate_streak": C.P2_GATE_STREAK,
            "min_warmup_iters": C.P2_MIN_WARMUP_ITERS, "blend_iters": C.P2_BLEND_ITERS,
            "give_up_iter": C.P2_GIVE_UP_ITER, "band_hold_factor": C.P2_BAND_HOLD_FACTOR,
            # CP 11: entropy schedule, LR floor (D7), action-noise floors from S4
            "entropy": C.ENTROPY, "lr_floor": C.LR_FLOOR,
            "std_floor_legs": C.STD_FLOOR_LEGS, "std_floor_wheels": C.STD_FLOOR_WHEELS, "std_floor_from": "S4",
            "critic_warmup_iters": 0,  # CP 14 warm start only
        },
    )
    algorithm.class_name = "xterra_loco.mjlab.rl.cg_model:CgPPO"
    return RslRlOnPolicyRunnerCfg(
        actor=actor,
        critic=critic,
        algorithm=algorithm,
        experiment_name="mjlab/dhav1w/doomsday",
        save_interval=100,
        num_steps_per_env=C.STEPS_PER_ITER,
        max_iterations=20_000,
        # Raw-action bound at the vecenv wrapper (numerical stability only; the physical wheel
        # bound is the velocity-target clip on the wheel action terms).
        clip_actions=100.0,
    )
