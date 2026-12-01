"""RL configuration for the xTerra DHAV-1W (wheeled) velocity tasks.

The actor obs group is 6 frames of a 60-dim one-step obs (3 command +
3 ang_vel + 3 gravity + 16 joint_pos with zeroed wheels + 16 joint_vel +
16 actions + 3 pose_commands) = 360 dims, laid out TERM-MAJOR: mjlab flattens
each term's history buffer oldest->newest and concatenates per term. The stock
``MLPModel`` actor consumes that vector verbatim.

MJLab instantiates runners as ``runner_cls(env, cfg, log_dir, device)``, so the
deploy-contract assertion below — interleaved per-leg action layout and 16-slot
joint ordering — is forced through a runner subclass. It matters because mjlab
resolves action-term joints in natural model order and the contract depends on
the MJCF joint nesting (see env_cfgs.py docstring).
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


# --- PPO config (hyperparameters unchanged from the HIM pipeline) -----------
_PPO_CFG = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    # XT_ENTROPY_COEF overrides (run G sets 0 so the reduced fine-tune std does not grow back; 11.17).
    entropy_coef=float(__import__("os").environ.get("XT_ENTROPY_COEF", "0.01")),
    num_learning_epochs=5,
    num_mini_batches=8,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)
# Fix 4 (handover/AUTONOMOUS_RUN_REPORT.md): XT_ANCHOR_BETA > 0 switches to PPO with a KL-to-reference anchor.
if float(__import__("os").environ.get("XT_ANCHOR_BETA", "0")) > 0:
    _PPO_CFG.class_name = "xterra_loco.mjlab.rl.anchored_ppo:AnchoredPPO"

_CRITIC_CFG = RslRlModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
)


def dhav1w_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Base PPO runner cfg for the dhav1w envs.

    Pair with :class:`Dhav1wVelocityRunner` (60-dim one-step obs x 6 frames).
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                # Per-dimension std in LINEAR space. "scalar" names the
                # parameterization (vs "log"), not the shape: rsl_rl builds
                # ``std_param = init_std * ones(output_dim)``, so this is a
                # 16-vector, one std per action dim. Checkpoints carry all 16.
                "std_type": "scalar",
                # Cap the std at 4.0 (rsl_rl's default max is 1e6, i.e.
                # unbounded) to close the wheel free-entropy channel: the wheel
                # action terms are scale 5.0 into a (-60, +60) velocity-target
                # clip, so |action| > 12 saturates, every reward gradient w.r.t.
                # a wheel action is identically zero out there, and entropy_coef
                # keeps paying to grow the std. Observed wheel std climbing
                # 1.18 -> 84.0 over 10.6k iters at a steady ~7e-3/iter while the
                # 12 leg dims sat at 0.68. ``Policy/mean_std`` averages all 16,
                # so this reads as a whole-policy runaway when it is not — log
                # the leg and wheel groups separately.
                #
                # 4.0 is where the wheel's usable range runs out: 3*sigma = 12 is
                # exactly the clip saturation point, so ~99.7% of samples land
                # where the reward can see them. Legs operate at 0.42-0.85, so
                # this never binds on them (a leg dim at 4.0 would be 1.0 rad of
                # noise at the 0.25 position scale).
                #
                # The cap bites in the gradient, not just at sampling time:
                # ``update()`` builds the Normal from
                # ``std_param.clamp(*std_range)`` and ``entropy`` reads that
                # Normal, so clamping zeroes the entropy gradient per-dim above
                # the cap.
                #
                # Warm starts: a checkpoint saved with std > 4.0 loads its raw
                # parameter unchanged, so the EFFECTIVE std is capped but the
                # stored number stays misleading until it decays back under 4.0.
                "std_range": (1e-6, 4.0),
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=_PPO_CFG,
        experiment_name="mjlab/dhav1w_minimal_him_velocity",
        save_interval=100,
        num_steps_per_env=100,
        max_iterations=5_000,
        # Raw-action bound at the vecenv wrapper, clamped BEFORE env.step so
        # last_action obs, rate penalties and physics all see the bounded value.
        # 100 is the IsaacLab/controller contract value and a numerical-stability
        # bound only: unclamped, a raw-action/last_action feedback loop runs away
        # on the wheel slice (action_rate cascading -0.1 -> -1e6, Gaussian std ->
        # NaN, actions reaching ~1e8). The PHYSICAL wheel-speed bound is not here
        # — it is the velocity-target clip on the wheel action terms
        # (DHAV1W_WHEEL_VEL_LIMIT), enforced like a <velocity> ctrlrange.
        clip_actions=100.0,
    )


def dhav1w_phase1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner cfg for phase1 (the registered high-speed task).

    The base cfg with ``num_steps_per_env`` 100 -> 24: 8192 envs x 24 steps =
    196k transitions per update. PPO algorithm constants are left at the base
    cfg's values; phase1 owns its own cfg so the shared builder is not retuned
    for its sake.
    """
    cfg = dhav1w_ppo_runner_cfg()
    cfg.num_steps_per_env = 24
    return cfg


# --- Symmetry (Stage 2, DEPLOYABILITY_RESEARCH.md section 7) -----------------
# Mittal et al., ICRA 2024 (arXiv 2403.04359): symmetry DATA AUGMENTATION
# (preferred over the mirror loss in their experiments; the paper gives no fixed
# mirror-loss weight). rsl_rl 5.4's built-in ``Symmetry`` extension; mjlab's PPO
# cfg has no ``symmetry_cfg`` field, so the runner injects it. Only the actor
# observation is mirrored (verified against MuJoCo: outputs/diag/check_symmetry.py);
# mirrored samples reuse the original advantages/log-probs (the paper's on-policy
# argument), and the critic sees its original observation twice.
_SYMMETRY_CFG = {
    "data_augmentation_func": "xterra_loco.mjlab.tasks.velocity.mdp.symmetry_dhav1w:data_augmentation_func",
    "use_data_augmentation": True,
    "use_mirror_loss": False,
    "mirror_loss_coeff": 0.0,
}


class Dhav1wSymmetryRunner(Dhav1wVelocityRunner):
    """Deploy-contract runner with left/right symmetry data augmentation."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        train_cfg = dict(train_cfg)
        train_cfg["algorithm"] = {**train_cfg["algorithm"], "symmetry_cfg": dict(_SYMMETRY_CFG)}
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


# --- Curriculum v2: stateful LSTM actor / critic (docs/handover/e2e_live/CURRICULUM_V2_PLAN.md section 3) --------
from dataclasses import dataclass as _dataclass  # noqa: E402


@_dataclass
class XtRnnModelCfg(RslRlModelCfg):
    """``RslRlModelCfg`` + the stateful-memory switches of ``StatefulRNNModel`` (passed through as model kwargs)."""

    keep_state: bool = True
    """Keep the hidden state across episode ends (never cleared, as on the robot after power-on)."""
    zero_frac: float = 0.07
    """Share of resets that start from h = c = 0 (the power-on state stays in distribution)."""


_STATEFUL_RNN = "xterra_loco.mjlab.rl.stateful_rnn:StatefulRNNModel"


def _policy_cfg() -> dict:
    """``policy`` block of configs/pipeline.yaml (the only training config); defaults = the plan's values."""
    try:
        from .e2e_env_cfg import load_pipeline_cfg

        return dict(load_pipeline_cfg().get("policy") or {})
    except Exception:  # noqa: BLE001
        return {}


def dhav1w_e2e_lstm_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """E2E stages: LSTM(60 -> 256, 1 layer) -> MLP 512-256-128 (ELU) -> 16, critic the same shape on the privileged
    group, stateful memory with a 7 % zero-state share, 64-step rollouts (truncated BPTT window 1.28 s), 16
    mini-batches (each the same size as 24 steps x 8), 5 epochs, lr 1e-3 adaptive, entropy 0.01 (XT_ENTROPY_COEF=0
    only in the convergence stage). PPO is always ``AnchoredPPO`` (it draws the shared zero-state mask and runs the
    critic warm-up; with XT_ANCHOR_BETA unset it is plain PPO). No symmetry augmentation: rsl_rl rejects it for
    recurrent models, and mirroring single steps would be wrong for a memory."""
    pc = _policy_cfg()
    cfg = dhav1w_ppo_runner_cfg()
    rnn = dict(rnn_type=str(pc.get("rnn_type", "lstm")), rnn_hidden_dim=int(pc.get("rnn_hidden", 256)),
               rnn_num_layers=int(pc.get("rnn_layers", 1)), keep_state=bool(pc.get("keep_state", True)),
               zero_frac=float(pc.get("zero_frac", 0.07)), class_name=_STATEFUL_RNN)
    mlp = tuple(int(x) for x in pc.get("mlp", (512, 256, 128)))
    dist = dict(cfg.actor.distribution_cfg)
    # 2026-12-01 (S0 it 1000, measured): with entropy 0.01 the 4 wheel stds ran to the 4.0 cap (legs 1.0 -> 1.55) and
    # the action-rate / smoothness / attitude-rate penalties rose until the reward fell 90 -> 8. Cap and coefficient
    # come from configs/pipeline.yaml policy (std_max, entropy_coef); XT_ENTROPY_COEF still overrides (S7: 0).
    dist["std_range"] = (1e-6, float(pc.get("std_max", 4.0)))
    cfg.actor = XtRnnModelCfg(hidden_dims=mlp, activation="elu", obs_normalization=False,
                              distribution_cfg=dist, **rnn)
    cfg.critic = XtRnnModelCfg(hidden_dims=mlp, activation="elu", obs_normalization=False, **rnn)
    cfg.num_steps_per_env = int(pc.get("num_steps_per_env", 64))
    import copy as _copy

    alg = _copy.deepcopy(_PPO_CFG)
    alg.num_mini_batches = int(pc.get("num_mini_batches", 16))
    alg.entropy_coef = float(__import__("os").environ.get("XT_ENTROPY_COEF", pc.get("entropy_coef", 0.01)))
    alg.class_name = "xterra_loco.mjlab.rl.anchored_ppo:AnchoredPPO"
    cfg.algorithm = alg
    return cfg
