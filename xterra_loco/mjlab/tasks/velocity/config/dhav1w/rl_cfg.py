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
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=8,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)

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


def dhav1w_skate_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner cfg for the TwoFold-Skate task: phase1's, with exploration reined in.

    In both skate runs the action std ROSE through training (0.55 -> 0.78 by
    iteration 300 of run 2; wheel dims 0.9 -> 1.38, i.e. +-7 rad/s of noise on
    the wheel speed target) and the entropy loss climbed 12 -> 17.7: the
    entropy bonus was beating the return signal as the randomisation got
    harder, and the extra noise showed up as growing smoothness, slip and fall
    penalties. Hence a smaller entropy coefficient and a tighter wheel std cap
    (2.0 x 5 rad/s = 10 rad/s, still a quarter of the wheel's speed range).
    """
    import copy

    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())  # _PPO_CFG is shared: never mutate it
    # Run 5: 0.005 -> 0.0025; in run 4 the std rose again (0.578 -> 0.60) while
    # reward fell, after the curriculum had saturated.
    cfg.algorithm.entropy_coef = 0.0012  # run 14: 0.0025 -> 0.0012, action noise had climbed to 0.56
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, 2.0)}
    return cfg


def dhav1w_baseline_e2_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner configuration for Baseline Experiment 2 (E2).

    Uses the stock MLP actor (360-D input history -> 512-256-128 -> 16 action)
    with identical PPO hyperparameters, training duration (6,000 iters), and rollout
    length (24 steps/env) as ATRos E2.
    """
    cfg = dhav1w_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w/baseline_e2"
    cfg.num_steps_per_env = 24
    cfg.save_interval = 100
    cfg.max_iterations = 6000
    return cfg



# --- Skate10: fine-tune of 10,100 with estimator + left/right mirror ----------
import dataclasses as _dc  # noqa: E402
from dataclasses import dataclass as _dataclass  # noqa: E402


@_dataclass(kw_only=True)
class _PpoSymmetryEstimatorCfg(RslRlPpoAlgorithmCfg):
    """mjlab's PPO cfg has neither field; ``asdict`` carries both to the algorithm
    and rsl_rl injects the env into ``symmetry_cfg`` (kachua's pattern)."""

    symmetry_cfg: dict | None = None
    estimator_cfg: dict | None = None


@_dataclass(kw_only=True)
class _EstimatorActorCfg(RslRlModelCfg):
    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    est_dim: int = 11


@_dataclass(kw_only=True)
class _WideningCriticCfg(RslRlModelCfg):
    zero_input_cols: tuple[int, ...] = ()


def dhav1w_skate10_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Skate10 (fine-tune of run 14's 10,100).

    * actor: ``EstimatorWindowRNNModel`` = run 14's LSTM(128) over the 6 frames
      + MLP head 512-256-128, with a velocity+payload estimator (11-d,
      detached, own Adam via ``EstimatorPPO``) as an extra head input;
    * critic: ``WideningMLPModel`` (the payload descriptor appended to its
      input; zero columns on loading 10,100);
    * left/right mirror data augmentation (``mdp.symmetry.lr_mirror_augment``,
      Mittal et al. 2024; mirror loss logged, not optimised), which doubles
      each mini-batch. Entropy / std cap as run 14.
    """
    import copy

    cfg = copy.deepcopy(dhav1w_skate_ppo_runner_cfg())
    cfg.actor = _EstimatorActorCfg(**_dc.asdict(cfg.actor), estimator_hidden_dims=(256, 128), est_dim=11)
    cfg.actor.class_name = "xterra_loco.mjlab.rl.estimator:EstimatorWindowRNNModel"
    cfg.actor.rnn_type = "lstm"
    cfg.actor.rnn_hidden_dim = 128
    cfg.actor.rnn_num_layers = 1
    cfg.critic = _WideningCriticCfg(**_dc.asdict(cfg.critic), zero_input_cols=(12, 16, 20, 24))
    cfg.critic.class_name = "xterra_loco.mjlab.rl.estimator:WideningMLPModel"
    alg = _dc.asdict(cfg.algorithm)
    alg["class_name"] = "xterra_loco.mjlab.rl.estimator:EstimatorPPO"
    alg["estimator_cfg"] = {"target_group": "est_target", "learning_rate": 1.0e-3, "num_epochs": 1, "num_mini_batches": 4}
    alg["symmetry_cfg"] = {
        "data_augmentation_func": "xterra_loco.mjlab.tasks.velocity.mdp.symmetry:lr_mirror_augment",
        "use_data_augmentation": True,
        "use_mirror_loss": False,
        "mirror_loss_coeff": 0.0,
    }
    cfg.algorithm = _PpoSymmetryEstimatorCfg(**alg)
    cfg.experiment_name = "mjlab/dhav1w/highspeed"
    return cfg


@_dataclass(kw_only=True)
class _PpoSymmetryPredictorCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict | None = None
    predictor_cfg: dict | None = None


@_dataclass(kw_only=True)
class _PredictorActorCfg(RslRlModelCfg):
    frames: int = 50
    lstm_frames: int = 6
    predictor_channels: int = 64
    predictor_hidden: tuple[int, ...] = (256, 128)
    predictor_features: int = 0


def dhav1w_skate10p_ppo_runner_cfg(pc=None) -> RslRlOnPolicyRunnerCfg:
    """Skate10P: run 14's LSTM over the newest 6 frames + a 50-frame CNN predictor
    (``rl/predictor.py``), ``PredictorPPO`` (supervised predictor, optional
    frozen-policy warm-up), widening critic, left/right mirror augmentation."""
    import copy

    from .twofold_curriculum_cfg import PREDICTOR10

    pc = pc or PREDICTOR10
    cfg = copy.deepcopy(dhav1w_skate10_ppo_runner_cfg())
    base = {k: v for k, v in _dc.asdict(cfg.actor).items() if k not in ("estimator_hidden_dims", "est_dim")}
    cfg.actor = _PredictorActorCfg(**base, frames=pc.history_frames, lstm_frames=pc.lstm_frames,
                                   predictor_channels=pc.predictor_channels,
                                   predictor_hidden=tuple(pc.predictor_hidden),
                                   predictor_features=pc.predictor_features)
    cfg.actor.class_name = "xterra_loco.mjlab.rl.predictor:PredictorWindowRNNModel"
    alg = _dc.asdict(cfg.algorithm)
    alg.pop("estimator_cfg", None)
    alg["class_name"] = "xterra_loco.mjlab.rl.predictor:PredictorPPO"
    alg["predictor_cfg"] = {"target_group": "est_target", "learning_rate": pc.predictor_lr, "num_epochs": 2,
                            "num_mini_batches": 4, "warmup_iters": pc.warmup_iters,
                            "friction_weight": pc.friction_weight}
    cfg.algorithm = _PpoSymmetryPredictorCfg(**alg)
    return cfg


def dhav1w_skate10p_scratch_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Fresh start: Skate10P's runner with no warm-up (the trained predictor is
    plugged in with XTERRA_PREDICTOR_INIT) and more exploration."""
    from .twofold_curriculum_cfg import FRESH_START

    cfg = dhav1w_skate10p_ppo_runner_cfg()
    cfg.algorithm.entropy_coef = FRESH_START.entropy_coef
    cfg.algorithm.predictor_cfg = {**cfg.algorithm.predictor_cfg, "warmup_iters": 0}
    return cfg


@_dataclass(kw_only=True)
class _PpoSymmetryCgCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict | None = None
    predictor_cfg: dict | None = None
    cg_cfg: dict | None = None


@_dataclass(kw_only=True)
class _CgActorCfg(_PredictorActorCfg):
    p2_channels: tuple[int, ...] = (96, 96, 64)
    p2_hidden: tuple[int, ...] = (256, 128)
    hip_clip: float = 0.419


def dhav1w_cg_ppo_runner_cfg(cc=None) -> RslRlOnPolicyRunnerCfg:
    """CG task (CG_IMPLEMENTATION_PLAN.md): Skate10P actor + physics wrapper + P2 (``rl/cg_model.py``),
    ``CgPPO`` (staged: P2 warm-up, critic warm-up, fine-tune), widening critic (no donor columns
    zeroed: 11,400 already trained on the heading slots), mirror augmentation."""
    import copy

    from .twofold_curriculum_cfg import CG

    cc = cc or CG
    cfg = copy.deepcopy(dhav1w_skate10p_ppo_runner_cfg())
    cfg.actor = _CgActorCfg(**_dc.asdict(cfg.actor), p2_channels=tuple(cc.p2_channels),
                            p2_hidden=tuple(cc.p2_hidden), hip_clip=cc.hip_clip_rad)
    cfg.actor.class_name = "xterra_loco.mjlab.rl.cg_model:CgPredictorWindowRNNModel"
    cfg.critic.zero_input_cols = ()
    alg = _dc.asdict(cfg.algorithm)
    alg["class_name"] = "xterra_loco.mjlab.rl.cg_model:CgPPO"
    alg["predictor_cfg"] = {**(alg.get("predictor_cfg") or {}), "warmup_iters": 0}
    alg["cg_cfg"] = {
        "target_group": "cg_target", "learning_rate": cc.p2_lr, "num_epochs": cc.p2_epochs,
        "num_mini_batches": cc.p2_mini_batches, "mu_weight": cc.p2_mu_weight,
        "p2_min_iters": cc.p2_min_iters, "p2_max_iters": cc.p2_max_iters, "p2_streak": cc.p2_streak,
        "critic_iters": cc.critic_iters,
        "gates": {"vel_mps": cc.gate_vel_mps, "vel_fast_mps": cc.gate_vel_fast_mps, "h_cm": cc.gate_h_cm,
                  "cg_xy_cm": cc.gate_cg_xy_cm, "mass_kg": cc.gate_mass_kg, "contact_acc": cc.gate_contact_acc,
                  "fn_frac": cc.gate_fn_frac, "mu": cc.gate_mu},
    }
    cfg.algorithm = _PpoSymmetryCgCfg(**alg)
    cfg.experiment_name = "cg"
    return cfg


def dhav1w_cg_scratch_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """CG from scratch: the CG runner with FreshStartCfg exploration, starting directly in the
    joint-training stage (a frozen-policy warm-up means nothing for an untrained policy; P1 and P2
    train alongside the actor from iteration 0 with their own supervised losses and optimizers)."""
    from .twofold_curriculum_cfg import FRESH_START

    cfg = dhav1w_cg_ppo_runner_cfg()
    cfg.algorithm.entropy_coef = FRESH_START.entropy_coef
    cfg.algorithm.cg_cfg = {**cfg.algorithm.cg_cfg, "start_phase": 2}
    from .twofold_curriculum_cfg import CG

    if CG.desired_kl is not None:
        cfg.algorithm.desired_kl = CG.desired_kl
    cfg.experiment_name = "mjlab/cg"
    return cfg


def dhav1w_cg_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """CG v2 (CG_V2_PLAN.md): the CG-Scratch runner unchanged (same actor, CgPPO from the joint-training
    stage, FreshStartCfg exploration, desired_kl), its own experiment folder."""
    cfg = dhav1w_cg_scratch_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/cgv2"  # train.py names the folder after the text before "_" (cg_v2 -> cg/)
    return cfg
