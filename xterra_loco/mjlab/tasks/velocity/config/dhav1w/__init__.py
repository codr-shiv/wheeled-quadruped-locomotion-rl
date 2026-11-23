"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_baseline_e2_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Two-fold curriculum + shared environment fixes (same policy contract).
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold",
    env_cfg=dhav1w_highspeed_twofold_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Skate: TwoFold + Bjelonic leg utility + Chamorro position goal (same policy contract).
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_skate_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_skate_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate",
    env_cfg=dhav1w_highspeed_twofold_skate_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_skate_env_cfg(play=True),
    rl_cfg=dhav1w_skate_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Skate10: fine-tune of run 14's 10,100 -- 10 m/s, knee clearance, turning stages
# to 4 rad/s, learned heading hold, estimator, left/right mirror (Finetune10Cfg).
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_skate10_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_skate10_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10",
    env_cfg=dhav1w_highspeed_twofold_skate10_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_skate10_env_cfg(play=True),
    rl_cfg=dhav1w_skate10_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Skate10P: Skate10 + 50-frame CNN predictor (velocity, payload/COM, contact,
# friction) feeding the actor head; LSTM keeps the newest 6 frames.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_skate10p_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_skate10p_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P",
    env_cfg=dhav1w_highspeed_twofold_skate10p_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_skate10p_env_cfg(play=True),
    rl_cfg=dhav1w_skate10p_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Fresh start (branch privileged_predictor): Skate10P from scratch.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_skate10p_scratch_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_skate10p_scratch_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate10P-Scratch",
    env_cfg=dhav1w_highspeed_twofold_skate10p_scratch_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_skate10p_scratch_env_cfg(play=True),
    rl_cfg=dhav1w_skate10p_scratch_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# CG task (CG_IMPLEMENTATION_PLAN.md): Skate10P + physics wrapper + CG predictor P2,
# CG band rewards, hip clip, staged training (CgPPO). Continues from models/final_weights.pt.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_cg_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG",
    env_cfg=dhav1w_highspeed_twofold_cg_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_cg_env_cfg(play=True),
    rl_cfg=dhav1w_cg_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# CG task FROM SCRATCH (branch privileged_predictor): FreshStartCfg + CgCfg, iteration 0.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_scratch_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_cg_scratch_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch",
    env_cfg=dhav1w_highspeed_twofold_cg_scratch_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_cg_scratch_env_cfg(play=True),
    rl_cfg=dhav1w_cg_scratch_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# CG v2 FROM SCRATCH (CG_V2_PLAN.md): CG-Scratch + leg skin, trunk clearance, curbs, joints by role.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_v2_env_cfg  # noqa: E402
from .rl_cfg import dhav1w_cg_v2_ppo_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2",
    env_cfg=dhav1w_highspeed_twofold_cg_v2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_cg_v2_env_cfg(play=True),
    rl_cfg=dhav1w_cg_v2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# CG v2 FINE-TUNE from 34,900 (CG_V2_PLAN.md section 12): same env, new terms ramp from the warm start.
from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_v2_ft_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2-FT",
    env_cfg=dhav1w_highspeed_twofold_cg_v2_ft_env_cfg(),
    play_env_cfg=dhav1w_highspeed_twofold_cg_v2_ft_env_cfg(play=True),
    rl_cfg=dhav1w_cg_v2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .atros_rl_cfg import dhav1w_atros_runner_cfg, dhav1w_atros_e2_runner_cfg
from .e2_env_cfg import dhav1w_e2_env_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-ATRos-Dhav1w-E1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_atros_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# ---- Experiment 2 (E2): 5 m/s competition target ----
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2",
    env_cfg=dhav1w_e2_env_cfg(),
    play_env_cfg=dhav1w_e2_env_cfg(play=True),
    rl_cfg=dhav1w_baseline_e2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .r1_env_cfg import dhav1w_e2_r1_env_cfg, dhav1w_r1_runner_cfg

# ---- R1: single best-guess run on top of Baseline-E2 (plan/single_run.md) ----
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2-R1",
    env_cfg=dhav1w_e2_r1_env_cfg(),
    play_env_cfg=dhav1w_e2_r1_env_cfg(play=True),
    rl_cfg=dhav1w_r1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# R1b: R1 without mirror augmentation (diagnosis of the R1 collapse)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2-R1b",
    env_cfg=dhav1w_e2_r1_env_cfg(),
    play_env_cfg=dhav1w_e2_r1_env_cfg(play=True),
    rl_cfg=dhav1w_r1_runner_cfg(symmetry=False),
    runner_cls=Dhav1wVelocityRunner,
)

from .b0_env_cfg import B0Runner, dhav1w_b0_env_cfg, dhav1w_b0_runner_cfg

# ---- B0 (MASTER_PLAN.md): B1 = PS-complete rolling baseline, G2 = + gait ----
for _stage in ("B1", "G2"):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-Dhav1w-B0-{_stage}",
        env_cfg=dhav1w_b0_env_cfg(stage=_stage),
        play_env_cfg=dhav1w_b0_env_cfg(stage=_stage, play=True),
        rl_cfg=dhav1w_b0_runner_cfg(stage=_stage),
        runner_cls=B0Runner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-ATRos-Dhav1w-E2",
    env_cfg=dhav1w_e2_env_cfg(),
    play_env_cfg=dhav1w_e2_env_cfg(play=True),
    rl_cfg=dhav1w_atros_e2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
