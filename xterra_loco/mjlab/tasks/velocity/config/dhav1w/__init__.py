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
    Dhav1wSymmetryRunner,
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)

from .deploy_env_cfg import (
    dhav1w_deploy_env_cfg,
    dhav1w_deploy_obstacle_env_cfg,
    dhav1w_deploy_speed_env_cfg,
    dhav1w_deploy_speed2_env_cfg,
    dhav1w_deploy_speed3_env_cfg,
    dhav1w_deploy_speed4_env_cfg,
    dhav1w_deploy_obstacle_fast_env_cfg,
    dhav1w_deploy_ride_env_cfg,
    dhav1w_deploy_smooth_env_cfg,
    dhav1w_deploy_smooth2_env_cfg,
    dhav1w_deploy_gov_env_cfg,
    dhav1w_deploy_speed5_env_cfg,
    dhav1w_deploy_step_env_cfg,
)

# Stage 1 of DEPLOYABILITY_RESEARCH.md: pass the organisers' deployability gate.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy",
    env_cfg=dhav1w_deploy_env_cfg(),
    play_env_cfg=dhav1w_deploy_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Stage 2: structured stepping for sideways and turning (DEPLOYABILITY_RESEARCH.md section 7).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Step",
    env_cfg=dhav1w_deploy_step_env_cfg(),
    play_env_cfg=dhav1w_deploy_step_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Obstacle stage: discrete boxes, self-clearance margin (DEPLOYABILITY_RESEARCH.md section 10).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Obstacle",
    env_cfg=dhav1w_deploy_obstacle_env_cfg(),
    play_env_cfg=dhav1w_deploy_obstacle_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Speed stage: >= 5 m/s with the professor's CG guard (DEPLOYABILITY_RESEARCH.md section 11).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed",
    env_cfg=dhav1w_deploy_speed_env_cfg(),
    play_env_cfg=dhav1w_deploy_speed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Speed stage v6: progress reward, lateral-acceleration envelope, pooled curriculum (section 11.7).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed2",
    env_cfg=dhav1w_deploy_speed2_env_cfg(),
    play_env_cfg=dhav1w_deploy_speed2_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed3",
    env_cfg=dhav1w_deploy_speed3_env_cfg(),
    play_env_cfg=dhav1w_deploy_speed3_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Speed stage v8: Speed3 + curriculum hysteresis (demote above 0.30, floor 5.0; section 11.12).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed4",
    env_cfg=dhav1w_deploy_speed4_env_cfg(),
    play_env_cfg=dhav1w_deploy_speed4_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run A (section 11.13): obstacle exposure at speed + per-wheel friction changes, cap 5.5.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-ObstacleFast",
    env_cfg=dhav1w_deploy_obstacle_fast_env_cfg(),
    play_env_cfg=dhav1w_deploy_obstacle_fast_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run B (section 11.14): run A + ride-quality (roll/pitch-rate excess) term.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride",
    env_cfg=dhav1w_deploy_ride_env_cfg(),
    play_env_cfg=dhav1w_deploy_ride_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run C (section 11.16): run B + smoothness hinges, positive leg power, heave damping.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Smooth",
    env_cfg=dhav1w_deploy_smooth_env_cfg(),
    play_env_cfg=dhav1w_deploy_smooth_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run C2 (section 11.16b): run C's style terms only at <= wheel-limit commands and outside impacts; heave down-only.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Smooth2",
    env_cfg=dhav1w_deploy_smooth2_env_cfg(),
    play_env_cfg=dhav1w_deploy_smooth2_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run G (section 11.17): run B with the deployed IMU slow-down governor applied to the actor's command input.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Gov",
    env_cfg=dhav1w_deploy_gov_env_cfg(),
    play_env_cfg=dhav1w_deploy_gov_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Run S (section 11.18): run B's env with the forward cap free to rise 5.5 -> 7.0 under curriculum hysteresis.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-Speed5",
    env_cfg=dhav1w_deploy_speed5_env_cfg(),
    play_env_cfg=dhav1w_deploy_speed5_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Section 12 stage 1: run B's env on the official XTerra leg curve, paced by ADR (Akkaya et al. 2019).
# Section 12 stage 2: motor / body / sensor DR on the official leg curve (ADR).
# Section 12 stage 3: forces in any direction at any point, wheels included (ADR), stage 2 DR kept.
# Section 12 stage 4: speed (cap 5.5 -> 7.0, run S rule) with every earlier randomisation frozen in.
# End-to-end pipeline (configs/pipeline.yaml, train/run_pipeline.py): official XTerra leg curve from iteration 0.
from .e2e_env_cfg import STAGES as _E2E_STAGES, e2e_stage_builder as _e2e_builder  # noqa: E402
from .e2e_env_cfg import load_pipeline_cfg as _load_pcfg, policy_arch as _policy_arch  # noqa: E402
from .rl_cfg import Dhav1wLstmRunner, dhav1w_lstm_ppo_runner_cfg  # noqa: E402

# configs/pipeline.yaml -> MLP (symmetry augmentation); configs/pipeline_lstm.yaml (policy.arch: lstm, selected with
# XT_E2E_CONFIG) -> stateful LSTM actor with shadow-state symmetry / anchor (docs/LSTM_HEADING_HOLD.md).
_E2E_LSTM = _policy_arch(_load_pcfg()) == "lstm"
for _st in _E2E_STAGES:
    _b = _e2e_builder(_st)
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-Dhav1w-E2E-{_st}",
        env_cfg=_b(),
        play_env_cfg=_b(play=True),
        rl_cfg=dhav1w_lstm_ppo_runner_cfg() if _E2E_LSTM else dhav1w_phase1_ppo_runner_cfg(),
        runner_cls=Dhav1wLstmRunner if _E2E_LSTM else Dhav1wSymmetryRunner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
