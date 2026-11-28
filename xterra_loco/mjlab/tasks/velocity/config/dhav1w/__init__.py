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
    dhav1w_deploy_hwcurve_env_cfg,
    dhav1w_deploy_hwdr_env_cfg,
    dhav1w_deploy_hwforces_env_cfg,
    dhav1w_deploy_hwspeed_env_cfg,
    dhav1w_deploy_hwlatency_env_cfg,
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
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwCurve",
    env_cfg=dhav1w_deploy_hwcurve_env_cfg(),
    play_env_cfg=dhav1w_deploy_hwcurve_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Section 12 stage 2: motor / body / sensor DR on the official leg curve (ADR).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwDR",
    env_cfg=dhav1w_deploy_hwdr_env_cfg(),
    play_env_cfg=dhav1w_deploy_hwdr_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Section 12 stage 3: forces in any direction at any point, wheels included (ADR), stage 2 DR kept.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwForces",
    env_cfg=dhav1w_deploy_hwforces_env_cfg(),
    play_env_cfg=dhav1w_deploy_hwforces_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Section 12 stage 4: speed (cap 5.5 -> 7.0, run S rule) with every earlier randomisation frozen in.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwSpeed",
    env_cfg=dhav1w_deploy_hwspeed_env_cfg(),
    play_env_cfg=dhav1w_deploy_hwspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

# Section 12 stage 5: sensor-to-actuation latency 0-40 ms (ADR on an observation delay).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-Deploy-HwLatency",
    env_cfg=dhav1w_deploy_hwlatency_env_cfg(),
    play_env_cfg=dhav1w_deploy_hwlatency_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
