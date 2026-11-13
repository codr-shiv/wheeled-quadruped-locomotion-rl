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
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .rl_cfg import dhav1w_sprint_sym_ppo_runner_cfg  # noqa: E402
from .sprint_env_cfg import dhav1w_sprint_env_cfg  # noqa: E402

# Same env as Sprint; PPO with left-right mirror data augmentation.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Sprint-Sym-Dhav1w",
    env_cfg=dhav1w_sprint_env_cfg(),
    play_env_cfg=dhav1w_sprint_env_cfg(play=True),
    rl_cfg=dhav1w_sprint_sym_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Sprint-Dhav1w",
    env_cfg=dhav1w_sprint_env_cfg(),
    play_env_cfg=dhav1w_sprint_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .rl_cfg import dhav1w_sprint_v2_ppo_runner_cfg  # noqa: E402
from .sprint_v2_env_cfg import dhav1w_sprint_v2_env_cfg  # noqa: E402

# Sprint + reward/curriculum fixes + heading hold + symmetry + velocity estimator.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-SprintV2-Dhav1w",
    env_cfg=dhav1w_sprint_v2_env_cfg(),
    play_env_cfg=dhav1w_sprint_v2_env_cfg(play=True),
    rl_cfg=dhav1w_sprint_v2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .rl_cfg import dhav1w_sprint_v3_ppo_runner_cfg  # noqa: E402
from .sprint_v3_env_cfg import dhav1w_sprint_v3_env_cfg  # noqa: E402

# 100 Hz; launch/turn/stop lanes; stance, clearance, joint-limit, drift and
# low-speed terms; payload COM + push ramp to PS limits. Train from scratch.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-SprintV3-Dhav1w",
    env_cfg=dhav1w_sprint_v3_env_cfg(),
    play_env_cfg=dhav1w_sprint_v3_env_cfg(play=True),
    rl_cfg=dhav1w_sprint_v3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Same task at decimation 2 (100 Hz): EXPERIMENT. The PS runs the policy at
# 50 Hz, so a submission must come from the decimation-4 task above.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-SprintV3-D2-Dhav1w",
    env_cfg=dhav1w_sprint_v3_env_cfg(decimation=2),
    play_env_cfg=dhav1w_sprint_v3_env_cfg(play=True, decimation=2),
    rl_cfg=dhav1w_sprint_v3_ppo_runner_cfg(decimation=2),
    runner_cls=Dhav1wVelocityRunner,
)
