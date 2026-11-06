"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). A grid curriculum opens the
forward command range as tracking earns it; see ``grid_curriculum_cfg.py``. Pure
ROLLING tops out at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that
bounds the wheels rather than the robot, which can also propel itself with its
legs.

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
