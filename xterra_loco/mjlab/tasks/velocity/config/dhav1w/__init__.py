"""Register the xTerra DHAV-1W (wheeled) high-speed velocity tasks.

* ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: the organisers' starter task.
* ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait``: the from-scratch task
  (two-fold curriculum, robustness first, drift measures from iteration 0). Every
  value is in ``gait_cfg.py``.

Both use the stock MLP actor over the 360-d input and 16 outputs; the runner
subclass asserts the interleaved deploy contract at startup (see ``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .gait_env_cfg import dhav1w_gait_env_cfg
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_gait_ppo_runner_cfg,
    dhav1w_phase1_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait",
    env_cfg=dhav1w_gait_env_cfg(),
    play_env_cfg=dhav1w_gait_env_cfg(play=True),
    rl_cfg=dhav1w_gait_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
