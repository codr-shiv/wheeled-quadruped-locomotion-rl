"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``:
- environment: ``env_cfg.dhav1w_env_cfg``
- rewards: ``reward_weights.build_rewards`` (functions in ``mdp/rewards.py``)
- PPO: ``rl_cfg.dhav1w_ppo_runner_cfg`` with ``rl_cfg.Dhav1wVelocityRunner``,
  stock PPO on an MLP actor-critic that asserts the deploy contract at startup.
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import dhav1w_env_cfg
from .rl_cfg import Dhav1wVelocityRunner, dhav1w_ppo_runner_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_env_cfg(),
    play_env_cfg=dhav1w_env_cfg(play=True),
    rl_cfg=dhav1w_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
