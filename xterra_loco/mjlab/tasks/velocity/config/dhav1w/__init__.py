"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Doomsday`` (CURRICULUM_PLAN.md v2.6, IMPLEMENTATION_GUIDE.md):
- environment: ``env_cfg.dhav1w_env_cfg``
- PPO: ``rl_cfg.dhav1w_ppo_runner_cfg`` (CG actor + CgPPO) with ``rl_cfg.Dhav1wVelocityRunner``,
  which asserts the deploy contract at startup.

``...-Phase1`` is an alias to the same builders, so the README's eval scripts keep working.
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import dhav1w_env_cfg
from .rl_cfg import Dhav1wVelocityRunner, dhav1w_ppo_runner_cfg

TASK_ID = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Doomsday"
TASK_ALIASES = ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",)

for _task in (TASK_ID, *TASK_ALIASES):
    register_mjlab_task(
        task_id=_task,
        env_cfg=dhav1w_env_cfg(),
        play_env_cfg=dhav1w_env_cfg(play=True),
        rl_cfg=dhav1w_ppo_runner_cfg(),
        runner_cls=Dhav1wVelocityRunner,
    )
