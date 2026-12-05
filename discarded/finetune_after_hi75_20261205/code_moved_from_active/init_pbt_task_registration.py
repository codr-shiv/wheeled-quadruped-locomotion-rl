# Moved from xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py

# PBT reward-group search (fine_tune/PBT_PORT_PLAN.md): S4V's environment with the config's fine_tune.scales applied.
from .e2e_env_cfg import pbt_env_cfg as _pbt_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT",
    env_cfg=_pbt_env_cfg(),
    play_env_cfg=_pbt_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wSymmetryRunner,
)

