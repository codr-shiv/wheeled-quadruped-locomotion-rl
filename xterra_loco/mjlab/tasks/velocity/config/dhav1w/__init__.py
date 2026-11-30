"""Register the xTerra DHAV-1W (wheeled) velocity tasks.

* ``xTerra-Mjlab-Velocity-Dhav1w-E2E-<stage>`` (curriculum v2, branch ``lstm_scratch``): the stages of the one
  scripted run (``train/run_pipeline.py`` + ``configs/pipeline.yaml``), each a stateful LSTM policy on a 60-d
  single-frame observation (``rl_cfg.dhav1w_e2e_lstm_runner_cfg``). Stage builders: ``e2e_env_cfg.py``.
* ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: the organisers' starter task (kept as shipped).

The env family the E2E stages build on (``deploy_env_cfg.dhav1w_deploy_ride_env_cfg`` and the chain below it) is
code, not registered tasks: the earlier lineage's own tasks were removed with run 1 (2026-11-30).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_e2e_lstm_runner_cfg,
    dhav1w_phase1_ppo_runner_cfg,
)
from .e2e_env_cfg import STAGES as _E2E_STAGES, e2e_stage_builder as _e2e_builder  # noqa: E402

for _st in _E2E_STAGES:
    _b = _e2e_builder(_st)
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-Dhav1w-E2E-{_st}",
        env_cfg=_b(),
        play_env_cfg=_b(play=True),
        rl_cfg=dhav1w_e2e_lstm_runner_cfg(),
        runner_cls=Dhav1wVelocityRunner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
