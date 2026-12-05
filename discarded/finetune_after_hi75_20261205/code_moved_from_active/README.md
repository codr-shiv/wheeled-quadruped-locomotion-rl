# Fine-tune (PBT) code moved out of the active package (user 2026-12-05: discard every fine-tuning stage)

Moved verbatim, not deleted:
- `e2e_env_cfg_pbt_block.py`: the PBT reward-group search block that sat at the end of
  `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py` (REWARD_GROUPS, pbt_env_cfg, ...), plus the S4 branch
  that froze the force ranges for PBT search v2 option B (`_PBT_FREEZE_FORCES`).
- `init_pbt_task_registration.py`: the `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` task registration from
  `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py`.
To restore: paste them back at the same places (the fine-tune tooling in ../fine_tune expects them).
