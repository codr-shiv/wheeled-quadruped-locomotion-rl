# logs/

Only the runs on the path of the curriculum S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V -> S5A -> S5P -> S6 -> S7 ->
S8 -> SX -> SW1 -> SW2 -> S70 -> S75 -> E75 -> C75 are kept here. Stage names and the earlier names they replace:
`STAGE_NAMES.md`. Everything off the path (fine-tunes, the action-std tests on S75, other evaluations) is in
`../discarded_logs/`, kept, not deleted.

- `pipeline/<stage>/` (S0 .. S4V): per stage of `train/run_pipeline.py`: `stage_env.json` (every environment variable
  and the seed the stage ran with), `runs/<run>/params/{env,agent,deploy}.yaml` (resolved configs), tensorboard events,
  `console.log.gz`, `selected/model_N.pt` (the checkpoint carried forward), `carried_ranges.json` (ADR ranges
  frozen for later stages), `gates/<N>/` (gate results), `selection/` (96-seed run-off).
- `pipeline/pipeline.log`, `pipeline/state.json`: the orchestrator's decisions, in order.
- `speed6/<NN>_<STAGE>/` (08_S5A .. 19_C75): `runs/<run>/` (tensorboard events, resolved params), `selected/model_N.pt`
  (the checkpoint the next stage started from), `train.log` (console); `speed6/eval/<STAGE>_m<N>/`: evaluations of
  path checkpoints; `speed6/<STAGE>.train.log`: the launcher's console log.
- `tensorboard/curriculum/`: one continuous TensorBoard run from S0 iteration 0 to the last selected stage
  (`train/branches/tb_sync_final.py`).
- `run_all.log`: every step `train/run_all.py` ran.
- `eval/` (written by `train/run_all.py --export`): final evaluation of `final.pt`.
- `him_rsl_rl/`: raw training directories of the wheel-limit stages SW1 .. E75 (every checkpoint; git-ignored).
