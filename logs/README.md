# logs/

The runs on the path of the curriculum S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V -> S5A -> S5P -> S6 -> S7 -> S8 ->
SX -> SW1 -> SW2 -> S70 -> S75 -> C75 (final.pt = C75 model_1000). Stage names and the earlier run names they replace:
`STAGE_NAMES.md`.

- `pipeline/<stage>/` (S0 .. S4V): per stage of `train/run_pipeline.py`: `stage_env.json` (every environment variable
  and the seed the stage ran with), `runs/<run>/params/{env,agent,deploy}.yaml` (resolved configs), tensorboard events,
  `console.log.gz`, `selected/model_N.pt` (the checkpoint carried forward), `carried_ranges.json` (ADR ranges
  frozen for later stages), `gates/<N>/` (gate results), `selection/` (96-seed run-off).
- `pipeline/pipeline.log`, `pipeline/state.json`: the orchestrator's decisions, in order.
- `speed6/<NN>_<STAGE>/` (08_S5A .. 18_C75): `runs/<run>/` (tensorboard events, resolved params), `selected/model_N.pt`
  (the checkpoint the next stage started from; for C75 the submitted checkpoint), `train.log` (console);
  `speed6/eval/<STAGE>_m<N>/`: evaluations of path checkpoints; `speed6/18_C75/eval/`: the evaluation battery of
  final.pt (`C75_m1000/`) and of S75_300 (`S75_300/`), same seeds; `speed6/<STAGE>.train.log`: launcher console logs.
- `tensorboard/curriculum/`: one continuous TensorBoard run from S0 iteration 0 to C75 model_1000 (iteration 20 912;
  `Pipeline/stage` = 0 .. 18; `train/branches/tb_sync_final.py`).
- `eval/` (written by `train/run_all.py --export`): `EVALUATION.md` (speed, CoT, push recovery, payload of
  `final.pt`) and its evidence files.
- `run_all.log`: every step `train/run_all.py` ran on the team PC, in order.
