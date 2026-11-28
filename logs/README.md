# logs/

- `pipeline/<stage>/`: per stage of `train/run_pipeline.py`: `stage_env.json` (every environment variable and the
  seed the stage ran with), `runs/<run>/params/{env,agent,deploy}.yaml` (resolved configs), tensorboard events,
  `console.log.gz`, `selected/model_N.pt` (the checkpoint carried forward), `carried_ranges.json` (ADR ranges
  frozen for later stages), `gates/<N>/` (gate results), `selection/` (96-seed run-off).
- `pipeline/pipeline.log`, `pipeline/state.json`: the orchestrator's decisions, in order.
- `eval/`: final evaluation of `final.pt`: speed and CoT, push recovery, payload, latency, sensitivity, starter eval,
  fresh-seed Terrain.py.
- Raw training directories (`logs/him_rsl_rl/`, every checkpoint) stay local (git-ignored, ~75 GB).
