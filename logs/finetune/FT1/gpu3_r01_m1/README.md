# GPU3 round 1, member m1 = FT1: GPU3's own records

The training and evaluation records of the GPU3 `robustmaxnew7` run `r01/m1` (stage FT1, `docs/finetune/FT1.md`),
whose selected checkpoint was `model_300.pt`. Source on GPU3:
`xt_final_submission_7ms/logs/robustmaxnew7/hub/rounds/r01/m1/`.

- `instruction.json` (reward scales, seed, parent checkpoint sha256), `work/launch.json` (exact command and
  environment), `done.json`, `worker.log`
- `metrics.json`, `fresh.json`: the search's evaluation of model_300 (Terrain.py screen + fresh seeds, speed probes
  at 33 / 34 / 35 rad/s, deploy audit, slopes, torque, self-contact, wheel-wheel probe)
- `eval/`: the evaluation files, incl. `stage_a/` (model_300 vs model_500, `selection.json`) and the gate at 300
  (`eval/S4V/gates/300`); `eval_m300/`: the GPU probes of model_300; `out/console.log.gz`: the worker's console

The console log is `../train.log`; the checkpoint and its params are `../selected/`; the TensorBoard event file
rebuilt from the console log is in `../runs/`.
