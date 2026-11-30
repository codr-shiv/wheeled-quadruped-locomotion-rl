# Commands (run from the repo root `/home/team8914/interiit/xterra_high_speed_challenge`)

```bash
PY=/home/team8914/miniconda3/envs/dhav/bin/python
```

## Watch
```bash
systemctl --user is-active xt-e2e xt-e2e-tbsync xt-e2e-tb
tail -20 logs/pipeline/pipeline.log
grep "Learning iteration" logs/pipeline/S2/train.log | tail -1      # current stage's console log
$PY train/run_pipeline.py status
journalctl --user -u xt-e2e -n 50 --no-pager
```

## Training curves per window, from the event files (example for S2)
See `scripts/stage_curves.py`:
```bash
$PY docs/handover/e2e_live/scripts/stage_curves.py S2 250
```

## Stop / resume / restart (only right after a checkpoint; never during a stage-end selection)
```bash
touch logs/pipeline/STOP                       # clean stop at the next poll (delete the file before resuming)
systemctl --user stop xt-e2e                   # immediate (kills trainer and gate workers; KillMode=control-group)
systemctl --user start xt-e2e                  # resume current stage from its last checkpoint
```

Log a decision before restarting, with the orchestrator stopped:
```bash
$PY - <<'EOF'
import sys; sys.path.insert(0, "train"); import run_pipeline as rp
st = rp.load_state(); rp.log(st, "[decision] <who, when, what, why>"); rp.save_state(st)
EOF
```

## Tests and plan
```bash
$PY -m pytest -q tests/          # 121 pass at hand-over
$PY train/run_pipeline.py plan   # resolved env and cmd per stage, budget 33000
```

## Gate one checkpoint by hand (48 seeds)
```bash
$PY train/run_pipeline.py gate S2 logs/him_rsl_rl/mjlab/e2e/dhav1w/<run>/model_<n>.pt
```

## Terrain.py tests on the vendored evaluator (third_party/xterra_ultimate_test) (≤ 10-12 workers while training runs)
```bash
$PY scripts/export_deploy.py <model.pt> --out /tmp/x/exp --lat-acc 2.943 [--vx-max 3.44]
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_headless.py \
  --models /tmp/x/exp/final.pt --scen cruise55 stopgo steer4 --seeds 24 --seed0 200 --workers 10 --out /tmp/x/terrain.json
$PY docs/handover/e2e_live/scripts/fall_anatomy.py /tmp/x/terrain.json
```

## View a policy in the MuJoCo viewer (the user runs this)
```bash
$PY train/eval/terrain_view_xt2026.py \
  --model logs/pipeline/S1/selection/exp_500/final.pt --gamma 1.0
```

## Fall anatomy across all gates of the run
```bash
$PY docs/handover/e2e_live/scripts/fall_anatomy.py --all
```

## TensorBoard rebuild (if a curve looks stale)
```bash
systemctl --user stop xt-e2e-tbsync
mv logs/tensorboard/pipeline logs/tensorboard_archive/pipeline_$(date +%H%M)    # keep it OUT of logs/tensorboard
$PY train/eval/tb_sync.py && systemctl --user start xt-e2e-tbsync && systemctl --user restart xt-e2e-tb
```

## Probes and analyses added 2026-11-29 (all run from the repo root; ≤ 2 CPU workers while training)
```bash
# Self-collision anatomy (GPU, small fleet; body pairs, tilt, fall-after). Env vars as the stage (stage_env.json):
XT_E2E_CONFIG=$PWD/configs/pipeline.yaml XT_E2E_CAP=4.1899999999999995 $PY train/eval/selfcol_probe.py \
  --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S2 --ckpt <model.pt> [<model2.pt> ...] --num-envs 1024 --steps 1000 --out <res.json>

# Flat top speed of an export above its cap (unclamped export sits next to every gate export):
OMP_NUM_THREADS=1 $PY train/eval/speed_probe.py logs/pipeline/<stage>/gates/<n>/export/final_unclamped.pt \
  --cmds 4.19 4.44 5.0 --payloads 0 10 --workers 2 --actuator-model xterra2026 --out <probe.json>

# Terrain.py ablation (one evaluator ingredient off at a time: shoves, friction, motor DR, payload); edit M= first:
analysis/corner_lane_test/ablation/run_ablate.sh          # wrapper ablate.py; results abl_*.json / abl_*.log

# Offline branch test template (train a branch from a live checkpoint with a changed config, then screen it):
analysis/corner_lane_test/launch_branch.sh                 # copy + edit config path, warm checkpoint, run name
analysis/corner_lane_test/eval_branch.sh <ckpt> <tag> 2    # note: the trainer's last save is model_<N-1>.pt
```
