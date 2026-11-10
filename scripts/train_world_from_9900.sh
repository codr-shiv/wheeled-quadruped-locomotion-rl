#!/usr/bin/env bash
# Resume run 13 iteration 9,900 on the world-frame task.
#
# 9,900 (run 13, `skate_v13_stroke`) is the first policy submitted to main:
# 5.65 m/s in the official evaluator, no falls in 100 runs. No 9,500 checkpoint
# was kept (run 13 saved only its best models).
#
# Task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World: the skate task
# with one world-frame velocity kernel on the vector error
# e = v_world - R(heading_ref) cmd_xy, a linear kernel on |e|, and the yaw-rate
# rewards gated by |e| (WorldFrameCfg in twofold_curriculum_cfg.py).
#
#   scripts/train_world_from_9900.sh                      # 1000 iterations -> model_10900.pt, background
#   MAX_ITER=11 FOREGROUND=1 scripts/train_world_from_9900.sh   # 10-iteration smoke test
#   MAX_ITER=2001 RUN_NAME=skate_world_b scripts/train_world_from_9900.sh
#
# MAX_ITER counts iterations ADDED to 9,900; the last checkpoint is 9,900 + MAX_ITER - 1.
# Training checks: run scripts/drift_check.py on an export of each checkpoint
# (see the commands at the end of this file).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

EXPERIMENT="${EXPERIMENT:-mjlab/overnight}"
START=2026-11-11_start_from_9900
START_DIR="logs/him_rsl_rl/$EXPERIMENT/highspeed/$START"
SRC=logs/him_rsl_rl/previous_runs/2026-11-08_19-03-59_skate_v13_stroke
# sha256 of run 13's best/model_best.pt = submission/final_weights.pt in commit a2c3e59
SHA=7a69e04aeb726126338b5cff09fc0f3f91c744baddf8b3445588415c39b13b71

if [[ ! -f "$START_DIR/model_9900.pt" ]]; then
  [[ -f "$SRC/best/model_best.pt" ]] || { echo "[world] missing $SRC/best/model_best.pt" >&2; exit 1; }
  mkdir -p "$START_DIR/params"
  cp "$SRC/best/model_best.pt" "$START_DIR/model_9900.pt"
  cp "$SRC/params/agent.yaml" "$SRC/params/env.yaml" "$SRC/params/deploy_model_9900.yaml" "$START_DIR/params/"
  cp "$SRC/params/deploy_model_9900.yaml" "$START_DIR/params/deploy.yaml"
fi
got="$(sha256sum "$START_DIR/model_9900.pt" | cut -d' ' -f1)"
[[ "$got" == "$SHA" ]] || { echo "[world] $START_DIR/model_9900.pt is not run 13's 9,900 (sha $got)" >&2; exit 1; }

export TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate-World
export ACTOR_ARCH=lstm               # 9,900 is the LSTM-over-6-frames actor
export NUM_ENVS="${NUM_ENVS:-4096}"
export MAX_ITER="${MAX_ITER:-1001}"
export RUN_NAME="${RUN_NAME:-skate_world_from9900}"
export EXPERIMENT
export PY="${PY:-/home/robotics/miniconda3/envs/dhav/bin/python}"

exec scripts/train_hs_dhav1w.sh --resume true --load_run "$START" --checkpoint model_9900.pt "$@"

# Checks on a checkpoint N. The network ALONE shows what the world-frame reward
# fixed; the heading-hold export is what would be submitted.
#   R=$(ls -d logs/him_rsl_rl/mjlab/overnight/highspeed/*skate_world_from9900 | tail -1)
#   $PY scripts/export_final.py $R/model_N.pt --keep-deploy-range --out analysis/world_N/net/final.pt
#   $PY scripts/drift_check.py --policy analysis/world_N/net/final.pt --deploy-cfg analysis/world_N/net/deploy.yaml
#   $PY scripts/export_final.py $R/model_N.pt --heading-hold --keep-deploy-range --out analysis/world_N/hh/final.pt
#   $PY scripts/drift_check.py --policy analysis/world_N/hh/final.pt --deploy-cfg analysis/world_N/hh/deploy.yaml
