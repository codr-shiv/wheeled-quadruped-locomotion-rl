#!/bin/bash
# Queued 288-run evaluation of convergence v2 (branch_conv2_1k model_999, std 0.25, S4 policy, cap 4.19), run when no
# screen evaluation is using the CPU (<= ~10 sim workers in total). Feeds the convergence step's design (SLOPE_PLAN.md).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python
CK=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_conv2_1k)/model_999.pt
O=$R/logs/branches/screens/eval/conv2_1k_m999; mkdir -p $O
sleep 900   # let the S4S pair-1 evaluations start first
while pgrep -f "eval_screen.sh" >/dev/null; do sleep 60; done
echo "$(date +%T) export"; "$PY" scripts/export_deploy.py "$CK" --out "$O/export" --lat-acc 2.943 --vx-max 4.19 > "$O/export.log" 2>&1
echo "$(date +%T) broad 288"
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 "$PY" train/eval/terrain_broad.py --models "$O/export/final.pt" --scen cruise55 stopgo steer4 \
  --seeds 96 --seed0 200 --workers 2 --out "$O/terrain288.json" > "$O/terrain.log" 2>&1
echo "$(date +%T) slope battery"
OMP_NUM_THREADS=1 "$PY" scripts/deploy_audit.py --policy "$O/export/final.pt" --slopes --workers 2 --actuator-model xterra2026 --out "$O/slope" > "$O/slope.log" 2>&1
echo "$(date +%T) done"
