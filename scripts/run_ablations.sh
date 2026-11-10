#!/usr/bin/env bash
# One-change tests from iteration 10,100: control, then each group added on its own.
#   nohup setsid scripts/run_ablations.sh > analysis/ablations.log 2>&1 &
# Pass test names to run only those (e.g. after a shutdown); the status file is then appended to.
# Each test trains 400 iterations (to model_10500) and runs the checks every 100.
# Status goes to analysis/ablation_status.txt; the report is ABLATION_REPORT.md.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/home/robotics/miniconda3/envs/dhav/bin/python
STATUS=analysis/ablation_status.txt
START=2026-11-09_start_from_10100
NAMES=("$@")
if [ ${#NAMES[@]} -eq 0 ]; then NAMES=(control heading commands grass payload noise stand target); : > "$STATUS"; fi
for name in "${NAMES[@]}"; do
  run="skate_abl_$name"
  echo "$(date +%H:%M) START $name" | tee -a "$STATUS"
  PY=$PY XT_ABLATION=$name NUM_ENVS=4096 MAX_ITER=401 RUN_NAME=$run EXPERIMENT=mjlab/overnight \
    scripts/train_hs_dhav1w.sh --resume true --load_run "$START" --checkpoint model_10100.pt > /dev/null
  for _ in $(seq 1 90); do [ -n "$(ls -d logs/him_rsl_rl/mjlab/overnight/highspeed/*"$run" 2>/dev/null)" ] && break; sleep 2; done
  sleep 20
  XT_RUN=$run XT_EVERY=100 XT_FROM=10200 XT_GAIT_EVERY=100 XT_ROBUST_EVERY=400 XT_SUITE_EVERY=100 \
    XT_SUITE_FULL_EVERY=400 scripts/overnight_watch.sh >> analysis/ablation_watch.log 2>&1
  r=$(ls -d logs/him_rsl_rl/mjlab/overnight/highspeed/*"$run" | head -1)
  echo "$(date +%H:%M) DONE $name $(ls "$r"/model_*.pt | sort -V | tail -1 | xargs basename)" | tee -a "$STATUS"
done
"$PY" scripts/ablation_report.py >> "$STATUS" 2>&1
echo "$(date +%H:%M) ALL DONE" | tee -a "$STATUS"
