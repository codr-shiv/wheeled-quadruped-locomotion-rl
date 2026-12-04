#!/bin/bash
# robustmaxnew search: REF evaluation (skipped if complete), then round loop (`coordinator.py run`).
cd "$(dirname "$0")/.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
CFG=fine_tune/robustmaxnew.yaml
mkdir -p logs/robustmaxnew
echo "$(date '+%F %T') run_robustmaxnew.sh: REF evaluation" >> logs/robustmaxnew/run.log
$PY fine_tune/pbt/coordinator.py --config $CFG ref >> logs/robustmaxnew/run.log 2>&1 || { echo "$(date '+%F %T') REF evaluation FAILED" >> logs/robustmaxnew/run.log; exit 1; }
echo "$(date '+%F %T') run_robustmaxnew.sh: round loop" >> logs/robustmaxnew/run.log
exec $PY fine_tune/pbt/coordinator.py --config $CFG run >> logs/robustmaxnew/run.log 2>&1
