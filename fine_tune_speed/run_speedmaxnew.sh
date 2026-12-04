#!/bin/bash
# speedmaxnew search: REF evaluation (skipped if complete), then round loop (`coordinator.py run`).
cd "$(dirname "$0")/.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
CFG=fine_tune_speed/speedmaxnew.yaml
mkdir -p logs/speedmaxnew
# guards: the thigh_legs / knee_wall terms must be in xterra_loco (patch 01, applied after step 17), REF must be set
grep -q "^class knee_wall" xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py || {
  echo "$(date '+%F %T') patch fine_tune_speed/patches/01_thigh_legs_knee_wall.patch not applied: not starting" >> logs/speedmaxnew/run.log; exit 1; }
grep -qE "^  sha256: [0-9a-f]{64}" $CFG || {
  echo "$(date '+%F %T') ref not prepared (fine_tune_speed/prepare_ref.py): not starting" >> logs/speedmaxnew/run.log; exit 1; }
echo "$(date '+%F %T') run_speedmaxnew.sh: REF evaluation" >> logs/speedmaxnew/run.log
$PY fine_tune_speed/pbt/coordinator.py --config $CFG ref >> logs/speedmaxnew/run.log 2>&1 || { echo "$(date '+%F %T') REF evaluation FAILED" >> logs/speedmaxnew/run.log; exit 1; }
echo "$(date '+%F %T') run_speedmaxnew.sh: round loop" >> logs/speedmaxnew/run.log
exec $PY fine_tune_speed/pbt/coordinator.py --config $CFG run >> logs/speedmaxnew/run.log 2>&1
