#!/bin/bash
# speedmax search from scratch (docs/speed6/SPEEDMAX_METHOD.md): REF evaluation (`coordinator.py ref`: REF copy, GPU
# probes x2, CPU evaluation), then the round loop (`coordinator.py run`). Started as unit xt-speedmax. After a reboot
# fine_tune/launch_speedmax.sh (run only) is what resume.py starts. Logs: logs/speedmax/run.log, hub PBT_LOG.md.
cd "$(dirname "$0")/.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
CFG=fine_tune/speedmax.yaml
echo "$(date '+%F %T') run_speedmax.sh: REF evaluation" >> logs/speedmax/run.log
$PY fine_tune/pbt/coordinator.py --config $CFG ref >> logs/speedmax/run.log 2>&1 || { echo "$(date '+%F %T') REF evaluation FAILED" >> logs/speedmax/run.log; exit 1; }
echo "$(date '+%F %T') run_speedmax.sh: round loop" >> logs/speedmax/run.log
exec $PY fine_tune/pbt/coordinator.py --config $CFG run >> logs/speedmax/run.log 2>&1
