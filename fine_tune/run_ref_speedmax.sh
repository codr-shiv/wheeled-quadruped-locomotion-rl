#!/bin/bash
# speedmax REF evaluation (docs/speed6/SPEEDMAX_METHOD.md): waits until no other CPU evaluation runs (<= ~10 sim
# workers in total), then `coordinator.py ref` (REF copy, GPU probes x2, CPU evaluation). Log: logs/speedmax/ref.log
cd "$(dirname "$0")/.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
while pgrep -f "eval_speed6.py|eval_speed6_lite.py|terrain_broad.py|deploy_audit.py|eval_member.py" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') CPU free: coordinator ref" >> logs/speedmax/ref.log
exec $PY fine_tune/pbt/coordinator.py --config fine_tune/speedmax.yaml ref >> logs/speedmax/ref.log 2>&1
