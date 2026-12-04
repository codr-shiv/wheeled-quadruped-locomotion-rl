#!/bin/bash
# robustmaxnew search: REF evaluation (skipped if complete), then round loop (`coordinator.py run`).
#   bash fine_tune/run_robustmaxnew.sh [CONFIG]     (normally started by fine_tune/launch_robustmaxnew.sh)
cd "$(dirname "$0")/.."
CFG="${1:-fine_tune/robustmaxnew.yaml}"
PY="${PY:-$(command -v python || echo /home/team8914/miniconda3/envs/dhav/bin/python)}"
LOGD=$("$PY" -c "import yaml, os; print(os.path.dirname(yaml.safe_load(open('$CFG'))['hub']['root']))")
mkdir -p "$LOGD"
echo "$(date '+%F %T') run_robustmaxnew.sh ($CFG): REF evaluation" >> "$LOGD/run.log"
"$PY" fine_tune/pbt/coordinator.py --config "$CFG" ref >> "$LOGD/run.log" 2>&1 || { echo "$(date '+%F %T') REF evaluation FAILED" >> "$LOGD/run.log"; exit 1; }
echo "$(date '+%F %T') run_robustmaxnew.sh ($CFG): round loop" >> "$LOGD/run.log"
exec "$PY" fine_tune/pbt/coordinator.py --config "$CFG" run >> "$LOGD/run.log" 2>&1
