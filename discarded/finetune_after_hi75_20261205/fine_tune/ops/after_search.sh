#!/bin/bash
# After the robustness fine-tune stops by itself (user 2026-12-05: "after this finetune ends, stop and save the best
# model, setup the logs properly"): wait for <hub>/STOPPED and the search service to end, then
#   1. coordinator.py final  - every round's best + REF on never-used seeds (the suite's acceptance) -> final/decision.json
#   2. only if final names a winner: run_all.py --stop-after finetune - records its lineage (fine_tune/lineage_hi7.json),
#      collects step 18 into logs/speed6/18_finetune (runs, selected, eval, lineage, train_env), rebuilds
#      the continuous TensorBoard run. No winner (nobody passed every limit): stop and wait for the user's pick (user
#      2026-12-05: "ask me then"). Nothing after that: no std step, no export, no commit.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
H=logs/robustmaxnew/hub
LOG=logs/robustmaxnew/after_search.log
echo "$(date '+%F %T') waiting for $H/STOPPED and xt-robustmaxnew to end" >> $LOG
until [ -f $H/STOPPED ] && ! systemctl --user is-active -q xt-robustmaxnew; do sleep 120; done
echo "$(date '+%F %T') search stopped: $(cat $H/STOPPED)" >> $LOG
OMP_NUM_THREADS=1 $PY fine_tune/pbt/coordinator.py --config fine_tune/robustmaxnew.yaml final >> $LOG 2>&1
echo "$(date '+%F %T') final rc=$? decision: $(cat $H/final/decision.json 2>/dev/null | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d.get("winner"), d.get("verdict"))' 2>/dev/null)" >> $LOG
WIN=$($PY -c 'import json; print(json.load(open("logs/robustmaxnew/hub/final/decision.json")).get("winner") or "")' 2>/dev/null)
if [ -z "$WIN" ]; then   # user 2026-12-05: no member passed every limit -> report and wait for the user's pick
  echo "$(date '+%F %T') NO WINNER passed every limit: stopping here; step 18 waits for the user's pick (nothing saved)" >> $LOG
  exit 0
fi
OMP_NUM_THREADS=4 $PY train/run_all.py --stop-after finetune >> $LOG 2>&1
echo "$(date '+%F %T') run_all --stop-after finetune rc=$? ; step 18: $(ls logs/speed6/18_finetune/selected/ 2>/dev/null | tr '\n' ' ')" >> $LOG
echo "$(date '+%F %T') DONE (stopped; nothing else runs)" >> $LOG
