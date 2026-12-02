#!/bin/bash
# Speed-6 stage 5 (user 2026-12-02 ~17:25: "after the training ends, train for 1k more iterations on high obstacles so
# that exposure to it increases and stability also increases, just as we did in stage 1 ... robustness while
# maintaining the speed"): configs/branches/speed6_stage5.yaml = stage 4 + tall boxes (7-12 cm) on all four box
# columns + row_mix 0.75 (rows 7-9). Warm from stage4 model_399, 1000 iterations, cap 7.0, KL anchor 0.3 to S4V m3000
# gated <= 5.5, seed 42 (as every speed-6 stage). Then, after stage 4's evaluations (xt-speed6-s4) are done, evaluates
# model_500 / model_800 / model_999 with train/branches/eval_speed6.py. Clean stop: logs/speed6/STOP5.
set -e
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
REF=logs/pipeline/S4V/selected/model_3000.pt
L=logs/speed6; TB=logs/him_rsl_rl/mjlab/e2e/dhav1w
ck() { ls -d $TB/*_"$1" 2>/dev/null | tail -1 | sed "s|$|/model_$2.pt|"; }
RUN=branch_speed6_stage5; WARM=$(ck branch_speed6_stage4 399)
[ -f $L/STOP5 ] && exit 0
[ -f "$WARM" ] || { echo "$(date '+%F %T') missing warm start $WARM for $RUN" | tee -a $L/chain.log; exit 3; }
if [ ! -f "$(ck $RUN 999)" ]; then
  echo "$(date '+%F %T') start $RUN cfg configs/branches/speed6_stage5.yaml cap 7.0 iters 1000 warm $WARM" | tee -a $L/chain.log
  bash train/branches/launch_speedlane.sh $RUN configs/branches/speed6_stage5.yaml $REF 0.3 5.5 1000 7.0 $WARM > $L/$RUN.train.log 2>&1 || true
  [ -f "$(ck $RUN 999)" ] || { echo "$(date '+%F %T') $RUN FAILED (no model_999; see $L/$RUN.train.log)" | tee -a $L/chain.log; exit 4; }
  echo "$(date '+%F %T') done $RUN" | tee -a $L/chain.log
fi
while systemctl --user -q is-active xt-speed6-s4; do sleep 60; done   # one evaluation at a time (CPU cap, audit scene)
for it in 500 800 999; do
  T=stage5_m$it
  [ -f $L/eval/$T/summary.json ] && continue
  [ -f $L/STOP5 ] && exit 0
  echo "$(date '+%F %T') eval $T <- $(ck $RUN $it)" >> $L/eval.log
  $PY train/branches/eval_speed6.py "$(ck $RUN $it)" $T > $L/eval/$T.log 2>&1
  echo "$(date '+%F %T') eval $T rc $?" >> $L/eval.log
done
echo "$(date '+%F %T') stage 5 complete" | tee -a $L/chain.log
