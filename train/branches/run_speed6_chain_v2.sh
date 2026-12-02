#!/bin/bash
# Speed-6 chain, the parts that reached 6.5+ m/s in s4v_high_speed.md (user 2026-12-02 15:1x: "just run the parts of
# curriculum that actually matter and achieved speed 6.5+"): A2 (S4V m3000) -> P (A2 m399) -> stage1, 200 iterations
# (only its model_200 is used) -> stage2 (stage1 m200), 400 iterations: model_399 = the doc's 6.55 m/s checkpoint.
# Stage 3 (doc: unfinished, flat 5.75 / 5.26 m/s) and arms A / A3 (redundant / rejected) are not run.
# Every stage: KL anchor 0.3 to S4V m3000 gated at cmd <= 5.5, seed 42. Waits for the first chain unit (xt-speed6,
# which stops after P through logs/speed6/STOP) to exit. Clean stop: touch logs/speed6/STOP2.
set -e
cd "$(dirname "$0")/../.."
REF=logs/pipeline/S4V/selected/model_3000.pt
L=logs/speed6; mkdir -p $L
TB=logs/him_rsl_rl/mjlab/e2e/dhav1w
ck() { ls -d $TB/*_"$1" 2>/dev/null | tail -1 | sed "s|$|/model_$2.pt|"; }
while systemctl --user -q is-active xt-speed6; do sleep 30; done
rm -f $L/STOP
stage() {   # run cfg cap warm iters last
  [ -f $L/STOP2 ] && { echo "$(date '+%F %T') STOP2 file: not starting $1" | tee -a $L/chain.log; exit 0; }
  if [ -f "$(ck $1 $6)" ]; then echo "$(date '+%F %T') $1 already done" | tee -a $L/chain.log; return; fi
  [ -f "$4" ] || { echo "$(date '+%F %T') missing warm start $4 for $1" | tee -a $L/chain.log; exit 3; }
  echo "$(date '+%F %T') start $1 cfg $2 cap $3 iters $5 warm $4" | tee -a $L/chain.log
  bash train/branches/launch_speedlane.sh $1 $2 $REF 0.3 5.5 $5 $3 $4 > $L/$1.train.log 2>&1 || true
  [ -f "$(ck $1 $6)" ] || { echo "$(date '+%F %T') $1 FAILED (no model_$6; see $L/$1.train.log)" | tee -a $L/chain.log; exit 4; }
  echo "$(date '+%F %T') done $1" | tee -a $L/chain.log
}
stage branch_speed6_A2 configs/branches/speed6_dash_lane.yaml 6.5 $REF 400 399
stage branch_speed6_P configs/branches/speed6_P.yaml 6.5 "$(ck branch_speed6_A2 399)" 400 399
stage branch_speed6_stage1 configs/branches/speed6_stage1.yaml 6.5 "$(ck branch_speed6_P 399)" 201 200
stage branch_speed6_stage2 configs/branches/speed6_stage2.yaml 7.0 "$(ck branch_speed6_stage1 200)" 400 399
echo "$(date '+%F %T') chain v2 complete" | tee -a $L/chain.log
