#!/bin/bash
# Speed-6 curriculum chain on top of S4V (docs/speed6/SPEED6_REBUILD.md; s4v_high_speed.md section 4), one stage after
# the other, warm starts as in the doc (A2 <- S4V m3000; P <- A2 m399; stage1 <- P m399; stage2 <- stage1 m200;
# stage3 <- stage2 m200). Every stage: KL anchor 0.3 to S4V m3000 gated at cmd <= 5.5, 400 iterations, seed 42.
# Stop cleanly: touch logs/speed6/STOP (checked between stages).
set -e
cd "$(dirname "$0")/../.."
REF=logs/pipeline/S4V/selected/model_3000.pt
L=logs/speed6; mkdir -p $L
TB=logs/him_rsl_rl/mjlab/e2e/dhav1w
ck() { ls -d $TB/*_"$1" 2>/dev/null | tail -1 | sed "s|$|/model_$2.pt|"; }
stage() {   # run cfg cap warm
  [ -f $L/STOP ] && { echo "$(date '+%F %T') STOP file: not starting $1" | tee -a $L/chain.log; exit 0; }
  if [ -f "$(ck $1 399)" ]; then echo "$(date '+%F %T') $1 already done" | tee -a $L/chain.log; return; fi
  [ -f "$4" ] || { echo "$(date '+%F %T') missing warm start $4 for $1" | tee -a $L/chain.log; exit 3; }
  echo "$(date '+%F %T') start $1 cfg $2 cap $3 warm $4" | tee -a $L/chain.log
  bash train/branches/launch_speedlane.sh $1 $2 $REF 0.3 5.5 400 $3 $4 > $L/$1.train.log 2>&1 || true
  [ -f "$(ck $1 399)" ] || { echo "$(date '+%F %T') $1 FAILED (no model_399; see $L/$1.train.log)" | tee -a $L/chain.log; exit 4; }
  echo "$(date '+%F %T') done $1" | tee -a $L/chain.log
}
stage branch_speed6_A2 configs/branches/speed6_dash_lane.yaml 6.5 $REF
stage branch_speed6_P configs/branches/speed6_P.yaml 6.5 "$(ck branch_speed6_A2 399)"
stage branch_speed6_stage1 configs/branches/speed6_stage1.yaml 6.5 "$(ck branch_speed6_P 399)"
stage branch_speed6_stage2 configs/branches/speed6_stage2.yaml 7.0 "$(ck branch_speed6_stage1 200)"
stage branch_speed6_stage3 configs/branches/speed6_stage3.yaml 7.0 "$(ck branch_speed6_stage2 200)"
echo "$(date '+%F %T') chain complete" | tee -a $L/chain.log
