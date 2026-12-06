#!/bin/bash
# FT2 gate queue (docs/finetune/FT2.md; user 2026-12-06 13:40 / 13:46: "start the tuning now", "stop everything
# else"). Starts as soon as no other simulation evaluation runs (<= ~14 sim workers on the PC), then, one at a time at
# 12 workers: FT1_300 (the start, same flags: clamp 7.0) -> training health checks -> FT2a_300 FT2a_399
# FT2b_300 FT2b_399 -> GPU self-collision census of all five (after both trainings ended) -> select -> select.log.
cd "$(dirname "$0")/../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
G="$PY train/branches/eval_robust.py"
Q=logs/finetune/FT2; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w; FT1=logs/finetune/FT1/selected/model_300.pt
PEER=/home/team8914/interiit/xterra_final_submission_std/logs/speed6/r75/eval/queue11.log
busy() { [ -n "$(ps -eo args | grep -E 'eval_r75.py|eval_robust.py eval|hw_readiness_eval.py|terrain_broad.py|deploy_audit.py|yaw_step_probe|wheel_contact_probe|eval_actionreduction.py' | grep -v grep | grep -v "$$")" ]; }
# user 2026-12-06 13:46: "start this training right now, stop everything else": the final_submission queue was stopped,
# so no waiting for it; only a check that no other simulation evaluation runs.
n=0; while [ $n -lt 2 ]; do if busy; then n=0; else n=$((n+1)); fi; sleep 5; done
echo "$(date +%T) eval FT1_300"
$G eval FT2 FT1_300 $FT1 --cap 7.0 --workers 12 > $Q/eval_FT1_300.log 2>&1 || echo "$(date +%T) eval FT1_300 FAILED"
tail -1 $Q/eval_FT1_300.log
for a in FT2a FT2b; do
  until [ -n "$(ls $RD/*_$a/model_399.pt 2>/dev/null)" ] && ! pgrep -f -- "--run_name $a " >/dev/null; do sleep 60; done
  $PY train/branches/check_training.py logs/finetune/$a.train.log --lanes --json $Q/health_$a.json > $Q/health_$a.log 2>&1 \
    || echo "$(date +%T) HEALTH CHECK FAILED for $a (see $Q/health_$a.log)"
  tail -1 $Q/health_$a.log
done
for t in FT2a_300 FT2a_399 FT2b_300 FT2b_399; do
  a=${t%_*}; it=${t#*_}; run=$(ls -d $RD/*_$a | tail -1)
  echo "$(date +%T) eval $t"
  $G eval FT2 $t $run/model_$it.pt --cap 7.0 --workers 12 > $Q/eval_$t.log 2>&1 || echo "$(date +%T) eval $t FAILED"
  tail -1 $Q/eval_$t.log
done
echo "$(date +%T) census"
for t in FT1_300 FT2a_300 FT2a_399 FT2b_300 FT2b_399; do
  if [ $t = FT1_300 ]; then ck=$FT1; else a=${t%_*}; it=${t#*_}; ck=$(ls -d $RD/*_$a | tail -1)/model_$it.pt; fi
  $G eval FT2 $t $ck --cap 7.0 --workers 12 --census > $Q/census_$t.log 2>&1 || echo "$(date +%T) census $t FAILED"
done
$G select FT2 --start FT1_300 --cands FT2a_300 FT2a_399 FT2b_300 FT2b_399 --cap 7.0 > $Q/select.log 2>&1
cat $Q/select.log
echo "$(date +%T) FT2 queue done"
