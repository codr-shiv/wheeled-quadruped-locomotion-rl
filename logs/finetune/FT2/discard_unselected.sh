#!/bin/bash
# After the FT2 gate (queue3.log "FT2 queue done"): every arm that was not selected (both, when none passes) goes to
# discarded_logs/ft2_<arm>_20261206/ (user 2026-12-06: "logs of tunes that are not selected are put in discarded
# folder"): its run folder (checkpoints, events, params), console log, gate evaluation and health check. The selection
# itself (select.log, eval/selection.json, selection.json) and FT1_300's evaluation stay in logs/finetune/FT2/.
cd "$(dirname "$0")/../../.."
Q=logs/finetune/FT2; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
until grep -q "FT2 queue done" $Q/queue3.log 2>/dev/null; do sleep 60; done
chosen=FT2b   # user 2026-12-06 ~15:00: "i will keep FT2b as that is more robust" (whatever the gate verdict)
echo "$(date +%T) chosen arm: ${chosen:-none}"
for a in FT2a FT2b; do
  [ "$a" = "$chosen" ] && continue
  D=discarded_logs/ft2_${a}_20261206
  mkdir -p $D/eval
  for r in $RD/*_$a; do [ -d "$r" ] && mv "$r" $D/; done
  for f in logs/finetune/$a.train.log $Q/health_$a.json $Q/health_$a.log; do [ -e "$f" ] && mv "$f" $D/; done
  for e in $Q/eval/${a}_* $Q/eval_${a}_*.log $Q/census_${a}_*.log; do [ -e "$e" ] && mv "$e" $D/eval/; done
  echo "$(date +%T) $a -> $D ($(du -sh $D | cut -f1))"
done
echo "$(date +%T) discard done"
