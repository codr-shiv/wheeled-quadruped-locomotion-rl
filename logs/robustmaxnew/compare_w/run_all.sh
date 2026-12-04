#!/bin/bash
# hi7 / r1m1 / r1m2 through the fine-tune evaluator at wheel speeds 33 and 35 rad/s (34 = the fine-tune's own
# evaluation). User 2026-12-04: "compare hi7, r1m2, r1m1 on all W = 33, 34, 35; all metrics of robustness and speed".
# Same seeds as the fine-tune (screen 200+, fresh 800+ = round 1's), cap 7.0, 12 workers, one evaluation at a time.
cd "$(dirname "$0")/../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
H=logs/robustmaxnew/hub; D=logs/robustmaxnew/compare_w
declare -A CK=( [hi7]=$H/ref/model_REF.pt [r1m1]=$H/rounds/r01/m1/out/model_300.pt [r1m2]=$H/rounds/r01/m2/out/model_300.pt )
declare -A GPU=( [hi7]=$H/ref/gpu_runs/run1.json [r1m1]=$H/rounds/r01/m1/eval_m300/gpu.json [r1m2]=$H/rounds/r01/m2/eval_m300/gpu.json )
for W in 33 35; do for M in hi7 r1m1 r1m2; do
  O=$D/${M}_w$W; [ -f $O/metrics.json ] && [ -f $O/fresh.json ] && continue
  mkdir -p $O; echo "$(date '+%F %T') start $M W=$W" >> $D/run.log
  env -u XT_WHEEL_ERA OMP_NUM_THREADS=1 $PY fine_tune/pbt/eval_robustmaxnew.py --ckpt ${CK[$M]} --iter 0 --out $O/eval \
    --metrics $O/metrics.json --health ok --gpu ${GPU[$M]} --cap 7.0 --wmax $W --wmode damping \
    --fresh-seed0 800 --fresh-seeds 96 --fresh-metrics $O/fresh.json --workers 12 >> $O/eval.log 2>&1
  echo "$(date '+%F %T') done $M W=$W rc=$? metrics=$([ -f $O/metrics.json ] && echo y || echo n)" >> $D/run.log
done; done
echo "$(date '+%F %T') ALL DONE" >> $D/run.log
