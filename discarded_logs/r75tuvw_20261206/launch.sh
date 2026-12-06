#!/bin/bash
# Round 7c/8 on r75g (2026-12-06 ~11:15, user: "r75g is much more stable than r75l, continue training with it instead of l").
# 150 it each from r75g_299, KL anchor 0.35 = s75_300, cap 7.5, seed 42; two at a time on the GPU:
#   r75t (+20 ms on 70 %), r75u (corner payload 80 %)  ->  r75v (yaw lane also on flat / rough), r75w (r75g continued).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75tuvw_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
W=$(ls -d $RD/*_branch_speed6_r75g | tail -1)/model_299.pt; AN=logs/speed6/s75/selected/model_300.pt
mkdir -p $D/smoke
for a in r75t r75u r75v; do
  ( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/$a.yaml XT_CARRY_CURRICULUM=1 \
      XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
    $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
      --experiment_name mjlab/dhav1w/e2e --run_name smoke_$a --logger tensorboard --headless --seed 42 --warm_start $R/$W ) \
      > $D/smoke/smoke_$a.log 2>&1 || { echo "$(date +%T) SMOKE $a FAILED"; exit 1; }
  mv $RD/*_smoke_$a $D/smoke/; echo "$(date +%T) smoke $a ok"
done
go() {  # <stage> <config>
  setsid nohup train/branches/launch_speedlane.sh branch_speed6_$1 $2 $AN 0.35 7.5 150 7.5 $W > $D/train_$1.log 2>&1 < /dev/null &
  sleep 20
}
go r75t r75/r75t.yaml; go r75u r75/r75u.yaml
echo "$(date +%T) launched r75t r75u"
while [ -n "$(ps -eo args | grep -E -- '--run_name branch_speed6_r75[tu] ' | grep -v grep)" ]; do sleep 20; done
go r75v r75/r75v.yaml; go r75w r75/r75g.yaml
echo "$(date +%T) launched r75v r75w"
