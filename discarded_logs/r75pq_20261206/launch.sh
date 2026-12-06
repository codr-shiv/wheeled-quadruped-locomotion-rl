#!/bin/bash
# Round 7b (2026-12-06 ~11:00, user: "any more experiments to reduce falls and get the hardware criteria met"):
# r75p = r75p.yaml (+20 ms delay on 70 % of robots), r75q = r75q.yaml (corner payload 80 %), both 150 it from r75l_299,
# KL anchor 0.35 = s75_300, cap 7.5, seed 42. Waits for r75n / r75o (GPU); smoke each 256 x 4. Then a GPU census
# (selfcol_probe, r75 env, 512 x 1000) of r75l_299 r75n_149 r75o_149 r75p_149 r75q_149 -> GPU screen (CPU = gates).
cd "$(dirname "$0")/../.."
R=$PWD; PY=/home/team8914/miniconda3/envs/dhav/bin/python; D=discarded_logs/r75pq_20261206; RD=logs/him_rsl_rl/mjlab/e2e/dhav1w
O=logs/speed6/r75/eval/analysis
W=$(ls -d $RD/*_branch_speed6_r75l | tail -1)/model_299.pt; AN=logs/speed6/s75/selected/model_300.pt
while [ -n "$(ps -eo args | grep -E -- '--run_name branch_speed6_r75[no] ' | grep -v grep)" ]; do sleep 20; done
mkdir -p $D/smoke
for a in r75p r75q; do
  ( export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XT_E2E_CONFIG=$R/r75/$a.yaml XT_CARRY_CURRICULUM=1 \
      XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json XT_ANCHOR_BETA=0.35 XT_ANCHOR_CKPT=$R/$AN XT_ANCHOR_CMD_MAX=7.5
    $PY scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --num_envs 256 --device cuda:0 --max_iterations 4 \
      --experiment_name mjlab/dhav1w/e2e --run_name smoke_$a --logger tensorboard --headless --seed 42 --warm_start $R/$W ) \
      > $D/smoke/smoke_$a.log 2>&1 || { echo "$(date +%T) SMOKE $a FAILED"; exit 1; }
  mv $RD/*_smoke_$a $D/smoke/; echo "$(date +%T) smoke $a ok"
done
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75p r75/r75p.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75p.log 2>&1 < /dev/null &
sleep 20
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75q r75/r75q.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75q.log 2>&1 < /dev/null &
sleep 20
echo "$(date +%T) launched r75p r75q"
while [ -n "$(ps -eo args | grep -E -- '--run_name branch_speed6_r75[pq] ' | grep -v grep)" ]; do sleep 20; done
CK="$W"; for a in r75n r75o r75p r75q; do CK="$CK $(ls -d $RD/*_branch_speed6_$a | tail -1)/model_149.pt"; done
echo "$(date +%T) census5 in r75 env: $CK"
( export OMP_NUM_THREADS=4 XT_WHEEL_ERA=w35 XT_CARRY_CURRICULUM=1 XT_E2E_CAP=7.5 XT_E2E_CARRIED=$R/logs/pipeline/S4V/carried_ranges.json \
    XT_E2E_CONFIG=$R/r75/r75.yaml
  $PY train/eval/selfcol_probe.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V --ckpt $CK --num-envs 512 --steps 1000 \
    --out $O/selfcol5_r75env.json > $O/selfcol5_r75env.log 2>&1 ) || echo "$(date +%T) census5 FAILED"
grep -E "first self-contacts|all falls" $O/selfcol5_r75env.log
echo "$(date +%T) census5 done"
