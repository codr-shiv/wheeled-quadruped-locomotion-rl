#!/bin/bash
# Wheel top-speed hardware change (organisers 2026-12-03: actual max wheel speed 33-35 rad/s).
# 1. train X2 -> wheel34 (configs/branches/speed6_wheel34.yaml: per-wheel top speed annealed 40 -> U(32, 36) rad/s
#    over 400 it, then held; rolling-limit gates at 2.924 m/s; KL anchor 0.3 to X2 below 2.8 m/s), 601 iterations;
# 2. evaluate model_300 / 400 / 500 / 600 on 33-35 rad/s wheels (XT_WHEEL_W=33,35) with eval_speed6.py, one at a time,
#    after any other evaluation. The std reduction is NOT started here (user: only after this is finalised).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
X2=logs/speed6/13_x2_anchor399/selected/model_399.pt
L=logs/speed6/wheel34.log
echo "$(date '+%F %T') train start" >> $L
bash train/branches/launch_speedlane.sh branch_wheel34 configs/branches/speed6_wheel34.yaml $X2 0.3 2.8 601 7.0 $X2 > logs/speed6/branch_wheel34.train.log 2>&1
echo "$(date '+%F %T') train end" >> $L
RUN=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_wheel34 | tail -1)
for n in 600 500 400 300; do
  ck=$RUN/model_$n.pt; t=wheel34_m$n
  [ -f "$ck" ] || { echo "$(date '+%F %T') $t: no $ck" >> $L; continue; }
  [ -f logs/speed6/eval/$t/summary.json ] && continue
  while ps aux | grep -E "[e]val_speed6.py|[t]errain_broad.py|[d]eploy_audit.py" >/dev/null; do sleep 60; done
  echo "$(date '+%F %T') eval $t" >> $L
  XT_WHEEL_W=33,35 OMP_NUM_THREADS=1 $PY train/branches/eval_speed6.py $ck $t > logs/speed6/eval/$t.log 2>&1
  echo "$(date '+%F %T') eval $t done" >> $L
done
echo "$(date '+%F %T') all done (std reduction waits for the user)" >> $L
