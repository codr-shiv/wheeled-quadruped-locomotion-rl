#!/bin/bash
# Wheel top-speed change, retrain with option A (user 2026-12-03 17:10; wheel34 m100-m600 stroked in place on command
# steps above the 2.924 m/s stroke gate because their anchor stopped at 2.8 m/s):
# 1. train X2 -> wheel34b (configs/branches/speed6_wheel34b.yaml = speed6_wheel34.yaml + 20 % ACS-exempt instant
#    command steps), KL anchor 0.3 to X2 at EVERY command (cmd_max empty, as X2 itself was trained), 601 iterations;
# 2. evaluate model_600 / 500 / 400 / 300 on 33-35 rad/s wheels (XT_WHEEL_W=33,35) with eval_speed6.py (now incl. the
#    command-step probe), one at a time, after any other evaluation. The std reduction is NOT started here.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
X2=logs/speed6/13_x2_anchor399/selected/model_399.pt
L=logs/speed6/wheel34b.log
echo "$(date '+%F %T') train start" >> $L
bash train/branches/launch_speedlane.sh branch_wheel34b configs/branches/speed6_wheel34b.yaml $X2 0.3 "" 601 7.0 $X2 > logs/speed6/branch_wheel34b.train.log 2>&1
echo "$(date '+%F %T') train end" >> $L
RUN=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_wheel34b | tail -1)
for n in 600 500 400 300; do
  ck=$RUN/model_$n.pt; t=wheel34b_m$n
  [ -f "$ck" ] || { echo "$(date '+%F %T') $t: no $ck" >> $L; continue; }
  [ -f logs/speed6/eval/$t/summary.json ] && continue
  while ps aux | grep -E "[e]val_speed6.py|[t]errain_broad.py|[d]eploy_audit.py" >/dev/null; do sleep 60; done
  echo "$(date '+%F %T') eval $t" >> $L
  XT_WHEEL_W=33,35 OMP_NUM_THREADS=1 $PY train/branches/eval_speed6.py $ck $t > logs/speed6/eval/$t.log 2>&1
  echo "$(date '+%F %T') eval $t done" >> $L
done
echo "$(date '+%F %T') all done (std reduction waits for the user)" >> $L
