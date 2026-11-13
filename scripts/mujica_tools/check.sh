#!/usr/bin/env bash
# usage: check.sh <model.pt> <tag>
set -e
cd /home/het/Documents/xTerra/xterra_high_speed_challenge
SP=${SP:-$PWD/logs/mujica_history/scratch}; mkdir -p $SP
PY=/home/het/Downloads/dhav-baselines-task/.venv/bin/python
$PY scripts/export_final.py "$1" --out $SP/$2_export/final.pt 2>&1 | grep "twist"
MUJOCO_GL=egl $PY scripts/eval_policy_dhav1w.py --policy $SP/$2_export/final.pt --terrain flat --axes forward \
  --vx 0.0 1.0 2.0 3.0 3.5 4.0 4.5 5.0 5.5 6.0 6.5 7.0 --duration 10 --transient 3.0 --out $SP/$2_eval > $SP/$2_eval.log 2>&1
python3 -c "
import csv
for r in csv.DictReader(open('$SP/$2_eval/runs.csv')):
    print('cmd vx %4s | vx %5.2f  vy %+.3f  wz %+.3f | wheel peak %4.1f rad/s | fell %s' % (r['cmd_vx'], float(r['vx_mean']), float(r['vy_mean']), float(r['yaw_mean']), float(r['wheel_speed_peak']), r['fell']))
"
PYTHONPATH=$PWD $PY scripts/mujica_tools/yawtest.py "$1" 2>&1 | grep -a "cmd vx"
MUJOCO_GL=egl $PY scripts/eval_policy_dhav1w.py --policy $SP/$2_export/final.pt --terrain flat --axes forward \
  --vx 1.0 2.0 3.0 5.0 6.0 7.0 --duration 10 --transient 3.0 --payload-kg 10 --payload-com-z 0.10 --out $SP/$2_pay10 > /dev/null 2>&1
echo "--- +10 kg payload"
python3 -c "
import csv
for r in csv.DictReader(open('$SP/$2_pay10/runs.csv')):
    print('cmd vx %4s | vx %5.2f  vy %+.3f  wz %+.3f | fell %s' % (r['cmd_vx'], float(r['vx_mean']), float(r['vy_mean']), float(r['yaw_mean']), r['fell']))
"
