#!/bin/bash
# GPU queue (one training at a time): wait for A75's training to end, then plan B2, then B1 (each 500 it, ~20-30 min);
# then evaluate B2 and B1 (m300 / m400 / m499) after the A / A75 evaluation chain ends. Log: logs/speed6/queue_B.log
cd "$(dirname "$0")/../.."
while pgrep -f -- "--run_name branch_wheel34A75 " >/dev/null; do sleep 30; done
bash train/branches/run_wheel34B2.sh > logs/speed6/branch_wheel34B2.train.log 2>&1
bash train/branches/run_wheel34B1.sh > logs/speed6/branch_wheel34B1.train.log 2>&1
