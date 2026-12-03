#!/bin/bash
# CPU queue (one evaluation at a time, --workers 4): after the A chain (pid file-free wait on the running
# eval_wheel34_branch.sh for branch_wheel34A), evaluate A75, B2, B1 (m300 / m400 / m499; waits for checkpoints).
cd "$(dirname "$0")/../.."
while pgrep -f "^bash train/branches/eval_wheel34_branch.sh branch_wheel34A wheel34A 7.0" >/dev/null; do sleep 60; done
bash train/branches/eval_wheel34_branch.sh branch_wheel34A75 wheel34A75 7.5 300 400 499
bash train/branches/eval_wheel34_branch.sh branch_wheel34B2 wheel34B2 7.5 300 400 499
bash train/branches/eval_wheel34_branch.sh branch_wheel34B1 wheel34B1 7.5 300 400 499
