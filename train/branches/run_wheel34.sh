#!/bin/bash
# Wheel top speed 33-35 rad/s (xTerra hardware notice 2026-12-03): fine-tune X2 model_399 for 500 iterations in X2's
# own env (speed6_stage5) + speed6.wheel_limit (configs/branches/speed6_wheel34.yaml): band 40 -> [32.5, 35.5] rad/s
# over 300 it, held 200 it; half damping / half lower motor v_nl; every 3.44 m/s gate -> 2.924. KL anchor 0.2 to X2 at
# EVERY command (cmd_max ""), warm start = X2, seed 42, 4096 envs. ~45 min on one GPU. Then evaluate m300 / m400 / m499
# with train/branches/eval_wheel34.py (sequential, --workers 4).
set -e
cd "$(dirname "$0")/../.."
X2=logs/speed6/13_x2_anchor399/selected/model_399.pt
bash train/branches/launch_speedlane.sh branch_wheel34 configs/branches/speed6_wheel34.yaml $X2 0.2 "" 500 7.0 $X2
