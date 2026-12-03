#!/bin/bash
# wheel34 plan B2 (WHEEL34_IMPROVEMENT_PLAN.md 3.B) at cap 7.5: plan A + thigh-led rear sweep terms; from wheel34 m400,
# 500 it in configs/branches/speed6_wheel34A.yaml (wheels held at U(32.5, 35.5) rad/s, 25 % ACS-exempt instant command
# steps, progress reward / 7.0), KL anchor 0.2 to m400 at every command, seed 42, 4096 envs. ~20 min.
set -e
cd "$(dirname "$0")/../.."
W=logs/speed6/14_wheel34/selected/model_400.pt
bash train/branches/launch_speedlane.sh branch_wheel34B2 configs/branches/speed6_wheel34B2.yaml $W 0.2 "" 500 7.5 $W
