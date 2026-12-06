#!/bin/bash
# Convergence (method A, docs/convergence/ACTION_STD_CONVERGENCE.md section 9) of FT2b_399, started as soon as the FT2
# gate ends (user 2026-12-06 ~15:05: "as soon as the eval finishes start the convergence training too").
cd "$(dirname "$0")/../../.."
until grep -q "FT2 queue done" logs/finetune/FT2/queue3.log 2>/dev/null; do sleep 30; done
unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA
CK=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_FT2b | tail -1)/model_399.pt
echo "$(date +%T) convergence CFT2b (method A, beta 3.0) on $CK"
exec bash train/branches/launch_conv2.sh CFT2b "$CK" configs/branches/FT2b.yaml xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT 7 \
  logs/pipeline/S4V/carried_ranges.json 1000 1200 3.0 1.0
