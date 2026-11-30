#!/bin/bash
# Plan B branch, then its control, one after the other on the GPU (SPEED_PUSH_PLAN.md).
set -e
cd "$(dirname "$0")/../.."
mkdir -p logs/branches
train/branches/launch_s6_branch.sh configs/branches/s6_knee_headroom.yaml branch_s6_kneeB > logs/branches/branch_s6_kneeB.log 2>&1
train/branches/launch_s6_branch.sh configs/branches/s6_control.yaml branch_s6_control > logs/branches/branch_s6_control.log 2>&1
echo "$(date +%T) both branches done"
