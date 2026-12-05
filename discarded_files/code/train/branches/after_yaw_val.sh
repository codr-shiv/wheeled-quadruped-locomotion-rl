#!/bin/bash
# Waits for xt-yaw-val, then picks the yaw variant and launches the S4T re-run (pick_yaw_and_launch.py).
cd "$(dirname "$0")/../.."
while [ "$(systemctl --user is-active xt-yaw-val)" = "active" ]; do sleep 60; done
/home/team8914/miniconda3/envs/dhav/bin/python train/branches/pick_yaw_and_launch.py
