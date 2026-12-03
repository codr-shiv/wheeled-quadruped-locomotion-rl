#!/usr/bin/env bash
# Re-evaluation of final.pt with the in-policy heading hold (2026-12-03), max 14 sim workers at a time.
set -x
cd /home/team8914/interiit/xterra_final_submission
export OMP_NUM_THREADS=1
/home/team8914/miniconda3/envs/dhav/bin/python scripts/deploy_audit.py --policy final.pt --workers 14 --actuator-model xterra2026 --out logs/eval/hh/audit > logs/eval/hh/audit.log 2>&1
XT_ACT_LAW=xterra2026 /home/team8914/miniconda3/envs/dhav/bin/python train/eval/terrain_broad.py --models final.pt --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 14 --out logs/eval/hh/terrain288.json > logs/eval/hh/terrain.log 2>&1
echo DONE
