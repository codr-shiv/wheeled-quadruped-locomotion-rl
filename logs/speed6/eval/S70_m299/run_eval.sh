#!/bin/bash
# hi7_299 evaluation on the 35 rad/s wheels (vendored Terrain.py patched 2026-12-04); reproducible: bash this file
cd "$(dirname "$0")/../../../.."
O=logs/speed6/eval/S70_m299; P=$O/export/final.pt; U=$O/export/final_unclamped.pt
PY=${PY:-/home/team8914/miniconda3/envs/dhav/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XT_ACT_LAW=xterra2026
XT_RAMPS= $PY train/eval/terrain_broad.py --models $P --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 8 --out $O/terrain288.json > $O/terrain288.log 2>&1
XT_RAMPS=10,15,20,25 $PY train/eval/terrain_broad.py --models $P --scen cruise55 stopgo steer4 --seeds 96 --seed0 200 --workers 8 --out $O/terrain288_ramps.json > $O/terrain288_ramps.log 2>&1
XT_EVAL_WHEEL_WMAX=34.0 XT_EVAL_WHEEL_MODE=damping $PY train/eval/speed_probe.py $U --cmds 5.0 5.5 6.0 6.5 7.0 --payloads 0 10 --workers 4 --actuator-model xterra2026 --out $O/speedprobe_34.json > $O/speedprobe_34.log 2>&1
XT_EVAL_WHEEL_WMAX=34.0 $PY train/eval/torque_rms_probe.py hi7=$U --cmds 5.5 6.0 6.5 7.0 --secs 24 --workers 4 --actuator-model xterra2026 --out $O/torque_rms.json > $O/torque_rms.log 2>&1
echo done > $O/DONE
