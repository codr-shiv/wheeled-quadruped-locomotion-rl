#!/usr/bin/env bash
# Quick xTerra-style check of the e2e pipeline's current checkpoint: organisers' evaluator, flat forward / lateral /
# yaw sweeps inside the declared ranges, official XTerra leg curve. Prints falls, reached speed and CoT. CPU only.
#   cd /scratch/data/interiit_ps1/ws_eval && sbatch -p test -c 1 --mem-per-cpu=3G -t 1:00:00 -J xt_eval \
#        -o logs/xt_eval_%j.log jobs/xt_quick_eval.sh            (CKPT=<path> to choose the checkpoint)
set -uo pipefail
source /iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh
conda activate dhav_cu124
export LD_LIBRARY_PATH="/iitjhome/interiit_ps1/miniconda3/lib:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=1
unset MUJOCO_GL PYOPENGL_PLATFORM          # CPU nodes have no EGL; nothing here renders
WS=/scratch/data/interiit_ps1/ws_eval
SRC=/scratch/data/interiit_ps1/ws_xthpc/xterra_high_speed_challenge
OUT=$WS/xt_eval/$(date +%m%d_%H%M)
rsync -a --exclude logs/ --exclude .git/ --exclude __pycache__/ "$SRC/" "$WS/repo_quick/"
cd "$WS/repo_quick" && export PYTHONPATH=$PWD
CK=${CKPT:-$(ls -t "$SRC"/logs/pipeline/S*/selected/*.pt 2>/dev/null | head -1)}
[[ -z "$CK" ]] && CK=$(ls -t "$SRC"/logs/him_rsl_rl/mjlab/e2e/dhav1w/*/model_*.pt | head -1)
echo "checkpoint: $CK"
# The export needs params/deploy.yaml next to the checkpoint: selected/ holds only the .pt file. Use, in order:
#   1. the pipeline's own governed export from its gate at that iteration (logs/pipeline/<S>/gates/<N>/export)
#   2. the same model_N.pt inside its training run folder (which has params/), exported here
IT=$(basename "$CK" .pt | sed 's/model_//'); ST=$(echo "$CK" | grep -oE "pipeline/S[0-9]" | cut -d/ -f2)
GX="$SRC/logs/pipeline/$ST/gates/$IT/export"
mkdir -p "$OUT"
if [[ -n "$ST" && -f "$GX/final.pt" ]]; then
  echo "using the pipeline's own export: $GX"; cp -r "$GX" "$OUT/export"
else
  [[ -d "$(dirname "$CK")/params" ]] || CK=$(ls -t "$SRC"/logs/him_rsl_rl/mjlab/e2e/dhav1w/*_e2e_${ST:-S*}/model_${IT}.pt 2>/dev/null | head -1)
  echo "exporting $CK"
  python scripts/export_deploy.py "$CK" --out "$OUT/export" --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 2>&1 | grep -E "forward clamp|Error"
fi
[[ -f "$OUT/export/final.pt" ]] || { echo "NO EXPORT: stopping"; exit 1; }
grep -A3 "^command_clamp:" "$OUT/export/deploy.yaml" 2>/dev/null | head -4
python scripts/eval_policy_dhav1w.py --policy "$OUT/export/final.pt" --terrain flat --axes forward lateral yaw \
  --vx -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 --vy -1.0 -0.5 0.0 0.5 1.0 \
  --wz -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 --duration 8 --transient 2.5 --actuator-model xterra2026 \
  --out "$OUT/flat" > "$OUT/eval.log" 2>&1
grep "runs done" "$OUT/eval.log" || tail -5 "$OUT/eval.log"
python - "$OUT/flat/runs.csv" <<'PY'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
fell = [x for x in r if x["fell"] == "True"]
print(f"\nFALLS {len(fell)}/{len(r)}", [(x["axis"], x["cmd_vx"], x["cmd_vy"], x["cmd_wz"]) for x in fell])
print("forward command -> reached speed, CoT")
for x in r:
    if x["axis"] == "forward":
        print(f"  {float(x['cmd_vx']):5.1f} -> {float(x['vx_mean']):5.2f} m/s   CoT {x['cot'][:5]}")
for ax in ("lateral", "yaw"):
    e = [float(x["vy_err_rms" if ax == "lateral" else "yaw_err_rms"]) for x in r if x["axis"] == ax]
    if e: print(f"{ax} tracking error RMS (mean) {sum(e) / len(e):.3f}")
PY
echo "results: $OUT"
