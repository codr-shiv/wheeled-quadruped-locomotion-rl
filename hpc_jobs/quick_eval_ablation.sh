#!/usr/bin/env bash
# Quick xTerra-style check of an ablation run's newest checkpoint (same test as the IITJ xt_quick_eval.sh):
# organisers' evaluator, flat forward / lateral / yaw sweeps inside the declared ranges, official XTerra leg
# curve. Prints falls, reached speed, CoT, tracking. CPU only, low priority: never touches the training GPU.
#
#   bash quick_eval_ablation.sh <repo dir> <run prefix>      e.g.  ~/xt_abl/xterra_high_speed_challenge_nohist nohist
#   CKPT=<path to model_N.pt> bash quick_eval_ablation.sh ...   to choose the checkpoint
set -uo pipefail
REPO=$(cd "$1" && pwd); PFX=$2
cd "$REPO"
export PYTHONPATH=$REPO OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= GIT_PYTHON_REFRESH=quiet NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1
unset MUJOCO_GL PYOPENGL_PLATFORM
CK=${CKPT:-$(find -L logs/him_rsl_rl -path "*_${PFX}_S*" -name "model_*.pt" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)}
[[ -f "$CK" ]] || { echo "no checkpoint found for prefix $PFX under $REPO/logs"; exit 1; }
RUN=$(basename "$(dirname "$CK")"); IT=$(basename "$CK" .pt)
OUT=logs/quick_eval/${RUN}_${IT}
mkdir -p "$OUT"
echo "checkpoint: $CK"
nice -n 10 python scripts/export_deploy.py "$CK" --out "$OUT/export" --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 \
  > "$OUT/export.log" 2>&1 || { echo "EXPORT FAILED:"; tail -15 "$OUT/export.log"; exit 1; }
grep -h "forward clamp" "$OUT/export.log"
grep -h "history_size\|num_one_step_obs" "$OUT/export/deploy.yaml" | head -2
nice -n 10 python scripts/eval_policy_dhav1w.py --policy "$OUT/export/final.pt" --terrain flat --axes forward lateral yaw \
  --vx -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 --vy -1.0 -0.5 0.0 0.5 1.0 \
  --wz -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 --duration 8 --transient 2.5 --actuator-model xterra2026 \
  --out "$OUT/flat" > "$OUT/eval.log" 2>&1
grep -h "runs done" "$OUT/eval.log" || { echo "EVAL FAILED:"; tail -15 "$OUT/eval.log"; exit 1; }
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
echo "results: $REPO/$OUT"
