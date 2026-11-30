#!/bin/bash
# Weight screen for the vertical CG bound (stage S4Z, user 2026-11-30): offline run, NOT the pipeline lineage (run
# names start with "branch_"). Exactly the S4Z stage as run_pipeline would launch it (task E2E-S4Z, warm start S4
# model_1500 with curriculum + terrain carry, KL anchor 0.1 to S4 model_1500, cap = S1's 4.19, S4's carried ADR ranges,
# seed 42, 4096 envs), except the cg_height weights, which come from a per-run copy of configs/pipeline.yaml (no
# env-var override that could leak into other runs).
# usage: train/branches/launch_cgz.sh <run_name> <w_bound> <w_rate> [iters 300]
#   e.g. train/branches/launch_cgz.sh branch_cgz_B 10 1        (weights are magnitudes; the env applies the minus)
set -e
cd "$(dirname "$0")/../.."
R=$PWD
PY=/home/team8914/miniconda3/envs/dhav/bin/python
[ $# -ge 3 ] || { echo "usage: $0 <run_name> <w_bound> <w_rate> [iters]"; exit 2; }
RUN=$1; WB=$2; WR=$3; IT=${4:-300}
case "$RUN" in branch_*) ;; *) echo "run name must start with branch_"; exit 2;; esac
if ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_"$RUN" >/dev/null 2>&1 || pgrep -f -- "--run_name $RUN " >/dev/null; then
  echo "$(date +%T) $RUN already exists or is running; not starting it again"; exit 0
fi
S4=$R/logs/pipeline/S4/selected/model_1500.pt
D=$R/logs/branches/cgz/$RUN; mkdir -p "$D"
"$PY" - "$R/configs/pipeline.yaml" "$D/pipeline.yaml" "$WB" "$WR" <<'EOF'
import sys, yaml
P = yaml.safe_load(open(sys.argv[1]))
P["reward"]["cg_height"]["w_bound"] = -abs(float(sys.argv[3]))
P["reward"]["cg_height"]["w_rate"] = -abs(float(sys.argv[4]))
yaml.safe_dump(P, open(sys.argv[2], "w"), sort_keys=False)
print("cg_height:", P["reward"]["cg_height"])
EOF
CAP=$("$PY" -c "import json;print(json.load(open('$R/logs/pipeline/state.json'))['stages']['S1']['cap'])")
export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset XT_ENTROPY_COEF XT_STD_ANNEAL XT_ANCHOR_SCALE XT_STD_TIMING XT_ACT_PERTURB XT_E2E_PHASE XT_E2E_LAT_CEIL
export XT_E2E_CONFIG=$D/pipeline.yaml XT_CARRY_CURRICULUM=1 XT_ANCHOR_BETA=0.1 XT_ANCHOR_CKPT=$S4
export XT_E2E_CAP=$CAP XT_E2E_CARRIED=$R/logs/pipeline/S4/carried_ranges.json
echo "$(date +%T) $RUN: w_bound $WB w_rate $WR, $IT iterations, cap $CAP, warm $S4"
exec "$PY" scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4Z \
  --num_envs 4096 --device cuda:0 --max_iterations "$IT" --experiment_name mjlab/dhav1w/e2e --run_name "$RUN" \
  --logger tensorboard --headless --seed 42 --warm_start "$S4"
