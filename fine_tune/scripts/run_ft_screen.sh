#!/bin/bash
# S4F reward-group screen (FINE_TUNE_STAGE.md 4). Replaces the old B 500 kit (rs_queue / rs_gate): E2E task S4F,
# warm start = S4V's selected checkpoint with curriculum carry (launch_screen.py = the orchestrator's stage_env), the
# official leg curve with flipped braking (xterra2026) everywhere, exports with the pipeline's flags (wheel lock, no
# governor), the vendored evaluator, <= 2 trainings on the GPU and <= 8 sim workers for evaluation.
#   usage: train/branches/ft/run_ft_screen.sh <jobfile> [iters 501]
#   jobs run 2 at a time; each: train -> eval_screen.sh (slopes 15-25, audit, broad 72, speed probe 5.0-6.5) + ww_probe.
#   The reference (S4V's winner) is evaluated once as tag ft_REF. Then: train/branches/ft/ft_score.py
cd "$(dirname "$0")/../../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens; D=logs/him_rsl_rl/mjlab/e2e/dhav1w
JOBS=$1; IT=${2:-501}; LAST=$((IT - 1)); CMDS="5.0 5.5 6.0 6.5"
CAP=$($PY -c "import sys;sys.path.insert(0,'train');import run_pipeline as rp;print(rp.load_cfg()['speed']['cap'])")
REF=$($PY -c "import sys;sys.path.insert(0,'train');import run_pipeline as rp;print(rp.selected_ckpt(rp.load_state(),'S4V') or '')")
[ -n "$REF" ] || { echo "S4V has no selected checkpoint yet"; exit 1; }
WW() { CK=$1; OUT=$2; ( eval "$($PY - <<PYEOF
import sys, shlex; sys.path.insert(0, "train"); import run_pipeline as rp
e = rp.stage_env(rp.load_cfg(), rp.load_state(), "S4F")
print(" ".join(f"export {k}={shlex.quote(v)};" for k, v in e.items() if k.startswith("XT_")))
PYEOF
)"; OMP_NUM_THREADS=1 $PY train/eval/ww_probe.py --task xTerra-Mjlab-Velocity-Dhav1w-E2E-S4F --ckpt "$CK" --out "$OUT" > "$OUT.log" 2>&1 ); }
EVAL() { CK=$1; TAG=$2; W=${3:-4}; mkdir -p $L/eval/$TAG; WW "$CK" $L/eval/$TAG/ww.json; bash train/branches/eval_screen.sh "$CK" $TAG $W $CAP "$CMDS"; }
[ -f $L/eval/ft_REF/speedprobe.json ] || { echo "$(date +%T) reference $REF"; EVAL "$REF" ft_REF 8; }
mapfile -t LINES < <(grep -v '^\s*#' "$JOBS" | grep -v '^\s*$')
for ((i = 0; i < ${#LINES[@]}; i += 2)); do
  PAIR=(); TP=()
  for j in $i $((i + 1)); do [ $j -lt ${#LINES[@]} ] || continue
    read -r TAG ARGS <<< "${LINES[$j]}"; R=branch_ft_$TAG; PAIR+=("$TAG")
    [ -f "$(ls -d $D/*_$R 2>/dev/null | tail -1)/model_$LAST.pt" ] && continue
    mkdir -p $L/$R
    $PY train/branches/launch_screen.py --stage S4F --run $R --iters $IT ${ARGS:+--set $ARGS} > $L/$R/train.log 2>&1 &
    TP+=($!); sleep 60
  done
  for p in "${TP[@]}"; do wait $p; done; echo "$(date +%T) trained ${PAIR[*]}"   # trainings only, not the evals
  # evaluations run ONE AT A TIME (deploy_audit's scene-file race), in the background while the next pair trains
  # (CPU vs GPU); the previous pair's evaluations must have finished first
  [ -n "${EV:-}" ] && wait $EV
  ( for TAG in "${PAIR[@]}"; do CK=$(ls -d $D/*_branch_ft_$TAG 2>/dev/null | tail -1)/model_$LAST.pt
      [ -f "$CK" ] && [ ! -f $L/eval/ft_$TAG/speedprobe.json ] && EVAL "$CK" ft_$TAG 8
    done ) &
  EV=$!
done
wait
echo "$(date +%T) screen done -> $PY train/branches/ft/ft_score.py"
