#!/bin/bash
# S4F reward-group screen (FINE_TUNE_STAGE.md 4), SINGLE GPU (user 2026-12-01): one training at a time.
# E2E task S4F, warm start = S4V's selected checkpoint with curriculum carry and KL anchor (launch_screen.py = the
# orchestrator's stage_env); official leg curve with flipped braking (xterra2026) everywhere; exports with the
# pipeline's flags (wheel lock, no governor); vendored evaluator; evaluations one at a time (audit scene race),
# 8 sim workers, running on the CPU while the next candidate trains.
#   usage: train/branches/ft/run_ft_screen.sh <jobfile> [iters 501]
#   per candidate: train (GPU) -> ww_probe (GPU, alone) -> [background, after the previous evaluation]
#   eval_screen.sh (slopes 15-25, audit, broad 72, speed probe 5.0-6.5) + turning/hold battery (deploy_audit --slope-yaw)
#   The reference (S4V's winner) is evaluated first as ft_REF. Then: train/branches/ft/ft_score.py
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
EVAL() { CK=$1; TAG=$2; E=$L/eval/$TAG   # CPU only; one at a time
  bash train/branches/eval_screen.sh "$CK" $TAG 8 $CAP "$CMDS"
  OMP_NUM_THREADS=1 $PY scripts/deploy_audit.py --policy $E/export/final.pt --slope-yaw --workers 8 \
    --actuator-model xterra2026 --out $E/turn_hold > $E/turn_hold.log 2>&1
  echo "$(date +%T) $TAG evaluated"; }
if [ ! -f $L/eval/ft_REF/turn_hold/audit.json ]; then
  echo "$(date +%T) reference $REF"; mkdir -p $L/eval/ft_REF; WW "$REF" $L/eval/ft_REF/ww.json; EVAL "$REF" ft_REF
fi
EV=
while read -r TAG ARGS; do
  [ -z "$TAG" ] || [[ "$TAG" == \#* ]] && continue
  R=branch_ft_$TAG; CK=$(ls -d $D/*_$R 2>/dev/null | tail -1)/model_$LAST.pt
  if [ ! -f "$CK" ]; then
    mkdir -p $L/$R; echo "$(date +%T) train $TAG ($ARGS)"
    $PY train/branches/launch_screen.py --stage S4F --run $R --iters $IT ${ARGS:+--set $ARGS} < /dev/null > $L/$R/train.log 2>&1
    CK=$(ls -d $D/*_$R 2>/dev/null | tail -1)/model_$LAST.pt
    [ -f "$CK" ] || { echo "$(date +%T) $TAG: no model_$LAST.pt (see $L/$R/train.log)"; continue; }
  fi
  mkdir -p $L/eval/ft_$TAG
  [ -f $L/eval/ft_$TAG/ww.json ] || WW "$CK" $L/eval/ft_$TAG/ww.json < /dev/null   # GPU, before the next training
  [ -n "$EV" ] && wait $EV                                                          # one evaluation at a time
  [ -f $L/eval/ft_$TAG/turn_hold/audit.json ] || { EVAL "$CK" ft_$TAG < /dev/null & EV=$!; }
done < <(grep -v '^\s*$' "$JOBS")
wait
echo "$(date +%T) screen done -> $PY train/branches/ft/ft_score.py"
