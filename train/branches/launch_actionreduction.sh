#!/bin/bash
# Action-std reduction METHOD TEST on s75_300 (user 2026-12-05: test which method works; not on the curriculum).
# Ported from branch `actionreduction` (ed481b2): start = THIS repo's s75 (curriculum step 17), team PC.
# On-policy distillation of s75_300 into a std-0.25 student with conv2 (AnchoredPPO, XT_ANCHOR_SCALE=current,
# XT_ACT_PERTURB=1.0, XT_STD_ANNEAL=0.25,1000, 1200 it, entropy 0) in s75's own env. Arms differ only in beta.
# usage: train/branches/launch_actionreduction.sh <b3|b03> [--dry]
#   b3  : beta 3.0 (distillation-dominant, priority)   b03 : beta 0.3 (the measured conv2 recipe)
#   --dry: freeze the start model, print the launch line, start nothing. submission/ is never touched.
set -e
cd "$(dirname "$0")/../.."
R=$PWD
ARM=$1; DRY=$2
case "$ARM" in b3) BETA=3.0 ;; b03) BETA=0.3 ;; *) sed -n 2,7p "$0"; exit 2 ;; esac

SRC_RUN=logs/speed6/17_S75/selected   # curriculum step 17 (s75_300), committed
SRC=$SRC_RUN/model_300.pt
SHA_EXPECT=02f40d16d3cc564e8fdccd54ec0dd5d3ec5d514768eb94240a00205d32dda133
D=discarded_logs/actionreduction_on_s75_20261205
START=$D/start/s75_300.pt
CFG=configs/branches/SW2.yaml
TASK=xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V
CAP=7.5
CAR=logs/pipeline/S4V/carried_ranges.json
RUN=ar_${ARM}_s75
LOG=$D/$RUN.train.log

mkdir -p "$D/start"
# 1. freeze the start model once (copy of step 17's s75_300), verified on every launch
if [ ! -f "$START" ]; then
  [ "$(sha256sum "$SRC" | cut -d' ' -f1)" = "$SHA_EXPECT" ] || { echo "source $SRC does not match $SHA_EXPECT"; exit 2; }
  cp "$SRC" "$START"
  sha256sum "$START" | cut -d' ' -f1 > "$START.sha256"
  echo "$(date +%T) froze start model $START"
fi
[ "$(sha256sum "$START" | cut -d' ' -f1)" = "$(cat "$START.sha256")" ] || { echo "start model hash mismatch"; exit 2; }
[ "$(cat "$START.sha256")" = "$SHA_EXPECT" ] || { echo "start model is not s75_300"; exit 2; }
# export_deploy.py needs <ckpt dir>/params/deploy.yaml: take the s75 run's own params/
if [ ! -f "$D/start/params/deploy.yaml" ]; then
  mkdir -p "$D/start/params"
  if [ -f "$SRC_RUN/params/deploy.yaml" ]; then cp "$SRC_RUN"/params/* "$D/start/params/"
  else cp submission/deploy.yaml "$D/start/params/deploy.yaml"; fi
fi

export XT_PYTHON=${XT_PYTHON:-/home/team8914/miniconda3/envs/dhav/bin/python}
export PYTHONPATH=$R${PYTHONPATH:+:$PYTHONPATH}
unset XT_ANCHOR_CMD_MAX XT_WHEEL_ERA   # anchor at every command; 35 rad/s wheels (w35, s75's own plant)
STD=$("$XT_PYTHON" -c "import torch; s=torch.load('$START',map_location='cpu',weights_only=False)['actor_state_dict']; k=[k for k in s if 'std' in k][0]; print(f'{s[k].mean().item():.4f}')")
echo "$(date +%T) arm $ARM beta $BETA start $START (sha $(cut -c1-12 "$START.sha256")…, std $STD) run $RUN log $LOG"
CMD=(bash train/branches/launch_conv2.sh "$RUN" "$START" "$CFG" "$TASK" "$CAP" "$CAR" 1000 1200 "$BETA" 1.0)
if [ "$DRY" = "--dry" ]; then echo "[dry] ${CMD[*]} > $LOG"; exit 0; fi
nohup "${CMD[@]}" > "$LOG" 2>&1 &
echo "$(date +%T) started pid $! -> $LOG"
