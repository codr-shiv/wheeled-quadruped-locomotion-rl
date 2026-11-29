#!/usr/bin/env bash
# Train, then gate, each reward-search candidate in turn on ONE GPU (docs/FINE_TUNING_RUNBOOK.md, section 6).
# Training runs alone; its gate runs after it, never alongside.
# usage: scripts/rs/rs_queue.sh JOBFILE
#   JOBFILE lines: CAND SCALES_JSON SEED      (blank lines and lines starting with # are skipped)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-501}"     # iterations 0..500 -> model_500.pt (section 4.4 confirms this on your machine)
LAST="${LAST:-500}"
SEEDS="${SEEDS:-12}"
ROOT=logs/him_rsl_rl/mjlab/deploy/dhav1w
# run B's PPO and reward settings: none of the run C / G overrides may leak in
unset XT_WARM_STD_SCALE XT_ENTROPY_COEF XT_RIDE_WEIGHT XT_GOV XT_SMOOTH_RATE_W XT_SMOOTH_ACC_W XT_LEG_POWER_W \
      XT_HEAVE_W XTERRA_LOG_BUCKET XT_REWARD_SCALES
mkdir -p outputs/rs analysis/rs
QLOG=outputs/rs/queue.log
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }

mapfile -t JOBS < "$1"     # read the whole list first: the trainer must not eat the job file from stdin
for line in "${JOBS[@]}"; do
  read -r CAND SCALES SEED _ <<< "$line"
  [[ -z "${CAND:-}" || "$CAND" == \#* ]] && continue
  OUTC="analysis/rs/$CAND"
  if [[ -f "$OUTC/$LAST/terrain_dc.json" ]]; then log "$CAND: already gated, skipped"; continue; fi
  [[ -f "$SCALES" && -n "${SEED:-}" ]] || { log "$CAND: bad job line '$line'"; continue; }
  mkdir -p "$OUTC"
  cp "$SCALES" "$OUTC/scales.json"
  D=$(ls -td "$ROOT"/*_rs_"$CAND" 2>/dev/null | head -n 1)
  if [[ -z "$D" || ! -f "$D/model_$LAST.pt" ]]; then
    for attempt in 1 2; do
      while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; do
        log "$CAND: GPU busy with another job, waiting 5 min"; sleep 300
      done
      TLOG="outputs/rs/train_${CAND}_a$attempt.log"
      log "$CAND: train attempt $attempt, scales $SCALES = $(tr -d '\n' < "$SCALES"), seed $SEED, $NUM_ENVS envs"
      XT_REWARD_SCALES="$REPO/$SCALES" TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride NUM_ENVS="$NUM_ENVS" \
        MAX_ITER="$MAX_ITER" EXPERIMENT=mjlab/dhav1w/deploy RUN_NAME="rs_$CAND" DEVICE=cuda:0 FOREGROUND=1 PY="$PY" \
        scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt --seed "$SEED" < /dev/null > "$TLOG" 2>&1
      if ! grep -q "^\[XT_REWARD_SCALES\] " "$TLOG"; then
        log "STOP: $TLOG has no [XT_REWARD_SCALES] line. The reward hook is missing; nothing else is trained."
        exit 4
      fi
      if ! grep -q "warm start: actor + critic transferred" "$TLOG"; then
        log "STOP: $TLOG shows no warm start from submission/final_weights.pt"
        exit 4
      fi
      D=$(ls -td "$ROOT"/*_rs_"$CAND" 2>/dev/null | head -n 1)
      [[ -n "$D" && -f "$D/model_$LAST.pt" ]] && break
      log "$CAND: training ended without model_$LAST.pt (see $TLOG)"
    done
    [[ -n "$D" && -f "$D/model_$LAST.pt" ]] || { log "$CAND: FAILED twice, skipped"; continue; }
  fi
  echo "$D" > "$OUTC/run_dir.txt"
  log "$CAND: gate model_$LAST ($D)"
  if scripts/rs/rs_gate.sh "$D/model_$LAST.pt" "$OUTC/$LAST" "$SEEDS" dc > "$OUTC/gate_$LAST.log" 2>&1; then
    log "$CAND: gated ($(grep -o 'done in [0-9]* min' "$OUTC/gate_$LAST.log"))"
  else
    log "$CAND: gate FAILED, see $OUTC/gate_$LAST.log"
  fi
done
log "queue $1 finished"
