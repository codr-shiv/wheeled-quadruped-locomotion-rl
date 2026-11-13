#!/usr/bin/env bash
# Train the TwoFold-Gait task as a resumable sequence of stages, with the checks running alongside.
#
#   RUN=gait_v1 STAGES="A:1000" scripts/train_gait.sh                 # stage A only
#   RUN=gait_v1 STAGES="A:1000 B:5000 C:8000 D:11000" scripts/train_gait.sh
#
# Each stage trains the SAME run up to an absolute iteration (the curriculum moves through the
# stages by itself: caps widen and rho rises with the forward cap; gait_v2 has no speed lock). Before every
# stage, and after a crash, power cut or reboot, the script resumes from the newest checkpoint of
# the run with --resume (curriculum state kept in _xt_speed*). Progress is in
# analysis/checks/$RUN/train.status (START / DONE lines); a DONE stage is skipped on a rerun, so
# rerunning the same command continues where it stopped.
#
# Environment: RUN (required), STAGES (required), NUM_ENVS (4096), SEED (1), PY (python on PATH),
#   XT_ACTOR_HISTORY_LEN (actor frames, default 6; a resume must use the checkpoint's own length),
# CHECKS=0 to train without the watcher, MAX_RETRIES (3) per stage.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"
RUN="${RUN:?set RUN}"
STAGES="${STAGES:?set STAGES, e.g. A:1000}"
TASK="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
export XTERRA_LOG_BUCKET=gait
EXP="mjlab/dhav1w/gait"
LOGROOT="logs/him_rsl_rl/$EXP"
CHK="analysis/checks/$RUN"
STATUS="$CHK/train.status"
mkdir -p "$LOGROOT" "$CHK"
touch "$STATUS"
export XT_CAP_CEILING_FILE="$PWD/$CHK/cap_ceiling"  # written by the checks, read by the speed curriculum
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

latest_ckpt() {  # prints "<run dir> <iteration>" of the newest checkpoint of this run, or nothing
  local best_n=-1 best_d=""
  for d in "$LOGROOT"/*_"$RUN"; do
    [ -d "$d" ] || continue
    for f in "$d"/model_*.pt; do
      [ -f "$f" ] || continue
      n=$(basename "$f" .pt); n=${n#model_}
      [ "$n" -gt "$best_n" ] && { best_n=$n; best_d=$d; }
    done
  done
  [ "$best_n" -ge 0 ] && echo "$best_d $best_n"
}

WATCH_PID=""
if [ "${CHECKS:-1}" = 1 ]; then
  XT_RUN="$RUN" XT_EXP="$EXP" XT_WATCH_PID=$$ PY="$PY" nohup scripts/overnight_watch.sh >> "$CHK/watch.log" 2>&1 &
  WATCH_PID=$!
  echo "[gait] checks watcher pid $WATCH_PID -> $CHK/watch.log, $CHK/report.md"
fi

for spec in $STAGES; do
  stage=${spec%%:*}; target=${spec##*:}
  if grep -qx "DONE $stage $target" "$STATUS"; then echo "[gait] stage $stage (to $target) already done"; continue; fi
  tries=0
  while :; do
    read -r rdir n <<< "$(latest_ckpt)"
    n=${n:--1}
    if [ "$n" -ge "$target" ]; then break; fi
    tries=$((tries + 1))
    [ "$tries" -le "${MAX_RETRIES:-3}" ] || { echo "[gait] stage $stage failed $((tries - 1)) times; stopping"; exit 1; }
    ARGS=(scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --seed "$SEED" --run_name "$RUN"
          --logger tensorboard --headless --device cuda:0)
    if [ "$n" -lt 0 ]; then
      ARGS+=(--max_iterations $((target + 1)))  # iterations 0..target, so model_<target>.pt is written
      from="scratch"
    else
      # rsl_rl adds max_iterations to the resumed count; +1 so model_<target>.pt is written.
      ARGS+=(--resume true --load_run "$(basename "$rdir")" --checkpoint "model_$n.pt" --max_iterations $((target - n + 1)))
      from="$(basename "$rdir")/model_$n.pt"
    fi
    LOG="$LOGROOT/$RUN.stdout.log"
    [ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d_%H%M%S)"
    echo "START $stage $target from $from $(date +%F_%T) history ${XT_ACTOR_HISTORY_LEN:-6}" >> "$STATUS"
    echo "[gait] stage $stage: $from -> $target  (log $LOG)"
    "$PY" "${ARGS[@]}" > "$LOG" 2>&1
    echo "EXIT $stage code $? $(date +%F_%T)" >> "$STATUS"
  done
  echo "DONE $stage $target $(date +%F_%T)" >> "$STATUS"
done
echo "[gait] all stages done; the watcher finishes the last checks and exits"
