#!/usr/bin/env bash
# Train the CG policy (CG_IMPLEMENTATION_PLAN.md).
#
#   Branch privileged_predictor default: MODE=scratch = the CG task trained from scratch (task
#   ...-TwoFold-CG-Scratch: FreshStartCfg + CgCfg), 20,000 iterations in total.
#
#   ON A NEW PC, JUST RUN:   ./train_model.sh
#     It continues the run from the checkpoint committed in models/cg_scratch/ (weights, all optimizers,
#     curriculum and training stage; currently iteration 2,600) up to iteration TARGET (default 20,000).
#     Later runs of ./train_model.sh on that PC continue its own newest local checkpoint instead.
#   FRESH=1 ./train_model.sh             # really start again from iteration 0
#   MODE=finetune ./train_model.sh       # the other recipe: continue 11,400 (models/final_weights.pt), staged
#   MODE=v2 ./train_model.sh             # CG v2 (CG_V2_PLAN.md) from iteration 0, TARGET 35,000; resumes itself after
#
#   To hand the run to another PC: copy the newest model_N.pt (+ its run params/) into models/cg_scratch/,
#   commit, push; on the other PC pull and ./train_model.sh.
#
#   ./train_model.sh                     # 10,000 iterations, 4096 envs, background, TensorBoard on :6006
#   ITERS=10000 NUM_ENVS=4096 ./train_model.sh
#   FOREGROUND=1 ./train_model.sh        # attached (Ctrl-C stops it)
#   RESUME=1 ./train_model.sh            # continue the newest CG run from its last checkpoint
#   SMOKE=1 ./train_model.sh             # 2-minute check: tiny stages, 256 envs, 12 iterations
#
# One process runs the whole staged curriculum (rl/cg_model.py: CgPPO):
#   stage 0  CG-predictor warm-up: policy + critic frozen, P2 learns until its accuracy gates hold
#            for 50 iterations (300..1500 iterations)
#   stage 1  critic warm-up, 150 iterations: new CG rewards on, policy frozen
#   stage 2  fine-tune: everything trains; speed cap rises toward 10 m/s through the TwoFold gates,
#            turning stages, full robustness (payload, COM, pushes, friction, terrain); the CG band is
#            re-measured every BAND_EVERY iterations and updated (scripts/cg_band_watch.py)
#
# Environment: PY=<python> (default: the conda env "dhav", else python3), DEVICE=cuda:0,
# TB=0 to skip TensorBoard, BAND=0 to skip the live band updates, GOAL=0 to skip the MuJoCo goal checks, FORCE=1 to start even if another
# python job is on the GPU (default: refuse).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# ---------------------------------------------------------------- python
if [[ -z "${PY:-}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CENV="$(conda env list 2>/dev/null | awk '$1=="dhav"{print $NF}')"
    [[ -n "$CENV" && -x "$CENV/bin/python" ]] && PY="$CENV/bin/python"
  fi
  for c in "$HOME"/miniconda3/envs/dhav/bin/python "$HOME"/anaconda3/envs/dhav/bin/python \
           "$HOME"/miniforge3/envs/dhav/bin/python "$HOME"/mambaforge/envs/dhav/bin/python; do
    [[ -z "${PY:-}" && -x "$c" ]] && PY="$c"
  done
  PY="${PY:-$(command -v python3)}"
fi
echo "[train_model] python: $PY"
"$PY" -c "import mjlab, rsl_rl, torch, xterra_loco; assert torch.cuda.is_available(), 'no CUDA'" \
  || { echo "[train_model] $PY cannot import mjlab / rsl_rl / torch(+CUDA) / xterra_loco. Set PY=<env python>." >&2; exit 1; }

# ---------------------------------------------------------------- settings
MODE="${MODE:-scratch}"
if [[ "$MODE" == "v2" ]]; then
  # CG v2 (CG_V2_PLAN.md): CG-Scratch + leg skin, trunk clearance, curbs, joints by role. Always from
  # iteration 0 on the first launch (no seed checkpoint); later launches resume its own newest run.
  TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2
  # V2_FT=1: fine-tune 34,900 (CG_V2_PLAN.md section 12; seed folder *_cg_v2ft/model_34900.pt): new terms
  # ramp in from the warm start. Later launches auto-resume the newest *_cg_v2ft run.
  if [[ "${V2_FT:-}" == "1" ]]; then TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-V2-FT; RUN_NAME="${RUN_NAME:-cg_v2ft}"; fi
  EXPERIMENT=mjlab/cgv2   # no underscore: train.py names the folder after the text before "_"
  ROOT="$REPO/logs/him_rsl_rl/mjlab/cgv2/highspeed"
  RUN_NAME="${RUN_NAME:-cg_v2r2}"   # round 2 (CG_V2_PLAN.md section 9); the first run was cg_v2
  BEST_SUFFIX="_$RUN_NAME"           # best_goal_<run>/ and best_noreg_<run>/
  BAND="${BAND:-0}"
  TARGET="${TARGET:-35000}"
elif [[ "$MODE" == "scratch" ]]; then
  TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG-Scratch
  EXPERIMENT=mjlab/cg
  ROOT="$REPO/logs/him_rsl_rl/mjlab/cg/highspeed"
  RUN_NAME=cg_scratch
  BAND="${BAND:-0}"   # 16 GB GPU: the live band sweeps would not fit next to training
  TARGET="${TARGET:-20000}"
else
  TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG
  EXPERIMENT=mjlab/cg
  ROOT="$REPO/logs/him_rsl_rl/mjlab/cg/highspeed"
  RUN_NAME=cg
  ITERS="${ITERS:-10000}"
fi
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-4096}"
BAND_EVERY="${BAND_EVERY:-1000}"
SEED_RUN="2026-11-15_00-00-00_cg_seed"
SEED_CKPT="model_11400.pt"
mkdir -p "$ROOT"

if [[ -n "${SMOKE:-}" ]]; then
  ITERS=12; NUM_ENVS=256; TB=0; BAND=0; FOREGROUND=1
  export XTERRA_CG_P2_MIN=3 XTERRA_CG_P2_MAX=4 XTERRA_CG_P2_STREAK=1 XTERRA_CG_CRITIC_ITERS=3
fi

if [[ -z "${FORCE:-}" ]] && command -v nvidia-smi >/dev/null 2>&1 \
   && nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; then
  echo "[train_model] another python job is on the GPU; not starting (FORCE=1 to override)." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi

# ---------------------------------------------------------------- seed run (11,400) and band table
if [[ "$MODE" == "finetune" && ! -f "$ROOT/$SEED_RUN/$SEED_CKPT" ]]; then
  mkdir -p "$ROOT/$SEED_RUN/params"
  cp models/final_weights.pt "$ROOT/$SEED_RUN/$SEED_CKPT"
  cp models/agent.yaml models/env.yaml "$ROOT/$SEED_RUN/params/"
  cp models/deploy.yaml "$ROOT/$SEED_RUN/params/deploy.yaml"
  cp models/deploy.yaml "$ROOT/$SEED_RUN/params/deploy_model_11400.yaml"
  echo "[train_model] seed run created from models/final_weights.pt (iteration 11,400)"
fi
mkdir -p "$ROOT/cg_band"
BAND_FILE="$ROOT/cg_band/current.json"
[[ "$MODE" == "v2" ]] && BAND_FILE="$ROOT/cg_band/$RUN_NAME.json"   # one band per v2 run (floor 0.25 m)
if [[ ! -f "$BAND_FILE" ]]; then
  if [[ "$MODE" == "v2" ]]; then
    cp xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_band_v2.json "$BAND_FILE"
  elif [[ "$MODE" == "scratch" && -f models/cg_scratch/cg_band_current.json && -z "${FRESH:-}" ]]; then
    cp models/cg_scratch/cg_band_current.json "$BAND_FILE"   # the band the committed checkpoint trained with
  else
    cp xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_band_11400.json "$BAND_FILE"
  fi
fi
export XTERRA_CG_BAND="$BAND_FILE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Forward-cap ceiling (scratch mode): the goal watcher writes best recent MuJoCo top speed + 0.5 m/s
# here and the speed curriculum never lets cap_x exceed it. CAP_CEILING=0 turns it off.
# v2: OFF by default (user, 2026-11-23: the ceiling stalled cap_x at 3.5 m/s while the gate kept passing);
# the speed gate (tracking, falls, slow-band and standing checks) alone decides. CAP_CEILING=1 turns it on.
if [[ ( "$MODE" == "scratch" && "${CAP_CEILING:-1}" != "0" ) || ( "$MODE" == "v2" && "${CAP_CEILING:-0}" == "1" ) ]]; then
  export XT_CAP_CEILING_FILE="$ROOT/cap_ceiling.txt"
  CEIL_ARGS=(--ceiling-file "$XT_CAP_CEILING_FILE")
  # v2 starts from iteration 0 with the ceiling on; measured speed is ~3.1 m/s (rolling only) until strokes
  # appear, so best+0.5 pinned cap_x at 3.5 m/s. The floor keeps the ceiling out of the way until the robot
  # is past it (34,900's run had no ceiling until 4,400, then started it at 5.50). CEIL_FLOOR=0 = no floor.
  if [[ "$MODE" == "v2" && "${CEIL_FLOOR:-5.5}" != "0" ]]; then
    CEIL_ARGS+=(--ceiling-floor "${CEIL_FLOOR:-5.5}")
    "$PY" - "$XT_CAP_CEILING_FILE" "${CEIL_FLOOR:-5.5}" <<'PYEOF'
import sys
path, floor = sys.argv[1], float(sys.argv[2])
try:
    cur = float(open(path).read().split()[0])
except (OSError, ValueError, IndexError):
    cur = 0.0
if cur < floor:
    open(path, "w").write(f"{floor:.2f}\n")
PYEOF
  fi
  [[ -f "$XT_CAP_CEILING_FILE" ]] && echo "[train_model] forward-cap ceiling $(cat "$XT_CAP_CEILING_FILE") m/s ($XT_CAP_CEILING_FILE)"
else
  unset XT_CAP_CEILING_FILE || true
  CEIL_ARGS=()
fi
unset XTERRA_PREDICTOR_WARMUP XTERRA_PREDICTOR_INIT XTERRA_CG_PHASE || true

# ---------------------------------------------------------------- resume or start
# scratch mode, default: continue (newest local run, else the checkpoint committed in models/cg_scratch/)
if [[ "$MODE" == "v2" && -z "${FRESH:-}" && -z "${SMOKE:-}" ]]; then
  if ls "$ROOT"/*_"$RUN_NAME"/model_*.pt >/dev/null 2>&1; then RESUME=1; fi
fi
if [[ "$MODE" == "scratch" && -z "${FRESH:-}" && -z "${SMOKE:-}" ]]; then
  HAVE_LOCAL="$(ls "$ROOT"/*_"$RUN_NAME"/model_*.pt 2>/dev/null | head -1 || true)"
  MODEL_CK="$(ls models/cg_scratch 2>/dev/null | grep -E "^model_[0-9]+\.pt$" | sort -V | tail -1 || true)"
  if [[ -z "$HAVE_LOCAL" && -n "$MODEL_CK" ]]; then
    SEED_SCRATCH="$ROOT/2026-11-15_13-50-00_$RUN_NAME"
    mkdir -p "$SEED_SCRATCH/params"
    cp "models/cg_scratch/$MODEL_CK" "$SEED_SCRATCH/"
    cp models/cg_scratch/params/*.yaml "$SEED_SCRATCH/params/"
    echo "[train_model] seed run created from models/cg_scratch/$MODEL_CK"
  fi
  if [[ -n "$HAVE_LOCAL" || -n "$MODEL_CK" ]]; then
    RESUME=1
  fi
fi
if [[ -n "${RESUME:-}" ]]; then
  LAST_RUN="$(ls -dt "$ROOT"/*_"$RUN_NAME" 2>/dev/null | head -1 || true)"
  [[ -n "$LAST_RUN" ]] || { echo "[train_model] RESUME=1 but no CG run in $ROOT" >&2; exit 1; }
  [[ -n "${LOAD_RUN:-}" ]] && LAST_RUN="$ROOT/$LOAD_RUN"   # resume a chosen run / checkpoint (best point)
  CK="${LOAD_CKPT:-$(ls "$LAST_RUN" | grep -E "^model_[0-9]+\.pt$" | sort -V | tail -1)}"
  LOAD=(--resume true --load_run "$(basename "$LAST_RUN")" --checkpoint "$CK")
  N_DONE="${CK//[^0-9]/}"
  if [[ -z "${ITERS:-}" ]]; then
    ITERS=$(( ${TARGET:-20000} - N_DONE ))
    (( ITERS > 0 )) || { echo "[train_model] already at iteration $N_DONE >= TARGET ${TARGET:-20000}" >&2; exit 0; }
  fi
  unset XTERRA_RESUME_FRESH_OPTIMIZER || true
  echo "[train_model] resuming $(basename "$LAST_RUN") from $CK (stage restored from the checkpoint)"
elif [[ "$MODE" == "scratch" || "$MODE" == "v2" ]]; then
  ITERS="${ITERS:-${TARGET:-20000}}"
  LOAD=()
  unset XTERRA_RESUME_FRESH_OPTIMIZER || true
  echo "[train_model] from scratch: iteration 0"
else
  LOAD=(--resume true --load_run "$SEED_RUN" --checkpoint "$SEED_CKPT")
  export XTERRA_RESUME_FRESH_OPTIMIZER=1   # carry Adam moments over by parameter name (never a fresh Adam)
fi

ARGS=(scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS"
      --experiment_name "$EXPERIMENT" --run_name "$RUN_NAME" --logger tensorboard --headless --actor_arch lstm ${LOAD[@]+"${LOAD[@]}"})
echo "[train_model] $TASK, +$ITERS iterations, $NUM_ENVS envs, $DEVICE"
if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi
BEFORE="$(ls -d "$ROOT"/*_"$RUN_NAME" 2>/dev/null | sort || true)"
LOG="$ROOT/train_$(date +%Y%m%d_%H%M%S).log"
nohup setsid "$PY" "${ARGS[@]}" >"$LOG" 2>&1 &
TRAIN_PID=$!
echo "[train_model] training pid $TRAIN_PID, log $LOG"

RUN_DIR=""
for _ in $(seq 1 120); do
  NEW="$(comm -13 <(echo "$BEFORE") <(ls -d "$ROOT"/*_"$RUN_NAME" 2>/dev/null | sort) | tail -1 || true)"
  if [[ -n "$NEW" ]]; then RUN_DIR="$NEW"; break; fi
  kill -0 "$TRAIN_PID" 2>/dev/null || { echo "[train_model] training exited early; see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  sleep 5
done
[[ -n "$RUN_DIR" ]] || { echo "[train_model] run folder did not appear; see $LOG" >&2; exit 1; }
echo "[train_model] run folder $RUN_DIR"

if [[ "${BAND:-1}" != "0" ]]; then
  nohup setsid "$PY" scripts/cg_band_watch.py "$RUN_DIR" --band "$BAND_FILE" --every "$BAND_EVERY" --task "$TASK" \
    >"$RUN_DIR/cg_band_watch.log" 2>&1 &
  echo "[train_model] CG-band watcher pid $! (every $BAND_EVERY iterations), log $RUN_DIR/cg_band_watch.log"
fi
if [[ "${TB:-1}" != "0" ]] && "$PY" -c "import tensorboard" 2>/dev/null; then
  PORT="${TB_PORT:-6006}"
  # free the port from a TensorBoard this script started before (a resume makes a new run folder)
  OLD="$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -o 'pid=[0-9]*' | cut -d= -f2 | head -1 || true)"
  [[ -n "$OLD" ]] && grep -q tensorboard "/proc/$OLD/cmdline" 2>/dev/null && kill "$OLD" 2>/dev/null || true
  pkill -f "tb_cg_important.py $ROOT" 2>/dev/null || true
  nohup setsid taskset -c "${ECORES:-16-31}" nice -n 19 "$PY" scripts/tb_cg_important.py "$RUN_DIR" --every 60 >"$RUN_DIR/tb_important.log" 2>&1 &
  if [[ -n "${TB_ALL:-}" ]]; then
    SPEC="$(ls -d "$ROOT"/*_"$RUN_NAME" | while read -r d; do echo "$(basename "$d"):$d"; done | paste -sd,)"
  else  # important curves only, ONE TensorBoard run: the latest folder's mirror holds the whole history
    sleep 5
    mkdir -p "$RUN_DIR/_important"
    SPEC="$RUN_NAME:$RUN_DIR/_important"
  fi
  nohup setsid "$PY" -m tensorboard.main --logdir_spec "$SPEC" --bind_all --port "$PORT" --reload_interval 30 \
    >"$RUN_DIR/tensorboard.log" 2>&1 &
  echo "[train_model] TensorBoard on port $PORT (important curves; TB_ALL=1 for all) - ssh -N -L 16006:127.0.0.1:$PORT <user>@<this pc>"
fi
NOREG_ARGS=()
if [[ "$MODE" == "v2" ]]; then   # no-regression check against the 34,900 submission (CG_V2_PLAN.md section 9)
  NOREG_ARGS=(--baseline xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_goal_baseline_34900.json
              --noreg-dir "$ROOT/best_noreg${BEST_SUFFIX:-}")
fi
if [[ "${GOAL:-1}" != "0" && ( "$MODE" == "scratch" || "$MODE" == "v2" ) ]]; then
  # MuJoCo goal checks (flat top speed with / without payload, turning, falls, 250 N push) every
  # GOAL_EVERY iterations, on the CPU; results show as 0_Goal_MuJoCo/* on the important-curves page.
  if ! ps -eo args | awk '$2 == "scripts/cg_goal_probe.py"' | grep -q .; then
    XT_GOAL_WORKERS="${GOAL_WORKERS:-6}" nohup setsid taskset -c "${ECORES:-16-31}" nice -n 19 "$PY" scripts/cg_goal_probe.py watch "$ROOT" --suffix "$RUN_NAME" --every "${GOAL_EVERY:-200}" "${CEIL_ARGS[@]}" --best-dir "$ROOT/best_goal${BEST_SUFFIX:-}" ${NOREG_ARGS[@]+"${NOREG_ARGS[@]}"} \
      >>"$ROOT/goal_watch.log" 2>&1 &
    echo "[train_model] MuJoCo goal checks every ${GOAL_EVERY:-200} iterations (CPU), log $ROOT/goal_watch.log"
  fi
fi
cat <<EOF
[train_model] watch:  tail -f $LOG
              stage:  grep -E '\[cg\]' $LOG     (P2 warm-up -> critic warm-up -> fine-tune)
              export: $PY scripts/export_cg.py $RUN_DIR/model_<N>.pt
              stop:   kill $TRAIN_PID   (then RESUME=1 ./train_model.sh continues)
EOF
