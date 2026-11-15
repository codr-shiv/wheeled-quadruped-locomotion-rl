#!/usr/bin/env bash
# Train the CG policy (CG_IMPLEMENTATION_PLAN.md) from the best model, 11,400 (models/final_weights.pt).
#
#   ./train_model.sh                     # 10,000 iterations, 4096 envs, background, TensorBoard on :6006
#   ITERS=10000 NUM_ENVS=4096 ./train_model.sh
#   FOREGROUND=1 ./train_model.sh        # attached (Ctrl-C stops it)
#   RESUME=1 ./train_model.sh            # continue the newest CG run from its last checkpoint
#   RESUME=1 LOAD_RUN=<run folder> LOAD_CKPT=model_N.pt ./train_model.sh   # from a chosen checkpoint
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
# TB=0 to skip TensorBoard (TB_ALL=1 for every curve instead of the important ones; TB_HISTORY=1 to
# also show earlier CG runs), BAND=0 to skip the live band updates, FORCE=1 to start even if another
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
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG
EXPERIMENT=mjlab/cg
ROOT="$REPO/logs/him_rsl_rl/mjlab/cg/highspeed"
DEVICE="${DEVICE:-cuda:0}"
ITERS="${ITERS:-10000}"
NUM_ENVS="${NUM_ENVS:-4096}"
BAND_EVERY="${BAND_EVERY:-500}"  # plan section 5.5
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
if [[ ! -f "$ROOT/$SEED_RUN/$SEED_CKPT" ]]; then
  mkdir -p "$ROOT/$SEED_RUN/params"
  cp models/final_weights.pt "$ROOT/$SEED_RUN/$SEED_CKPT"
  cp models/agent.yaml models/env.yaml "$ROOT/$SEED_RUN/params/"
  cp models/deploy.yaml "$ROOT/$SEED_RUN/params/deploy.yaml"
  cp models/deploy.yaml "$ROOT/$SEED_RUN/params/deploy_model_11400.yaml"
  echo "[train_model] seed run created from models/final_weights.pt (iteration 11,400)"
fi
mkdir -p "$ROOT/cg_band"
BAND_FILE="$ROOT/cg_band/current.json"
export XTERRA_CG_BAND="$BAND_FILE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset XTERRA_PREDICTOR_WARMUP XTERRA_PREDICTOR_INIT XTERRA_CG_PHASE || true

# ---------------------------------------------------------------- resume or start
if [[ -n "${RESUME:-}" ]]; then
  # LOAD_RUN / LOAD_CKPT pick a specific run folder / checkpoint (e.g. a rollback to an earlier
  # checkpoint); default: the newest CG run's last checkpoint.
  LAST_RUN="${LOAD_RUN:+$ROOT/$LOAD_RUN}"
  LAST_RUN="${LAST_RUN:-$(ls -dt "$ROOT"/*_cg 2>/dev/null | head -1 || true)}"
  [[ -n "$LAST_RUN" && -d "$LAST_RUN" ]] || { echo "[train_model] RESUME=1 but no CG run ${LOAD_RUN:-in $ROOT}" >&2; exit 1; }
  CK="${LOAD_CKPT:-$(ls "$LAST_RUN"/model_*.pt | sort -t_ -k2 -n | tail -1 | xargs basename)}"
  [[ -f "$LAST_RUN/$CK" ]] || { echo "[train_model] no checkpoint $LAST_RUN/$CK" >&2; exit 1; }
  LOAD=(--resume true --load_run "$(basename "$LAST_RUN")" --checkpoint "$CK")
  unset XTERRA_RESUME_FRESH_OPTIMIZER || true
  echo "[train_model] resuming $(basename "$LAST_RUN") from $CK (stage restored from the checkpoint)"
else
  LOAD=(--resume true --load_run "$SEED_RUN" --checkpoint "$SEED_CKPT")
  export XTERRA_RESUME_FRESH_OPTIMIZER=1   # carry Adam moments over by parameter name (never a fresh Adam)
fi
# The CG band follows the checkpoint being loaded: the table it trained with (seed: the measured
# 11,400 table). A rollback to an earlier checkpoint must not keep a band measured on a later,
# abandoned policy (plan 5.5; 15 Nov).
if [[ -z "${RESUME:-}" ]]; then BAND_SRC="$ROOT/$SEED_RUN/$SEED_CKPT"; else BAND_SRC="$LAST_RUN/$CK"; fi
"$PY" scripts/cg_band_watch.py restore "$BAND_SRC" --band "$BAND_FILE"

ARGS=(scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS"
      --experiment_name "$EXPERIMENT" --run_name cg --logger tensorboard --headless --actor_arch lstm "${LOAD[@]}")
echo "[train_model] $TASK, +$ITERS iterations, $NUM_ENVS envs, $DEVICE"
if [[ -n "${FOREGROUND:-}" ]]; then
  exec "$PY" "${ARGS[@]}"
fi
BEFORE="$(ls -d "$ROOT"/*_cg 2>/dev/null | sort || true)"
LOG="$ROOT/train_$(date +%Y%m%d_%H%M%S).log"
nohup setsid "$PY" "${ARGS[@]}" >"$LOG" 2>&1 &
TRAIN_PID=$!
echo "[train_model] training pid $TRAIN_PID, log $LOG"

RUN_DIR=""
for _ in $(seq 1 120); do
  NEW="$(comm -13 <(echo "$BEFORE") <(ls -d "$ROOT"/*_cg 2>/dev/null | sort) | tail -1 || true)"
  if [[ -n "$NEW" ]]; then RUN_DIR="$NEW"; break; fi
  kill -0 "$TRAIN_PID" 2>/dev/null || { echo "[train_model] training exited early; see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  sleep 5
done
[[ -n "$RUN_DIR" ]] || { echo "[train_model] run folder did not appear; see $LOG" >&2; exit 1; }
echo "[train_model] run folder $RUN_DIR"

if [[ "${BAND:-1}" != "0" ]]; then
  nohup setsid "$PY" scripts/cg_band_watch.py "$RUN_DIR" --band "$BAND_FILE" --every "$BAND_EVERY" \
    >"$RUN_DIR/cg_band_watch.log" 2>&1 &
  echo "[train_model] CG-band watcher pid $! (every $BAND_EVERY iterations), log $RUN_DIR/cg_band_watch.log"
fi
if [[ "${TB:-1}" != "0" ]] && "$PY" -c "import tensorboard" 2>/dev/null; then
  # Only the important curves (scripts/tb_dashboard.py CG_LAYOUT), mirrored into <run>/_important every
  # 60 s; the CUSTOM SCALARS tab has the grouped dashboard. TB_ALL=1 shows every curve of the run instead.
  # Only the CURRENT run folder (a resume starts a new one; older folders stay on disk but are not
  # shown). TB_HISTORY=1 also shows every earlier CG run's mirror, continuing on the iteration axis.
  if [[ "${TB_ALL:-0}" == "1" ]]; then
    TB_ARGS=(--logdir "$RUN_DIR")
  else
    nohup setsid "$PY" scripts/tb_important.py "$RUN_DIR" --layout cg --every 60 \
      >"$RUN_DIR/tb_important.log" 2>&1 &
    echo "[train_model] important-curve mirror pid $!, log $RUN_DIR/tb_important.log"
    mkdir -p "$RUN_DIR/_important"
    if [[ "${TB_HISTORY:-0}" == "1" ]]; then
      SPEC=""
      for d in $(ls -d "$ROOT"/*_cg | sort); do
        [[ -d "$d/_important" ]] && SPEC="${SPEC:+$SPEC,}$(basename "$d"):$d/_important"
      done
      TB_ARGS=(--logdir_spec "$SPEC")
    else
      TB_ARGS=(--logdir "$RUN_DIR/_important")
    fi
  fi
  # Free the port from an earlier TensorBoard of this script (never touches other servers).
  pkill -f "tensorboard.main .*--port ${TB_PORT:-6006}" 2>/dev/null || true
  sleep 1
  nohup setsid "$PY" -m tensorboard.main "${TB_ARGS[@]}" --bind_all --port "${TB_PORT:-6006}" \
    >"$RUN_DIR/tensorboard.log" 2>&1 &
  echo "[train_model] TensorBoard on port ${TB_PORT:-6006}: ${TB_ARGS[*]} (ssh -N -L 16006:127.0.0.1:${TB_PORT:-6006} <user>@<this pc>)"
fi
cat <<EOF
[train_model] watch:  tail -f $LOG
              stage:  grep -E '\[cg\]' $LOG     (P2 warm-up -> critic warm-up -> fine-tune)
              export: $PY scripts/export_cg.py $RUN_DIR/model_<N>.pt
              stop:   kill $TRAIN_PID   (then RESUME=1 ./train_model.sh continues)
EOF
