#!/usr/bin/env bash
# THE doomsday launcher (IMPLEMENTATION_GUIDE WP12, CURRICULUM_PLAN 14): one run folder, restart-safe.
#
#   scripts/train_doomsday.sh             # start, or continue the run where it stopped
#   scripts/train_doomsday.sh --dry-run   # only print what it would do (checkpoint, stage, caps, command)
#
# Every launch looks at $ROOT/$RUN_NAME. If it holds checkpoints, training RESUMES (never warm-starts) from
# the newest checkpoint that loads (a truncated or corrupt last file is skipped), restoring the stage, caps,
# windows, rho, row cap, c_obs, predictor blend, CG band and its calibrator, MuJoCo ceiling, terrain rows,
# optimizer and learning rate. Otherwise it starts fresh. The same command after a crash, a reboot or on a
# new PC (copy the run folder) continues at the same level of robustness and caps.
#
# Per-run files (never shared between runs): <run>/cap_ceiling.txt, <run>/cg_band/, <run>/_goal/.
#
# Training runs under a supervisor (background by default; FOREGROUND=1 to keep it in this terminal):
#   exit 0  run complete (S5c done) or TARGET reached      -> stop
#   exit 3  S1 predictor gates failed by 2,000 it (CP 3.3) -> stop for diagnosis
#   exit 4  S5 guard failed (CP 10)                        -> resume from the newest checkpoint before the
#           failed step began, with that step skipped (XT_S5_SKIP, remembered in <run>/_s5_skip.txt)
#   other   crash                                          -> resume, up to AUTO_RESTART times (default 3)
#
# Environment (all optional):
#   PY              python (default: the dhav conda env if present, else python3)
#   NUM_ENVS        4096        DEVICE      cuda:0         TARGET   20000 (iteration ceiling; S5c ends the run)
#   ROOT            logs/doomsday              RUN_NAME   doomsday     TASK   xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Doomsday
#   NUMBA_LIB       /home/robotics/numba_lib (added to PYTHONPATH if present; XT_NUMBA=1 if numba imports)
#   BEST_ROOT       best-model folders, outside logs/ (CP 12.2; default <repo>/best_models)
#   GOAL=0          do not start the MuJoCo goal watcher (scripts/goal_watch.py watch <run>, CPU only)
#   TB=1            start TensorBoard on TB_PORT (6006) with the custom-scalars layout
#   AUTO_RESTART    crash restarts (3)        FOREGROUND=1  supervise in this terminal
#   ALLOW_UNCALIBRATED=1   allow a fresh long run without calibration/rolling.json
#   ALLOW_CONCURRENT=1     start although another scripts/mjlab/train.py runs (GPU rule: normally wait)
#   EXTRA_ARGS      more train.py arguments (e.g. "--seed 3")
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

DRY=0
SUPERVISE=0
for a in "$@"; do
  case "$a" in
    --dry-run|-n) DRY=1 ;;
    --supervise) SUPERVISE=1 ;;
    -h|--help) sed -n '2,33p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "[doomsday] unknown argument: $a (see --help)"; exit 2 ;;
  esac
done

if [[ -z "${PY:-}" ]]; then
  for c in /home/robotics/miniconda3/envs/dhav/bin/python "$(command -v python3 2>/dev/null)" "$(command -v python 2>/dev/null)"; do
    if [[ -n "$c" && -x "$c" ]]; then PY="$c"; break; fi
  done
fi
[[ -n "${PY:-}" && -x "$PY" ]] || { echo "[doomsday] no python found; set PY"; exit 1; }
NUM_ENVS="${NUM_ENVS:-4096}"
DEVICE="${DEVICE:-cuda:0}"
TARGET="${TARGET:-20000}"
TASK="${TASK:-xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Doomsday}"
ROOT="${ROOT:-$REPO/logs/doomsday}"
[[ "$ROOT" = /* ]] || ROOT="$REPO/$ROOT"
RUN_NAME="${RUN_NAME:-doomsday}"
RUN_DIR="$ROOT/$RUN_NAME"
AUTO_RESTART="${AUTO_RESTART:-3}"
LONG_RUN_ITERS=500   # a fresh run at least this long needs the rolling calibration (CP 16)

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
NUMBA_LIB="${NUMBA_LIB:-/home/robotics/numba_lib}"
if [[ -d "$NUMBA_LIB/numba" && ":$PYTHONPATH:" != *":$NUMBA_LIB:"* ]]; then export PYTHONPATH="$PYTHONPATH:$NUMBA_LIB"; fi
if "$PY" -c "import numba" >/dev/null 2>&1; then
  export XT_NUMBA="${XT_NUMBA:-1}"; NUMBA_MSG="numba found: XT_NUMBA=$XT_NUMBA"
else
  export XT_NUMBA=0; NUMBA_MSG="numba NOT importable: torch fallback kernels (slower), XT_NUMBA=0"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XT_RUN_DIR="$RUN_DIR"
export XT_CAP_CEILING_FILE="$RUN_DIR/cap_ceiling.txt"
export XTERRA_CG_BAND="$RUN_DIR/cg_band/current.json"
export XT_GOAL_DIR="$RUN_DIR/_goal"

# ---------------------------------------------------------------- checkpoint choice (python, torch only)
# Prints shell assignments: CKPT, CKPT_ITER, SKIPPED, SUMMARY. Optional 2nd arg: newest allowed iteration.
pick_checkpoint() {
  "$PY" - "$RUN_DIR" "${1:-}" <<'PYEOF'
import re, shlex, sys
from pathlib import Path
run, hi = Path(sys.argv[1]), sys.argv[2]
hi = int(hi) if hi else None
out = {"CKPT": "", "CKPT_ITER": "", "SKIPPED": "", "SUMMARY": ""}
cks = []
if run.is_dir():
    for f in run.iterdir():
        m = re.fullmatch(r"model_(\d+)\.pt", f.name)
        if m and (hi is None or int(m.group(1)) <= hi):
            cks.append((int(m.group(1)), f))
skipped = []
if cks:
    import torch
    for n, f in sorted(cks, reverse=True):
        try:
            d = torch.load(f, map_location="cpu", weights_only=False)
            assert isinstance(d, dict) and "actor_state_dict" in d and "iter" in d, "not a training checkpoint"
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{f.name} ({type(e).__name__}: {str(e)[:80]})")
            continue
        out["CKPT"], out["CKPT_ITER"] = f.name, str(int(d["iter"]))
        c = (d.get("xt_curriculum") or {}).get("_xt_speed_curr")
        if c:
            ceil = c.get("ceiling", float("inf"))
            ceil = f"{ceil:.2f}" if ceil == ceil and ceil != float("inf") else "none"
            out["SUMMARY"] = (f"stage {c.get('stage')} (since it {c.get('stage_iter0')}), c_x {float(c.get('cap_x', 0)):.2f}, "
                              f"c_y {float(c.get('cap_y', 0)):.2f}, c_obs {float(c.get('cap_obs', 0)):.2f}, "
                              f"rho {float(c.get('rho', 0)):.3f}, row cap {c.get('row_cap')}, "
                              f"P2 blend {float(c.get('p2_blend', 0)):.2f}, ceiling {ceil}, frozen {bool(c.get('frozen'))}, "
                              f"decision {c.get('decision')}")
        else:
            out["SUMMARY"] = "checkpoint without curriculum state (pre-doomsday?): the curriculum would start fresh"
        t = d.get("xt_terrain") or {}
        if "levels" in t:
            out["SUMMARY"] += f", terrain mean row {float(t['levels'].float().mean()):.2f}"
        if d.get("xt_band_table"):
            out["SUMMARY"] += f", CG band v{d['xt_band_table'].get('version', 0)}"
        lr = (d.get("xt_runner") or {}).get("learning_rate")
        if lr is not None:
            out["SUMMARY"] += f", lr {lr:.2e}"
        break
out["SKIPPED"] = "; ".join(skipped)
for k, v in out.items():
    print(f"{k}={shlex.quote(v)}")
PYEOF
}

# ---------------------------------------------------------------- one training launch decision
# Sets MODE (fresh|resume|done), CKPT, CKPT_ITER, ITERS, SKIP_STAGES, BACK_TO, CMD.
plan() {
  BACK_TO=""
  SKIP_STAGES=""
  [[ -f "$RUN_DIR/_s5_skip.txt" ]] && SKIP_STAGES="$(tr '\n' ' ' <"$RUN_DIR/_s5_skip.txt")"
  if [[ -f "$RUN_DIR/_s5_revert.json" ]]; then
    eval "$("$PY" - "$RUN_DIR/_s5_revert.json" <<'PYEOF'
import json, shlex, sys
d = json.load(open(sys.argv[1]))
print(f"BACK_TO={int(d.get('back_to_iteration', 0))}")
print(f"REVERT_STAGE={shlex.quote(str(d.get('failed_stage', '')))}")
print(f"REVERT_WHY={shlex.quote(str(d.get('reason', '')))}")
PYEOF
)"
    SKIP_STAGES="$SKIP_STAGES $REVERT_STAGE"
  fi
  eval "$(pick_checkpoint "$BACK_TO")"
  if [[ -n "$CKPT" ]]; then
    MODE=resume
    ITERS=$(( TARGET - CKPT_ITER ))
    (( ITERS <= 0 )) && MODE=done
  else
    MODE=fresh
    ITERS="$TARGET"
  fi
  CMD=("$PY" scripts/mjlab/train.py --task "$TASK" --num_envs "$NUM_ENVS" --device "$DEVICE"
       --max_iterations "$ITERS" --run_dir "$RUN_DIR" --run_name "$RUN_NAME" --logger tensorboard --headless)
  [[ "$MODE" == resume ]] && CMD+=(--resume_checkpoint "$CKPT")
  # shellcheck disable=SC2206
  [[ -n "${EXTRA_ARGS:-}" ]] && CMD+=(${EXTRA_ARGS})
  export XT_S5_SKIP="$(echo $SKIP_STAGES | xargs -n1 2>/dev/null | sort -u | xargs)"
}

show_plan() {
  echo "[doomsday] repo $REPO"
  echo "[doomsday] python $PY; $NUMBA_MSG"
  echo "[doomsday] run folder $RUN_DIR (task $TASK, $NUM_ENVS envs on $DEVICE, target iteration $TARGET)"
  [[ -n "$SKIPPED" ]] && echo "[doomsday] skipped unreadable checkpoints: $SKIPPED"
  [[ -n "$BACK_TO" ]] && echo "[doomsday] S5 revert: $REVERT_STAGE failed ($REVERT_WHY); back to iteration <= $BACK_TO"
  [[ -n "$XT_S5_SKIP" ]] && echo "[doomsday] S5 steps skipped: $XT_S5_SKIP"
  case "$MODE" in
    resume) echo "[doomsday] RESUME from $CKPT (iteration $CKPT_ITER, +$ITERS iterations)"
            echo "[doomsday] continues at: $SUMMARY" ;;
    fresh)  echo "[doomsday] FRESH start (no checkpoint in the run folder): stage S1, c_x 1.0, rho 0, row cap 2" ;;
    done)   echo "[doomsday] target iteration $TARGET already reached by $CKPT (raise TARGET to continue)" ;;
  esac
  echo "[doomsday] command: ${CMD[*]}"
}

calibration_ok() {
  [[ -f "$REPO/calibration/rolling.json" ]] && return 0
  [[ "${ALLOW_UNCALIBRATED:-0}" == 1 ]] && { echo "[doomsday] WARNING: no calibration/rolling.json (ALLOW_UNCALIBRATED=1): v_roll = 3.0 assumed"; return 0; }
  return 1
}

other_training() {
  pgrep -af "scripts/mjlab/train.py" || true
}

# ---------------------------------------------------------------- supervisor
supervise() {
  local restarts=0 code log
  mkdir -p "$RUN_DIR"
  while true; do
    plan
    show_plan
    [[ "$MODE" == done ]] && return 0
    if [[ "$MODE" == fresh ]] && (( ITERS >= LONG_RUN_ITERS )) && ! calibration_ok; then
      echo "[doomsday] REFUSED: fresh long run without calibration/rolling.json (scripts/calibrate_rolling.py; or ALLOW_UNCALIBRATED=1)"
      return 1
    fi
    if [[ -n "$BACK_TO" ]]; then   # the revert is consumed by this launch; the skip is remembered
      echo "$REVERT_STAGE" >>"$RUN_DIR/_s5_skip.txt"
      mv "$RUN_DIR/_s5_revert.json" "$RUN_DIR/_s5_revert.$(date +%Y%m%d_%H%M%S).consumed.json"
    fi
    log="$RUN_DIR/train_$(date +%Y%m%d_%H%M%S).log"
    echo "[doomsday] training log $log"
    "${CMD[@]}" >"$log" 2>&1
    code=$?
    echo "[doomsday] training exited with code $code at $(date)"
    case "$code" in
      0) echo "[doomsday] done (run complete or target reached)"; return 0 ;;
      3) echo "[doomsday] STOPPED: S1 predictor gates failed (CP 3.3). Diagnose (Loss/cg_* per band) before restarting."; return 3 ;;
      4) echo "[doomsday] S5 guard failed: resuming from the previous step's model with the step skipped"; continue ;;
      *) if (( restarts < AUTO_RESTART )); then
           restarts=$(( restarts + 1 ))
           echo "[doomsday] crash restart $restarts/$AUTO_RESTART in 30 s (resumes the newest readable checkpoint)"
           sleep 30
           continue
         fi
         echo "[doomsday] giving up after $restarts restarts; see $log"; return "$code" ;;
    esac
  done
}

if (( SUPERVISE )); then
  supervise
  exit $?
fi

# ---------------------------------------------------------------- front end
plan
show_plan
if [[ "$MODE" == fresh ]] && (( ITERS >= LONG_RUN_ITERS )) && ! calibration_ok; then
  echo "[doomsday] would REFUSE: fresh long run without calibration/rolling.json (scripts/calibrate_rolling.py; or ALLOW_UNCALIBRATED=1)"
  (( DRY )) || exit 1
fi
RUNNING="$(pgrep -af "scripts/mjlab/train.py.*--run_dir $RUN_DIR" | grep -v pgrep || true)"
OTHERS="$(other_training)"
if (( DRY )); then
  [[ -n "$RUNNING" ]] && echo "[doomsday] note: this run is already training: $RUNNING"
  [[ -n "$OTHERS" ]] && echo "[doomsday] note: other training processes: $OTHERS"
  [[ "${GOAL:-1}" != 0 ]] && { [[ -f "$REPO/scripts/goal_watch.py" ]] && echo "[doomsday] would start: scripts/goal_watch.py watch $RUN_DIR (CPU)" || echo "[doomsday] scripts/goal_watch.py not found: no MuJoCo checks (stage exits that need them hold)"; }
  [[ "${TB:-1}" != 0 ]] && echo "[doomsday] would start TensorBoard on port ${TB_PORT:-6006} (logdir $ROOT)"
  echo "[doomsday] dry run: nothing started"
  exit 0
fi
[[ "$MODE" == done ]] && exit 0
if [[ -n "$RUNNING" ]]; then echo "[doomsday] this run is already training: $RUNNING"; exit 1; fi
if [[ -n "$OTHERS" && "${ALLOW_CONCURRENT:-0}" != 1 ]]; then
  echo "[doomsday] another training process is running (GPU rule: wait, never stop it):"; echo "$OTHERS"
  echo "[doomsday] set ALLOW_CONCURRENT=1 to start anyway"; exit 1
fi
command -v nvidia-smi >/dev/null && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/[doomsday] GPU app: /'
mkdir -p "$RUN_DIR/cg_band" "$RUN_DIR/_goal"

if [[ "${GOAL:-1}" != 0 ]]; then
  if [[ -f "$REPO/scripts/goal_watch.py" ]]; then
    if ! pgrep -f "goal_watch.py watch $RUN_DIR" >/dev/null; then
      nohup setsid env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 "$PY" scripts/goal_watch.py watch "$RUN_DIR" \
        --best-root "${BEST_ROOT:-$REPO/best_models}" --workers "${GOAL_WORKERS:-12}" \
        >>"$RUN_DIR/goal_watch.log" 2>&1 &
      echo "[doomsday] MuJoCo goal watcher pid $! (CPU), log $RUN_DIR/goal_watch.log"
    else
      echo "[doomsday] goal watcher already running for this run"
    fi
  else
    echo "[doomsday] scripts/goal_watch.py not found: no MuJoCo checks (stage exits that need them hold)"
  fi
fi
if [[ "${TB:-1}" != 0 ]]; then
  "$PY" scripts/tb_layout.py "$ROOT" >/dev/null 2>&1 || echo "[doomsday] tb_layout failed (TensorBoard still works)"
  ROOT_ABS="$(cd "$ROOT" && pwd)"
  if pgrep -f "tensorboard.main --logdir ($ROOT|$ROOT_ABS)( |$)" >/dev/null; then
    echo "[doomsday] TensorBoard already serving $ROOT_ABS"
  else
    # A busy port (e.g. a TensorBoard left over on another folder) would make the new one fail silently and
    # leave the browser on the wrong run: take the first free port from TB_PORT upwards.
    port="${TB_PORT:-6006}"
    port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
    for _ in 1 2 3 4 5 6 7 8 9 10; do port_busy "$port" || break; echo "[doomsday] port $port is busy (another TensorBoard?)"; port=$((port + 1)); done
    nohup setsid "$PY" -m tensorboard.main --logdir "$ROOT_ABS" --bind_all --port "$port" \
      --reload_interval 60 >"$ROOT/tensorboard.log" 2>&1 < /dev/null &
    echo "[doomsday] TensorBoard pid $! on http://localhost:$port (CUSTOM SCALARS tab) for $ROOT_ABS"
  fi
fi

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  supervise
  exit $?
fi
nohup setsid "${BASH_SOURCE[0]}" --supervise >>"$RUN_DIR/launcher.log" 2>&1 &
echo "[doomsday] supervisor pid $! (log $RUN_DIR/launcher.log); training logs $RUN_DIR/train_*.log"
