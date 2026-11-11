#!/usr/bin/env bash
# Watch the best policy so far in MuJoCo, in a randomly drawn problem-statement world.
#
#   scripts/view_best.sh                 # live viewer, random payload / COM / friction / push
#   scripts/view_best.sh --no-dr         # live viewer, nominal robot (no disturbances)
#   scripts/view_best.sh --video out.mp4 # record 12 s at 4.5 m/s instead of a live window
#   scripts/view_best.sh --list          # only print the ranking of candidate policies
#   scripts/view_best.sh --ranked        # ignore models/bestmodel.pt, use the ranking below
#
# By default this runs models/bestmodel.pt (the policy chosen by hand) with
# models/bestmodel_deploy.yaml. Without those files, or with --ranked:
#
# "Best" = the highest measured top speed among every <run>/best_measured/
# folder under logs/him_rsl_rl/ (the current run and logs/him_rsl_rl/previous_runs/),
# ties broken by average speed. best_measured/ is written by the monitoring
# checks (scripts/speed_probe.py results). If no best_measured/ exists yet, the
# newest <run>/best/ is used instead. The command is the same whichever run is
# training.
#
# Random world, re-drawn on every launch, within the training ranges:
#   payload 10-12 kg; COM x and y +-0.07 m, z 0-0.14 m; wheel friction 0.3-1.25;
#   one 250 N push for 0.1 s, in a random horizontal direction, at a random 5-15 s.
#
# Viewer keys (click the window first): Up/Down forward speed +-0.25 m/s,
# Left/Right turn +-0.25 rad/s, ',' / '.' sideways +-0.1 m/s, Backspace stop.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DEFAULT_PY="/home/robotics/miniconda3/envs/dhav/bin/python"
if [[ -n "${PY:-}" ]]; then
  if ! { [[ -x "$PY" ]] || command -v "$PY" >/dev/null 2>&1; }; then
    echo "[view] error: configured PY=$PY is not executable" >&2
    exit 1
  fi
elif [[ -x "$DEFAULT_PY" ]]; then
  PY="$DEFAULT_PY"
else
  PY=""
  for _cand in \
    "${MAMBA_ROOT_PREFIX:+$MAMBA_ROOT_PREFIX/bin/python}" \
    "$HOME/micromamba/bin/python" \
    "$HOME/.local/share/micromamba/bin/python"; do
    if [[ -n "$_cand" && -x "$_cand" ]]; then
      PY="$_cand"
      break
    fi
  done
  if [[ -z "$PY" ]] && command -v micromamba >/dev/null 2>&1; then
    _mamba_py="$(micromamba run -n base which python 2>/dev/null || true)"
    [[ -n "$_mamba_py" && -x "$_mamba_py" ]] && PY="$_mamba_py"
  fi
  if [[ -z "$PY" ]]; then
    PY="$(command -v python3 || command -v python || true)"
  fi
  if [[ -z "$PY" ]]; then
    echo "[view] error: python not found (checked $DEFAULT_PY and micromamba base)" >&2
    exit 1
  fi
  echo "[view] python : $PY (fallback: $DEFAULT_PY not found)"
fi

DR=1; VIDEO=""; LIST=0; RANKED=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-dr) DR=0 ;;
    --video) VIDEO="$2"; shift ;;
    --list) LIST=1 ;;
    --ranked) RANKED=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ "$LIST" == 0 && "$RANKED" == 0 && -f models/bestmodel.pt ]]; then
  [[ -f models/bestmodel_deploy.yaml ]] || { echo "models/bestmodel_deploy.yaml is missing; use --ranked" >&2; exit 2; }
  CKPT=models/bestmodel.pt; DEPLOY=models/bestmodel_deploy.yaml; INFO="models/bestmodel.pt"
else
  _PICK="$("$PY" - "$LIST" <<'EOF'
import glob, os, sys
rows = []
for info in glob.glob("logs/him_rsl_rl/**/best_measured/best_info.yaml", recursive=True):
    d = dict(l.split(": ", 1) for l in open(info).read().splitlines() if ": " in l)
    try:
        top, mean = float(d["top_speed"]), float(d.get("mean_speed", "nan"))
    except (KeyError, ValueError):
        continue
    mean = mean if mean == mean else 0.0
    rows.append((top, mean, os.path.dirname(info), d.get("checkpoint", "?")))
rows.sort(reverse=True)
if sys.argv[1] == "1":
    for top, mean, folder, ck in rows:
        print(f"  {top:.2f} m/s max | {mean:.2f} m/s avg | {ck} | {folder}", file=sys.stderr)
if rows:
    top, mean, folder, ck = rows[0]
    print(f"{folder}/model_best.pt {folder}/params/deploy.yaml {ck}@{top:.2f}m/s")
else:
    best = sorted(glob.glob("logs/him_rsl_rl/**/best/model_best.pt", recursive=True), key=os.path.getmtime)
    if not best:
        sys.exit("no best_measured/ or best/ policy found under logs/him_rsl_rl/")
    folder = os.path.dirname(best[-1])
    print(f"{folder}/model_best.pt {folder}/params/deploy.yaml runner-best")
EOF
)"
  read -r CKPT DEPLOY INFO <<< "$_PICK"
  [[ "$LIST" == 1 ]] && exit 0
fi

echo "[view] policy : $CKPT"
echo "[view] chosen : $INFO"

ARGS=(-m xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml -p "$CKPT" --deploy-cfg "$DEPLOY")
if [[ "$DR" == 1 ]]; then
  read -r PK CZ CX CY FR PD PT <<< "$("$PY" -c "import random as r; print(round(r.uniform(10,12),1), round(r.uniform(0,0.14),3), round(r.uniform(-0.07,0.07),3), round(r.uniform(-0.07,0.07),3), round(r.uniform(0.3,1.25),2), r.choice(['0,1,0','0,-1,0','1,0,0','-1,0,0']), round(r.uniform(5,15),1))")"
  PD="${PD//,/ }"
  echo "[view] world  : payload ${PK} kg | COM x ${CX} y ${CY} z ${CZ} m | friction ${FR} | push 250 N dir [${PD}] at t=${PT} s"
  ARGS+=(--payload-kg "$PK" --payload-com-z "$CZ" --payload-com-xy "$CX" "$CY" --wheel-friction "$FR"
         --push-force-n 250 --push-dir $PD --push-start-s "$PT" --push-dur-s 0.1)
else
  echo "[view] world  : nominal (no disturbances)"
fi

if [[ -n "$VIDEO" ]]; then
  exec "$PY" scripts/sim2sim_mujoco_dhav1w.py "${ARGS[@]}" --cmd-vel 4.5 0 0 --duration 12 --video-out "$VIDEO"
fi
export PYGLFW_LIBRARY_VARIANT=x11
echo "[view] keys   : Up/Down speed, Left/Right turn, ',' '.' sideways, Backspace stop"
exec "$PY" scripts/sim2sim_mujoco_dhav1w.py "${ARGS[@]}" --cmd-vel 0 0 0 --viewer
