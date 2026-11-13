#!/usr/bin/env bash
# Heading-hold wrapper vs plain export under gyro noise / bias (MuJoCo dev driver).
#   scripts/dev/imu_hh_matrix.sh <export_dir_with_hh_and_plain> <out_dir> [PARALLEL]
# hh/ = export_final.py --heading-hold 0.5 0.5 ; plain/ = export_final.py (no wrapper)
set -uo pipefail
SRC="$1"; OUT="$2"; PAR="${3:-10}"
PY=/home/akshat-sinha/Research/robotics/environments/robo/bin/python
SCENE=xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml
mkdir -p "$OUT/logs"
jobs=()
declare -A PLACE=( [centre]="" [left7]="--payload-com-xy 0 0.23" [right7]="--payload-com-xy 0 -0.23"
                   [push250]="--push-force-n 250 --push-dir 0 1 0 --push-start-s 7" )
declare -A IMU=( [clean]="" [n02]="--gyro-noise 0.2" [n02_bp005]="--gyro-noise 0.2 --gyro-bias 0 0 0.005"
                 [n02_bm005]="--gyro-noise 0.2 --gyro-bias 0 0 -0.005" [n02_bp01]="--gyro-noise 0.2 --gyro-bias 0 0 0.01"
                 [n02_bm01]="--gyro-noise 0.2 --gyro-bias 0 0 -0.01" )
for pol in hh plain; do for v in 3 7; do for p in "${!PLACE[@]}"; do for i in "${!IMU[@]}"; do
  jobs+=("$pol|$v|$p|$i")
done; done; done; done
run() {
  IFS='|' read -r pol v p i <<<"$1"
  log="$OUT/logs/${pol}_v${v}_${p}_${i}.log"
  [[ -s $log ]] && grep -q Final "$log" && return
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl "$PY" scripts/dev/sim2sim_mujoco_dhav1w.py \
    -m "$SCENE" -p "$SRC/$pol/final.pt" --payload-kg 10 --payload-com-z 0.05 \
    --cmd-vel "$v" 0 0 --cmd-accel 2.5 --duration 20 ${PLACE[$p]} ${IMU[$i]} > "$log" 2>&1
}
export -f run; export OUT SRC PY SCENE
export PLACE_S="$(declare -p PLACE)" IMU_S="$(declare -p IMU)"
printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -I{} bash -c 'eval "$PLACE_S"; eval "$IMU_S"; run "{}"'
echo "[matrix done] $(ls "$OUT"/logs/*.log | wc -l) logs"
