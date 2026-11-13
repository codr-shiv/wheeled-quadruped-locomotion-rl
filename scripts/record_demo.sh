#!/usr/bin/env bash
# Record a straight-line dash video of a DHAV-Hy policy with the organisers'
# sim2sim driver (scripts/sim2sim_mujoco_dhav1w.py: raw MJCF, deploy.yaml
# actuator model, TorchScript policy -- the same path the evaluator replays),
# rendered offscreen on the GPU (MUJOCO_GL=egl), and print the measured dash
# numbers next to it: steady speed, 100 m time, falls, self-collisions, drift.
#
#   scripts/record_demo.sh models/mujica_stroke4/model_499.pt
#   scripts/record_demo.sh logs/.../<run>/export/final.pt
#   CMD_VX=7 DURATION=22 PAYLOAD_KG=10 scripts/record_demo.sh <policy.pt>
#
# <policy.pt> may be a training checkpoint (model_N.pt -> exported first with
# scripts/export_final.py, deploy.yaml/agent.yaml taken from the run's params/)
# or an already exported TorchScript final.pt with deploy.yaml next to it.
#
# Knobs (env vars):
#   CMD_VX      forward command, m/s           (7.0: the speed-sweep top command)
#   DURATION    seconds simulated              (22: ~100 m incl. the standing start)
#   PAYLOAD_KG  payload on the base            (0)
#   PAYLOAD_COM_Z payload COM height, m        (0.10)
#   TRANSIENT   s excluded from steady speed   (3.0, as in the speed sweep)
#   CAM_VIEW    back | front                   (back: chase cam behind the robot)
#   CAM_DISTANCE chase-cam distance, m         (2.5)
#   OUT         output directory               (videos/demo_<policy>_<cmd>)
#   PY          python interpreter             (python)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

[[ $# -ge 1 && -f "$1" ]] || { echo "usage: $0 <model_N.pt | final.pt>" >&2; exit 2; }
POLICY_IN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
PY="${PY:-python}"
CMD_VX="${CMD_VX:-7.0}"
DURATION="${DURATION:-22}"
PAYLOAD_KG="${PAYLOAD_KG:-0}"
PAYLOAD_COM_Z="${PAYLOAD_COM_Z:-0.10}"
TRANSIENT="${TRANSIENT:-3.0}"
CAM_VIEW="${CAM_VIEW:-back}"
CAM_DISTANCE="${CAM_DISTANCE:-2.5}"
TAG="$(basename "$(dirname "$POLICY_IN")")_$(basename "${POLICY_IN%.*}")_vx${CMD_VX}"
[[ "$PAYLOAD_KG" != "0" ]] && TAG="${TAG}_${PAYLOAD_KG}kg"
OUT="${OUT:-$REPO/videos/demo_${TAG}}"
mkdir -p "$OUT"

# GPU offscreen rendering; fall back to OSMesa only if EGL is unavailable.
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# --- 1. TorchScript policy + its deploy.yaml --------------------------------
if "$PY" - "$POLICY_IN" <<'PY' 2>/dev/null; then
import sys, torch
torch.jit.load(sys.argv[1], map_location="cpu")
PY
  POLICY="$POLICY_IN"
  [[ -f "$(dirname "$POLICY")/deploy.yaml" ]] \
    || { echo "[demo] $POLICY has no deploy.yaml next to it" >&2; exit 2; }
else
  echo "[demo] exporting checkpoint -> $OUT/policy/final.pt"
  "$PY" scripts/export_final.py "$POLICY_IN" --out "$OUT/policy/final.pt" | grep -E "INFO|WARN|ERROR" || true
  POLICY="$OUT/policy/final.pt"
fi
"$PY" scripts/export_final.py --check "$POLICY"

# --- 2. Rollout + video on the evaluator's flat scene -----------------------
SCENE="xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
[[ -f "$SCENE" ]] || "$PY" scripts/_scene_builder.py >/dev/null
VIDEO="$OUT/dash.mp4"
echo "[demo] policy  : $POLICY"
echo "[demo] command : vx=$CMD_VX m/s, vy=0, wz=0 for ${DURATION}s (payload ${PAYLOAD_KG} kg)"
echo "[demo] render  : MUJOCO_GL=$MUJOCO_GL -> $VIDEO"
"$PY" scripts/sim2sim_mujoco_dhav1w.py \
  --model "$SCENE" \
  --policy "$POLICY" \
  --cmd-vel "$CMD_VX" 0 0 \
  --duration "$DURATION" \
  --payload-kg "$PAYLOAD_KG" --payload-com-z "$PAYLOAD_COM_Z" \
  --video-out "$VIDEO" --video-width 960 --video-height 540 \
  --track-cam --cam-flat-view "$CAM_VIEW" --cam-distance "$CAM_DISTANCE" \
  --analyze --analyze-dir "$OUT/analysis" --plot-format none \
  > "$OUT/rollout.log" 2>&1 || { tail -30 "$OUT/rollout.log"; exit 1; }

# --- 3. Measured dash numbers ------------------------------------------------
"$PY" - "$OUT/analysis" "$TRANSIENT" "$CMD_VX" <<'PY' | tee "$OUT/dash_summary.txt"
import csv, json, math, sys
d, transient, cmd = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rows = list(csv.DictReader(open(f"{d}/timeseries_policy.csv")))
t = [float(r["t"]) for r in rows]
x = [float(r["base_x"]) for r in rows]
y = [float(r["base_y"]) for r in rows]
yaw = [float(r["yaw"]) for r in rows]
vx = [float(r["v_x"]) for r in rows]
m = json.load(open(f"{d}/metrics.json"))
st, sc = m["stability"], m["self_collision"]
ss = [v for ti, v in zip(t, vx) if ti >= transient]
win = max(1, int(round(1.0 / (t[1] - t[0]))))
peak1s = max(sum(vx[i:i + win]) / win for i in range(len(vx) - win + 1))
dist = x[-1] - x[0]
t100 = next((ti - t[0] for ti, xi in zip(t, x) if xi - x[0] >= 100.0), None)
lat = [yi - y[0] for yi in y]
dyaw = math.degrees(math.atan2(math.sin(yaw[-1] - yaw[0]), math.cos(yaw[-1] - yaw[0])))
print(f"command                 : vx {cmd:.2f} m/s, vy 0, wz 0")
print(f"steady speed (t>={transient:.1f}s)  : {sum(ss)/len(ss):.2f} m/s   (peak 1 s average {peak1s:.2f} m/s)")
print(f"distance / time         : {dist:.1f} m in {t[-1]-t[0]:.1f} s" + (f"   100 m in {t100:.2f} s (standing start)" if t100 else ""))
print(f"line keeping            : lateral offset at end {lat[-1]:+.2f} m (max |{max(abs(v) for v in lat):.2f}| m) over {dist:.0f} m"
      f" = {100*abs(lat[-1])/max(dist,1e-6):.2f} %;  heading change {dyaw:+.1f} deg")
print(f"fall                    : {'YES at %.2f s' % st['fell_at_s'] if st['fell'] else 'none'}"
      f"   (max roll {math.degrees(st['roll_abs_max']):.1f} deg, max pitch {math.degrees(st['pitch_abs_max']):.1f} deg)")
print(f"self-collision          : {'NONE' if sc['steps_frac'] == 0 else 'YES %.3f %% of steps, pairs %s' % (100*sc['steps_frac'], sc['pairs'])}"
      f"   (min leg clearance {sc['min_clearance_m']:.3f} m)")
PY
echo "[demo] video   : $VIDEO"
echo "[demo] summary : $OUT/dash_summary.txt"
