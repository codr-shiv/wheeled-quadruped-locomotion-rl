#!/usr/bin/env bash
# Evaluate a DHAV-1W (wheeled) policy across the full high-speed envelope,
# reporting both head-on body velocity and world-frame velocity along command
# (to catch yaw drift), under payload + tough domain randomisation + terrain.
#
#   scripts/eval_hs_dhav1w.sh <checkpoint.pt>
#   VIEWER=1 scripts/eval_hs_dhav1w.sh <checkpoint.pt>      # watch live
#   TERRAIN=0 TOUGH_DR=0 PAYLOAD_KG=0 scripts/eval_hs_dhav1w.sh <ckpt.pt>  # nominal flat only
#
# Three passes:
#   1. High-speed sweep (vx -2..7 m/s, vy +-1.5, wz +-2, pose) on flat + full-width steps
#      (10 cm step-up / step-down ground plateaus spanning ~60 m along +x).
#   2. Multi-terrain battery (flat, uneven, steps at 10 cm; no stairs by default)
#      up to 4 m/s across forward, lateral, and yaw axes.
#   3. Stress suite (STRESS=1 default): clean extreme-corner weight drift (10 & 12 kg
#      at FL/FR/RL/RR corners on flat + steps + uneven) + compounded adversarial stress
#      (ice mu=0.25, double 250 N pushes, 20/40 ms latency, IMU/gyro bias, overhang, reversals).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt> [extra eval args...]" >&2
  exit 2
fi
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }

if [[ -z "${PY:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PY="python"
  elif [[ -x "$HOME/micromamba/bin/python" ]]; then
    PY="$HOME/micromamba/bin/python"
  else
    PY="python3"
  fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/hs_dhav1w/$RUN/$STEM}"

PAYLOAD_KG="${PAYLOAD_KG:-10}"
TOUGH_DR="${TOUGH_DR:-1}"
TERRAIN="${TERRAIN:-1}"
STRESS="${STRESS:-1}"
STAIR_HEIGHT="${STAIR_HEIGHT:-0.10}"
STEP_HEIGHT="${STEP_HEIGHT:-0.10}"
UNEVEN_HEIGHT="${UNEVEN_HEIGHT:-0.10}"
JOBS="${JOBS:-8}"
DR_SEED="${DR_SEED:-42}"
PASS1_TERRAINS="${PASS1_TERRAINS:-flat steps}"
PASS2_TERRAINS="${PASS2_TERRAINS:-flat uneven steps}"

VIEW=()
if [[ -n "${VIEWER:-}" ]]; then
  VIEW=(--viewer)
  JOBS=1
  export PYGLFW_LIBRARY_VARIANT=x11
  unset WAYLAND_DISPLAY
fi

DR_ARGS=(
  --payload-kg "$PAYLOAD_KG"
  --stair-height "$STAIR_HEIGHT"
  --step-height "$STEP_HEIGHT"
  --uneven-height "$UNEVEN_HEIGHT"
  --jobs "$JOBS"
)
if [[ "$TOUGH_DR" != "0" ]]; then
  DR_ARGS+=(--tough-dr)
else
  DR_ARGS+=(--no-tough-dr)
  PASS1_TERRAINS="${PASS1_TERRAINS_CLEAN:-flat}"
fi

# shellcheck disable=SC2206
P1_TERR=($PASS1_TERRAINS)

echo "[eval] policy  : $CKPT"
echo "[eval] out     : $OUT"
echo "[eval] config  : payload=${PAYLOAD_KG}kg tough_dr=${TOUGH_DR} terrain=${TERRAIN} stress=${STRESS} jobs=${JOBS} step=${STEP_HEIGHT}m stair=${STAIR_HEIGHT}m uneven=${UNEVEN_HEIGHT}m"

# --- pass 1: full command range up to 7 m/s on flat (+ steps under tough DR) ---
"$PY" scripts/eval_policy_dhav1w.py \
  --policy "$CKPT" \
  --terrain "${P1_TERR[@]}" \
  --axes forward lateral yaw pose \
  --vx -2.0 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 6.0 6.5 7.0 \
  --vy -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 \
  --wz -2.0 -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 \
  --duration 8 --transient 2.5 \
  --dr-seed "$DR_SEED" \
  "${DR_ARGS[@]}" \
  --out "$OUT/flat" \
  "${VIEW[@]}" "$@"

# --- pass 2: multi-terrain battery (flat, uneven, steps; stairs opt-in via PASS2_TERRAINS) ---
# shellcheck disable=SC2206
P2_TERR=($PASS2_TERRAINS)
if [[ "$TERRAIN" != "0" && -n "$TERRAIN" ]]; then
  "$PY" scripts/eval_policy_dhav1w.py \
    --policy "$CKPT" \
    --terrain "${P2_TERR[@]}" \
    --axes forward lateral yaw \
    --vx -2.0 -1.5 -0.5 0.0 0.5 1.0 1.5 2.0 3.0 4.0 \
    --vy -1.0 -0.5 0.0 0.5 1.0 \
    --wz -1.5 -0.5 0.0 0.5 1.5 \
    --duration 6 --transient 2.0 \
    --dr-seed "$((DR_SEED + 1000))" \
    "${DR_ARGS[@]}" \
    --out "$OUT/terrain" \
    "${VIEW[@]}" "$@"
fi

# --- pass 3: extreme-corner weight drift + compounded adversarial stress suite ---
if [[ "$STRESS" != "0" && -n "$STRESS" ]]; then
  "$PY" scripts/eval_policy_dhav1w.py \
    --policy "$CKPT" \
    --stress-suite \
    --payload-kg "$PAYLOAD_KG" \
    --stair-height "$STAIR_HEIGHT" \
    --step-height "$STEP_HEIGHT" \
    --uneven-height "$UNEVEN_HEIGHT" \
    --dr-seed "$((DR_SEED + 2000))" \
    --jobs "$JOBS" \
    --out "$OUT/stress" \
    "${VIEW[@]}" "$@"
fi

echo
echo "[eval] === COMBINED SUMMARY ACROSS ALL PASSES ($CKPT) ==="
"$PY" - "$OUT" <<'PYEOF'
import csv, glob, math, os, sys

out_dir = sys.argv[1]
csvs = sorted(glob.glob(os.path.join(out_dir, "*", "runs.csv")))
rows = []
for p in csvs:
    pass_name = os.path.basename(os.path.dirname(p))
    with open(p) as f:
        for r in csv.DictReader(f):
            r["_pass"] = pass_name
            rows.append(r)

if not rows:
    print("  no runs.csv rows found")
    raise SystemExit(0)

def flt(r, k):
    try:
        return float(r.get(k, "nan"))
    except Exception:
        return float("nan")

def is_true(v):
    return str(v).strip().lower() in ("1", "true", "yes")

fwd = [r for r in rows if r.get("axis") == "forward" and flt(r, "cmd_vx") > 0]
falls_all = sum(1 for r in rows if is_true(r.get("fell")))
sc_all = sum(1 for r in rows if int(float(r.get("self_collisions", 0) or 0)) > 0)
gnd_all = sum(1 for r in rows if int(float(r.get("non_wheel_ground", 0) or 0)) > 0)
gnd_nf = sum(1 for r in rows if (not is_true(r.get("fell"))) and int(float(r.get("non_wheel_ground", 0) or 0)) > 0)
print(f"  total rollouts: {len(rows)} | falls: {falls_all} | self-collision runs: {sc_all} | non-wheel ground-contact runs: {gnd_all} (non-fallen: {gnd_nf})")

nofall = [r for r in fwd if not is_true(r.get("fell"))]
clean = [r for r in nofall if int(float(r.get("self_collisions", 0) or 0)) == 0]
strict = [r for r in clean if int(float(r.get("non_wheel_ground", 0) or 0)) == 0]
for label, pool in (
    ("All non-fallen fwd runs", nofall),
    ("Ranked (no fall & no self-col)", clean),
    ("Strict (no fall, no SC, no non-wheel gnd)", strict),
):
    if not pool:
        print(f"  {label}: NONE survived")
        continue
    pool_h = [r for r in pool if math.isfinite(flt(r, "v_headon_mean"))]
    pool_w = [r for r in pool if math.isfinite(flt(r, "v_cmd_world_mean"))]
    bh = max(pool_h, key=lambda r: flt(r, "v_headon_mean"))
    bw = max(pool_w, key=lambda r: flt(r, "v_cmd_world_mean"))
    print(f"  [{label}]")
    print(f"    1) Max head-on v (body +X)       : {flt(bh, 'v_headon_mean'):.2f} m/s "
          f"(peak {flt(bh, 'v_headon_peak'):.2f}) on {bh['_pass']}/{bh['terrain']} cmd={flt(bh, 'cmd_vx'):g} "
          f"[world_cmd={flt(bh, 'v_cmd_world_mean'):.2f}, gap={flt(bh, 'drift_gap_mps'):+.2f}, drift={flt(bh, 'heading_drift_deg'):+.1f} deg, s100={flt(bh, 'side_per_100m'):+.2f} m]")
    print(f"    2) Max v along command (world)   : {flt(bw, 'v_cmd_world_mean'):.2f} m/s "
          f"(peak {flt(bw, 'v_cmd_world_peak'):.2f}) on {bw['_pass']}/{bw['terrain']} cmd={flt(bw, 'cmd_vx'):g} "
          f"[head-on={flt(bw, 'v_headon_mean'):.2f}, gap={flt(bw, 'drift_gap_mps'):+.2f}, drift={flt(bw, 'heading_drift_deg'):+.1f} deg, s100={flt(bw, 'side_per_100m'):+.2f} m]")

stress_rows = [r for r in rows if r["_pass"] == "stress"]
if stress_rows:
    grp_a = [r for r in stress_rows if r.get("group") == "corner_drift_flat"]
    if grp_a:
        print("\n  [Extreme-Corner Weight Drift (flat, 12s, 0 push; limit <=5 deg, <=5 m/100m)]")
        seen_c = []
        for r in grp_a:
            if r.get("case") not in seen_c:
                seen_c.append(r.get("case"))
        for cs in seen_c:
            sub = [r for r in grp_a if r.get("case") == cs]
            ok_n = sum(1 for r in sub if is_true(r.get("drift_pass")))
            f_n = sum(1 for r in sub if is_true(r.get("fell")))
            s_n = sum(1 for r in sub if int(float(r.get("self_collisions", 0) or 0)) > 0)
            g_n = sum(1 for r in sub if int(float(r.get("non_wheel_ground", 0) or 0)) > 0)
            max_hd = max((abs(flt(r, "heading_drift_deg")) for r in sub if math.isfinite(flt(r, "heading_drift_deg"))), default=float("nan"))
            max_s1 = max((abs(flt(r, "side_per_100m")) for r in sub if math.isfinite(flt(r, "side_per_100m"))), default=float("nan"))
            max_vw = max((flt(r, "v_cmd_world_mean") for r in sub if math.isfinite(flt(r, "v_cmd_world_mean"))), default=float("nan"))
            print(f"    {cs:18s} | pass={ok_n}/{len(sub)} | max|head|={max_hd:5.2f} deg | max|s100|={max_s1:5.2f} m | max_vw={max_vw:4.2f} | fall={f_n} sc={s_n} gnd={g_n}")
    other_s = [r for r in stress_rows if r.get("group") != "corner_drift_flat"]
    if other_s:
        ok_o = sum(1 for r in other_s if is_true(r.get("drift_pass")))
        print(f"\n  [Terrain Corners & Adversarial Stress: {ok_o}/{len(other_s)} passed]")
        for r in other_s:
            if not is_true(r.get("drift_pass")) or int(float(r.get("non_wheel_ground", 0) or 0)) > 0:
                st = "PASS(GND)" if is_true(r.get("drift_pass")) else "FAIL"
                print(f"    {st:9s} {r.get('case'):28s} {r.get('terrain'):6s} cmd=({flt(r,'cmd_vx'):4.1f},{flt(r,'cmd_vy'):+4.1f},{flt(r,'cmd_wz'):+4.1f}) "
                      f"vw={flt(r,'v_cmd_world_mean'):4.2f} head={flt(r,'heading_drift_deg'):+5.1f}deg s100={flt(r,'side_per_100m'):+5.2f}m "
                      f"fell={str(is_true(r.get('fell'))):5s} sc={int(float(r.get('self_collisions',0) or 0))} gnd={int(float(r.get('non_wheel_ground',0) or 0))}")
PYEOF

echo
echo "[eval] figures:"
find "$OUT" -name "*.png" | sort | sed 's/^/  /'
echo "[eval] tables : $OUT/*/runs.csv, $OUT/*/summary.csv"
