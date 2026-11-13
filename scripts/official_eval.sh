#!/usr/bin/env bash
# Final evaluation EXACTLY as xTerra specifies (README section 1):
#   export -> final.pt (TorchScript) -> export_final.py --check ->
#   scripts/eval_hs_dhav1w.sh <final.pt>   in a CLEAN checkout, no extra args.
#
#   scripts/official_eval.sh <checkpoint.pt>            # README command only
#   TOP=1 scripts/official_eval.sh <checkpoint.pt>      # + forward sweep to 7 m/s
#   TERRAIN=1 scripts/official_eval.sh <checkpoint.pt>  # + README's terrain pass
#
# The evaluator runs from a git worktree of xTerra's starter commit, whose evaluator files
# (eval_hs_dhav1w.sh, eval_policy_dhav1w.py, sim2sim_mujoco_dhav1w.py, _*.py)
# are byte-identical to xTerra's starter commit b9a62dc -- so our local edits
# to those files can never leak into this result. TOP=1 uses the documented
# override (--vx ... appended; argparse keeps the last one), nothing else.
#
# Output: analysis/official/<run>/<ckpt>/{submission/, flat/, terrain/, top/, *.log}
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ $# -ge 1 && -e "$1" ]] || { echo "usage: $0 <checkpoint.pt>" >&2; exit 2; }
CKPT="$(realpath "$1")"
PY="${PY:-/home/akshat-sinha/Research/robotics/environments/robo/bin/python}"
RUN="$(basename "$(dirname "$CKPT")")"; STEM="$(basename "${CKPT%.*}")"
OUT="$REPO/analysis/official/$RUN/$STEM"
SUB="$OUT/submission"
mkdir -p "$SUB"

# 1. export + check (our exporter: wraps the velocity estimator; contract 360 in / 16 out)
"$PY" scripts/export_final.py "$CKPT" --out "$SUB/final.pt" 2>&1 | tee "$OUT/export.log"
"$PY" scripts/export_final.py --check "$SUB/final.pt" 2>&1 | tee "$OUT/check.log"
for y in deploy.yaml agent.yaml; do
  [[ -f "$SUB/$y" ]] || cp "$(dirname "$CKPT")/params/$y" "$SUB/$y" 2>/dev/null || true
done
grep -nE "policy_dt|decimation|lin_vel_x|ang_vel_z" "$SUB/deploy.yaml" | head -8 || true

# 2. clean checkout of xTerra's evaluator
CLEAN="$REPO/.xterra_clean"
if [[ ! -d "$CLEAN" ]]; then
  # xTerra's own commits after b9a62dc only touch README.md; origin/main (our
  # fork) now carries team edits to eval_hs_dhav1w.sh / sim2sim (vx to 6 m/s,
  # heading hold), so the clean evaluator is xTerra's starter commit itself.
  git worktree add --detach "$CLEAN" b9a62dc >/dev/null
  grep -qx ".xterra_clean" .git/info/exclude 2>/dev/null || echo ".xterra_clean" >> .git/info/exclude
fi
for f in scripts/eval_hs_dhav1w.sh scripts/eval_policy_dhav1w.py scripts/sim2sim_mujoco_dhav1w.py \
         scripts/_scene_load.py scripts/_scene_builder.py scripts/_actuator.py scripts/_contacts.py \
         scripts/_pose_frame.py scripts/_analytics.py; do
  git -C "$CLEAN" diff --quiet b9a62dc -- "$f" || { echo "evaluator file differs from xTerra's: $f" >&2; exit 3; }
done
echo "[official] evaluator files identical to xTerra starter commit b9a62dc"

# 3. README command, unmodified
cd "$CLEAN"
export CUDA_VISIBLE_DEVICES=""
PY="$PY" OUT="$OUT" bash scripts/eval_hs_dhav1w.sh "$SUB/final.pt" 2>&1 | tee "$OUT/readme_eval.log"
if [[ -n "${TERRAIN:-}" ]]; then
  PY="$PY" OUT="$OUT" TERRAIN=1 bash scripts/eval_hs_dhav1w.sh "$SUB/final.pt" 2>&1 | tee "$OUT/terrain_eval.log"
fi
if [[ -n "${TOP:-}" ]]; then
  PY="$PY" OUT="$OUT/top" bash scripts/eval_hs_dhav1w.sh "$SUB/final.pt" \
    --vx -2.0 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 4.0 5.0 6.0 7.0 2>&1 | tee "$OUT/top_eval.log"
fi
echo "[official] results: $OUT  (summary.csv / runs.csv per pass)"
