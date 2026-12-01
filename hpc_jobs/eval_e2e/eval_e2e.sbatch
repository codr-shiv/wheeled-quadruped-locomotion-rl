#!/usr/bin/env bash
# CPU-only evaluation of the e2e pipeline's current best checkpoint, next to best_s2, on the same tests.
# Never touches the running pipeline: the code is copied out of ws_xthpc into this workspace first.
#   policies : e2e checkpoint (CKPT, default = newest logs/pipeline/S*/selected/*.pt, else the newest model_*.pt)
#              exported as it ships (governor + clamp, configs/pipeline.yaml), and baselines/best_s2/final.pt
#   tests    : official XTerra leg curve everywhere
#              1. organisers' evaluator (scripts/eval_policy_dhav1w.py): flat forward / lateral / yaw sweeps inside
#                 the declared ranges; uneven (6 cm) + 10 cm drop; 10 kg payload at +14 cm
#              2. gym-quadruped held-out scenes at gamma 1 (10 kg corner payload, per-wheel friction, motor DR,
#                 delay, noise, 250 N pushes): mjp_rough, myo_boulders, myo_stones, myo_rough, mj_soft, slippery
# Submit:  cd /scratch/data/interiit_ps1/ws_eval && sbatch jobs/eval_e2e.sbatch          (or CKPT=<path> sbatch ...)
#SBATCH -J eval_e2e
#SBATCH -p medium
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3G         # medium allows at most 3 GB per CPU
#SBATCH --time=06:00:00
#SBATCH -o logs/eval_e2e_%j.log
set -uo pipefail
export LD_LIBRARY_PATH="/iitjhome/interiit_ps1/miniconda3/lib:${LD_LIBRARY_PATH:-}"
source /iitjhome/interiit_ps1/miniconda3/etc/profile.d/conda.sh
conda activate dhav_cu124
WS=/scratch/data/interiit_ps1/ws_eval
SRC=/scratch/data/interiit_ps1/ws_xthpc/xterra_high_speed_challenge     # the running pipeline (read only)
GQ_ROOT=/scratch/data/interiit_ps1/ws_ftct/gym-quadruped                # gym-quadruped copy already on the HPC
R=$WS/repo
unset MUJOCO_GL PYOPENGL_PLATFORM   # CPU nodes have no EGL; nothing here renders
export GQ_ROOT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 NO_GIT=1 XTERRA_NO_GIT_SNAPSHOT=1
W=${WORKERS:-14}
SEEDS=${SEEDS:-6}

echo "[eval] job $SLURM_JOB_ID on $(hostname) $(date)"
rsync -a --delete --exclude logs/ --exclude .git/ --exclude __pycache__/ "$SRC/" "$R/"
export PYTHONPATH="$R"
cd "$R"

# ---- which e2e checkpoint ----
if [[ -z "${CKPT:-}" ]]; then
  CKPT=$(ls -t "$SRC"/logs/pipeline/S*/selected/*.pt 2>/dev/null | head -1)
  [[ -z "$CKPT" ]] && CKPT=$(ls -t "$SRC"/logs/him_rsl_rl/mjlab/e2e/dhav1w/*/model_*.pt 2>/dev/null | head -1)
fi
[[ -f "${CKPT:-}" ]] || { echo "[eval] no e2e checkpoint found"; exit 2; }
TAG=$(echo "$CKPT" | sed -E 's|.*/pipeline/(S[0-9])/selected/.*|\1_selected|; s|.*_e2e_(S[0-9]+)/model_([0-9]+)\.pt|\1_\2|')
OUT=$WS/results/$(date +%m%d_%H%M)_$TAG
mkdir -p "$OUT/e2e" "$OUT/best_s2"
echo "[eval] e2e checkpoint: $CKPT  ->  $OUT"
cp "$CKPT" "$OUT/e2e/checkpoint.pt"

# ---- export as it ships (governor + clamp from the checkpoint's own curriculum cap) ----
python scripts/export_deploy.py "$OUT/e2e/checkpoint.pt" --out "$OUT/e2e/export" --lat-acc 2.943 \
  --slowdown 3.0,0.6,1.5,1.5 > "$OUT/e2e/export.log" 2>&1 || { echo "[eval] export failed"; tail "$OUT/e2e/export.log"; exit 1; }
grep "forward clamp" "$OUT/e2e/export.log"
mkdir -p "$OUT/best_s2/export"; cp baselines/best_s2/{final.pt,final_nogov.pt,deploy.yaml} "$OUT/best_s2/export/"

run_policy() {   # $1 = name
  local D="$OUT/$1" P="$OUT/$1/export/final.pt"
  echo "== $1: organisers' evaluator (official curve)"
  python scripts/eval_policy_dhav1w.py --policy "$P" --terrain flat --axes forward lateral yaw \
    --vx -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 --vy -1.0 -0.5 0.0 0.5 1.0 \
    --wz -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 --duration 8 --transient 2.5 --actuator-model xterra2026 \
    --out "$D/org_flat" > "$D/org_flat.log" 2>&1
  python scripts/eval_policy_dhav1w.py --policy "$P" --terrain uneven drop --drop-height 0.10 --axes forward lateral yaw \
    --vx -1.5 -0.5 0.0 0.5 1.0 1.5 2.0 3.0 --vy -1.0 -0.5 0.0 0.5 1.0 --wz -1.5 -0.5 0.0 0.5 1.5 \
    --duration 6 --transient 2.0 --actuator-model xterra2026 --out "$D/org_terrain" > "$D/org_terrain.log" 2>&1
  python scripts/eval_policy_dhav1w.py --policy "$P" --terrain flat uneven --axes forward lateral yaw \
    --vx 0.0 1.0 2.0 3.0 4.0 5.0 5.5 --vy -0.5 0.5 --wz -1.0 1.0 --payload-kg 10 --payload-com-z 0.14 \
    --duration 8 --transient 2.5 --actuator-model xterra2026 --out "$D/org_payload10" > "$D/org_payload10.log" 2>&1
  grep -h "runs done" "$D"/org_*.log
  echo "== $1: gym-quadruped held-out scenes, gamma 1, $SEEDS seeds"
  PYTHONPATH="$GQ_ROOT:$R" python "$WS/jobs/gq_batch.py" --policy "$P" --seeds "$SEEDS" --seed0 200 \
    --actuator measured --workers "$W" --out "$D/gq.json" > "$D/gq.log" 2>&1
  grep -vi warn "$D/gq.log" | tail -8
}
run_policy e2e
run_policy best_s2

# ---- side-by-side summary ----
python - "$OUT" > "$OUT/SUMMARY.md" <<'PY'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
def org(p, name):
    f = out / p / name / "runs.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []
def num(x):
    try: return float(x)
    except Exception: return float("nan")
def mean(v):
    v = [x for x in v if x == x]; return sum(v) / len(v) if v else float("nan")
rows = []
for p in ("e2e", "best_s2"):
    fl, te, pl = org(p, "org_flat"), org(p, "org_terrain"), org(p, "org_payload10")
    G = json.load(open(out / p / "gq.json")) if (out / p / "gq.json").exists() else []
    fwd = [r for r in fl if r["axis"] == "forward"]
    top = max((num(r["vx_mean"]) for r in fwd), default=float("nan"))
    rows.append((p,
        f"{sum(r['fell'] == 'True' for r in fl)}/{len(fl)}", f"{sum(r['fell'] == 'True' for r in te)}/{len(te)}",
        f"{sum(r['fell'] == 'True' for r in pl)}/{len(pl)}",
        f"{sum(bool(g.get('fell')) for g in G)}/{len(G)}",
        f"{top:.2f}", f"{mean([num(r['vx_err_rms']) for r in fwd if num(r['cmd_vx']) >= 3]):.3f}",
        f"{mean([num(r['yaw_err_rms']) for r in fl if r['axis'] == 'yaw']):.3f}",
        f"{mean([num(r['vx_err_rms']) for r in pl if r['axis'] == 'forward']):.3f}",
        f"{mean([num(r['cot']) for r in fwd if num(r['cmd_vx']) >= 3]):.3f}",
        f"{mean([g.get('vx_after_2s', float('nan')) for g in G if g['scen'] != 'slippery' and not g.get('error')]):.2f}",
        "; ".join(f"{s} {sum(bool(g.get('fell')) for g in G if g['scen'] == s)}" for s in sorted({g['scen'] for g in G}))))
print(f"# e2e vs best_s2 ({out.name}), official XTerra leg curve\n")
print("| policy | org flat falls | org uneven+10cm drop falls | org 10 kg falls | gym-quadruped falls | flat top vx | fwd err 3-5.5 | yaw err | 10 kg fwd err | CoT 3-5.5 | rough-ground vx | gq falls by scene |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows: print("| " + " | ".join(r) + " |")
PY
cat "$OUT/SUMMARY.md"
echo "[eval] done $(date)"
