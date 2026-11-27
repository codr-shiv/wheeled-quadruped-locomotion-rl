#!/usr/bin/env bash
# Run S gate: wait for model_N.pt, export (clamp = trained cap, governor hold 0.6), audit vs candidate,
# speed probe (0/10 kg, commands up to full throttle), 24-seed Terrain A/B vs candidate incl. full throttle.
# usage: gate_watch_s.sh RUN_DIR N
set -u
REPO=/home/robotics/xterra_high_speed_challenge; cd "$REPO"
PY=/home/robotics/miniconda3/envs/dhav/bin/python
D="$1"; N="$2"; CANDLOGS=analysis/audit/govtune/logs
CK="$D/model_${N}.pt"; OUT="analysis/audit/runs/$N"
while [[ ! -f "$CK" ]]; do
  if ! pgrep -f "Deploy-Speed5" >/dev/null; then echo "[gate] TRAINING NOT RUNNING before $CK"; ls -t "$D"/model_*.pt | head -3; exit 2; fi
  sleep 60
done
sleep 20
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
$PY scripts/export_deploy.py "$CK" --out "$OUT/export" --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5 > "$OUT/export.log" 2>&1
grep "forward clamp" "$OUT/export.log"
echo "== audit (governed export) vs candidate"
$PY scripts/deploy_audit.py --policy "$OUT/export/final.pt" --workers 6 --out "$OUT" > "$OUT/audit.log" 2>&1
tail -1 "$OUT/audit.log"
$PY - "$OUT/audit.json" <<'PYEOF'
import json, sys
a = json.load(open("analysis/audit/govtune/v30_h06/audit.json")); b = json.load(open(sys.argv[1]))
ka = {(c["scenario"], c["rule"]): c for c in a["checks"]}; kb = {(c["scenario"], c["rule"]): c for c in b["checks"]}
print(f"checks: candidate {sum(c['pass'] for c in a['checks'])}/{len(a['checks'])}  new {sum(c['pass'] for c in b['checks'])}/{len(b['checks'])}")
for k in ka:
    if k in kb and ka[k]["pass"] != kb[k]["pass"]:
        print(("  LOST " if ka[k]["pass"] else "  GAIN ") + f"{k[0]} | {k[1]}: {ka[k]['value']} -> {kb[k]['value']}")
for s in ("fwd_5mps", "top_speed_0kg", "top_speed_10kg", "turn_3mps_0.8", "push_moving_5mps"):
    print(f"  {s:18s} vx {a['results'][s].get('vx_mean', 0):.2f} -> {b['results'][s].get('vx_mean', 0):.2f}")
PYEOF
echo "== speed probe (no governor, flat; commands above the cap are clamped by the policy)"
$PY outputs/runc/speed_probe.py "$OUT/export/final_nogov.pt" --cmds 5.0 5.5 6.0 6.5 7.0 9.0 --payloads 0 10 --workers 8 \
    --out "$OUT/speedprobe.json" 2>&1 | grep -v "Warning\|INFO\|WARN\|tau_lim"
echo "== Terrain.py A/B vs candidate (24 seeds, gamma 1)"
$PY outputs/runc/terrain_headless.py --models "$OUT/export/final.pt" --scen cruise55 stopgo steer4 full9 \
    --seeds 24 --seed0 200 --workers 8 --out "$OUT/terrain24.json" --save-logs "$OUT/logs" 2>&1 | grep -v "Warning\|torch.load"
cp $CANDLOGS/v30_h06_export__* "$OUT/logs/" 2>/dev/null
for s in full9 cruise55 stopgo steer4; do $PY outputs/runc/gov_analysis.py "$OUT/logs" $s; done
echo "TERRAIN: cd ~/xterra_ultimate_test && $PY scripts/Terrain.py --model $REPO/$OUT/export/final.pt --gamma 1.0"
