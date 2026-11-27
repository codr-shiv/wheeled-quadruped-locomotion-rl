#!/usr/bin/env bash
# Candidate (B 500 + hold 0.6) vs S 500 under the official XTerra leg curve (test-only motor model).
set -u
REPO=/home/robotics/xterra_high_speed_challenge; cd "$REPO"; PY=/home/robotics/miniconda3/envs/dhav/bin/python
export OMP_NUM_THREADS=1
O=analysis/audit/xt2026; mkdir -p $O
CAND=analysis/audit/govtune/v30_h06/export; S500=analysis/audit/runs/500/export
for n in cand:$CAND s500:$S500; do
  tag=${n%%:*}; d=${n#*:}
  $PY scripts/deploy_audit.py --policy $d/final.pt --workers 6 --actuator-model xterra2026 --out $O/audit_$tag > $O/audit_$tag.log 2>&1
  echo "audit $tag: $(tail -1 $O/audit_$tag.log)"
done
for n in cand:$CAND s500:$S500; do
  tag=${n%%:*}; d=${n#*:}
  echo "== speed probe $tag (official curve)"
  $PY outputs/runc/speed_probe.py $d/final_nogov.pt --cmds 4.0 5.0 5.5 9.0 --payloads 0 10 --workers 6 --actuator-model xterra2026 \
      --out $O/speedprobe_$tag.json 2>&1 | grep -v "Warning\|INFO\|WARN\|tau_lim\|torch.load\|OriginType\|env.yaml"
done
echo "== Terrain 24 seeds, official curve"
XT_ACT_LAW=xterra2026 $PY outputs/runc/terrain_headless.py --models $CAND/final.pt $S500/final.pt --scen cruise55 stopgo steer4 \
    --seeds 24 --seed0 200 --workers 6 --out $O/terrain24.json --save-logs $O/logs 2>&1 | grep -v "Warning\|torch.load"
for s in cruise55 stopgo steer4; do $PY outputs/runc/gov_analysis.py $O/logs $s; done
