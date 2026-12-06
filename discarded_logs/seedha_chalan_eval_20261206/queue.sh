#!/bin/bash
# Gate of submission/seedha_chalan_master (robustmaxnew7 r01 m1 model_300, ckpt sha c0d8c0ef; trained cap 7.0) with
# the same r75/eval_r75.py battery as r75g, vs s75_300 (user 2026-12-06 ~11:50: "Yes, queue it"). Staged checkpoint:
# ckpt/model_300.pt (byte copy of its final_weights.pt) + ckpt/params/{deploy,agent}.yaml from the bundle (the exporter
# reads params/deploy.yaml). Starts as soon as r75u's gate ends (main session asked to hold) so <= 14 sim
# workers hold. Output lands in logs/speed6/r75/eval/seedha_300 (eval_r75's fixed folder); moved here afterwards.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
E=logs/speed6/r75/eval; D=discarded_logs/seedha_chalan_eval_20261206
# start as soon as no gate / suite process runs (user ~12:32: "After r75u, hold main"; the main session was asked to hold)
idle=0
while [ $idle -lt 1 ]; do
  if [ -n "$(ps -eo args | grep -E 'r75/eval_r75.py|hw_readiness_eval.py|terrain_broad.py|deploy_audit.py|yaw_step_probe|wheel_contact_probe' | grep -v grep)" ]; then idle=0; else idle=$((idle+1)); fi
  sleep 15
done
echo "$(date +%T) eval seedha_300"
$PY r75/eval_r75.py eval seedha_300 $D/ckpt/model_300.pt --workers 12 > $D/eval.log 2>&1 || echo "$(date +%T) eval FAILED"
tail -1 $D/eval.log
# read-only comparison (eval_r75.py select would overwrite the main session's selection.json files)
$PY - > $D/compare.log 2>&1 <<'PY'
import importlib.util as u, json
s = u.spec_from_file_location("e", "r75/eval_r75.py"); e = u.module_from_spec(s); s.loader.exec_module(e)
E = "logs/speed6/r75/eval/"
S = json.load(open(E + "s75_300/metrics.json"))
for t in ("seedha_300", "r75g_299", "r75l_299"):
    m = json.load(open(E + t + "/metrics.json"))
    print(e.line(m))
    print(f"   falls 0+20 ms {e.falls_all(m)} (s75 {e.falls_all(S)}), hw fixed {e.hw_fixed(m, S)}, vetoes: {e.vetoes(m, S) or 'none'}")
PY
cat $D/compare.log
mv $E/seedha_300 $D/seedha_300 && echo "$(date +%T) moved results to $D/seedha_300"
echo "$(date +%T) seedha queue done"
