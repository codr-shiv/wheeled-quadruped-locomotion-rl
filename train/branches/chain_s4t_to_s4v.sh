#!/bin/bash
# Overnight chain (user asleep 2026-12-01: "pick the best and start S4T training and continue"):
#   wait for xt-yaw-pick (yaw variant pick + S4T re-run launch) -> wait for xt-e2e to stop (S4T done, stops at S4V hold)
#   -> S4T pass check (slopes 0 falls / 0 self-contacts at the winner's gate; 288 broad not significantly worse than S4)
#   -> S4V screens (run_s4v_screen.sh, old outputs archived) -> pick_s4v_and_launch.py (full S4V).
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python; L=logs/branches/screens/eval
while [ "$(systemctl --user is-active xt-yaw-pick)" = "active" ]; do sleep 60; done
sleep 120
while [ "$(systemctl --user is-active xt-e2e)" = "active" ]; do sleep 120; done
echo "$(date +%T) pipeline stopped"
$PY - <<'PYEOF' || { echo "S4T CHECK FAILED - stopping chain"; exit 1; }
import json, sys
sys.path.insert(0, "train"); import run_pipeline as rp
st = rp.load_state(); s = st["stages"].get("S4T") or {}
assert s.get("selected"), "S4T has no selected checkpoint"
g = json.load(open(rp.PIPE / "S4T" / "gates" / str(s["selected_iter"]) / "gate.json"))
w, ref = s["winner"], st["stages"]["S4"]["winner"]
ok = g.get("slope_falls", 99) == 0 and g.get("slope_selfc", 99) == 0 and \
     rp.wilson(w["sel_falls"], w["sel_runs"])[0] <= rp.wilson(ref["sel_falls"], ref["sel_runs"])[1]
rp.log(st, f"[S4T check] winner m{s['selected_iter']}: slope falls {g.get('slope_falls')} selfc {g.get('slope_selfc')}, "
           f"broad {w['sel_falls']}/{w['sel_runs']} vs S4 {ref['sel_falls']}/{ref['sel_runs']} -> {'PASS' if ok else 'FAIL'}")
rp.save_state(st)
sys.exit(0 if ok else 1)
PYEOF
A=$L/_s4v_screen_on_S4T_v1_$(date +%Y%m%d_%H%M); mkdir -p $A
for d in $L/v_base $L/v_G $L/v_4 $L/v_4a $L/v_4t; do [ -e $d ] && mv $d $A/; done
for r in G 4 4a 4t smoke; do d=$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_branch_s4v_$r 2>/dev/null); [ -n "$d" ] && mv $d $A/; done
bash train/branches/run_s4v_screen.sh
$PY train/branches/pick_s4v_and_launch.py
