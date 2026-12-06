#!/bin/bash
# Round 7 (2026-12-06 ~10:45, user: "One more round"): 150-it fine-tunes from r75l_299 (short: 300-it continuations
# traded falls for speed). r75n = r75/r75c.yaml (gap lo 1.5, edge-box off, M1a, gap 0.8) - targets the 3 m/s organiser
# cells r75c tracked; r75o = r75/r75l.yaml continued. KL anchor 0.35 = s75_300, cap 7.5, seed 42 (configs already smoked).
cd "$(dirname "$0")/../.."
RD=logs/him_rsl_rl/mjlab/e2e/dhav1w; D=discarded_logs/r75no_20261206
W=$(ls -d $RD/*_branch_speed6_r75l | tail -1)/model_299.pt; AN=logs/speed6/s75/selected/model_300.pt
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75n r75/r75c.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75n.log 2>&1 < /dev/null &
sleep 20
setsid nohup train/branches/launch_speedlane.sh branch_speed6_r75o r75/r75l.yaml $AN 0.35 7.5 150 7.5 $W > $D/train_r75o.log 2>&1 < /dev/null &
sleep 20
echo "$(date +%T) launched r75n r75o"
