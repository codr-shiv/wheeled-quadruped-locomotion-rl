#!/bin/bash
# final.pt = CFT2 model_1000 (user 2026-12-06 ~15:05: "make the convergence into final.pt and prepare the branch for
# submission ... run the eval too"): when FT2b_399's gate ends its results become the FT2_399 reference column
# (same checkpoint, same flags), and when CFT2b has trained, train/run_all.py --export collects CFT2, evaluates
# model_1000 (eval_robust.py, 14 workers), writes logs/eval/EVALUATION.md, exports final.pt (clamp 7) and rebuilds the
# continuous TensorBoard run.
cd "$(dirname "$0")/../.."
PY=/home/team8914/miniconda3/envs/dhav/bin/python
while pgrep -f "eval_robust.py eval FT2 FT2b_399" >/dev/null; do sleep 30; done
mkdir -p logs/finetune/CFT2/eval
[ -d logs/finetune/CFT2/eval/FT2_399 ] || cp -a logs/finetune/FT2/eval/FT2b_399 logs/finetune/CFT2/eval/FT2_399
echo "$(date +%T) FT2_399 reference = FT2b_399's gate"
until [ -f "$(ls -d logs/him_rsl_rl/mjlab/e2e/dhav1w/*_CFT2b 2>/dev/null | tail -1)/model_1199.pt" ] && ! pgrep -f -- "--run_name CFT2b" >/dev/null; do sleep 60; done
$PY train/branches/check_training.py logs/finetune/CFT2b.train.log > logs/finetune/health_CFT2b.log 2>&1; tail -1 logs/finetune/health_CFT2b.log
echo "$(date +%T) run_all --export"
$PY train/run_all.py --export
echo "$(date +%T) finalize done"
