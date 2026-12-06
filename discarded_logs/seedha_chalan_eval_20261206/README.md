# Gate of submission/seedha_chalan_master (2026-12-06, user: compare with r75g; not on the S0 -> r75 path)

robustmaxnew7 r01 m1 model_300 (seed 3001, ckpt sha c0d8c0ef, action std 1.82, curriculum cap 7.0 m/s) from the
xterra_final_submission worktree. ckpt/ = byte copy of its final_weights.pt as model_300.pt + params/{deploy,agent}.yaml
from the bundle (scripts/export_deploy.py reads params/deploy.yaml). queue.sh runs r75/eval_r75.py eval seedha_300
(same battery / seeds / export chain as r75g: cap 7.5 - one above its trained 7.0 -, lat 2.943, heading hold 2.0,
wheel lock) after the main session's gates, then a read-only comparison vs s75_300, r75g_299, r75l_299 -> compare.log.
