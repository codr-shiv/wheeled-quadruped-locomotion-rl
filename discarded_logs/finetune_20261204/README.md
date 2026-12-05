# Discarded 2026-12-04 ~23:55 (user: "rewind back to hi7 and build hi75 on that ... move the fine tuning logs to discarded")

Everything after hi7 (chain step 16) that belonged to the robustness fine-tune and its evaluations; not on the path.
- robustmaxnew/: the fine-tune hub (rounds 1-2, reports, decisions, provenance), the W 33/35 comparison, lineages
- speed6_17_finetune_r01m1/: the former step 17 (r01/m1 model_300, shipped on final_submission d0a9705)
- eval_r01m1/: its logs/eval evaluation; lineage_r01m1.json: its recorded lineage
- final_eval/, quick_eval/: the 4-model final evaluation (stopped) and the r1m2 vs hi75 quick evaluation
- him_rsl_rl_robustmaxnew/: the members' raw training runs
The path now continues hi7 -> hi75 (chain step 17, docs/speed6/REPRODUCE_X2_TO_HI7.md).
