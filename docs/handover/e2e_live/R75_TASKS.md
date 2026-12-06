# r75 task list (live; tick [x] when done). Context: ROBUST_NO_SPEED_LOSS_PLAN.md, WHEEL34.md (event log), r75/README.md

Running (detached, survive the session):
- gate queue: logs/speed6/r75/eval/queue.sh -> queue.log (s75 extras, r75_399, r75_300, select)
- analysis: logs/speed6/r75/eval/analysis/cpu_analysis.sh (starts after "queue done") -> cpu_analysis.log
- GPU census: logs/speed6/r75/eval/analysis/gpu_census.sh -> gpu_census.log (done 03:21)
- p75 training (payload-only arm A, launched 03:37, ETA ~04:04): discarded_logs/p75_20261206/train.log
- p75 gate: logs/speed6/r75/eval/p75_queue.sh -> p75_queue.log (after queue done + p75 trained; select over 4 -> select_all.log)
- cpu_analysis now waits for "p75 queue done"

## Done
- [x] r75 code + config (r75/), tests 287 pass, smoke, training 400 it (02:48-03:06), collected logs/speed6/r75/
- [x] TensorBoard continuous (stage 18 = 19912-20311), config consistency vs params/env.yaml
- [x] fine_tune/ -> r75/, PBT code -> discarded_files/code/ (delete.md), README / CLAUDE.md updated
- [x] s75_300 reference: battery + hw subset + yaw + wheel contact

## To do
- [x] checkpoints/ = every export (r75_100..399, s75_300, sub_metA/B) for other-PC eval (README there)
- [x] r75_399 battery (03:35): falls better (27/17 vs 36/40), 0 kg faster, but 10 kg flat / obstacle / organiser 10 kg speeds
      below s75 by 0.2-0.56 -> no-speed-loss veto expected (lat20 / hw / yaw / wheel pending) -> WHEEL34.md 03:35
- [x] p75 = payload-only (gap lane only, share 0.8 -> 13 % of fleet) on s75_300: smoke ok, training launched 03:37
- [x] r75b / r75c fix arms (M1a + gap 0.8; r75c also no edge-box lane): code + tests, auto smoke+launch after p75
      (discarded_logs/r75bc_20261206/launch.sh -> launch.log)
- [ ] gates p75_399 -> r75b_299 -> r75c_299 (p75_queue.sh, ~50 min each) -> select over 5 -> select_all.log
- [ ] Winner: wire into run_all.py CHAIN, re-collect logs/speed6/<stage>, tb_sync_final.py, losers -> discarded_logs/
- [ ] Std reduction: ONLY when the user says so
- [ ] If p75 chosen: CHAIN step 18 -> p75 in train/run_all.py, re-collect logs/speed6/r75, tb_sync_final.py, docs
- [ ] r75_300 gate result (~04:40) -> select (logs/speed6/r75/selection.json). If chosen != 399: set CHAIN r75 `used`
      in train/run_all.py, re-collect (logs/speed6/r75/selected/), rerun train/branches/tb_sync_final.py (cut changes)
- [ ] If none passes: report vetoes to the user; decide (user) fallback: export ramp / revert to s75 / tweak lanes
- [x] GPU census done -> compare self-contacts s75 vs r75 (both envs) (see gpu_census.log)
- [ ] CPU analysis (hw full 462, audit slopes/yaw/brake/forces, ramps) -> `python r75/eval/analyse_r75.py --a s75_300
      --b <choice> --out logs/speed6/r75/eval/analysis/REPORT.md`
- [ ] Gait + failure write-up and improvement proposals (data-backed) -> docs/handover/e2e_live/ (new section in plan)
- [ ] Ask user before step 19 (std reduction: `python train/run_all.py --stop-after std`, ~1 h + gate ~45 min)
- [ ] After step 19: export (run_all step 5; note step_eval still uses old eval_speed6 -> switch to r75 gate metrics),
      MODEL_CARD, README results, tests, commit only on the user's word
