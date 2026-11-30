# Handover: the live end-to-end training run (branch `scratch_run`)

> **Branch `lstm_scratch` (2026-11-30 evening): curriculum v2.** Start with `CURRICULUM_V2_PLAN.md`, then
> `AGENT_CONTEXT.md` section 0, `docs/RUN_GUIDE.md` (exact commands) and `CLAUDE.md`. Everything else in this folder
> describes run 1 (360-d MLP, S6 speed branches) and is history.


> **NEW AGENT? Read [AGENT_CONTEXT.md](AGENT_CONTEXT.md) first.** It is the living, always-current summary (state,
> what is running, rules, open decisions, event log) and is updated after every event. The files below are the detail.


Updated 2026-11-29 23:05 IST for the next agent, which is to see the run through to `final.pt`. Start here, then read
in this order:

| # | file | what it gives you |
|---|---|---|
| 1 | [STATUS.md](STATUS.md) | What is running now, every stage's result, gates, tonight's restarts |
| 2 | [OPEN_ITEMS.md](OPEN_ITEMS.md) | **The plan for what is not fixed (falls, speed), with triggers**, routine, what waits for the user |
| 3 | [RULES_AND_DECISIONS.md](RULES_AND_DECISIONS.md) | The user's binding rules and every decision with time and reason |
| 4 | [PLAN_AND_CURRICULUM.md](PLAN_AND_CURRICULUM.md) | The whole curriculum S0-S6 + final, every value traced to the config / code |
| 5 | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Why the run is reproducible as a procedure, its gaps, the rule for any further change |
| 6 | [S1_FALLS_DIAGNOSIS.md](S1_FALLS_DIAGNOSIS.md) | Why Terrain.py falls are high: the 10 kg corner payload + motor / sensor DR (ablation), not speed |
| 7 | [SELFCOL_DIAGNOSIS.md](SELFCOL_DIAGNOSIS.md) | Self-collision: 65 % stumble collapse (= fall mechanism), 14 % wheel-wheel at speed, 13 % thigh-trunk in turns |
| 8 | [INCIDENTS.md](INCIDENTS.md) | What went wrong, cause, fix, recovery |
| 9 | [TENSORBOARD.md](TENSORBOARD.md) | How the curves are built and read; the user's open complaint |
| 10 | [COMMANDS.md](COMMANDS.md) | Copy-paste commands: watch, stop, resume, gate, probes, ablations |
| 10b | [FINDINGS_2026-11-30.md](FINDINGS_2026-11-30.md) | All of 30 Nov's findings in one place (result, evaluation, bugs, speed, std, fine_tuning branch) |
| 10c | [SPEED_RESEARCH.md](SPEED_RESEARCH.md) | How to reach best_s2's 5.8-6 m/s under flipped braking: measurement, gait cause, literature, ranked branches |
| 11 | [FINE_TUNING_COMPAT.md](FINE_TUNING_COMPAT.md) | Review of the `fine_tuning` branch: conflicts and what to fix before fine-tuning |
| 12 | [scripts/](scripts/) | `fall_anatomy.py`, `stage_curves.py` |

Background: [`../E2E_PIPELINE_HANDOVER.md`](../E2E_PIPELINE_HANDOVER.md) (pipeline design, file-by-file changes, novelty),
[`../../TRAINING_PLAN.md`](../../TRAINING_PLAN.md) (the approved plan). Where they disagree, this folder is newer.
Repository guide for agents: [`../../../CLAUDE.md`](../../../CLAUDE.md).

## One-paragraph summary

One from-scratch PPO run (mjlab 1.5.3 + rsl_rl, 4096 envs, seed 42) trains the Dhav1w wheel-legged robot through
S0-S6 under the official XTerra leg curve (flipped braking) from iteration 0, driven by `train/run_pipeline.py run`
(reads only `configs/pipeline.yaml` and `dhav1w_constants.py`) as the systemd user unit `xt-e2e`, which resumes from
the last checkpoint after any crash or reboot. Every file it needs is inside the repository, including the
team-written Terrain.py (vendored unmodified in `third_party/xterra_ultimate_test/`).

- **Done:** S0 (53 / 288 falls), S1 (97 / 288, cap 4.19), S2 (84 / 288).
- **Running:** S3 motor / sensor ADR (since 22:45).
- **Not fixed yet:** falls (bar: best_s2 31 / 288) and speed (cap 4.19; raised only in S6). Plan in OPEN_ITEMS.md.
- **Expected end:** `final.pt` 2026-11-30 afternoon / evening.

## The plan for what is not fixed (full version with triggers: OPEN_ITEMS.md)

**Falls** (S2 selection 84 / 288; bar best_s2 31 / 288). Cause measured: Terrain.py's 10 kg corner payload,
worsened by motor / sensor variation (S1_FALLS_DIAGNOSIS.md).
1. S3 (running) trains the motor / sensor variation; switching it off in the evaluator halved falls. Judge S3 on its
   288-run selection vs S2's 84, not on 72-run gates.
2. If S3's selection is not clearly better (≥ ~70 / 288): re-run the Terrain.py ablation on the S3 winner, then test
   harder training obstacles (boxes are mostly 2-9 cm at the trained level vs Terrain.py's 10 cm; the policy recovers
   from trips ~10× worse than best_s2 at equal speed) as an offline branch judged on 288 runs; apply only at a stage
   boundary.
3. Beating best_s2 is not guaranteed; `final` compares on the same fresh seeds and flags "BAR NOT MET".

**Speed** (cap 4.19, flat top speed ~4.1 m/s).
1. Raised only in S6: +0.25 m/s steps 4.44 … 5.94, 500 iterations each, gated on falls, audit, 40 ms latency and
   front-rear wheel self-contacts.
2. Known risk: commanded above its trained cap, the policy at 0 kg often stops stroking and rolls at 3.1-3.7 m/s;
   each step must learn its new speed.
3. **P1, approved 23:20 and coded, not yet loaded (restart before S6 pending the user's go):** accept an S6 step only if its flat top speed at
   0 and 10 kg beats the previous accepted step's (the 3.44 m/s floor of `gates.min_top_speed_0kg` is too weak at
   caps of 4.7+). Code in `s6_accepts` / `run_s6` + test; orchestrator restart right after a checkpoint, before S6.
4. Realistic outcome if S6 goes well: ~5.2-5.7 m/s flat, ~+10 % obstacle cruise.

## Golden rules (details in RULES_AND_DECISIONS.md)

- **Ask the user before:** a training launch or restart that changes behaviour, any config or reward change, any
  commit or push. Building something is not permission to run it.
- **Diagnose first:** measured cause → offline validation (judge on 288 runs, not a 72-run screen) → the user's review.
- **Reproducibility:** change training only at a stage boundary, through `configs/pipeline.yaml` or code; log a
  `[decision]` / `[recovery]` line (`rp.log(st, ...)`, `rp.save_state(st)`) with the orchestrator stopped; restart only
  right after a checkpoint (save interval 100), never during a stage-end selection; check afterwards that the new run
  dir's `params/env.yaml` matches the previous segment.
- **Everything inside the repo:** Terrain.py only from `third_party/xterra_ultimate_test/` (`gates.terrain_dir`); never
  read or modify `~/interiit/xterra_ultimate_test`.
- **Limits:** ≤ ~14 CPU simulation workers in total (gates use 12, so 2 for anything else while training); never stop
  `xt-oneshot` or anyone else's job.
- **Scripts that call `terrain_headless.run_one` in-process:** it rewrites `sys.argv` (the Terrain.py command line);
  never write outputs to `sys.argv[...]` afterwards (that overwrote a gate export on 2026-11-29 22:36).
