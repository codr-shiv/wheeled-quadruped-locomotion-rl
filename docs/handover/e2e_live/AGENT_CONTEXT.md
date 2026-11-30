# AGENT CONTEXT: read this first (living file, updated after every event)

**Last updated: 2026-11-30 (evening) IST**, by the Claude Code session that built curriculum v2 on branch
`lstm_scratch` (build PC `/home/robotics/xterra_high_speed_challenge`, RTX A4000 16 GB, 20 cores, 23 GB RAM).

> **Branch `lstm_scratch_withoutcg`:** identical to `lstm_scratch` except two reward terms are removed in
> `configs/pipeline.yaml` (weight 0, so the builder leaves them out): `heading_drift` (heading hold) and
> `com_height_rate` (COM-height rate). `lateral_drift` (still gated by the yaw unlock), the vertical CG bound
> `com_height_bound` and the COM-height critic input stay. Run it with the same commands (`docs/RUN_GUIDE.md`).

## 0. CURRENT STATE: curriculum v2 (stateful LSTM), branch `lstm_scratch`

- **Plan:** `CURRICULUM_V2_PLAN.md` (this folder).
- **Exact commands:** `docs/RUN_GUIDE.md`.
- **Rules and architecture:** `CLAUDE.md` at the repo root.
- **What exists now:** the full v2 implementation (see CLAUDE.md "Architecture"). It is built, unit-tested (247
  passed, 1 skipped) and smoke-tested on the build PC. It is **NOT committed**: the user asks before commits.
- **The full run** will run on a different GPU with `train/launch.sh` (one script: preflight + systemd unit `xt-e2e`).
  Nothing has been launched for the full run.
- **User decisions 2026-11-30 (this session):**
  - stop the `abl_cg` ablation (done: its processes were killed, `logs/pipeline_abl_cg` was deleted);
  - build in this folder;
  - the LSTM takes a **60-d single frame** (memory replaces the 6-frame stack);
  - remove every run-1 training file and fallback (`logs/pipeline`, `logs/eval`, `logs/him_rsl_rl`, `baselines/`,
    `submission/`, root `final.pt` / `deploy.yaml`, `train/branches`, `adopt`, legacy tests): **start from scratch**;
  - **train up to 7 m/s, at least 5.5 m/s delivered with full stability and the 10 kg payload**;
  - the final run is done through a single script;
  - all smoke tests on this PC, the real run elsewhere.
- **Deviations from the plan text, with reasons:**
  - Forward cap 7.0 from S1 (user), not 5.5. Optional S6 dropped (S1 already trains to 7). The convergence stage is
    named S7 as in the plan.
  - Symmetry augmentation is off: rsl_rl raises for recurrent models.
  - Critic warm-up: new terms stay at their old weight (0) during the critic-only phase, then ramp.
  - The old S4Z stage is gone; the vertical CG bound is in every stage from S0.
- **Pipeline-review fixes** (`docs/handover/e2e_live/` pasted error): the LSTM architecture lives in
  `runners/policy.py`; README / `runners/README` / `export_final.py` describe the LSTM; `final.pt` works stateless-style
  at any batch size and has `reset_state(B)`; our sim2sim / eval wrappers call `reset_state(1)` per rollout. The
  vendored `_ps_dr.py` is untouched by rule; it works because forward() manages the state.
- **Benchmark (build PC):** 12.6–15.7 s/it at 4096 envs × 64 steps; simulation ~13 s, learning ~2 s; the GPU throttles
  at 95 °C. Stage caps total 28 000 iterations, which is too long here; re-benchmark on the run GPU.
- **Open decisions for the user:**
  - iteration budget vs time: each v2 iteration carries 2.7× the samples of a run-1 iteration;
  - slope / drift weight screens (plan 9.3);
  - vertical-CG weights (provisional: −10 / −1);

### Event log (v2)
- 2026-11-30 ~19:00: user stopped `abl_cg` (S0 gate 5500) and chose to build here.
- 2026-11-30 ~19:00–21:00: v2 implemented; tests 247 passed; LSTM S0 training smoke (512 envs) OK; benchmark at 4096
  envs; full-pipeline smoke run (`train/smoke_run.py`) started.
- 2026-11-30 19:17–20:56: **smoke run PASSED end to end** (S0 -> S1 -> S2 -> S3 -> S4 -> S5_25 / S5_40 -> S7 ->
  final -> export -> evaluation): every gate probe wrote output, stage-start critic warm-up + ramp ran in S1, forced
  drift unlock in S2, S4 guard fallback exercised, S7 std 0.25, final accepted S7, `final.pt` passed `--check`. Fixed
  on the way: export self-check inputs (a random lateral command above the clamp), stale 4.19 cap in
  com_height / track probes, forced-unlock warm-up reference value loss, S0 at-cap lane off, unlock off-by-one.
- 2026-11-30 ~21:00: user asked to commit + push `lstm_scratch`, and to create `lstm_scratch_withoutcg` (heading_drift
  and com_height_rate removed, config only).

---

# RUN 1 (scratch_run, 29–30 Nov): history only below this line

## 1. Project in brief
- Team 8914, xTerra high-speed challenge (Inter IIT Tech Meet 15). One blind PPO policy for the DHAV-Hy / Dhav1w
  wheel-legged quadruped: 50 Hz, 360-d obs (6 x 60 history), 16-d action (12 leg position targets, action scales hip
  0.125 / thigh 0.25 / calf 0.25 rad, + 4 wheel velocity targets, scale 5, clip 45 rad/s).
- Repo `/home/team8914/interiit/xterra_high_speed_challenge`, branch **`scratch_run`**.
  `PY=/home/team8914/miniconda3/envs/dhav/bin/python` (conda env `dhav`). RTX 4090 23 GB, 32 cores, 62 GB RAM.
- The policy is produced by ONE pipeline: `train/run_pipeline.py run` reading only `configs/pipeline.yaml` and
  `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, stages S0..S6 then `final` (systemd unit `xt-e2e`).
- Scoring: 25 % hidden sim eval, 60 % real-robot 100 m dash (standing start, grass, 2 attempts, a fall = no re-run),
  5 % novelty presentation, 10 % report. Organisers' gate first: stability, smoothness, no self-collision, tracking.
- Deadline: repo freeze Tue 1 Dec evening (from origin/fine_tuning docs; NOT confirmed by the user), submission 3 Dec.
  The organisers evaluate the latest commit.

## 2. Binding rules (user; also CLAUDE.md and RULES_AND_DECISIONS.md)
1. **Ask before** launching / restarting / stopping training, changing any config or reward, committing, pushing.
   Building something is not permission to run it. Push: "not now". Never commit `logs/him_rsl_rl` or the root PDFs.
2. **Diagnose before changing:** measured cause -> research -> offline validation (288 runs, not 72) -> user review.
3. **Reproducibility:** every training change via config / code at a stage boundary; offline tests are branches
   (`train/branches/`, `configs/branches/`, run names `branch_*`), never the pipeline lineage. Whatever ships must be
   reproducible by `run_pipeline.py run` (user 14:55: "add it to the curriculum itself").
4. **Motor:** official leg curve with **flipped braking** only (never the old DC-brake law, never a governor). Wheels
   on the DC law. Constants file = single source of truth (tests forbid literals like 3.44 / 38.71 in code: import them).
   **Never lower the stance.** Fall penalty -250 from S1.
5. **No anchoring / distillation from best_s2** (user 13:55: it is not reproducible from this repo).
6. **Compute:** <= 2 GPU trainings at once (~9 GB each), <= ~10 CPU sim workers total (PC crashed twice at 18),
   `OMP_NUM_THREADS=1` for sim workers. Never touch `xt-oneshot` (not ours) or `~/interiit/xterra_ultimate_test`.
7. Report results leading with regressions; watch every 20-25 min while things run.
8. **Organisers (Discord):** mean action std in training must end < 0.3 (12:41); logs must include TensorBoard files
   or a PDF of the main curves (12:41); "an actuator cannot hold peak torque for long" (15:08, sim2real).
9. **User's time box today:** speed results by 16:30, never after 17:00; then the user does FINE-TUNING. Speed
   target 5.3-5.5 m/s flat.

## 3. Shipped baseline (committed in 44c992e)
- `final.pt` (root) = `submission/final.pt` = S5@4.19 = S4 checkpoint 1500 (`logs/pipeline/S4/selected/model_1500.pt`,
  called "S5 winner" below) with a 4.19 m/s forward clamp. 288 broad runs (seeds 200-295): **9/288 falls**, cruise
  3.93, same-side wheel contacts 17 (probe at 4.44), flat top 4.24/4.31 (0/10 kg). Fresh seeds 300-495: 16/576
  falls, cruise 3.89 (best_s2 raw 26/576, 3.51). Audit 281/307. 40 ms latency 77/144 falls. **Mean action std 1.58.**
- Pipeline finished 07:43 (`xt-e2e` inactive; on reboot `run` sees `state.final` and does nothing).

## 4. What was learned today (measured)
**Speed** (SPEED_RESEARCH.md; probes `logs/pipeline/S6/speed_compare/`, `logs/branches/eval/quick/`):
- best_s2 / p1_300 (old lineage) reach 5.87 / 5.75 m/s flat under FLIPPED braking too (= DC brake): the old speed is
  a trained gait (long, slow thigh stroke: 3.2 Hz, thigh amplitude 0.35 at ~4.9 m/s), not the old motor law.
- Fixed cap 5.5 alone (G: + ACS command scheduling + anchor 0.3; H: anchor 0.1) gives ~5.0-5.24 m/s and stalls:
  rear knee at its zero-torque speed, short fast stride (3.6-3.9 Hz, amplitude ~0.25).
- **thigh_drive reward (branch I) breaks the wall:** I model_100 5.51, model_200 5.46 m/s flat at cmd 5.5 (0 kg),
  ~4.9-5.1 at 10 kg; thigh amplitude 0.24 -> 0.31.
- Knee penalties (branches B, B2) remove thrust (knee near its limit is > 90 % propulsive): rejected.

**Stability of the speed candidates:**
| policy | flat @ cmd 5.5 0/10 kg | falls | obstacle cruise | wheel contacts |
|---|---|---|---|---|
| S5 winner = final.pt | 3.79 / 3.72 (gives up above 4.19) | 9/288 | 3.93 | 17 |
| G model_600 (288 runs) | 4.73 / 4.58 (best 4.89 @ cmd 5) | 10/288 | 3.66 (lower) | 41 (up) |
| I model_200 (72-run screen) | 5.46 / 4.94 | 6/72 | 3.94 | - |
| H model_500 (72-run screen) | 5.24 / 4.99 | 8/72 | 3.77 | - |
(72-run screens use seeds 200-223, cap 5.5; S5 winner ~5/72 on that screen.)

**Sustained torque** (`train/eval/torque_rms_probe.py`, `logs/branches/eval/torque/torque_rms.json`, 24 s flat run):
thigh RMS (motor side, worst leg) final.pt@4.19 11.5 N.m (9 % of time > half of the 38.7 N.m peak), G600@5.5 14.1
(15 %), **I m200@5.5 18.3 (30 %)**; 100 m from standstill: I 20.6 s, G600 23.2 s. The organisers' continuous torque
rating is unknown (not in the constants file); I's speed costs ~60 % more sustained thigh torque.

**Action std** (STD_CONVERGENCE.md): convergence v1 (`branch_conv_final`: std 1.58 -> 0.25 over 500 it, anchor 0.1
scaled by the REFERENCE std, entropy 0, 1000 it) -> **82/288 falls**. Same 72 runs per checkpoint: m100 5, m300 8,
m500 12, m700 6, m999 18. **m700's 288-run eval: 30 falls in the first 218 runs (~14 %) -> also fails.** Causes:
(1) at low std the anchor is ~40x too weak vs PPO's 1/sigma^2 pull, so the mean drifts (anchor loss 0.029 -> 0.059);
(2) the big exploration noise (thigh ~0.22 rad, wheel ~16 rad/s per step at std 1.58) was the robustness training.

## 5. Running now (15:58) - `systemctl --user list-units --type=service --all 'xt-*'`
| unit | what | expected |
|---|---|---|
| `xt-branch-H` | branch H: S5 winner, cap 5.5, anchor 0.1, 1000 it, run `branch_s6_H_cap55`, log `logs/branches/branch_s6_H_cap55.log` | 941/1000 at 15:53, ends ~15:58 |
| `xt-branch-I` | branch I: from G model_600, + thigh_drive (w 3, cap 0.6) + ACS, anchor 0.1 to the S5 winner, cap 5.5, 700 it, run `branch_s6_I_thigh` | 625/700 at 15:53, ends ~16:05 |
| `xt-branch-H-eval` / `xt-branch-I-eval` | `train/branches/eval_when_done.sh`: wait for model_999 / model_699, then eval_planB (cap 5.5, 5 workers: export, ww_probe, 288 broad runs, speed probe) + speed probe 5.0/5.5/6.0 -> `logs/branches/eval/<run>/`, logs `logs/branches/eval_H.log`, `eval_I.log` | H ~16:25, I ~16:35 |
| `xt-conv700-eval` | 288-run eval of conv v1 model_700 -> `logs/branches/eval/branch_conv_final_m700/`, log `logs/branches/eval_conv700.log` | ~16:05 (failing: ~14 %) |
| `xt-conv2-smoke` | waits for xt-branch-H to end, then `train/branches/launch_conv2.sh` smoke run: final.pt policy, S4 env, std anneal 20 it, 50 it, run `branch_conv2_smoke`, log `logs/branches/branch_conv2_smoke.log` | ~16:00-16:05 |
| `xt-branch-conv-E-eval` | leftover, waits for branch E which never ran: harmless; can be stopped (`systemctl --user stop`) | - |
| `xt-e2e-tb`, `xt-e2e-tbsync` | TensorBoard :6006 (merged pipeline curves) | keep |
| `xt-e2e` | pipeline orchestrator, finished | do NOT start without the user |
| `xt-oneshot` | not ours, auto-restarting | never touch |
Stopped today (do not restart): branches D, D+C (degrading), E (never started), G (stopped at model_600 by the user's
go, plateau), convergence v1 (finished). `logs/branches/eval/I_latest/` (15:46) was NOT made by this agent (probably
the user exporting I's latest checkpoint): leave it.

**Smoke-test check (when xt-conv2-smoke ends):** the log must show `[INFO] AnchoredPPO: beta=0.3`, warm start from
S4 model_1500, 50 iterations, `std_schedule_mean` falling to 0.25 by ~it 20, `act_perturb_sigma` > 0 rising, no
Traceback, falls / self-collision not exploding. Then report it to the user.

## 6. Results table and how to read results
```bash
cd /home/team8914/interiit/xterra_high_speed_challenge; PY=/home/team8914/miniconda3/envs/dhav/bin/python
$PY train/branches/summarize_planB.py branch_s6_control branch_s6_G_acs_m600 branch_s6_H_cap55 branch_s6_I_thigh branch_conv_final branch_conv_final_m700
grep -a 'Learning iteration' logs/branches/<run>.log | tail -1        # training progress
$PY train/eval/fall_diagnosis.py "A=logs/branches/eval/<tag>/terrain288.json"   # falls by corner / trip / roll
```
References printed by summarize_planB: S5 winner 9/288, cruise 3.93, 17 contacts, 4.24/4.31. Pass rule agreed with the
user for speed candidates: **flat >= 5.3 m/s at 0 kg AND falls/288 not clearly worse than 9 (Wilson CI)**; also look
at wheel contacts (organisers' self-collision gate), cruise, 10 kg speed, sustained torque. Note: the ww_probe of a
cap-5.5 branch is not like for like with the reference's 4.44 probe.

## 7. What to do next (in order)
1. ~16:00-16:05: check the conv2 smoke test (section 5) and conv700's final number; report both.
2. ~16:25-16:35: report H and I (288 runs, speed 5.0/5.5/6.0 at 0/10 kg, wheel contacts), leading with regressions;
   recommend the fastest candidate that passes. Expected: I is the lead (5.5 m/s), H second, G600 the ~5.0 fallback,
   final.pt the safe fallback. Mention I's sustained-torque cost and suggest asking the organisers for the continuous
   torque rating / thermal time constant.
3. The user then fine-tunes (FINE_TUNING_COMPAT.md: never with the old code of the `fine_tuning` branch; its
   reward-group method can be ported as a pipeline stage). Order agreed: speed -> fine-tune -> convergence (LAST) -> final.
4. Convergence v2 on the final candidate (after fine-tuning), with the user's go:
   `train/branches/launch_conv2.sh <run> <candidate ckpt> <config> <task> <cap> <carried> [anneal 1000] [iters 1200]
   [beta 0.3] [perturb 1.0]` (examples in its header: branch I uses configs/branches/s6_I_thigh.yaml, task E2E-S6,
   cap 5.5, logs/pipeline/S5/carried_ranges.json). Judge every 100 it on 72 runs and at the end on 288 runs + 40 ms;
   alternative: self-distillation (rsl_rl `algorithms/distillation.py`) then short PPO (STD_CONVERGENCE.md 4A).
5. Make the chosen recipe official in the pipeline (user's word, orchestrator stopped): `configs/pipeline.yaml`
   `s6_mode: fixed` with the winning phases (already written: S6_G 601 it take_last -> S6_I 700 it; H as one-phase
   alternative), archive `logs/pipeline/S6*` + `logs/pipeline/final` and their run dirs OUT of `logs/him_rsl_rl`,
   remove `S6*` / `final` from `logs/pipeline/state.json`, `[decision]` line, `systemctl --user start xt-e2e`
   (SPEED_RESEARCH.md section 9). A convergence stage must be added to the pipeline the same way once v2 works.
6. Commit only on the user's word (nothing since 569f194 is committed; list in section 9). Consider removing the stray
   `hf.npy` from 569f194. README still says "interim"; report / presentation PDFs; TensorBoard PDF of main curves.

## 8. Open decisions for the user
1. Which speed candidate (after H / I results), and whether its sustained-torque cost is acceptable.
2. Whether to switch the pipeline to `s6_mode: fixed` and re-run S6 + final (~2.5-3 h GPU).
3. Convergence v2 full run on the chosen candidate (after the smoke test and fine-tuning).
4. Ask the organisers: continuous torque rating / thermal limits; exact meaning of "std in training < 0.3".
5. Commit / README / report / presentation; confirm the freeze date.
6. Latency robustness (final.pt 53 % falls at 40 ms) - not addressed today.

## 9. Code and files changed today (uncommitted; 176 tests pass: `OMP_NUM_THREADS=1 $PY -m pytest -q tests/`)
- `xterra_loco/mjlab/tasks/velocity/mdp/commands.py`: `DeployRampVelocityCommand._acs_clip` + cfg `acs_delta`,
  `acs_floor` (adaptive command scheduling; off by default).
- `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py`: `thigh_drive`, `thigh_drive_value`, `THIGH_ZERO_SPEED`
  (plus the morning's knee_headroom, self_contact_onset, lateral_wheel_offset).
- `xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`: S6 hooks `command.acs`, `reward.thigh_drive`;
  `phase_overlay` / `_deep_merge` (XT_E2E_PHASE).
- `xterra_loco/mjlab/rl/anchored_ppo.py`: std anneal (`XT_STD_ANNEAL`), convergence v2 options `XT_ANCHOR_SCALE`
  (ref | current | number), `XT_STD_TIMING` (before | after), `XT_ACT_PERTURB` (k), `act()` override. All off by default.
- `train/run_pipeline.py`: `run_s6_fixed`, `s6_fixed_phases`, `s6_phase_env`, `run_stage(env_extra, take_last)`,
  `stage_env(env_extra)`, `s6_mode` dispatch in `run_s6`.
- `configs/pipeline.yaml`: `s6_mode: steps` (as run) + `s6_fixed` block (OFF until the user switches).
- Branch configs `configs/branches/s6_{G_acs,H_cap55,I_thigh,F_best_s2_anchor(rejected),D_*,knee_*}.yaml`.
- Branch scripts `train/branches/`: `launch_speed_branch.sh` (XT_BRANCH_START override), `launch_conv2.sh`,
  `eval_when_done.sh`, `eval_G_when_ready.sh`, `run_H1000_after_conv.sh`, `run_H_after_conv.sh` (superseded), plus the
  morning's launch_conv.sh, eval_* and run_* scripts.
- Tools: `train/eval/torque_rms_probe.py` (sustained torque), `fall_diagnosis.py`, `knee_work_probe.py`.
- Tests: `tests/test_speed_branches.py`, `tests/test_convergence_v2.py` (+ morning tests in test_p3_latency_steps.py).
- Docs: this file, SPEED_RESEARCH.md, STD_CONVERGENCE.md, FINDINGS_2026-11-30.md, FINE_TUNING_COMPAT.md,
  SPEED_PUSH_PLAN.md, README.md (index), root CLAUDE.md (rewritten 13:20).
- Data in git-tracked paths: `logs/pipeline/S6/{speed_compare,fall_diag,knee_work}/`. Branch logs / evals live in
  `logs/branches/` (git-ignored) and run dirs in `logs/him_rsl_rl/` (git-ignored).

## 10. Gotchas learned the hard way
- `run_dirs()` globs `*_e2e_<TAG>*`: to archive a run, MOVE it out of `logs/him_rsl_rl` (renaming in place once made
  a re-run resume from the archive; names containing ABORTED are ignored).
- `--max_iterations N` saves `model_<N-1>.pt` (500 -> model_499; S6_G uses 601 to end at model_600).
- The env builder reads `XT_E2E_CONFIG` once at import; tests patch `E.CONFIG_PATH`. `XT_E2E_PHASE` selects an s6_fixed
  overlay; an unknown phase exits.
- Python loads code at process start: editing code does not affect running trainings / the orchestrator.
- Never edit a bash script while it runs (bash reads incrementally): write a new script and swap units (done for H).
- A queued script redirecting into a log file truncates a live log of the same name.
- `pgrep -f "<pattern>"` also matches your own shell command.
- Training-side numbers are not comparable across envs / stages and can look BETTER while Terrain.py gets worse
  (convergence v1); judge on 288 broad runs. 72-run screens are coarse (conv m700 6/72 vs ~14 % over 288).
- Speed probe = flat ground, unclamped export, `train/eval/speed_probe.py`; a policy commanded above its trained cap
  often slows down (gives up stroking).
- The latency sweep's "0 ms" row = zero delay (Terrain.py default is 1 ms).
- Monitor tool expires every 30 min; background `until` loops + task notifications are more reliable.
- Constants test (`tests/test_constants_consistency.py`) fails on literals like 38.71 in any .py: import from
  `dhav1w_constants` (e.g. `XT_PLATEAU`, `XT_ZERO_SPEED`, `KNEE_REDUCTION`, `WHEEL_ROLL_LIMIT`).

## 11. Operating commands (more in COMMANDS.md)
```bash
systemctl --user list-units --type=service --all 'xt-*'                 # what runs
systemctl --user stop <unit>                                            # stop (ask the user first for trainings)
systemd-run --user --unit <name> --working-directory=$PWD -p MemoryMax=24G /bin/bash -c "<cmd> > <log> 2>&1"
# speed probe (flat, 0/10 kg) of a checkpoint:
$PY scripts/export_deploy.py <model.pt> --out <dir> --lat-acc 2.943 [--vx-max 5.5]
OMP_NUM_THREADS=1 $PY train/eval/speed_probe.py <dir>/final_unclamped.pt --cmds 5.0 5.5 6.0 --payloads 0 10 --workers 3 --actuator-model xterra2026 --out <probe.json>
# quick 72-run stability screen (clamped export):
OMP_NUM_THREADS=1 XT_ACT_LAW=xterra2026 $PY train/eval/terrain_broad.py --models <dir>/final.pt --seeds 24 --seed0 200 --scen cruise55 stopgo steer4 --workers 3 --out <q72.json>
# full 288-run evaluation of a branch checkpoint:
train/branches/eval_planB.sh <ckpt> <tag> 5 <cap>
# sustained torque over a 24 s run:
OMP_NUM_THREADS=1 $PY train/eval/torque_rms_probe.py NAME=<dir>/final_unclamped.pt --cmds 5.5 --payloads 0 10 --workers 3 --out <json>
# log a pipeline decision (orchestrator stopped):
$PY - <<'EOF'
import sys; sys.path.insert(0, "train"); import run_pipeline as rp
st = rp.load_state(); rp.log(st, "[decision] <who, when, what, why>"); rp.save_state(st)
EOF
```

---

## 12. Event log since the run finished (newest last; append here)
- 07:43 `final.pt` exported (S5@4.19). 07:50 STATUS / OPEN_ITEMS updated.
- 10:13 commit `44c992e` (user's go). Phase 0 diagnosis (knee limit, wheel-contact geometry, unfair selfcol check).
- 10:42 branch B + control launched; 11:02 control moved to parallel. 11:20 B finished -> REJECTED (cruise 1.34).
- 12:20 B2 launched; 12:45 B3 (positive knee work) dropped after `knee_work_probe`; control evaluated: 122/288.
- 12:30 fall diagnosis (self-collision termination hides falls). 12:36 D launched; B2 stopped (user). 12:38 D+C
  launched (user's hip idea, weight 1.0 from measured lateral offsets: median 3.4 cm at > 4 m/s).
- ~12:57 constrained_test analysed (section 7b).
- 12:40 E queued. ~12:42 organisers' std < 0.3 guideline relayed; ours 1.58. ~12:48 convergence branch built and
  queued first (user). ~12:50 user's fine-tuning kit reviewed (section 7). 12:55 this living handover file written
  (user's request).
- 13:08 fine_tuning branch reviewed in depth -> FINE_TUNING_COMPAT.md.
- 13:11 all findings consolidated into FINDINGS_2026-11-30.md (user's request); porting the fine-tune mechanism: not now.
- 13:15 D / D+C training trends show steady DEGRADATION (task 0.1); confirming screen interrupted by session end.
- 13:21 task list (section 0) added; forked session (user's request: keep the handover current before limits).
- 13:23 section 0b (unfinished / interrupted work) added at the user's request.
- 13:25 quick screen partial: control m400 4/72 falls, cruise 4.16; D m400 4/38, cruise 3.93 (D slower).
- 13:25 D and D+C NOT improving: training error 0.77->1.83, falls 0.07->0.20, self-contact cost growing; quick 72-run test at model_400: control 4/72 4.16 m/s, D 5/72 3.93, D+C 7/72 4.01. Recommended stopping D, D+C, cancelling E, starting convergence now (awaiting the user).
- 13:30 D and D+C no longer running; E not started. Convergence branch `branch_conv_final` running (`xt-branch-conv`,
  started 13:27, it 69/1000 at 13:30; eval queued in `xt-branch-conv-E-eval`). User (13:3x): keep it running as an
  offline feasibility test; the convergence step that ships stays LAST (after speed + fine-tune, before `final`).
  Organisers' logs rule re-confirmed: per-stage tfevents (30 files, 189 MB, none > 50 MB) are committed; a curves PDF
  is optional (offered, not built).
- ~13:45 Speed research (user: reproduce constrained_test's 5.8-6 m/s under the NEW law only) -> SPEED_RESEARCH.md.
  Measured (speed probe, logs/pipeline/S6/speed_compare/): best_s2 5.87 m/s and p1_300 5.75 m/s flat at cmd 6.0 under
  FLIPPED braking, identical to DC braking -> the braking law does not limit flat speed; the old speed is a trained
  gait (long low-frequency stroke: 3.2 Hz, thigh amp 0.35, rear knee 0.87 at 4.9 m/s vs our control 3.7 Hz, 0.25,
  1.11). Proposed branches F (anchor to best_s2, cap 5.5 + at-cap lane) and G (cap 5.5 + ACS commands + anchor 0.3);
  nothing launched; awaiting the user.
- ~13:50 Branches F and G PREPARED, not launched (user: "Prepare F and G"): `train/branches/launch_speed_branch.sh`,
  `configs/branches/s6_{F_best_s2_anchor,G_acs}.yaml`, ACS clip in `mdp/commands.py` (off by default), wiring in
  `e2e_env_cfg.py` (S6, only with `command.acs`), `tests/test_speed_branches.py`; 162 tests pass. Commands in
  SPEED_RESEARCH.md section 7. GPU: one slot free now (conv running, ends ~14:15). Awaiting the user's go to launch.
- ~13:55 User: F rejected (best_s2 not reproducible, no anchoring to it). Speed work time-boxed to 16:00 today, then
  fine-tuning (so: no re-run from S1). G still awaiting the go.
- 13:56 User go ("launch everything fast"): branch G LAUNCHED, unit `xt-branch-G` (run `branch_s6_G_acs`, log
  `logs/branches/branch_s6_G_acs.log`; cap 5.5, ACS delta 1.0 floor 3.44, self-anchor 0.3, 1000 it, ~15:00).
  Auto-evaluation unit `xt-branch-G-eval` (`train/branches/eval_G_when_ready.sh`: eval_planB at cap 5.5 with 5 workers
  + speed probe 5.0/5.5/6.0 -> `logs/branches/eval/branch_s6_G_acs/`, ~15:30). Decision at 16:00: G as fine-tune base
  if flat >= 5.3 m/s and falls/288 near 9, else final.pt.
- 14:10 User: "other options in parallel, need 5.3-5.5 by 4 pm". Branch H queued: unit `xt-branch-H`
  (`train/branches/run_H_after_conv.sh`: starts when `xt-branch-conv` ends, ~14:20), config `configs/branches/s6_H_cap55.yaml`
  (= pipeline), S6 fixed cap 5.5, anchor 0.1 to S5 winner, NO ACS, 800 it (ends ~15:10) = max-speed bet. Auto-eval
  `xt-branch-H-eval` (`train/branches/eval_when_done.sh`, 5 workers, cap 5.5 + probe 6.0) ~15:40. GPU full (G + H);
  no third training possible.
- 14:11 User: results by 16:30, never after 17:00. H changed to 1000 it before it started (units re-created:
  `train/branches/run_H1000_after_conv.sh`, eval waits for model_999). Expected: H trains ~14:20-15:20, results ~15:55.
- 14:30 G model_300 checks (logs/branches/eval/quick/): flat speed (unclamped) 4.64 / 5.03 / 4.66 / 4.42 m/s at cmd
  4.5 / 5.0 / 5.5 / 6.0 (0 kg; final.pt best 4.55) -> speed up, not yet at 5.5; same short fast stride (3.6 Hz).
  Quick broad screen 72 runs at cap 5.5: 5/72 falls (cruise 3, stopgo 1, steer 1) ~ S5 winner gate 5/72, control
  m400 4/72. Convergence training done (999), its eval running. H started 14:21.
- 14:38 CONVERGENCE BRANCH FAILED (regression): branch_conv_final (final.pt policy, std -> 0.25 over 500 it, entropy 0,
  self-anchor 0.1, cap 4.19, 1000 it; mean std 0.25 reached) -> 82/288 falls (23.6-33.9 %) vs final.pt's S5 winner
  9/288; cruise 3.65 vs 3.93; ww contacts 20 vs 17; top 4.25/4.24 (same); rear knee p95 0.79. Std reduction as built
  destroys robustness: needs a diagnosis before any further attempt (std guideline < 0.3 still open). Not shipped.
- 14:45 G at 595/1000 (training metrics flat since it 200: err ~1.14, selfcol ~0.5, wide ~0.40). H at 233/1000
  (err 1.46, wide 0.29: harder, no ACS).
- 14:49 Speed probes (unclamped, flat, 0 kg; logs/branches/eval/quick/): G model_600 4.44/4.89/4.73/4.58 at cmd
  4.5/5.0/5.5/6.0 (model_300 was 5.03 at 5.0: PLATEAU since ~300); H model_200 4.64/4.94/4.85/4.68. Both hit the same
  wall ~4.9-5.0 m/s: rear knee p95 1.17-1.20 of its zero-torque speed, short fast stride 3.6-3.9 Hz, thigh amp 0.22-0.26
  (best_s2: 3.2 Hz, 0.35 at the same speed). Cap / commands alone do not change the stroke type. Proposed to the user:
  stop G (plateaued), evaluate G model_600 now, use the slot for a stroke-shaping branch (lower stride frequency /
  larger thigh amplitude above the wheel limit) from G model_600. Awaiting the go.
- 14:51 User go ("Yes, try it"): G STOPPED at model_600 (plateau); G model_600 evaluated now (unit xt-branch-G600-eval,
  eval_planB cap 5.5, 5 workers, tag branch_s6_G_acs_m600, ~15:25). Branch I LAUNCHED 14:52 (unit xt-branch-I, run
  branch_s6_I_thigh, config configs/branches/s6_I_thigh.yaml = G + reward.thigh_drive {weight 3, cap 0.6}: +mean over
  thighs of min(|dq|/24.3, 0.6) while cmd > 3.44; warm start G model_600 via XT_BRANCH_START, anchor 0.1 to the S5
  winner, cap 5.5, 700 it, ~15:40); auto-eval xt-branch-I-eval (~16:15). Code: deploy_terms.thigh_drive(_value),
  e2e_env_cfg S6 hook (only with reward.thigh_drive), launcher START override; 164 tests pass. Calibration: thigh
  |dq|/w0 p50 ~0.18-0.20 at 5 m/s for G and best_s2, best_s2 0.28 at 5.87 m/s -> term ~0.55-0.85 /s x weight.
  Risk: exploration noise (std ~1.66) inflates the term in training (B's lesson); cap 0.6 bounds it.
- 14:57 User: "add it to the curriculum for reproducibility". Done, OFF by default: configs/pipeline.yaml `s6_mode:
  steps` (unchanged run) + `s6_fixed` (cap 5.5, phases S6_G 601 it take_last -> S6_I 700 it; H as alternative);
  orchestrator run_s6_fixed + phase overlay (XT_E2E_PHASE); 170 tests pass. Switch procedure in SPEED_RESEARCH.md s9.
  Timing at 14:57: H 353/1000 (ends ~15:50, results ~16:25), I 41/700 (ends ~16:00, results ~16:30), G600 eval running
  (~15:25).
- 15:09 I model_100 (thigh_drive) flat speed: 5.25 / 5.51 / 5.24 m/s at cmd 5.0 / 5.5 / 6.0 (0 kg), 5.07 / 5.09 / 4.78
  (10 kg); thigh amplitude 0.24 -> 0.31, thigh p95 0.38-0.43 (G600 ~0.35): the thigh lever WORKS for speed (target 5.3-5.5
  reached at 0 kg). Robustness not yet measured. G600 288-run eval partial: 9 falls / 235 runs (cruise 8/96, stopgo 1/96,
  steer 0/43). H 477/1000, I 167/700.
- 15:15 Organisers (Discord 15:08): "an actuator cannot hold peak torque for long" (sim2real gap). We do NOT model it
  (no continuous / thermal rating in dhav1w_constants; only the peak torque-speed curve + soft_torque_limit -5 above 75 %
  of available leg torque). Speed-probe numbers (fractions of the torque AVAILABLE at the current speed, flat): leg
  mechanical power final.pt 188 W @4.55, G600 223 W @4.73, best_s2 286 W @5.36, I m100 316 W @5.51 (+68 % vs final);
  I's calf at p95 1.00 of available (11 % of samples saturated); wheels on the DC line 100 % of the time for EVERY
  policy (at 0.89 of no-load speed, so low absolute torque). Proposed (not done): ask organisers for continuous torque /
  thermal time constant; measure RMS absolute torque per joint over a 20 s (100 m) run for final / G600 / I; if needed,
  an I^2t derating in the actuator model (constants file) or an RMS-torque penalty, as a curriculum stage.
- 15:11 G600 288-run eval: 10/288 falls (1.9-6.3 %; S5 winner 9), cruise 3.66 (S5 winner 3.93: LOWER), same-side wheel
  contacts 41 (S5 winner 17 at cap 4.44; G600 probed at 5.5, not like for like but a clear rise), top 4.89/4.74.
- 15:13 Speed probes (flat, 0/10 kg, cmd 5.5): I model_200 5.46 / 4.94 (cmd 5.0: 5.23 / 5.03); H model_500 5.24 / 4.99.
  H 529/1000, I 219/700.
- 15:13 Sustained torque (new tool train/eval/torque_rms_probe.py; logs/branches/eval/torque/torque_rms.json; 24 s flat
  run, motor-side RMS worst leg / worst 5 s window / % time > 50 % of 38.7 N.m peak): thigh final@4.19 11.5/12.6/9 %,
  G600@5.5 14.1/14.9/15 %, I m200@5.5 18.3/19.9/30 % (10 kg 17.4/19.0/31 %); calf (motor side) 8.8 -> 11.4 (13.4 @10 kg);
  hip ~8-11; wheels 2.5-3.8 N.m (of 14). 100 m from standstill: I 20.6 s, G600 23.2 s (0 kg).
  Started quick 72-run screens of I model_200 and H model_500 (3 workers each) -> logs/branches/eval/quick/*_q72.json.
- 15:20 Quick 72-run broad screens (cap 5.5, seeds 200-223): I model_200 6/72 falls (cruise 3/24, stopgo 2, steer 1),
  cruise v_mean 3.94; H model_500 8/72 (4/3/1), 3.77; G model_300 5/72, 3.44 (references: S5 winner gate 5/72, control
  m400 4/72). I = fastest and not clearly less stable on this coarse screen; 288-run evals decide (~16:25-16:30).
  H 613/1000, I 301/700.
- 15:35 Std analysis -> STD_CONVERGENCE.md. Conv checkpoints on the same 72 runs: m100 5, m300 8, m500 12, m700 6,
  m999 18 falls: collapse happens late at constant std 0.25 = mean DRIFT (anchor normalised by the reference std 1.58
  becomes ~40x too weak vs PPO's 1/sigma^2 signal; anchor loss 0.029 -> 0.059). Plan: mean-space anchor at current std +
  action-perturbation DR (old noise magnitude) + slower anneal + short hold, or self-distillation (rsl_rl Distillation)
  then short PPO. conv model_700 (std 0.25) 288-run eval started: unit xt-conv700-eval, tag branch_conv_final_m700, ~16:05.
  H 759/1000, I 443/700.
- 15:46 Convergence v2 built (STD_CONVERGENCE.md s6): anchored_ppo XT_ANCHOR_SCALE=current, XT_STD_TIMING=after,
  XT_ACT_PERTURB=k (defaults off); train/branches/launch_conv2.sh; tests/test_convergence_v2.py; torque probe now imports
  XT_PLATEAU (constants rule). 176 tests pass. Not run: needs the user's go for a 50-it smoke run then the full branch.
- 15:45 User go: convergence v2 SMOKE test queued (unit xt-conv2-smoke: waits for xt-branch-H to end, then launch_conv2.sh on final.pt's policy, S4 env, anneal 20 it, 50 it, run branch_conv2_smoke, log logs/branches/branch_conv2_smoke.log). Check: act_perturb_sigma / std_schedule_mean / anchor logged, no errors.
- 15:53 conv v1 model_700 288-run eval partial: 30 falls / 218 runs (~14 %) -> fails like model_999; v1 recipe dead.
- 15:58 AGENT_CONTEXT.md rewritten end to end (user's request); previous version backed up in the session scratchpad.
- 16:01 Verified (user's request): the only GPU training running is the convergence v2 SMOKE test (`xt-conv2-smoke`,
  run `branch_conv2_smoke`, PID 296853, task E2E-S4, warm start + AnchoredPPO beta=0.3 on S4 model_1500, env
  XT_STD_ANNEAL=0.25,20, XT_ENTROPY_COEF=0, XT_ANCHOR_SCALE=current, XT_STD_TIMING=after, XT_ACT_PERTURB=1.0). At it
  22/50: mean action std 1.58 -> 0.25 (reached by it ~20 as planned), act_perturb_sigma 1.55, anchor loss 0.12-0.14,
  no Traceback. H (model_999) and I (model_699) trainings finished; H eval running (ww_probe), I eval queued.
  conv v1 model_700 final: 37/288 falls (9.5-17.2 %) -> fails.
- 16:02 Branch I training DONE (model_699, 1:03:46); H done (model_999). Their evals (xt-branch-H-eval / -I-eval) at
  ww_probe, 288 runs + speed probe follow (~16:25-16:35). conv2 smoke at it 37/50.
- 16:12 User: "focus on the reproducible part: put G (first 600 it) then I directly after S5 in the curriculum, and
  append I's logs to the overall curves". Checked (no changes made): pipeline `s6_fixed` phases S6_G/S6_I == the real G/I
  runs (env.yaml of G and I differ only by thigh_drive; tests TestS6FixedMode; anchors 0.3/0.1 to S4 model_1500 = S5
  winner; warm chain S5 -> G m600 -> I; seed 42; carried ranges S6_G == S5 (G's ADR = S5 carried), cap 5.5).
  Caveats: G's tfevents run to it 656 (stopped after model_600) -> must be cut at 600; I's mean action std ends 1.83.
  Proposed: an `adopt` path in run_pipeline (record the real G/I run dirs as S6_G/S6_I, pipeline's own gates /
  selection / s6_accepts / final), vs a full re-run with s6_mode: fixed (~2.5-3 h GPU). Awaiting the user's choice;
  nothing touches the G/I run dirs while the I/H evals read them.
- 16:14 conv2 SMOKE test finished (50/50, no Traceback; std 1.58 -> 0.25 by it 20, act_perturb 1.55): mechanism works,
  robustness not measured.
- 16:15 User: "Adopt G and I runs" + "curriculum and train script end to end, fully reproducible". DONE (16:16):
  * `configs/pipeline.yaml` `s6_mode: fixed` (S5 winner -> S6_G 601 it take_last -> S6_I 700 it, cap 5.5);
    `tests/test_speed_branches.py` test now expects fixed. `run_pipeline.py plan` prints the S6 phases.
  * New `run_pipeline.py adopt <S6 phase> <run_dir> <train log>` + `train/adopt_check.py`: refuses unless the run's
    params/env.yaml + agent.yaml equal the phase's rebuilt configs (only num_envs/run_name/max_iterations ignored),
    the warm start and anchor reference are sha256-identical to the phase's, anchor beta matches, and model_<iters-1>
    exists. run_stage of an adopted phase: no trainer, checkpoints > upto invisible, gates / take_last / selection /
    freeze as usual; freeze copies tfevents truncated at upto (`truncate_events`) + the branch log as console.log.gz;
    tb_sync cuts adopted runs at upto (G's events go to 656). tests/test_adopt.py (12); 188 tests pass.
  * Archived: logs/pipeline/S6_4.44, logs/pipeline/final and run dir 2026-11-30_05-15-08_e2e_S6_4.44 ->
    logs/pipeline/_superseded_20261130_s6_steps_mode/; state: S6_4.44 + final removed, S6 reset; backup
    logs/pipeline/state.json.pre_adopt_20261130. [decision] lines logged.
  * Adopted S6_G = branch G (0-600) and S6_I = branch I (0-699): all checks passed. xt-e2e-tbsync restarted (new code).
  * NOT started yet: `systemctl --user start xt-e2e` (gates S6_G 500/600, S6_I 500/699, selection, s6_accepts,
    final on fresh seeds; CPU ~1.5-2.5 h, 8 workers) waits for the H / I evals to free the CPU (<= 10 workers).
- 16:17 REGRESSION (partial 288-run evals, cap 5.5): I 26 falls / 221 runs (~12 %; cruise 19, stopgo 7, steer 0),
  cruise 3.93; H 38 / 241 (~16 %), cruise 3.68. S5 winner 9/288. The pipeline's s6_accepts will likely reject S6_I
  -> final would stay S5@4.19. Reported to the user before starting xt-e2e.
- 16:25 User go: convergence v2 1k test LAUNCHED, unit xt-conv2-1k, run branch_conv2_1k (S4 model_1500 = final.pt policy,
  S4 env, cap 4.19, anneal std -> 0.25 over 700 it, 1000 it total, anchor 0.3 scale current, perturb 1.0, entropy 0),
  log logs/branches/branch_conv2_1k.log. Judge: std < 0.3 + 72-run screens per 100 it, then 288 runs on model_999.
- 16:19 NOT by this agent: unit `xt-conv2-1k` started (train/branches/launch_conv2.sh branch_conv2_1k, S4 model_1500 =
  final.pt's policy, S4 env, anneal 700 it, 1000 it, beta 0.3, perturb 1.0; run 2026-11-30_16-19-36_branch_conv2_1k).
  Left alone.
- 16:20 User ("remove B, F and all failed branches; repo clean, everything for reproducibility"; chose "Also delete
  logs"). DONE:
  * Stopped units xt-branch-H-eval (H removed) and xt-branch-conv-E-eval (idle leftover).
  * Moved OUT of the repo to ~/interiit/xterra_failed_branches_20261130/: configs s6_{control,knee_headroom,
    knee_headroom_B2,selfcontact_penalty_D,D_anchor03,D_plus_C,F_best_s2_anchor,H_cap55}.yaml; scripts
    eval_{B2,D}_when_ready, eval_conv_E, eval_when_ready, launch_conv (v1), launch_s6_branch, run_conv_then_E,
    run_E_when_slot, run_H*_after_conv, run_planB; plus the G/I launch files (s6_G_acs.yaml, s6_I_thigh.yaml,
    launch_speed_branch.sh, eval_G_when_ready.sh) whose copies now live in logs/pipeline/S6_{G,I}/adopted/ with the
    gzipped train logs (provenance). configs/branches/ is gone.
  * Code removed: deploy_terms knee_headroom(_value), self_contact_onset(_value), lateral_wheel_offset(_value); their
    e2e_env_cfg hooks; tests test_knee_headroom_only_when_configured, test_plan_d_self_contact_penalty,
    test_term_c_lateral_offset, TestAnchorCompat (F). Kept: acs, thigh_drive, KNEE_ZERO_SPEED (knee_work_probe),
    std anneal + v2 options, launch_conv2.sh, eval_planB.sh, eval_when_done.sh (no longer summarises the deleted
    control), summarize_planB.py, eval tools. tests repointed to the provenance configs. 184 tests pass.
  * DELETED (git-ignored logs, 592 MB+): run dirs kneeB, control, conv_final (v1), H_cap55; logs/branches/_aborted
    (B, B2, D, D+C); logs of control, kneeB, conv_final, H, eval_conv700, eval_H; evals branch_conv_final(_m700),
    branch_s6_control, branch_s6_H_cap55, branch_s6_kneeB; quick/conv_* and quick/H_*; logs/pipeline/S6/fall_diag,
    knee_work, speed_compare/control_xterra2026.json. Kept: G, I, conv2 smoke / 1k, I_latest (user's), quick G/I,
    torque, speed_compare (best_s2 / p1_300 / final).
  * CLAUDE.md updated (state, fixed S6, adopt, removed branch tooling, 184 tests).
- 16:20 I model_699 288-run eval DONE: 28/288 falls (6.8-13.7 %) vs S5 winner 9/288 (1.7-5.8 %) -> SIGNIFICANTLY
  WORSE (CIs disjoint); cruise 3.93 (same), wheel contacts 17 (same), flat top 5.15 / 5.02 m/s (0 / 10 kg; final.pt
  4.24 / 4.31), rear knee p95 1.21. G model_600: 10/288, cruise 3.66, contacts 41, top 4.89/4.74.
  Pipeline (xt-e2e) NOT started: s6_accepts judges the 72-run gate (coarse; I m200 was 6/72 vs 5/72) and final's
  bar is best_s2 raw (26/576), looser than final.pt (16/576) -> an I variant could ship with more falls than today's
  final.pt. Asked the user.
- Repo status: all remaining untracked files are meant to be committed (docs, tests, adopt_check, eval tools,
  logs/pipeline/S6_G|S6_I|_superseded...). Nothing committed. Stray tracked files from 569f194: hf.npy (19365x7
  float32), watch.sh (Terrain.py viewer) - ask before removing.
- 16:25 USER'S FINAL PLAN: S0..S5 -> S6_G -> S6_I (adopted) -> FINE-TUNING (here, in this repo) -> CONVERGENCE stage
  (std < 0.3, last) -> final. "Right now don't do anything; we will tell you how and what to set up." => xt-e2e NOT
  started; no fine-tune / convergence stage built; wait for the user's setup instructions. (Running, not ours:
  xt-conv2-1k.)
- 16:30 User: fine-tuning happens on scratch_run; write / change the code in a separate folder first, then bring the
  needed files here and start. DONE: `git clone --branch fine_tuning` -> /home/team8914/interiit/xterra_fine_tuning
  (fine_tuning @ 35c3255 = origin, fetched 16:28; origin set to GitHub, tracks origin/fine_tuning; NOT a worktree of
  this repo). Nothing changed in it. Its content and blockers (old Deploy-Ride task, DC law, governor export, forbidden
  ~/xterra_ultimate_test paths, git-ignored outputs, PBT V3 veto, S5 start path): FINE_TUNING_COMPAT.md. Waiting for
  the user's setup instructions; nothing ported yet.
- 16:36 User: "go through all the fine-tuning research / issues / conflicts and remember them for the implementation".
  Re-read FINE_TUNING_COMPAT.md + the clone's FINE_TUNING_RUNBOOK.md and PBT_IMPLEMENTATION_PLAN.md. Consolidated into
  agent memory `fine-tuning-port-rules` (keep the 4-group mechanism + CTRL/CTRL2 noise + vetoes; fix the 6 blockers
  and 5 silent conflicts in FINE_TUNING_COMPAT.md). New since the 13:15 review: the start point under the final plan is
  S6_I's frozen selection (needs xt-e2e to judge / freeze S6 first); S6_I adds thigh_drive + track_lin_vel_x_wide +
  ACS, so the group partition must place or fix those terms explicitly; I's std is 1.83. Nothing implemented.
- 16:42 REVIEW received (Discord, Aerofreak 16:27) of our "new policy": identified as branch I model_500 (user's
  export logs/branches/eval/I_latest, sha256 = I model_500.pt; range vx -1.5..5.5, vy +-1, yaw +-1.5). 1 fall +
  1 self-contact, both on the 25 deg slope at vx +5.5 (tips to 140 deg at 4.9 s; calf into hip right legs, FR thigh
  into trunk). Flat + 15 deg + pushes clean; fastest clean 5.38 m/s; clearance much better (flat min 0.077 m, was
  ~0.02); 10 kg corner 0 falls, peaks 4.9/5.3. Loses points on slopes: 15 deg vx 5.5 -> 2.45 m/s; 25 deg standstill
  creeps back 0.25 m/s; 25 deg vy +1 -> 0.09 m/s, slides back 0.66 m/s. Their asks: tip control on steep ramp at top
  speed; lateral traverse on slopes; raise the speed range. MEASURED GAP: our E2E env has NO slopes
  (deploy_env_cfg: "no slopes (not in the PS)"), and our gates (terrain_broad / Terrain.py) do not test slopes. Input
  for the fine-tune design; nothing changed. Saved as memory review-2026-11-30-i-model500.
- ~16:50 USER: fine-tuning dropped. S5, S6, G, I set aside. NEW PLAN: from S4 model_1500 add stage S4Z = vertical CG
  (COM-height) bound; speed stages later. Terms (user spec): COM height above ground (terrain scan) h; 0 in
  [0.25, 0.48]; linear to 1 over 0.20-0.25 / 0.48-0.53; 1 + quadratic beyond; plus |dh/dt| rate term (weight below
  the bound's); COM height fed to the CRITIC (appended last, 414 -> 415). Weights by a 300-iteration screen, then the
  full S4Z stage; user (18:0x): "once the best candidate is confirmed, start the S4Z training and report".
- 18:05 IMPLEMENTED (plan ~/.claude/plans/leave-the-fine-tune-*.md): deploy_terms com_height_bound_value /
  com_height_above_ground / com_height_obs / com_height_guard; e2e_env_cfg EXTRA_STAGES=("S4Z") + _add_cg_height
  (S4 env + terms + critic input); task E2E-S4Z registered; runner.pad_critic_input (warm start into a wider critic:
  new columns zero-initialised, value function unchanged); configs/pipeline.yaml reward.cg_height (lo 0.25, lo_quad
  0.20, hi 0.48, hi_quad 0.53, PROVISIONAL w_bound -10 w_rate -1), stages S0..S4 + S4Z (1500 it, min 500, warm S4,
  anchor, gates_flat_2, provisional), S5/S6 entries removed, total_iterations 26000, final.enabled false;
  run_pipeline LATENCY_STAGES=("S5","S6") (gates' 40 ms checks by name), `run` skips final when disabled.
  Archived logs/pipeline/{S5,S5_25,S6,S6_G,S6_I} -> logs/pipeline/_superseded_20261130_s5_s6_GI/ (state backup
  state.json.pre_s4z_20261130; [decision] logged). tests/legacy_stages.py keeps S5/S6 orchestration tests on the old
  stage list; tests/test_com_height.py (8); 192 tests pass. Tools: train/eval/com_height_probe.py,
  train/branches/{launch_cgz.sh, eval_cgz.sh, run_cgz_screen.sh}. Smoke (5 it): critic pad 414->415, anchor 0.1,
  terms active, curriculum + terrain carried, 2.15 s/it.
- 18:09 DIAGNOSIS (probe, S4 model_1500 in S4Z env, 1024 envs x 1500 steps): COM h p50 0.365, p1 0.318, p99 0.425,
  min 0.160, max 0.518; outside 25-48 cm 0.019 % of steps; |dh/dt| mean 0.073, p99 0.374 m/s; 0 falls/1000. Stance
  COM 0.354 m (FK).
- 18:10 SCREEN RUNNING: unit xt-cgz-screen (train/branches/run_cgz_screen.sh, log logs/branches/cgz/screen.log):
  300 it each from S4 model_1500, pairs CTRL (0/0) + A (5/0.5), then B (20/1) + C (50/3) (|w_bound|/|w_rate|);
  each pair evaluated by eval_cgz.sh (probe, 72 broad runs, speed probe) -> logs/branches/cgz/eval/cgz_<tag>/.
  Next: pick, confirm with 288 runs vs S4 (9/288), set weights in pipeline.yaml, start S4Z via xt-e2e, report.
