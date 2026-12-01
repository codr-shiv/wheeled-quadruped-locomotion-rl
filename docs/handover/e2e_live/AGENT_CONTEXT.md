# AGENT CONTEXT: read this first (living file, updated after every event)

**Last updated: 2026-12-01 IST**, by the Claude Code session that built curriculum v2 (revised plan of 1 Dec) on branch
`lstm_scratch` (build PC `/home/robotics/xterra_high_speed_challenge`, RTX A4000 16 GB, 20 cores, 23 GB RAM).

## 0. CURRENT STATE: curriculum v2 (stateful LSTM), branch `lstm_scratch`

- **Plan:** `CURRICULUM_V2_PLAN.md` (this folder).
- **Exact commands:** `docs/RUN_GUIDE.md`.
- **Rules and architecture:** `CLAUDE.md` at the repo root.
- **What exists now (2026-12-01):** v2 per the REVISED plan (1 Dec; section 14 of the plan lists how it was built):
  the other PC's slope / CG machinery (`scratch_run` 7f617b4) ported into the LSTM pipeline from S0 / S1 — long
  ramps on 20 x 10 m tiles with on-incline spawn and a ramp curriculum, slope gate (posture relaxation, slope-normal
  lin_vel_z, slope_hold, friction floor), contact-point CG projection, height bound only (no rate), heading hold
  removed, same-side clearance floor from S1, slope battery + ramp run-up + slope replay in every gate, shipped clamp
  chosen in final among 5.5 / 6.0 / 6.5 / 7.0.
- **The full run** runs on THIS workstation (user 2026-12-01: "start training on this workstation itself") after the
  smoke run, with `train/launch.sh`.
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
- 2026-12-01: user sent the revised plan (`CURRICULUM_V2_PLAN(1).md`, then (2) with section 13) and asked to implement
  it on `lstm_scratch`, commit + push, and train here. Decisions (asked): port the code from `scratch_run` (pulled
  7f617b4), keep the 60-d frame, skip S6 and compare S7 with S5, smoke first then launch with the current caps.
  Implemented; tests 278 passed, 1 skipped. Ramp spawn checked at 8 / 16 / 23 / 33 deg (zero action tips at >= 16 deg:
  physical; the ramp curriculum starts at 0 deg). Smoke run started.
- 2026-12-01 04:50-06:56: **smoke run PASSED end to end** (S0 -> S1 -> S2 -> S3 -> S4 -> S5_25 / S5_40 -> S7 -> final
  -> clamp choice -> export -> evaluation). Every gate wrote audit, speed probe, slope battery (121), ramp run-up,
  slope replay, torque, COM height, Terrain.py. One crash fixed on the way: a speed-probe row of a fallen run has no
  `vx_mean` (top_speed_0kg KeyError in S5 selection); now counted as 0 (test added). Tests 279 passed, 1 skipped.
  Then: commit + push `lstm_scratch`, launch the full run here (user: "start the training once done").
- 2026-12-01 06:56: full run launched (commit 406fb42); S0 at ~16.4 s/it, training holds 13.0 GB of 16 GB.
- 2026-12-01 ~07:10 [decision] user: stop, shrink the gate GPU probes, restart S0. Stopped at iteration 8 (files moved
  to logs/_aborted_20261201_gpu_probe/). COM-height probe + slope replay now use gates.gpu_probe_envs = 128 (were
  256 / 512): measured beside a 4096-env training, peak 15.8 / 16.4 GB, both probes OK, training unaffected.
- 2026-12-01 ~07:50 [decision] user: halve the stage caps (iteration time cannot drop without changing what is
  trained; each v2 iteration = 2.7x a run-1 iteration's samples). Stopped at S0 iteration 124 (files moved to
  logs/_aborted_20261201_halve_caps/). Caps / minimums: S0 4500/3000, S1 3000/2500, S2 1500/750, S3 1750/750,
  S4 1500/750, S5 1000/250 (latency steps 250 each), S7 unchanged 1500/1000 (proven std anneal). Total 14 750.
  Relaunched from S0.
- 2026-12-01 ~07:55 [decision] user (going to sleep, "do not wait for my approval for anything now"): promote a stage
  when it plateaus and extend a cap only when a stage is still improving strongly; log the iterations in a config
  file. Implemented (`plateau` block in configs/pipeline.yaml; run_pipeline.plateau / strong_progress): S0-S4 only;
  plateau after >= 50 % of the cap = last 2 gates no better than the best earlier gate + reward within 3 % over
  2 x 500 it (+ speed stages: top speed not rising > 0.1); extension +500 (max +50 % of the cap) only if the last 2
  gates each improved (or top speed +0.2) AND reward +3 %. Stage ends / decisions -> configs/stage_log.yaml.
  Orchestrator restarted at S0 iteration 16 (resumed from model_0).
- 2026-12-01 ~08:57 [recovery] ramp curriculum bug: `ramp_tracker` only counted robots on ramps steeper than tan 0.07,
  but every ramp robot starts at row 0 (flat), so none could ever promote (ramp_deg stuck at 0 by S0 it 191). Fix:
  track every ramp-column robot. Restarted right after model_200 (resumed from it).
- 2026-12-01 13:29 S0 ended by the hard-failure rule at it ~1011 ("mean reward 8.21 < 50 % of the stage peak 99");
  the orchestrator would have selected gate 500 and gone to S1 -> stopped it during the selection (S0 not frozen).
  Diagnosis (TensorBoard, checkpoints): episode length steady ~800, tip-overs DOWN; reward 90 -> 8 from terrain levels
  0 -> 5.4 (by it 500) and then noise: the 4 WHEEL stds ran to the 4.0 cap (legs 1.0 -> 1.55), action-rate /
  smoothness / attitude-rate / soft-torque penalties up, self-collision terminations up. [recovery]: policy
  entropy_coef 0.01 -> 0.005 and std cap 4.0 -> 2.0 (configs policy; S7 still 0 entropy); the reward-only collapse
  rule now also needs episodes to shorten or falls to double. S0 resumed from model_1000.
- 2026-12-01 13:37 false hard failure 5 min after that resume ("episode length fell": every episode restarts at a
  resume). Stopped during the selection again. [recovery]: the hard-failure check runs only after 300 iterations of
  the current trainer process (fresh start, resume or cap continuation). S0 resumed from model_1000 again.
- 2026-12-01 15:37 [incident] in /home/robotics/xterra_high_speed_challenge someone (VS Code started 15:36) ran
  `git stash` x2 + `git checkout scratch_run` (later pulled to fd0c9c4) while the run was live from that folder.
  scratch_run tracks run 1's logs/pipeline, so the checkout overwrote the live pipeline.log / S0 gate files and would
  have fed run-1 gate.json files (S0 1500..6000) to our selection, and the next gate / stage would have loaded the MLP
  code. [recovery] (no force-checkout of the user's folder): stopped our units at S0 it ~1420 (last ckpt 1300);
  backup of the live logs/pipeline at /home/robotics/xt_backup_20261201_1540/; NEW WORKTREE
  **/home/robotics/xterra_lstm_run** (branch lstm_scratch); live state rebuilt there (state.json from memory,
  committed S0 gates 500 / 1000, train.log), our S0 run dirs MOVED there, checkpoint paths rewritten; logs/pipeline
  untracked + gitignored on lstm_scratch (a branch switch can no longer overwrite it); relaunched from the worktree.
  **The run now lives in /home/robotics/xterra_lstm_run; do not edit code there while it runs.**
- 2026-12-01 ~17:00 [recovery] gate S0/1500 from the worktree: (1) the GPU probes (run as scripts from train/eval)
  imported xterra_loco from the editable pip install = the ORIGINAL folder, now on scratch_run (KeyError 'slope');
  the trainer was fine (scripts/mjlab/train.py puts its own repo first; ramp metrics present). Fix: the units set
  PYTHONPATH=<repo>. (2) ramp_runup_probe workers each rewrote scene_flat.xml (write_scene always writes) and raced
  into "ParseXML: empty file"; the parent now writes it once. Orchestrator restarted after model_1500.
- 2026-12-01 17:27 gate S0/1500: broad 13/72 falls (gate 500: 64/72), slope battery + run-up 45/129 (84/129), flat top
  3.1 m/s at 0 / 10 kg, audit 259/307 -> IMPROVED.
- 2026-12-01 17:46:29 someone touched logs/pipeline/STOP in THIS worktree (clean stop at 17:47, end: STOP file, S0 at
  ~it 1585, last checkpoint model_1500 in ..._e2e_S0_r6) and at 17:47 re-installed the xt-e2e units from
  /home/robotics/xterra_high_speed_challenge (scratch_run pipeline, S0 9000 its, its own GPU job). Not restarted:
  it is someone else's GPU job (rule: never stop it; both cannot fit on 16 GB). To resume THIS run later (after the
  other job ends or with the user's go): `cd /home/robotics/xterra_lstm_run && rm logs/pipeline/STOP &&
  train/launch.sh --skip-tests` (note: launch.sh rewrites the shared xt-e2e unit names).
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
- 18:37 Screen pair 1 trained (CTRL, A: 300 it, no errors, 4.9 s/it with two in parallel); pair 2 (B, C) training
  (~19:07), evals ~19:25.
- 18:48 REGRESSION (partial 72-run broad screens, seeds 200-223, same seeds as S4's gate 1500 = 5/72): CTRL 5 falls /
  22 runs, A 16 / 27 (mostly cruise55, falls 8-18 s in), on seeds where S4 stays up. COM probe (training env) shows no
  difference: outside 25-48 cm S4 0.019 % / CTRL 0.033 % / A 0.034 %; min h 0.160 / 0.160 / 0.156; |dh/dt| 0.073 /
  0.073 / 0.071; falls/1000 0 for all; high-speed tracking err (3.44-4.19) 0.70 / 0.78 / 0.76. Context: S4's own
  checkpoints 500 / 1000 had 35-36/288 falls vs model_1500's 9/288 -> model_1500 is a lucky checkpoint; any further
  training (CTRL) drifts. A's drop is far larger. Hypothesis (unverified): the rate term uses the terrain-RELATIVE
  height difference, so box edges under the scan create large spurious |dh/dt| spikes that penalise obstacle
  crossing at speed; alternative: world-frame COM vertical velocity. Reported to the user; B/C left running.
- 18:50 User: "Stop and diagnose". B (it 85) and C (it 76) training processes killed (TERM); CTRL / A evals kept.
- ~19:00 FINAL 72-run screens (seeds 200-223): S4 5/72 cruise 3.94; CTRL 7/72 (4.8-18.7 %) cruise 4.00 (within
  noise of S4); A 32/72 (33.5-55.9 %) cruise 3.74, falls in all scenarios (cruise 15, stopgo 8, steer 9).
  fall_diagnosis: trips per run A 0.99 vs CTRL 1.15 (same), trip->fall at 4.0-4.5 m/s A 36 % vs CTRL 9 %, unrecovered
  trips 30 vs 8, base dips > 6 cm per run 4.1 vs 6.7 => A trips as often but does not recover: vertically stiff.
- DIAGNOSIS (train/eval/com_rate_diag.py, logs/branches/cgz/diag/): terrain-edge-spike hypothesis REJECTED: terrain-
  relative rate = world COM vertical speed (S4 mean 0.074 vs 0.076 m/s; ground-estimate rate mean 0.019, steps
  > 0.5 m/s ~0). The bound term is ~never active (h outside 25-48 cm 0.02-0.03 % of steps); the RATE term is active
  every step and penalises ALL vertical COM motion incl. the dips / catches of trip recovery, which the training env
  rarely needs (probe: 0 falls/1000 for S4 / CTRL / A) -> PPO trades recovery for a smaller rate cost; damage shows
  only on Terrain.py's harder trips (4.2 m/s, 10 kg corners). Pending: A m100 / m200 / CTRL m200 72-run screens.
- 19:10 User asked why it degrades if inside the band, and why the vertical bound would not fix 30 deg slopes. Facts:
  training terrain (deploy_env_cfg _TERRAIN) = flat + rough <= 10 cm (+ boxes in obstacle variant), NO slopes; our
  gates / audit / Terrain.py have no slope test (vendored Terrain.py: small ramp after the 6-10 cm stairs only); old
  phase1 tasks had HfPyramidSlopedTerrainCfg (25 deg). Proposed: slope probe first (S4 baseline: up / down / standstill
  / lateral on 15-30 deg), then S4Z = slope terrain curriculum + bound (rate term dropped or dead-banded), judged on
  288 broad runs + the slope probe. Awaiting the user's go.
- ~19:25 USER: remove the vertical CG (critic input, rewards, bound) entirely; back to the S4 checkpoint; new plan =
  slope training (>= 30 deg), asked for all options. NOTE: the user committed the CG work as e6331f3 "cg fix".
  DONE (uncommitted, on top of e6331f3): removed deploy_terms com_height_*, e2e_env_cfg S4Z / _add_cg_height /
  EXTRA_STAGES, task registration of S4Z, runner pad_critic_input (warm start strict again), pipeline.yaml
  cg_height block + S4Z stage (stages S0..S4, total_iterations 24500, final.enabled false), tests/test_com_height.py,
  train/eval/com_height_probe.py + com_rate_diag.py, train/branches/{launch,eval,run_*,summarize}_cgz*. Leftover CG
  evals (A m100/m200, CTRL m200) stopped unfinished. 184 tests pass; `plan` shows S0..S4. Run data kept (git-ignored):
  logs/branches/cgz/, run dirs branch_cgz_*. Gotcha: `pkill -f <pattern>` killed my own shell (pattern matched it).
- 19:30 SLOPE PHYSICS (FK at stance, dhav1w.xml): COM 0.354 m, COM->front axle 0.260, ->rear 0.277, half track 0.198 m
  -> static tip angles: sideways 29.1 deg, nose-down 36.2, backward 38.0 (10 kg at +14 cm: COM ~0.42 -> sideways ~25).
  Traction: hold/climb needs mu >= tan(theta): 25 deg 0.47, 30 deg 0.58 (training friction 0.15-1.6). Wheel hold
  torque at 30 deg 2.4 N.m/wheel (3.5 with 10 kg) << 14 N.m. Existing tools: mjlab HfPyramidSlopedTerrainCfg (used by
  phase1 tasks, 25 deg, up + inverted), HfPerlinNoise, BoxTiltedGrid. Options presented to the user; nothing built.
- 19:45 USER DECISIONS for slopes (A new stage after S4; B mix, no stairs, no obstacles on slopes; C relax posture
  penalties only on detected slopes; D uphill speed may drop, anti-tipping max, must HOLD position on slopes via
  wheel "reverse torque"; E friction tied to slope + payload on slopes; no network-input dimension changes).
  PLAN WRITTEN: docs/handover/e2e_live/SLOPE_PLAN.md (stage S4S). Key facts behind it: wheel damping 0.5 N.m.s/rad
  with no position gain -> holding 2.4-3.5 N.m needs 4.8-7 rad/s of back-roll at zero target = 0.4-0.6 m/s creep
  (review: 0.25 / 0.66) -> hold must come from the policy commanding an uphill wheel target (learned via a slope_hold
  reward); lin_vel_z_l2 is body-frame -> with a level body it would punish climbing (must use the slope normal);
  slope gate from a plane fit of the existing terrain_scan (1.6 x 1.0 m grid, 0.1 m), not the IMU (policy could game
  body tilt); hip range +-0.84 rad. Awaiting the user's go to build (step 1 = slope probe).
- 20:05 USER: S4S plan OK as written. Append a speed stage after S4S "like G" + relax same-side (FL-RL, FR-RR) wheel
  clearance down to a 4 cm floor; no hip use; no left-right narrowing. DONE: SLOPE_PLAN.md section 10 (stage S4V):
  G recipe (cap 5.5, ACS delta 1.0 floor wheel limit, anchor 0.3 to S4S winner, wide x kernel + at-cap lane),
  per-group clearance (same-side group floor 4 cm, soft 5 cm; cross-body 2 cm + one-sided hip-adduction penalty;
  others 2 cm), acceptance replaces the contact-count rule (p0.1 same-side gap >= 4 cm, 0 wheel contacts, cross gap
  not lower, falls / slope probe / audit not worse, flat top speed up). Fact noted: today nothing enforces the 7.7 cm
  the reviewer saw (self_clearance margin is 2 cm on all pairs; contacts end episodes; S6 gated on contact counts).
  Risk noted: G alone plateaued ~4.9-5.0 m/s (short stride); I's thigh_drive (5.5 m/s, unstable) is NOT in the plan.
  Nothing built; awaiting the go.
- 20:15 USER: raise the forward cap (review: 5.5 'very modest'). SLOPE_PLAN.md 10.1/10.3/10.4 updated: S4V cap 6.5 m/s (config s4v.cap; with ACS commands stay within +1 m/s of actual speed; best_s2 5.87 and I 5.5 show > 5.5 is reachable under the training law); shipped clamp chosen later on fresh seeds among 5.5 / 6.0 / 6.5; probes at cmd up to 6.5. Awaiting confirmation of 6.5 and the go to build S4S.
- 20:20 USER: existing penalties already cover hips moving inward; don't over-engineer rewards. SLOPE_PLAN.md trimmed: S4S = 3 changes on slopes only (posture terms x(1 - r*on_slope); lin_vel_z along slope normal; ONE new term slope_hold); dropped flat_orientation x1.5, CG x2, uphill kernel widening, hip-adduction term. S4V = G recipe (cap 6.5) + per-group margins of the existing self_clearance term (same-side floor 4 cm), nothing else. Tunables: r, slope_hold weight (S4S); same-side margin (S4V). Awaiting go to build S4S.
- 20:25 USER: 'don't make it too basic either'. SLOPE_PLAN.md: lean core kept; added 7.1 targets (30 deg 0 falls / 0 self-contact; 25 deg with 10 kg; hold < 0.05 m/s; 288 not worse than S4; audit), 7.2 add-ons each tied to a failure mode, S4S screen = CTRL-S, CORE r0.5, CORE r0.8, CORE+CG(x2 on slopes); S4V screen = G-only, G+4cm, G+4cm anchor 0.1, G+4cm+light thigh_drive (w 1.0, cap 0.6); S4V target flat >= 5.5 m/s (stretch 6.0), >= 5.0 at 10 kg; pick the lightest candidate meeting targets.
- 20:30 USER: 'make sure all of this is reproducible as in the markdown instructions'. SLOPE_PLAN.md section 11 added: S4S / S4V as pipeline stages from configs/pipeline.yaml; all knobs in config; S0-S4 env/agent configs proven unchanged by a diff test (adopt_check method); screens only choose values ([decision] lines), the pipeline trains the full stages itself; probes in gate(); provenance, stage_env, freeze + tb_sync; changes only at stage boundaries; tests + smoke before runs; convergence + final as pipeline steps; commit on the user's word.
- ~19:45 USER: "Yes, start S4S"; "continue the entire plan till the end, keep giving updates"; "do not ask for my input
  unless it's for a necessary decision" (memory autonomous-slope-speed-plan). Plan = SLOPE_PLAN.md.
- ~19:55 SLOPE PROBE built: scripts/deploy_audit.py --slopes (slope_battery: 15/20/25/30/33 deg x 0 kg / 10 kg corner;
  hold 10 s, up/down at 1/2/3/4.19, traverse 2, lateral up/down 1; incline = tilted gravity on the flat scene;
  slope_metrics: uphill displacement/speed, roll-back) + train/eval/slope_summary.py (table + 7.1 slope targets).
  Validated: 0 deg cmd 2 -> 2.09 m/s, 10 deg -> 1.89.
  S4 BASELINE (final.pt = S4 m1500 @4.19; logs/branches/slope/S4_m1500/): 57/120 falls, 49 self-contact scenarios,
  7.1 slope targets 2/9. 0 kg: 15 deg OK (hold roll-back 0.17 m/s); 20 deg 1 fall; 25 deg uphill stalls / slides back
  (-3 m/s at cmd 4.19), hold 0.40; 30 deg all uphill fall, downhill overspeed 5.49 at cmd 4.19, hold 0.51; 33 deg all
  fall. 10 kg: 25 deg 9/12 falls, 30-33 all fall. Matches the review (creep 0.25, slide 0.66).
- 20:12 S4S BUILT (uncommitted): deploy_terms plane_fit_slope / slope_gate_value / terrain_slope (cached per step) /
  slope_scaled (reward wrapper, r relax or k scale) / lin_vel_z_slope_l2 / slope_hold / slope_tile_tan /
  slope_friction (@requires_model_fields geom_friction); e2e_env_cfg EXTRA_STAGES ("S4S"), BASE_OF, _add_slopes
  (S4 terrain + slope_up (inverted) / slope_down pyramids 0-33 deg, shares 0.1 x 6 + 0.2 + 0.2; relax 4 posture terms;
  normal-axis lin_vel_z; slope_hold; cg_k; friction floor); task E2E-S4S registered; runner carry_levels_appended
  (grid grows by appended columns: kept columns draw levels from the donor's column, new ones row 0);
  pipeline.yaml `slope:` block + S4S stage (2000 it, min 1000, warm S4, anchor, gates_flat_2; total 26500) +
  gates.slope_stages [S4S]; run_pipeline slope_gate (slope battery in gate(), slope falls in gate_score / improved /
  selection). Tests: tests/test_slope_stage.py (incl. S0-S4 env/agent identity vs frozen runs: only resume fields +
  inert acs_delta/acs_floor 0.0 differ); 196 pass. Tools: train/branches/launch_screen.py (stage_env + train_cmd of
  the orchestrator, per-run config copy), eval_screen.sh, run_s4s_screen.sh. Smoke (5 it): terrain carried (10,6) ->
  (10,8), anchor 0.1, slope_hold active, 2.15 s/it.
- 20:14 S4S SCREEN RUNNING: unit xt-s4s-screen (log logs/branches/screens/s4s_screen.log): 400 it each, pairs
  CTRL (relax 0, hold 0, normal_vz off) + CORE05 (r 0.5, hold 2), then CORE08 (r 0.8) + CORECG (r 0.5, cg_k 2);
  evals -> logs/branches/screens/eval/s4s_<name>/ (slope battery, audit, 72 broad, speed probe).
  (Note: some event times between 19:20 and 20:14 in this log were estimated, not read from the clock; order is right.)
- 20:47 USER: 'xt-oneshot, you can kill it if not needed'. It was a watchdog in a crash loop (exit 127, script missing, no GPU/CPU). STOP_WATCHDOG touched, unit stopped and disabled (re-enable: systemctl --user enable --now xt-oneshot).
- 20:56 APPROVED PLAN (user, ~20:30): S4 -> S4S -> S4V -> S4F (fine-tune, method from the user, placeholder)
  -> S4C (std) -> final; CG guard on contact points projected along gravity, every terrain from S4S on.
  20:51 S4S screen pair 2 started (CORE08, CORECG). 20:55 APPLIED: S4V code (speed block, S4V stage with hold: true,
  per-group clearance floor, exact same-side gap in the audit, s4v_accepts / apply_accept, per-stage cap / anchor
  beta, gates.speed_cmds), CG contact-point projection (cg_guard contact, slope.cg_contact true, audit cg metrics
  along gravity), run_pipeline stage "hold" flag. tests/test_speed_cg.py; 206 tests pass. SLOPE_PLAN.md section 12.
- 21:00 S4S SCREEN pair 1 results (400 it, logs/branches/screens/eval/): slope battery CTRL 55/120 falls, CORE05 56/120
  (S4 57/120), 7.1 targets 2/9 for all; broad 72: CTRL 7/72 cruise 4.08, CORE05 10/72 cruise 3.94 (S4 5/72); audit
  CTRL 275/307, CORE05 283/307; flat speed unchanged (~4.2 at cmd 4.19, ~5.0 at cmd 5.0). DIAGNOSIS: after 400 it the
  slope_up robots sit at rows 5-7 (20-26 deg; up curriculum stalls ~20-24 deg), slope_down spread over all rows.
  Uphill 25 deg at cmd 2: the policy commands BACKWARD wheel targets (CORE05 -7.3 rad/s, S4 +15.8 with a wheel off
  the ground) with wheel torque 1-5 N.m << 14 N.m limit -> not physics (15 deg climbs fine), a learning problem; at
  cmd 4.19 (leg stroke) the wheels skid and it slides back 3 m/s. 400 it is too short to separate candidates; the full
  S4S stage (2000 it, gates with the slope battery, 96-seed selection) is where slopes are learned.
- 21:36 S4S screen pair 2: CORE08 59/120 slope falls, 5/72 broad; CORECG 57/120, 9/72 -> all four within noise.
  Convergence v2 (branch_conv2_1k m999, std 0.25): 11/288 broad (cruise 3.91) vs S4 9/288 -> S4C viable; slope 57/120.
- 21:36 FULL S4S STAGE STARTED via xt-e2e (CORE05 = config defaults + cg_contact). stage_env OK (carry, anchor 0.1 to
  S4 m1500, cap 4.19, S4 carried ranges); terrain carried (10,6)->(10,8); ~2 s/it -> training ~22:50, gates every 500
  (broad 72 + audit + speed + slope battery), selection on 96 seeds; then `run` stops before S4V (hold).
- 22:37 S4S STAGE ENDED at 1500 (2 flat gates). Gates: 500 broad 1/72 cruise 4.01, slope 60/120 (targets 1/9, hold
  0.24 / 0.57 m/s at 25 / 30 deg); 1000 4/72, slope 57/120 (2/9); 1500 14/72 (regression), slope 58/120. S4 57/120.
  => NO slope gain. Uphill curriculum stuck: slope_up mean row 5.34 / 5.64 / 5.78 at 500 / 1000 / 1500 (~21-22 deg).
  Selection (96 seeds) running. Hypothesis: KL anchor 0.1 to S4 holds S4's steep-uphill behaviour (backward wheel
  targets). 22:58 DIAGNOSTIC launched: unit xt-s4s-anchor-diag, 400 it from S4 without anchor (noanchor; noanchor_hold4
  = + slope_hold x2); signal = slope_up terrain level vs S4S's 5.3 at 500 it. No plan change yet.
- 23:10 (forked session) USER: export S4's checkpoint and build the final submission for main. DONE: /home/team8914/interiit/xterra_submission_S4 = git archive of 44c992e (the run commit; final.pt = S4 model_1500 @4.19, sha256 47fa5254..., identical to the repo root final.pt) + README updated (status final, results table, S1/S5/S6 rows as run, 150 tests). Fresh re-export of S4 model_1500 (--lat-acc 2.943 --vx-max 4.19): max output diff 0.0, deploy.yaml identical. Staged folder: 150 tests pass, runners/policy.py + export_final --check OK, no file > 50 MB (logs 468 MB). Missing per guidelines: report/team8914_technical_report.pdf and presentation/team8914_novelty_presentation.pdf (only .md / README). Not copied to main, nothing committed or pushed.
- 23:12 (forked session) USER: 'Yes push this S4 checkpoint on main'. PUSHED: main 4fcb2dc (fast-forward from origin/main c8dc72c) = submission folder (44c992e tree + updated README) + organisers' latest README at docs/ORGANISERS_README.md; worktree /home/team8914/interiit/xterra_main_submit. origin/main:final.pt sha256 47fa5254... = S4 model_1500 @4.19. Still missing: report and presentation PDFs.
- 23:05 S4S SELECTED model_1000: 15/288 broad (S4 9/288), cruise 4.01; slope 57/120 -> no slope gain, slight obstacle
  regression. `run` stopped before S4V (hold). Frozen in logs/pipeline/S4S/selected/ (NOT to be used as S4V's start
  until the slope problem is solved).
- 23:05 USER: no more plans / blind fixes; thorough root-cause research first, every change backed by evidence; then
  slopes, then G-like speed to 5.5+.
- RESEARCH so far:
  * Physics (DC wheel law 14 N.m x (1 - w/45), damping 0.5, target <= 45 rad/s): wheels alone climb 30 deg at <= 3.2
    m/s (2.9 with 10 kg), 33 deg 3.1 m/s; torque per wheel 2.4 N.m << 14. Hold at a zero target creeps tau/kd:
    25 deg 0.35 m/s (measured 0.40), 30 deg 0.42 (0.51) -> holding needs a +4-5 rad/s target lead (action ~0.8-1.0).
    Above ~3.2 m/s uphill needs leg stroking (slips on slopes).
  * Uphill 25 deg at cmd 2 (within the envelope): policy commands backward wheel targets -> policy, not physics.
  * legged_gym reference (verified from source): slope = difficulty * 0.4 (max ~22 deg), 8 m tiles, platform 3 m,
    half the slope tiles +-5 cm rough; same promotion rule (distance > tile/2; demote if < 0.5 |cmd| T).
  * Anchor hypothesis REJECTED: slope_up mean row identical with / without anchor (it 100: 2.16 / 2.14; 200: 3.88 /
    3.95).
  * Pending (GPU busy until the diagnostic ends): train/eval/slope_train_probe.py on S4S m1500 with its own terrain
    state: exposure by slope angle, uphill command vs achieved, falls, per-term reward rates on slopes vs flat.
- 23:36 ROOT-CAUSE ANALYSIS written: docs/handover/e2e_live/SLOPE_ROOT_CAUSE.md (C1 steep-slope data starvation: >=25 deg = 1.7 % of steps, uphill >=25 deg 0.7 %, slope-column robots 52 % on flat; C2 exp tracking kernel ~0 gradient at large uphill error, only progress term pays; C3 hold = learned wheel lead, data-starved; ruled out: physics, torque, anchor, falls, penalties). Proposed F1 uniform-row sampling for part of the slope robots, F2 slope-widened x kernel, F3 more standing on slope columns; validation A (F1+F3) vs B (F1+F2+F3) 400 it with fixed pass/fail numbers. Awaiting the user.
- 23:40 (forked session) USER: fork was 2 commits behind upstream (README-only leaderboard updates). Merged xterra-robotics/main 3e0ce80 into main taking upstream's README.md (only file changed); pushed main 82a0dd4; 0 commits behind upstream; final.pt unchanged (47fa5254). Our team README text now only in history (4fcb2dc) / submission folder.
- 23:52 USER go 'Yes, validate'. F1 (slope.row_mix: terrain_levels_slope_mix keeps the curriculum level apart), F2 (slope.track_widen: track_lin_vel_x_slope_widened), F3 (slope.slope_standing: DeployRampVelocityCommand._slope_standing) implemented, default OFF; adopt_check + identity test allow the inert new fields; 209 tests pass; 30-it smoke OK (rows 5-9 populated). VALIDATION RUNNING: unit xt-fix-validation (A = F1 0.5 + F3 0.176; B = A + F2 2.0; 400 it from S4; then replay probe + slope battery + 72 broad for A, B and control S4S model_400). Pass numbers in SLOPE_ROOT_CAUSE.md section 4.
- 00:36 VALIDATION RESULT: F1/F2/F3 all FAIL (replay: steps>=25deg ctrl 1.44 %, A 1.25 %, B 1.42 %; uphill achieved 25-30 deg 10 / 7 / 7 %; slope battery 58 / 60 / 54 of 120). Cause found: chicken-and-egg lock -- robots start on the flat tile bottom and get steep-uphill data only if they can already climb (F1 robots on steep tiles: 62 % of time <4 deg, 0 % >30 deg); mjlab pyramid = product of tents, ~51 % of a 33-deg tile is >=25 deg, so terrain is not the limit, the START is. SLOPE_ROOT_CAUSE.md section 6. Proposed: spawn part of the slope-column robots ON the incline (analytic heightfield z + body tilted to the local normal), verified first by exposure. Tilted-gravity alternative rejected (mjlab expands only top-level model fields; projected-gravity obs uses a fixed gravity_vec_w). 72-run broad screens still running. Awaiting the user.
- 00:47 SPAWN-ON-INCLINE built + verified (exact surface; clean landing) but exposure barely rises (>=25 deg 1.29 -> 1.51 %): pyramid faces <= ~4 m, robots leave the incline in 1-3 s. Final cause: training slopes too SHORT. Next candidate: tilted gravity per robot (infinite incline) -- feasibility signals: mujoco_warp opt.gravity batched, mjlab EntityData.gravity_vec_w per env. SLOPE_ROOT_CAUSE.md sections 7-8. Validation broad 72: ctrl 8, A 0, B 9. Awaiting the user.
- 01:05 PROBE BUG FOUND + FIXED: deploy_audit/eval_policy + sim2sim fed the policy a fixed (0,0,-1) gravity -> on tilted-gravity slopes the policy saw level ground; all earlier slope-probe numbers INVALID. Fixed to model.opt.gravity (identical on flat). Corrected battery (logs/branches/slope/v2): S4 23/118 falls 5/9 targets; S4S m1000 27/120 5/9 (S4S learned downhill speed control at <=25 deg, climbs 25 deg at cmd 3); fails >=30 deg, traverse drifts downhill 1-1.6 m/s at 25 deg. Tilted-gravity per robot feasible (mujoco_warp per-world gravity verified). SLOPE_ROOT_CAUSE.md section 9.
- 01:27 USER: training slopes too short; zero-command forward creep on flat unacceptable; 25 deg ascent fails once the gait starts; train slopes only up to 25 deg. CHECKED: flat drift S4 0.078 / S4S m1000 0.144 m/s (both FAIL audit 0.05; S4S also yaw drift FAIL) -- cause: nothing penalises slow drift at zero command (x kernel std 0.5; stand_still = leg posture), slope_hold habit leaks to flat. DESIGN (not built): tilted gravity 0-25 deg per robot (pyramids removed), one ungated zero-command velocity term replacing slope_hold, slope gate from gravity tilt, judged by corrected probe + drift checks + broad runs. SLOPE_ROOT_CAUSE.md section 10.
- 01:32 USER asked why flat drift if slope terms were gated. MEASURED: drift is a constant forward bias in the body frame (independent of tilt direction), already in S4 (0.078, fails 0.05), same with/without slope terms at equal iterations (CTRL 0.075 vs CORE05 0.066 @400), grows with training length (S4S 0.086/0.094/0.144 @400/500/1000). Not the slope terms; cause = drift unpenalised at zero command. SLOPE_ROOT_CAUSE.md section 11.
- 01:40 USER go "build and validate". BUILT (uncommitted): deploy_terms tilt_gravity (reset event; per-world opt.gravity
  + EntityData.gravity_vec_w per env; friction floor tan(theta)+margin), tilt_gravity_vector, stand_hold (zero command =>
  no motion, all terrain), terrain_slope angle vs gravity; e2e_env_cfg stage S4T (S4 terrain + slope_tilt block via
  _add_slopes(block=...) / _add_slope_terms), S4V now built on S4T; pipeline.yaml slope_tilt block (share 0.3, max 25 deg,
  stand_hold w 3) + stage S4T (warm S4S, hold: true) + S4V warm S4T / accept_vs S4T; runner carry for a narrower grid;
  probe fix in eval_policy_dhav1w + sim2sim (model gravity). 216 tests pass. In-sim check (64 envs): gravity per world,
  17/64 tilted, gate 0.76 tilted / 0.001 flat, no falls. Smoke 20 it OK (carry (10,8)->(10,6), anchor 0.1 to S4S m1000).
  VALIDATION RUNNING: unit xt-s4t-validation (T30 / T50 = tilt share 0.3 / 0.5, 400 it from S4S m1000; then corrected
  slope battery 15-25 deg, full audit, 72 broad -> logs/branches/screens/eval/val_T30|T50).
- 02:33 S4T VALIDATION: slopes <=25 deg PASS (T30 / T50: 0 falls, 0 self-contacts, 7/7 targets; 25 deg cmd 4.19 no longer falls; broad 3/72, 6/72). FAIL: flat drift T30 0.117 / T50 0.121 (limit 0.05); traverse drift unchanged (~1.6 m/s downhill). Drift cause measured: constant forward wheel target at zero command (+3.5 rad/s), legs still. SLOPE_ROOT_CAUSE.md section 12. Awaiting the user.
- 02:36 [decision] user go: stand_wheel term (zero command => zero wheel target; pipeline.yaml slope_tilt.stand_wheel, default weight 0 = off). Validation unit xt-stand-wheel-val: W1 (w 0.1) / W3 (w 0.3), 400 it from S4S m1000, then slope battery + audit + broad 72 (logs/branches/screens/eval/val_W1, val_W3). 218 tests pass.
- 03:19 stand_wheel validation: drift W1 0.113 / W3 0.093 (limit 0.05) FAIL; wheel target barely moved (3.46 -> 3.19). Bias reproduced in the training env (S4S +3.62 rad/s at zero command). Suspect: KL anchor beta 0.1 to S4S (which has the bias). Slope/broad eval still running in xt-stand-wheel-val. SLOPE_ROOT_CAUSE.md 13.
- 03:22 [decision] user go: anchor-vs-weight test, unit xt-anchor-weight-test: A0 (stand_wheel 0.3, anchor_beta 0 = plain PPO), W10 (stand_wheel 1.0, anchor 0.1); 400 it from S4S m1000, then slope / audit / broad (eval/val_A0, val_W10).
- 04:01 VERIFIED: zero-command drift pre-dates all slope work (S4 gate audit 2026-11-30 02:51: 0.0779; S1 0.0588; bias +1.3 rad/s already at S0). SLOPE_ROOT_CAUSE.md 14.
- 04:20 anchor-vs-weight: A0 0.096, W10 0.111 -> FAIL, neither cause. Cause measured: wheel exploration noise ~19 rad/s vs 3.4 bias (std 3.9 x scale 5). conv2 low std alone 0.081. SLOPE_ROOT_CAUSE.md 15. Awaiting user.
- 04:21 USER: curriculum v2 (stateful LSTM, from scratch, target cap 7.0) revised with all learnings; written to ~/Downloads/CURRICULUM_V2_PLAN.md (original kept as .orig_20261201.md) and docs/handover/e2e_live/CURRICULUM_V2_PLAN.md. CG: height bound only (no rate) + com_height critic input (415) + contact-point/gravity projection from S0; slopes rebuilt from S4S root cause (long ramps, on-incline spawn, fixed share, ramp curriculum). Nothing built or run.
- 04:28 [decision] USER: fix zero-command creep with a wheel lock in final.pt, engaged ONLY at zero command (lifts 'no governor' for this rule only). Built: export_deploy.py --wheel-lock (WheelLockPolicy: newest cmd all <0.05 AND all wheels <2 rad/s -> wheel actions 0), tests/test_wheel_lock.py, 222 tests pass. Eval unit xt-wheel-lock-eval (S4, T30 x off/on; audit, slopes, broad 72 same seeds) -> logs/branches/screens/eval/wheel_lock/.
