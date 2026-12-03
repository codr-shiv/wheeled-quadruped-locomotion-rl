# AGENT CONTEXT: read this first (living file, updated after every event)

**Last updated: 2026-12-03 13:12 IST** by the Claude Code session that ran the E2E pipeline (29-30 Nov) and the
30 Nov afternoon speed / std work. **If you are a new agent (e.g. after a context or usage-limit reset), this file is
the complete state: read it top to bottom, then act from section 7.** Deeper detail: SPEED_RESEARCH.md (speed),
STD_CONVERGENCE.md (action std), FINDINGS_2026-11-30.md (morning findings), README.md (index of this folder),
CLAUDE.md at the repo root (rules, commands, architecture). Keep this file current after EVERY event, decision or
result, and bump "Last updated" (user's standing request, 12:50 and 15:10: "if the limit resets, your entire context
should be in that"). The user may switch agents at any time.


**2026-12-02 21:50 (speed-6 fork session):** main `c48ebb5` = final.pt (root + submission/) = speed-6 X2 model_399 (stage5 config warm from stage4 m399, 400 it, KL anchor 0.3 to stage4 m399 at every command; sha256 a66c80d5...). 288 runs: 5 falls (stage4 m399 22, PBT r01/m2 20, S4V 7); flat 6.42/5.82 m/s at 6.5 (0/10 kg). Code on speed6_rebuild `cbb9e1e`. Earlier: stage4 m399 702-run o40 eval = 50/702. Not yet run on X2: fresh seeds, 702-run o40, ww/torque probes.
---

## 0. CURRENT STATE (2026-12-03): read [STATE_2026-12-03.md](STATE_2026-12-03.md) first

Active work: `/home/team8914/interiit/xterra_speedmax`, branch `speedmaxfinetune` (local, not pushed). The speedmax
search ended (10/10 vetoed); unit `xt-run-all` is preparing THREE std-converged candidates (x2, fastest r02/m3, stable
r01/m0) in `candidates/<name>/` for the user to choose (`train/run_all.py --choose`). Sections 1-11 below are the
29 Nov - 1 Dec state (history); section 12 (event log) is current.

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
- 05:05 [decision] S4T hold removed, full S4T launched (xt-e2e, 2000 it from S4S m1000, T30 values, export wheel lock, slope gates 15-25). Hand gate of T30 m399 passed (slope 0/72, broad 5/144, drift PASS). Run continues autonomously to the end of S4V per the user (stop on any failed check). 226 tests pass.
- 05:38 S4T gate 500: 25/72 broad falls (18 pitch-forward after trips, front payload corners). Diagnosed as a one-checkpoint spike: same seeds, stage m400 5/72, m600 3/72, m700 6/72; curriculum / terrain / ADR flat 400->600; stage config identical to validation T30 (only max_iterations differs). No change (diagnose-before-changing); selection re-scores on 288 runs. Evals: logs/branches/screens/eval/s4t_stage_m{400,600,700}.
- 06:13 S4T gate 1500: 18/72 broad (11 roll, 7 pitch; front payload 15/18); slopes still 0/72, 0 self-contacts. Neighbours on the same seeds: m1400 2/72, m1600 5/72 -> second one-checkpoint spike (500: 25, 1000: 6). Checkpoint-to-checkpoint variance on the broad screen is large (2-25/72); selection's 288-run re-score is the guard. Note for S4V screens: a single m399 per screen is noisy; judge the top 2 on 288 runs as planned. No change.
- 06:44 USER OBSERVATION CONFIRMED: at zero command on slopes the S4T gate-1000 policy DRIVES UPHILL 0.45-0.66 m/s (slope15-25 hold rows, 0 and 10 kg). The hold metric only counted roll-back (rollback_mps), so it reported 0 = pass: test flaw. Wheel lock does not engage (wheels > 2 rad/s). Same creep bias as on flat, larger on slopes. S4V screens NOT started; waiting for the user's decision on the hold fix. Also asked: yaw on slopes (trained via random commands on tilted robots, never measured), post-fall behaviour (episodes end at a fall, so it is untrained).
- 07:09 Slope yaw/hold probe done (SLOPE_ROOT_CAUSE.md 17): hold creep 0.46-0.66 m/s uphill (lock never engages); turning while driving weak on flat (0.72-0.75 of command) and nearly absent across 20-25 deg slopes (0.01-0.12). Awaiting user's plan decision; S4V not started.
- 07:20 S4T DONE: selected m1000 (23/288 broad, not sig. worse than S4 9/288 but borderline; slopes 0/72; drift PASS w/ lock). m1999 gated (6/72) and re-selected: 29/288. Launched S4V screens: unit xt-s4v-screen (baseline v_base, smoke, pairs G+4, 4a+4t).
- 07:43 [handover] xt-s4v-screen STOPPED (baseline v_base done; smoke interrupted, no screen trained) at the fork session's request: user changed the plan there (wheel lock ~8 rad/s; S4T retrain for yaw / zero-command hold, then S4V). S4T/S4V work is driven by the fork session (local_50e9e489) from here. Baseline results kept: logs/branches/screens/eval/v_base (S4T m1000 at cap 6.5: top speed 5.03 m/s 0 kg / 4.84 10 kg, 27 same-side wheel contacts in ww_probe; note ww_probe fix: xt_adr popped).
- 07:44 [decision] USER 'Yes, go with it': (1) wider wheel lock 8 rad/s validation (xt-lock8-eval, CPU); (2) S4T yaw validation Y3 / Y45 (slope_tilt.yaw_track std 0.25, weight 3 / 4.5; xt-yaw-val, 400 it from S4S m1000); (3) then full S4T re-run, then S4V. Origin session's xt-s4v-screen stopped after my message (S4V from the old S4T would be discarded). New: deploy_audit --slope-yaw, hold_speed_mps metric, yaw_track knob (null = unchanged). 228 tests pass.
- 07:44 [handover received] origin session stopped xt-s4v-screen; S4T/S4V driven by the fork session from now. Inherited: gates.gate_last [S4T,S4V]; ww_probe fix; S4V baseline on S4T m1000 at cap 6.5 (logs/branches/screens/eval/v_base): top 5.03 m/s 0 kg / 4.84 10 kg, 27 same-side wheel contacts (ww_probe), broad 1/72, slopes 0/72. OPEN (user decision before S4V): SLOPE_PLAN 10.3 '0 wheel-wheel contacts' cannot hold when the reference already has 27; proposed rule 'not more than reference beyond Poisson noise' (S6 ww_worse).
- 07:46 [decision] USER: 'do the required changes and resume' + 'once code is written run it directly without my approval' (user asleep). S4V wheel-contact rule = not more than S4T winner beyond Poisson noise (gates.s4v_ww, ww_count in apply_accept, s4v_accepts); 228 tests pass. Running autonomously: lock8 eval -> yaw validation -> full S4T -> S4V screens -> S4V. Stop and report only on a failed check; no commit/push.
- 07:51 Hold on slopes NOT fixable by the wheel lock (SLOPE_ROOT_CAUSE.md 18): w_eps 8 halves it (25 deg 0.24-0.42 m/s), brake gain oscillates (obs delay). Needs a policy-side fix; open item for the user. Continuing: lock w_eps 8 if broad/audit not worse; yaw validation running (Y3/Y45 ~08:20 trained).
- 07:53 [decision] wheel lock w_eps 2 -> 8 adopted (broad / audit / slopes unchanged, slope hold halved; SLOPE_ROOT_CAUSE.md 18). Every pipeline export from now uses it.
- 07:59 [decision] USER (going to sleep): 'just pick the best and start S4T training and continue'. Automated: unit xt-yaw-pick waits for xt-yaw-val, then train/branches/pick_yaw_and_launch.py (rule in its docstring: safety vs S4T m1000 first, then best turning ratio; none safe -> keep current S4T, go to S4V) edits yaw_track, archives the first S4T, launches xt-e2e.
- 08:00 Overnight chain armed: xt-yaw-pick (pick yaw variant, archive S4T v1, launch S4T re-run) -> xt-chain-s4v (S4T pass check -> S4V screens, sequential evals -> pick_s4v_and_launch.py -> full S4V). Rules in the scripts' docstrings. Stops and logs on any failed check.
- 08:32 Yaw pick: Y45 (std 0.25, weight 4.5). 72-run validation vs S4T m1000: broad 1/72 vs 6/72; slopes 0/0; turning while driving 0.62 vs 0.55 of command (target 0.85 NOT met; picked as best per user); spin 0.93 vs 0.87; hold max 0.42 vs 0.66 m/s. S4T re-run started 08:32 (first S4T archived in logs/pipeline/_superseded_*_S4T_v1_no_yaw).
- 10:34 S4T v2 selected m1500 (16/288, check PASS). Turning test: spin fixed on slopes (0.97), turning while driving still poor on slopes (25 deg across 0.00). S4V baseline: 5.04 m/s at cmd 5, collapses at 6+; ww 8; broad 2/72. S4V screens pair 1 (G, 4) training. SLOPE_ROOT_CAUSE.md 19.
- 11:51 Fixed stale test (test_s4v_env follows speed.same_side.enabled; G picked = off) and stale config comments (S4V hold note, same_side line). Tests all pass. Nothing committed: awaiting the user's word.
- 12:16 S4V resumed from model_800 with cap 2000 iterations (trainer --max_iterations 2000 --checkpoint model_800.pt). Curriculum docs updated for reproducibility (PLAN_AND_CURRICULUM 'Chain as run', REPRODUCIBILITY, CLAUDE test count). 229 tests pass.
- 12:25 Fine-tuning clone (/home/team8914/interiit/xterra_fine_tuning, branch fine_tuning) updated to the current curriculum: merged origin/scratch_run 7f617b4 + copied today's uncommitted code/config/tests/docs (no logs/); local commit ad73873, NOT pushed; 227 tests pass there (2 skipped: offline runs). Fine-tuning kit itself not yet ported (FINE_TUNING_COMPAT.md). Main repo untouched.
- 12:36 Fine-tune port done in the clone (branch fine_tuning, local commits 6c3f550 conflicts removed: old kit with DC law / governor / forbidden paths / Deploy-Ride, bench logs, zip; PBT V3 floor fixed; cfee32c S4F stage: config-driven reward groups, ft_accepts, screen + scorer, tests 246 pass). Copied to ./fine_tune (docs, old plans with rule banners, pbt_kit, scripts, tests, s4f_port.patch + README). NOT applied to this repo (S4V training); patch applies except total_iterations (S4V now 4000 -> set 33501). Nothing pushed.
- 12:38 S4V resumed from model_1300 with 4000 iterations + speed_progress rule (cmd 6.0). 230 tests pass.
- 13:52 Branch curriculum_till_speed prepared in worktree /home/team8914/interiit/xterra_curriculum_till_speed (from scratch_run 7f617b4 + today's working tree; user: clean improved curriculum, T4 gate_last all stages + J3 turning/slope-hold battery in S4T/S4V gates + selection tie-break; T1 drop-S4S OUT). 233 tests pass. NOT committed/pushed yet: waits for S4V frozen (then copy logs/pipeline, commit, push). Fine-tune: single GPU noted in fine_tune/PLAN.md; D1-D7 OPEN (user decides; no fine-tune code changes until the user says start).
- 13:56 USER fine-tune decisions: D1 start S4V winner; D2 priority slope>falls>speed>turning>CoT; D3 yes (G5 = track_ang_vel_z_exp x1.5); D4 x2/x0.5; D5 500 it; D6 apply once S4V winner chosen; D7 do NOT commit or push anything (also holds the curriculum_till_speed push until the user confirms). Preparing step A in the clone (uncommitted).
- 13:59 Fine-tune step A prepared (clone, UNCOMMITTED per D7): re-based on the current tree, G5 turning group (D3), single-GPU runner + turning/hold battery, scorer with D2 priority + CoT rel. to REF, identity test S4F@1.0 vs frozen S4V (runs after freeze); 250 tests pass in the clone. fine_tune/s4f_port.patch regenerated: applies cleanly here. Apply per D6 when S4V's winner is chosen.
- 14:19 New viewer train/eval/terrain_ramps.py: vendored Terrain.py (unmodified, imported by path) + static ramp course 10/15/20/25 deg up via plateaus then down, no drop-offs along +x (checked by ray-cast: continuous 0 -> 9.58 m). Best S4V model so far: gate 3000 export.
- 15:01 S4V DONE: selected m3000 (7/288, 4.70 m/s at cmd 6.0) but REJECTED vs S4T on wheel contacts 18 vs 7 (limit 14.7). Pipeline finished (final off). SLOPE_ROOT_CAUSE.md 20. Committing locally (user: 'Yes, after S4V'); .gitignore excludes the superseded S4T v1 raw run / exports / console log.
- 15:06 [decision] USER: accept S4V anyway -> stages.S4V.accept_override; state accepted=True (rule failed: wheel contacts 18 vs 7). S4V m3000 is the chain's result. 231 tests pass. Not committed yet.
- 15:15 [decision] USER: export + submission now, tests later, push scratch_run only (no main merge). final.pt = S4V m3000 @6.5 with wheel lock; loads (runner + export_final --check OK). logs/eval not regenerated; final clamp choice pending.
- 15:27 PBT port plan written (user request: port the old PBT_IMPLEMENTATION_PLAN mechanisms exactly to scratch_run, no logic change without asking): fine_tune/PBT_PORT_PLAN.md. Plan only; nothing implemented or launched. Every item tagged SAME / MAP / Q-n; 21 open questions in its Part K (hardware, REF, S4V env wide kernel + moving force ADR, groups for stand_hold, scales delivery, screen, slopes, latency, V3 floor, laws, dates, reproduction path, S4F vs PBT). Awaiting the user.
- 15:59 USER answered PBT port questions (recorded at the top of fine_tune/PBT_PORT_PLAN.md): this PC only, REF S4V m3000, keep wide kernel, S4V moving force ADR, broad screen, drop 40 ms latency, beta like S4V (0.3), source initial vectors, replay + pipeline fine-tune stage, this branch after xt-final, missing health = veto, health = pipeline hard_failure. Pending: Q4 Q5 Q7 Q9 Q10 Q13 Q16 Q17, P=4/5. Measured: training startup ~10 s (S4V launch 11:42:12 -> model_0 11:42:23).
- 16:16 curriculum_till_speed pushed (6ea9277): other session's worktree WIP committed + scratch_run merged; T4 gate_last all stages, J3 turn_hold, gates.screen broad in every stage (user), CG along gravity unchanged; 232 pass / 2 skip. scratch_run untouched; xt-final still running.
- 17:16 USER: PBT port questions all answered (P=5 source vectors, 4 source groups, anchor incl. wide kernel + stand_hold, config-copy scales, broad screen, slope/ww vetoes with no new slope fall, no latency, xterra2026 only, V3 floor REF-0.1 on probe best, beta 0.3, adopt, eval overlap, 8 rounds one training at a time, no date bound, ~30 h). Recorded in fine_tune/PBT_PORT_PLAN.md. Implementation on scratch_run after xt-final ends, on the user's go.
- 17:16 FINAL done: S4V@5.50 picked (13/576 vs best_s2 raw 26/576; clamps tie); audit 277/307 (training law), 278/307 (DC); final.pt / submission / logs/eval regenerated, load checks OK, 231 tests pass. Committing + pushing scratch_run, then merging into curriculum_till_speed.
- 17:32 PBT implemented (uncommitted): train/pbt/{common,pbt_core,worker,eval_member,coordinator,replay}.py, configs/pbt.yaml, task E2E-PBT + reward buckets in e2e_env_cfg.py, tests test_pbt_{core,env,protocol}.py; full suite 259 passed. Dry hub logs/pbt/_dry (config logs/pbt/_dry/pbt_dry.yaml): REF evaluated, numbers = S4V gate 3000 exactly (audit 276/307, turn 0.104, CoT 0.421, probe best 5.31/5.00), ww 22 (S4V accept probe had 18). Round-1 instructions written. No training launched: awaiting the user's go for the dry run (2 rounds x 5 x 21 it), then the real run. HEAD moved to 7f6b93a (final.pt @5.5) by another commit.
- 18:09 PBT dry run passed (logs/pbt/_dry; all mechanisms exercised). Risk: critical audit check "front wheels not behind hips" REF margin 3 mm in yaw_+1_mu1.6 -> vetoed 5/5 members r1, 3/5 r2 (21 it). Added source rule: all vetoed twice -> stop. Code moved to fine_tune/pbt + fine_tune/pbt.yaml (user); unaudited S4F files removed from fine_tune/. Real hub logs/pbt/hub: init + REF evaluation running. Launch: fine_tune/launch.sh (unit xt-pbt).
- 18:19 REAL PBT LAUNCHED: unit xt-pbt (fine_tune/launch.sh), hub logs/pbt/hub, log logs/pbt/run.log + logs/pbt/hub/PBT_LOG.md. REF (S4V m3000) on seeds 500-547 (144 broad runs): 6/144 falls, cruise 3.237, probe best 5.31/5.00, audit 276/307, slope falls 0, ww 17, CoT 0.421. Veto rule for "front wheels not behind hips" = source (option A; the user did not answer B/C before launch). Round 1 m0 training since 18:18; ~1.85 h/round, 8 rounds -> ~09:15 Wed 2 Dec. Status: $PY fine_tune/pbt/coordinator.py status. Clean stop: touch logs/pbt/hub/STOP.
- 20:47 [decision] USER: manual gate after EVERY PBT round (search waits; I report verdict + full report; user picks best via `coordinator.py choose R mX`; best = rank 1, veto waived, every replaced member copies it). Round 1 best = m2 (user). Round 2 from m1 (auto rule) stopped 20:44, archived logs/pbt/hub/_discarded/r02_from_m1_auto_rule. Relaunched 20:46: round 2 = all members from m2 (m2 continues; m0,m1,m3,m4 perturbed copies). Reports: logs/pbt/hub/reports/round_RR.md. 260 tests pass.
- 22:25 [decision] USER 'Apply both' (PBT logic change, after round 1): F = 2 zf + zs + 0.5 zt + 1 zv (zv = flat top speed 0/10 kg, unit 2 % of REF's); the 5 margin critical checks (gap 5 mm, wheels ahead of COM 1 cm, wheels behind hips 1 cm, hips 0.05 rad, stance 0.05 rad) veto only beyond tolerance, the 4 actual-failure checks stay strict. Staged in the scratchpad (18 core tests pass); applied at round 2's gate: stop xt-pbt, copy code, new code hash, round 1 best F recomputed (7.23 -> 10.05), round 2 auto proposal re-made, restart. Recorded in fine_tune/PBT_PORT_PLAN.md 'Sixth answers'. Under the new rules round 1 is still m2 > m4 > m3; m2 still vetoed by 1 mm (wheel behind hip 6.1 cm), m3 no longer vetoed.
- 22:41 'Apply both' applied (xt-pbt stopped at the round-2 gate, code 80c0d293 -> 42115908, 264 tests pass, relaunched; round_02 report re-made, old proposal kept as decision_auto_v1.json / round_02_v1.md). ROUND 2 REGRESSION in falls (same seeds 500-547): all members 10-20/144 vs REF 6 and r01/m2 1/144; speed up (index 3.35-3.53 vs 3.14, top 5.50-5.70 / 5.32-5.52). m2 (continued) has real self-contact in spin-in-place (V1). Survivors m4 (F 4.06, 10 falls) and m1 (F 0.07, 15 falls). Waiting for the user's round-2 pick.
- 22:58 USER: fresh-seed check before the round-2 pick. Unit xt-pbt-diag (8 workers; xt-pbt idle at the gate): r01 m2, r02 m2, r02 m4 on seeds 800-847 (144 broad runs each, rp.terrain, xterra2026), out logs/pbt/hub/diag/fresh800/ (summary.json). Question: was r01 m2's 1/144 real, and did round 2 degrade it? Finding so far: the r02 m2 self-contact in spin-in-place grows with G2 x0.5 (front-thigh gap 1.9/1.8 cm r01 -> touching r02).
- 23:20 Fresh-seed check done (seeds 800-847, 144 runs each): r01 m2 7/144 (2.4-9.7 %; seeds 500 gave 1/144), r02 m2 19/144 (8.6-19.7 %), r02 m4 11/144 (4.3-13.2 %). Reading: r01 m2's 1/144 was partly seeds (true rate ~REF level); round 2 degraded the m2 line; m4 between. r02 m1 not checked (offered to the user). Search still paused at the round-2 gate.
- 2026-12-02 01:31 [decision] USER: search v2 (fine_tune/PBT_PORT_PLAN.md Part L, L.0 = answers): z_top removed; archive + backjump; grace round (hard = V0/V1/V6/V7/V8); fresh-seed checks of the top 3 each round (seeds 800+100(r-1)); learned rules fine_tune/pbt_rules.yaml (R1 proposed, NOT approved: G2<=0.5 & G1<=1.0 for >=1000 it -> spin self-contact; G2 alone contradicted by r02 m1/m3); ridge direction model + earned trust (0.6). Restart from the end of round 1 keeping the user's pick m2: round 2 v1 moved to logs/pbt/hub/_discarded/r02_from_m2_v1 (MOVED.json), round-1 v1 decision -> decision_v1.json, state reset to round 1. Reproducibility: decision_inputs.json + `coordinator.py redecide R --check`, provenance/<code hash>/ snapshots. 276 tests pass, plumbing tested on a hub copy. Code f36141cf. xt-pbt NOT relaunched: waiting for the user (approve R1? launch?). Preview: `coordinator.py preview 1 --best m2`. Round-2 plan: m0 (hard V8) copies r01 m2 nudged; m1/m3/m4 continue in grace; m2 continues (nudged to G2 0.55 if R1 approved).
- 01:41 [decision] USER 'Turn grace off': pbt_v2.GRACE_ROUNDS = 1; 277 tests pass; code 45c15c0a (snapshot in logs/pbt/hub/provenance/). Still not relaunched: waiting for R1 approval + go.
- 02:20 [decision] USER 'Yes, set up and launch': force ranges frozen at REF's (option B, kick<=20 N pull<=12 N offset<=0.2 vertical 0, no force ADR; per-instruction env.freeze_forces), R1 approved, exact-repeat block (archive + same-round plans). 278 tests pass; code c1d3463b (provenance snapshot). Diagnosis (paused, resumes later; logs/pbt/hub/diag/ckpt_traj, unit xt-pbt-diag): r01 m2 falls 13/19/19 at it 100/200/300 vs 1 at it 500 -> segment results very noisy; ADR force ranges swung 0-100 N inside segments. Training curves (fall terminations, episode length) do not see the Terrain degradation. xt-pbt RELAUNCHED 02:20: round 1 v2 decision (best r01/m2; redecide --check MATCHES) -> round 2: m0 exploit r01/m2 {G1 .9 G2 .55 G3 1.25 G4 1.25}; m1 backjump REF {G1 1.8 G2 1.1 G3 .8 G4 .8}; m2 continue_nudged r01/m2 {G1 .9 G2 .55 G3 1.25 G4 .8} (R1 + already trained); m3 continue {G3 2}; m4 exploit r01/m2 {G1 1.1 G2 .45 G3 1.25 G4 .8}. r02/m0 training verified (frozen forces line, scales, warm start, anchor, terrain restored). Gate ~04:40 (+ fresh checks of top 3 on seeds 900-947).
- 02:50 [recovery] PC rebooted ~02:45 (r02/m0 at it ~494/501, no model_500). Partial run archived to logs/pbt/hub/_discarded/r02_m0_interrupted_reboot (not evidence); xt-pbt relaunched 02:50, r02/m0 re-runs from scratch with the same instruction (seed 2000), code c1d3463b unchanged; verified frozen forces, scales, terrain restored. xt-pbt is NOT reboot-safe (plain systemd-run unit). Checkpoint diagnosis still paused (xt-pbt-diag, resumes from summary.json). Gate expected ~05:10.
- 02:55 USER 'Yes, add auto-resume': xt-pbt-resume.service (fine_tune/xt-pbt-resume.service -> ~/.config/systemd/user, ENABLED, linger on) runs fine_tune/pbt/resume.py 90 s after boot: archives interrupted segments of the current round to _discarded/rRR_mM_interrupted_<ts>, clears running_*, logs [recovery], relaunches launch.sh. BEFORE ANY DELIBERATE STOP: touch logs/pbt/hub/NO_AUTORESUME (STOP / STOPPED / phase stopped also block it). Tests tests/test_pbt_resume.py (3). resume.py is not in the code hash (operational only). Note: xt-e2e.service is also enabled at boot; it exits ('pipeline already finished').
- 04:25 USER 'I need you to automatically select the member after every round': fine_tune/pbt.yaml manual_gate false; coordinator's automatic branch also runs the fresh-seed checks and writes the round report + '[gate] round R decided AUTOMATICALLY' line. Applied at the round-2 gate by a switch-over script (NO_AUTORESUME, stop, new hash + snapshot, relaunch); round 2 decided by the automatic rule (best = top F among non-vetoed members). Round 2 so far: m0 12/144, m1 17/144, m2 32/144 (fastest: top 5.64/5.41, cruise 3.88) vs REF 6. main/origin-main already holds a94cf63 = r01 m2 submission (made 00:46, not reproducible from main: PBT code absent; model card claims 1/144, fresh seeds 7/144); proposed fix commit awaits the user.
- 04:59 [recovery] coordinator crashed 04:56 at the round-2 decision (pbt_v2.update_trust KeyError 'rules'); fixed (rules-forced nudges not counted for trust) + test; relaunched with automatic selection, code b941591e. ROUND 2 (auto): best r02/m3 (G3 x2, 2nd round) F +2.56, 5/144 falls (fresh seeds 900: 13/144). m4 F +2.61 vetoed (hips 0.276 at fwd_3mps), 4/144 (fresh 8); m0 12 (fresh 9, soft vetoes); m1 17; m2 32 (fastest 5.64/5.41). Trust 0.6 -> 0.7 (model 6/6 right vs random 1/6). Round 3 training since 04:59: m0 exploit r02/m3 {.9,1.1,2.5,.8}; m1 backjump REF {1.98,.99,1,.64}; m2 backjump r01/m2 {.99,.605,1.562,.64}; m3 continue G3 2; m4 exploit r02/m3 {.9,.9,2.5,.8}. Issue: auto rule ranks on search seeds only; fresh seeds disagree (m3 13 vs m4 8). Checkpoint diagnosis still paused (CPU busy with evals).
- 05:11 USER 'Yes, apply now' (pooled ranking): every member + REF on the round's fresh seeds (800+100(r-1)); F / ranking / backjump / bottom on search+fresh (288 runs) where member and REF both have them (pbt_v2.pool, archive ref_metrics); rounds 1-2 backfilled at the round-3 gate (~75 min once). redecide 1 and 2 still MATCH. Code 702e1ee8. Stop with NO_AUTORESUME; r03/m0 (it 220) archived by resume.py and re-run; round-3 instructions restamped to the new hash (decision-only change; old hash kept as code_hash_written) after the worker refused them (rc 3, as designed). Relaunched 05:11. NOTE: other Claude sessions on this machine also drove this hub: 447855eb made + PUSHED main a94cf63 (r01/m2 submission, 00:46); 52b68173 did the 01:24 rewind (_discarded/r03_from_r02m4_v1) and picks; 8794fefc (00:56). Only ONE session should drive xt-pbt.
- 2026-12-02 01:16 USER picked round-2 best = m4 ('continue from round 2' while the v2 redesign is discussed; v2 spec = PBT_PORT_PLAN.md Part L, not built). z_top still in F (removal approved but not applied). Round 3 running (xt-pbt): all members copy r02 m4 (m3 gets G2 0.5 again), m4 continues; ~2 h, then gate.
- 2026-12-02 01:23 USER: stop. xt-pbt stopped during r03/m0 training (partial, no done.json); no GPU/CPU jobs left.
- 2026-12-02 01:24 USER: rewind to round-2 gate for the v2 search. r03 (partial m0) and round-2 decision.json/choice.json (m4) moved to logs/pbt/hub/_discarded/r03_from_r02m4_v1 (state.json.pre_rewind kept). xt-pbt NOT restarted.

- **2026-12-02 13:15 (status check):** PBT ran rounds 3 and 4 automatically and **stopped itself at 10:28** by the
  early-stop rule (window 3, min_gain 1.0): round-4 best F 3.26 (r04/m2) vs round-1 best 7.23. Caveat: 7.23 was round
  1's search-seed-only F; on the pooled 288-run basis r01/m2 is F 6.16 (8/288 falls), still the best snapshot in the
  archive, so the stop holds on like-for-like numbers too. Round 3 best r03/m0 F 0.82 (28/288); round 4 best r04/m2
  F 3.26 (14/288, top 5.32), r04/m1 F 3.21 (14/288). REF fresh falls per round 3/5/9/4 of 144. xt-pbt inactive, phase
  stopped; nothing committed or pushed. Next per the coordinator: `coordinator.py final` (needs the user's word).

- **2026-12-02 14:50 (speed-6 rebuild, user "Rebuild from doc"):** the friend's high-speed curriculum
  (`~/Downloads/s4v_high_speed.md`; code never pushed) rebuilt in a SEPARATE folder `/home/team8914/interiit/
  xterra_speed6` (git worktree, branch `speed6_rebuild` from `7f6b93a`, logs/pipeline up to S4V copied). Design and
  interpretations: that folder's `docs/speed6/SPEED6_REBUILD.md`. Existing tests/eval scripts untouched (241 pass =
  229 + 12 new). Running: unit `xt-speed6` (chain A2 -> P -> stage1 -> stage2 -> stage3, 400 it each, ~15 min/stage,
  anchor S4V m3000 beta 0.3 gated <= 5.5) and `xt-speed6-eval` (S4V m3000 reference + m200/m399 of each stage through
  run_pipeline's S4V gate + 288 runs; results `logs/speed6/eval/<tag>/summary.json`). Stop: touch
  `xterra_speed6/logs/speed6/STOP`. Nothing committed. This main checkout and the PBT hub are not touched.

- **2026-12-02 14:57 (user "ok start the replay"):** PBT reproducibility replay of round 1 m2 (the `main` submission):
  `coordinator.py lineage m2 --round 1` -> `logs/pbt/lineage_m2_r01.json` (1 segment: REF S4V m3000, G2 x0.5, seed
  1002, 501 it, forces moving as in the search); unit `xt-pbt-replay` runs `replay.py` into `logs/pbt/replay/m2_r01/`
  (log `logs/pbt/replay/m2_r01.log`). Second GPU training next to xt-speed6 (18 GB of 23 GB; both ~2.4x slower).
  Original output sha c27d7327...; replay is not bit-identical (GPU), to be judged on the same eval (search seeds +
  fresh seeds 800) once CPU frees up after the speed-6 eval queue.

- **2026-12-02 15:00-15:06:** user: "don't bother with round 1 m2, start from S4V" -> replay STOPPED (unit
  xt-pbt-replay), partial run archived to `logs/pbt/_stopped/replay_m2_r01_2026-12-02_1500/` (not evidence). Speed-6 (from
  S4V m3000) continues. User: TensorBoard consistent from start to finish in xterra_speed6 -> S0-S4V run dirs copied
  there (2.7 GB); `train/branches/tb_sync_speed6.py` (unit xt-speed6-tbsync) = pipeline tb_sync unchanged + speed-6
  stages after S4V (Pipeline/stage 8-12); TensorBoard unit xt-speed6-tb on port 6007. S0-S4V curves identical to the
  main view.

- **2026-12-02 15:10-15:20 (xterra_speed6):** TensorBoard S4V cut at model_3000 (user "Yes, cut at 3000"; units
  xt-speed6-tbsync / xt-speed6-tb :6007 recreated). Chain trimmed (user: "just run the parts ... that achieved speed
  6.5+"; A / A3 redundant): A2 done 15:11 -> P (running) -> stage1 200 it -> stage2 400 it (m399 = doc's 6.55 m/s);
  stage 3 dropped. Units xt-speed6 (stops after P via logs/speed6/STOP), xt-speed6-v2 (stage1/stage2, stop file
  STOP2), xt-speed6-eval-v2 (stage1 m200, stage2 m200/m399). S4V m3000 reference eval reproduces the doc's baseline
  (0/72, flat 5.31/4.92/4.41 m/s at 5.5/6.0/6.5) and our 7/288.

- **2026-12-02 16:50 (xterra_speed6 results; chain + evals complete 16:33):** 288 runs (seeds 200-295) / flat 0 kg at
  cmd 6.5: S4V m3000 7/288, 4.41 m/s; stage1 m200 33/288, 5.75; stage2 m200 46/288, 6.36; stage2 m399 24/288, 6.04
  (10 kg 5.29). Doc claimed stage2 m399 6.55 / 6.04 m/s with 16/72; ours 4/72 on the same 72-run subset. Audit
  278-281/307, 0 self-contact, slopes 0/72 for all. Every speed-6 checkpoint falls 3-7x more than S4V (cruise, front-
  corner payload, trips above 4.5 m/s): none passes "never degrade". Nothing committed; units idle except tb.

- **2026-12-02 17:09 (xterra_speed6):** user: curriculum updated, "append the new stages". Friend's updated doc + their
  code now in `~/Downloads/xterra_high_speed_challenge-super_speed` (read only). Stage 4 (warm stage2 m399, 400 it, cap
  7.0, = stage 3 + thigh_drive 0.75 + sustained_torque -3.0/0.48, values checked against their speed6_stage4.yaml)
  running as unit xt-speed6-s4 (then evals stage4 m200/m399, ~17:25 train end, ~18:05 evals). Stage 3 (ablation) not
  run. TensorBoard: stage 4 = Pipeline/stage 12.

- **2026-12-02 ~17:20 (user "pussh it to github"):** speed-6 code committed in xterra_speed6 as `3de5303` on branch
  `speed6_rebuild` and pushed (new branch origin/speed6_rebuild). Code, configs, scripts, tests, docs only; logs
  (git-ignored) not included. MuJoCo viewer (terrain_view_xt2026.py) opened for the user on stage2 m399.

- **2026-12-02 17:29 (xterra_speed6, user: 1k more iterations on high obstacles, robustness while keeping speed):**
  stage 4 trained 17:09-17:26 (evals m200 / m399 running in xt-speed6-s4). Stage 5 = stage 4 + tall boxes (7-12 cm)
  on all four box columns + row_mix 0.75, warm stage4 m399, 1000 it, unit xt-speed6-s5 (~18:15 train end; evals
  m500/m800/m999 after stage 4's, ~19:20). Config + script uncommitted (not pushed).

- **2026-12-02 (motor-law audit, user: "make sure EVERYWHERE we are using the new motor curve"):** training (every
  S0-S4V and speed-6 run: XtCurveActuatorCfg on hip/thigh/knee, verified 38.71 / 27.46 / ~0 N·m at 0 / 15 / 24 rad/s,
  knee 2tau(2w), braking flipped) and every evaluation we ran (gates, 288 screens, audit, slopes, speed probes,
  viewer) already use the curve. In xterra_speed6 the tools' DEFAULT law was the organisers' DC law ("auto") when no
  law is passed: switched to xterra2026 in scripts/_actuator.py, speed_probe.py, terrain_headless{,_sweep,_cam}.py,
  terrain_ramps.py (243 tests pass; uncommitted). Still DC by design: deploy.yaml actuator block (organisers'
  format), vendored Terrain.py run directly, run_pipeline.final's "auto" comparison column, explicit opt-ins. The
  main checkout (scratch_run) still has the old defaults.
- **(follow-up, user "update this everywhere, even on main and push it"):** the 6-file default change committed and
  pushed: main 99029a3, scratch_run 71f027c, speed6_rebuild 20e3e83 (only those 6 files; scratch_run's other
  uncommitted PBT work untouched). main has a PRE-EXISTING failing test (test_root_and_submission_final_identical:
  root final.pt != submission/final.pt since a94cf63), not caused by this change.
  plus test_motor_law_everywhere.py guard (5 tests) on all three branches, pushed.

- **2026-12-02 ~19:30 (user: "CHANGE it ... forget about the old curve entirely ... consistently new values
  everywhere", push):** leg numbers = the posted curve: EFFORT_HIP = XT_PLATEAU 38.71, HIP_NO_LOAD_SPEED =
  XT_ZERO_SPEED 24.3 (knee 77.42 / 12.15), wheels unchanged; retired values only as RETIRED_* constants. Every
  tracked deploy.yaml / env.yaml record upgraded with the new scripts/motor_curve_upgrade.py (also run on this
  checkout's untracked logs: 1553 files); scripts/_actuator.py refuses an un-upgraded deploy.yaml under the curve
  law. Training torque identical (verified); soft_torque_limit normaliser 40 -> 38.71 and audit speed thresholds
  19.03 -> 24.3 change with it (audit counts not comparable with earlier ones). Pushed: main e236878, scratch_run
  3e9946e, speed6_rebuild 5744c3e (tests: 236 + the pre-existing final.pt failure / 291 / 250 pass). xterra_speed6
  checkout fast-forwards after its eval queue (unit xt-speed6-curvesync, log logs/speed6/motor_curve_sync.log).
  Vendored third_party/ untouched.
- 2026-12-02 23:20 - 12-03 00:10 speedmax fine-tuning BUILT, not launched (user: "Yes, start building while we tell
  you which model to start from ... keep logging every process ... reproducible ... torque max 26.12 instead of
  27.2"). Worktree /home/team8914/interiit/xterra_speedmax, branch speedmaxfinetune (local, NOT pushed):
  d4ec177 + a8247dc + bda9459 on origin/speed6_rebuild cbb9e1e (o40 numbers). Method + every decision:
  docs/speed6/SPEEDMAX_METHOD.md there. Search v2 (fine_tune/pbt) ported + mode speedmax: rank by speed (mean flat
  speed cmd 6.5/7.0 x 0/10 kg), vetoes: falls <= 6/288 (seeds 200-295), fall breakdowns <= REF + 1, every other
  measure <= REF (trips/min, unrecovered, audit checks, min gap, yaw +0.03, slopes, ww events/falls/near-misses,
  selfcol per kind) on the screen and on fresh seeds 800+100(r-1) x 96, torque (worst 5 s motor RMS) <= 26.12 N*m
  (X2 = 27.24, fails it). G5 = thigh_drive x0.5-2; sustained_torque / self_clearance / fall penalty fixed; anchor
  0.3 to REF at every command; R1 off; hub logs/speedmax/hub; unit xt-speedmax (not created). 319 tests pass (+1
  pre-existing final.pt failure). REF is EMPTY in fine_tune/speedmax.yaml until the user names it. Calibration: none
  of 15 evaluated speed-6 checkpoints passes X2's screen bounds (closest stage5 m800 fails trips/min only).
  Also committed on local speed6_rebuild 6c8ebbc (xterra_speed6; diverged from origin since 6e59524, not pushed).
- 2026-12-03 00:08 speedmax: torque limit 26.5 N*m (user "26.5 instead of 26.12", 341344e); REF = X2 model_399
  (user, 73a67c0); hub initialised (code b7e232ddd4ef). Unit xt-speedmax-ref (fine_tune/run_ref_speedmax.sh in
  xterra_speedmax) waits for the X2b evaluations (other session) to free the CPU, then `coordinator.py ref`:
  REF GPU probes x2 + evaluation (~40 min); log logs/speedmax/ref.log + hub PBT_LOG.md. Round 1 NOT launched (ask).
- 2026-12-03 00:17 speedmax LAUNCHED (user: "shift to 14 worker and begin finetuning"). Unit xt-speedmax
  (xterra_speedmax/fine_tune/run_speedmax.sh: `coordinator.py ref` then `run`), code a73efc03a81e (git 3341151),
  eval_workers 14. Machine was idle at launch (another session stopped all xt units at 00:14 on the user's word).
  Fixed before launch: selfcol_probe KeyError on ADR envs; GPU probes now import this checkout (PYTHONPATH; the
  editable install points at the main checkout). First hub moved to logs/speedmax/_superseded/hub_20261203_*.
  Stop: touch logs/speedmax/hub/NO_AUTORESUME logs/speedmax/hub/STOP. Auto-resume unit NOT installed (ask).
- 2026-12-03 00:23-00:41 speedmax: TensorBoard xt-speedmax-tb on :6008; auto-resume xt-speedmax-resume.service
  installed + enabled (user asked); periodic reports at :07/:32 (session cron). Two REF-evaluation fixes, each a
  fresh hub or a logged [recovery]: (1) model_REF.pt has no iteration in its name (52c746f, hub re-initialised,
  code 3ee5cb4fa8ce); (2) the REF audit hung: X2's params/deploy.yaml carries the retired linear leg numbers (X2 was
  trained before the o40 commit) and _actuator.py refuses them -> scripts/motor_curve_upgrade.py on hub ref/params
  (originals in ref/params_pre_o40). Member checkpoints are trained here, so their params are o40 already.
- 2026-12-03 01:35 speedmax branch made self-contained + single runner (user): commit 69c0e8c in xterra_speedmax.
  logs/speed6/<NN_stage> = copies of the speed-6 path runs (A2, P, stage1, stage2, stage4, X2; yaml upgraded to o40);
  dropped logs/pipeline/_aborted_* / _superseded_* removed; ONE continuous TensorBoard run logs/tensorboard/
  speedmax/line (S0 -> S4V@3000 -> speed-6 -> X2 -> speedmax best), built from this repo only (xt-speedmax-tbsync,
  :6008). train/run_all.py = whole training from zero (pipeline -> speed-6 -> X2 -> speedmax -> std convergence v2
  (launch_conv2: anneal 700 / 1000 it / beta 0.3 / perturb 1.0, accept std < 0.3 and Wilson falls) -> export);
  unit xt-run-all now WAITS for xt-speedmax, then runs speedmax final, convergence, export (final.pt not committed).
  Leg motor law: only xterra2026 accepted anywhere (DC / dcbrake / auto refused; DC audit removed). Hub code hash
  unchanged (search unaffected). xt-speed6-tb viewer slowdown: the MuJoCo viewer on the GPU cut training 4x.
- 2026-12-03 04:00 speedmax ROUND 1 decided: all 5 vetoed, every member SLOWER than X2 (speed obj 5.21-5.99 vs
  6.055) and 4/5 over 6/288 falls (m0: 3/288 but slower, torque 27.86, audit -4, ww 17). X2 itself: 5/288 screen,
  7/288 on fresh seeds 800-895. Round 2 (all 5 restart from X2, nudged scales) training since 04:00; if round 2
  is all-vetoed too the stop rule ends the search (~07:15) and xt-run-all continues: final check -> std
  convergence on X2 -> export.
- 2026-12-03 04:40 speedmax: fresh screen now right after each member's evaluation, REF's at the round start
  (user; 8471f80; hub code 35a59c9d4047, logged [decision]). Clean stop after r02/m0 (done), restart 04:40, nothing
  lost; xt-run-all restarted (waits for the search). ~2h25 per round. MuJoCo viewers on the GPU slow training ~4x.
- 2026-12-03 06:46 PC CRASH (journal ends 06:45:01, no OOM/kernel message; reboot 10:41) during r02/m4's evaluation
  (m4 trained 06:40). Auto-resume relaunched 10:42, but the crash had left gate.json + slope/audit.json EMPTY ->
  m4 "evaluation failed twice" -> round 2 decided "all vetoed" -> STOPPED 10:43:50; xt-run-all was stopped before it
  ran anything. Recovery (logged): tainted decision/STOPPED/empty files archived in rounds/r02/_crash_0646/, m4
  re-evaluated by hand (10 workers), unit xt-speedmax-relaunch relaunches the search when m4's metrics + fresh exist
  (re-decides round 2). Round 2 so far: m0-m3 vetoed (m3 faster 6.13 but 20/288 falls).
- 2026-12-03 11:22 speedmax search ENDED properly: r02/m4 re-evaluated (5.782 m/s, 8/288, torque 27.29, audit error)
  -> round 2 all vetoed (10/10 over two rounds) -> STOPPED by the rule. (Relaunch watcher had self-matched its pgrep;
  relaunched by hand.) User 2026-12-03: prepare THREE candidates in separate folders and choose one: x2 (X2 m399),
  fastest (r02/m3, 6.130, 28/576 falls), stable (r01/m0, 5.595, 6/576). train/run_all.py (034706b) now: speedmax
  final -> per candidate std convergence v2 -> same evaluation (288 + 864 runs on seeds 600/700/1700) -> export to
  candidates/<name>/ + MODEL_CARD.md + candidates/README.md; one continuous TB run per candidate
  (logs/tensorboard/speedmax/cand_<name>). xt-run-all started 11:24 (ETA ~15:45). Ship with
  `train/run_all.py --choose x2|fastest|stable` (user decides; commit/push on the user's word).

