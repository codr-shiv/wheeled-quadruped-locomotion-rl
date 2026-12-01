# Team 8914: technical report (outline; the PDF is built from this after the run)

1. Problem and constraints (problem statement, Review Meet 1, endterm guidelines).
2. Robot and motor model: official leg curve from iteration 0, flipped braking, DC wheel; constants as the single
   source of truth.
3. Training setup: PPO, symmetry, privileged critic, 6-frame history; the seven-stage pipeline (configs/pipeline.yaml).
4. Reward: the best_s2 reward set; the fall penalty (-250 per fall) from S1 on, none in S0 so the robot first
   learns to stand and roll; the centre-of-gravity bound (novelty).
5. Sim-to-real measures:
   - per-wheel friction;
   - payload with the corner lane;
   - ADR over gains, effort, motor noise, mass, damping, wheel spin / roll friction and sensor noise;
   - forces anywhere;
   - 0-40 ms loop latency;
   - no governor.

   Each measure is mapped to the sim-to-real gap review.
6. Evaluation:
   - deployability audit;
   - Terrain.py (the team's own stress test, vendored at commit 6f3d298; not an organiser script) on fresh seeds with
     Wilson intervals; the broad screen (all four payload corners, random per-wheel friction) from S3 on;
   - speed and CoT;
   - push recovery;
   - payload;
   - latency;
   - the sensitivity sweep.
7. Ablations and the earlier lineage. Evaluation-only, from docs/: corner lane, KL anchor, ride term, fix 10, forces
   stage, governor.
8. Timeline (docs/DEPLOYABILITY_RESEARCH.md, docs/handover/AUTONOMOUS_RUN_REPORT.md, logs/pipeline/pipeline.log).
10. Changes during the run (draft below, section 10).
11. Sources and licences (licenses/README.md): mjlab, rsl_rl, MuJoCo / MuJoCo-Warp, PyTorch; papers as cited in the
   code docstrings:
   - robot_lab, legged_gym, Lee et al. 2405.01792, Hound 2312.17507, Akkaya et al. 1910.07113;
   - Extreme Parkour 2309.14341, CaT 2403.18765, Kim et al. 2308.12517, Mittal et al. 2403.04359;
   - HIMLoco 2312.11460, Margolis et al. 2205.02824.


---

## 10. Changes during the run (draft, 2026-11-30)

The pipeline was launched once from iteration 0 (2026-11-29 11:04 IST) and ran to `final.pt` (2026-11-30 07:43). The
organisers may re-run it, so every change made after launch is listed here: what changed, when, why, and whether it
affected training or only the choice of checkpoints. Each one is a `[decision]` or `[recovery]` line in
`logs/pipeline/pipeline.log`, with the code and configuration in force saved at every restart
(`logs/pipeline/<stage>/provenance/<timestamp>/`); the faults are described in `docs/handover/e2e_live/INCIDENTS.md`.
The reward was never changed after launch: the only reward difference between stages is the planned fall penalty
(-250 per fall from S1 on, none in S0).

### 10.1 Changes that affected training

| when | change | reason |
|---|---|---|
| planned before S1 | lateral velocity +-1 m/s and yaw rate +-1.5 rad/s held at their full ranges from S1 on | S0's widening rule never widened yaw past +-1 |
| 2026-11-29 20:10 | S1 shortened from 8000 to 6000 iterations | the forward cap had plateaued at 4.44 m/s since ~iteration 1250 and the gates no longer improved |
| 2026-11-30 02:31 (before S5) | S5 trains latency in fixed steps (ceilings 25 / 30 / 35 / 40 ms, 500 iterations each) with an acceptance test, instead of one automatically widening stage | an earlier latency stage in our previous lineage was never accepted; the steps make "the highest latency that does not degrade the policy" a written rule |
| 2026-11-30 05:04 | bug fix: a speed step of S6 restored the previous stage's command range (4.19 m/s) over its own higher cap | found from the training log; the affected S6 attempt was archived (`logs/pipeline/_aborted_20261130_S6_4.44_trained_at_cap_4.19/`) and re-run; stages S2-S5 are provably unaffected (their cap equals the restored value) |

### 10.2 Changes to how checkpoints were chosen (evaluation only)

- **The evaluator.** Our Terrain.py stress test lived in a shared worktree that another user switched to another branch
  during the run (2026-11-29 19:11); one gate then ran zero episodes and was briefly counted as an improvement. From
  19:37 the evaluator was pinned to the commit every earlier gate used; a gate with zero runs is invalid; from 22:49
  the evaluator is vendored unmodified in the repository (`third_party/xterra_ultimate_test/`, byte-identity tested),
  later pruned to the files it opens (recorded rows reproduced identically).
- **The broad screen.** Terrain.py's test world always places the 10 kg payload at one corner (+7, +7, +14 cm) on one
  friction pattern. From S3 on (restart 2026-11-30 00:40), checkpoints are chosen on a broader screen
  (`train/eval/terrain_broad.py`): the payload corner cycles through all four +-7 cm corners by seed, and per-wheel
  friction is drawn from 0.25-1.25, deterministic per seed. The configuration records which screen chose each stage
  (`gates.screen`: pinned for S0-S2, broad from S3), so a re-run selects as this run did.
- **Re-score of S0-S2 on the broad screen** (288 runs per candidate, report only, no retraining): the S1 and S2 picks
  hold (45 and 48 falls vs 67 and 73 for the runners-up); S0's pick ties its runner-up exactly (16 vs 16 falls; the
  broad screen's tie-break on speed would have taken the other by 0.09 m/s). Falls concentrate on payloads over the
  front corners.
- **Selection rules added during the run:** checkpoints that stopped stroking at 0 kg are skipped (2026-11-29 21:40);
  S6 steps must not raise front-rear wheel self-contacts (22:49) and must beat the previous step's flat top speed
  (P1); S5's selection also scores falls at 40 ms latency and drops candidates significantly worse than the previous
  stage's winner (P2); `final` evaluates several forward-speed clamps and ships the fastest that meets the bar (21:40).

### 10.3 Faults and recoveries (no training setting changed)

- S0: restarts to load code fixes made after launch; a system crash (2026-11-29 13:20) zeroed the state file, rebuilt
  from the run directories, gate files and log (state now written with fsync and a backup).
- S1: a collapse detector raised a false alarm twice when the fall penalty first raised the value loss; the premature
  S1 end and S2 start were archived (`logs/pipeline/_aborted_20261129_S1_false_alarm/`) and the detector fixed. S1 was
  rolled back once (462 -> 400 iterations), which the current code would not do.
- Two PC crashes during S3's selection (2026-11-30 01:21 and 01:28) at the highest CPU load of the run; the simulation
  workers were reduced (gate workers 12 -> 8) and the selection resumed from its progress file.
- S5 kept no latency step (the 25 ms step was worse at 0 ms and at 40 ms than S4's winner), so S5's winner is S4's
  checkpoint; S6 then lacked a reference gate, which was added (`s6_reference`).
- An archived S6 directory was still matched by the run lookup, so one re-run resumed from it; the lookup now ignores
  archived directories, and the archive was moved out of the training-log tree.

### 10.4 Limitations

- **Reproducible as a procedure, not bit-for-bit.** One command (`train/run_pipeline.py run` with
  `configs/pipeline.yaml`) re-runs the same stages, rules, seeds and selection; GPU nondeterminism and the 16 resumes (23 training segments, `state.json` `run_dirs`)
  of this run mean a re-run produces a statistically similar, not identical, policy.
- S0 iterations 0-4400 have no code snapshot (provenance recording began at 15:07); their resolved training
  configuration equals the later segments'.
- S0-S2 were selected on the pinned screen (section 10.2).
- S6's wheel-contact check compared the reference at its own cap (4.19 m/s commands) with the step at 4.44; compared
  like for like the contacts were within noise, but the step also fell far more often over 288 runs (42 vs 9), so its
  rejection stands for that reason.
- Latency: at 40 ms actuator delay the shipped policy falls in 53 % of Terrain.py runs. The latency sweep's "0 ms" row
  is zero delay, below Terrain.py's built-in 1 ms and below training's minimum leg lag.
- A brief hip-calf touch (< 1 mm, deep knee flexion) occurs while driving on rough ground in every policy we tested,
  including the earlier baseline; no fall followed it.
- Speed: the forward clamp stopped at 4.19 m/s (flat top speed 4.25 / 4.31 m/s at 0 / 10 kg) against a 5.5 m/s+
  target; the measured limits are the knee's speed under the official curve and front-rear wheel reach at long strides
  (`docs/handover/e2e_live/SPEED_PUSH_PLAN.md`).

### Appendix: every decision and recovery logged during the run (`logs/pipeline/pipeline.log`)

| time (IST) | kind | summary |
|---|---|---|
| 2026-11-29 14:55 | recovery | state file zeroed by the 13:20 system crash; rebuilt |
| 2026-11-29 17:20 | recovery | false collapse alarm in S1; premature S1 end / S2 start archived; detector fixed |
| 2026-11-29 19:37 | recovery | evaluator vanished from the shared worktree; pinned to commit 6f3d298; zero-run gates invalid |
| 2026-11-29 20:10 | decision | S1 cut from 8000 to 6000 iterations |
| 2026-11-29 20:36 | decision | S6 raises the cap in 0.25 m/s steps |
| 2026-11-29 21:40 | decision | skip checkpoints that stopped stroking at 0 kg; `final` evaluates forward-clamp variants |
| 2026-11-29 22:49 | decision | evaluator vendored in the repository; S6 wheel-contact check |
| 2026-11-30 00:40 | decision | P1; broad screen from S3 (S0-S2 pinned); evaluator pruned |
| 2026-11-30 01:32 | recovery | two PC crashes during S3's selection |
| 2026-11-30 01:32 | decision | gate workers 12 -> 8; P2 (latency-aware S5 selection, larger latency gates) |
| 2026-11-30 02:31 | decision | P3: S5 as latency steps; 500-iteration steps gated on their last checkpoint |
| 2026-11-30 04:23 | recovery | S5 kept no step; S6 reference gate added |
| 2026-11-30 05:04 | recovery | S6 cap steps had trained at 4.19; fixed, step archived and re-run |
| 2026-11-30 05:15 | recovery | the re-run had resumed from the archive; run lookup fixed, re-run fresh |
