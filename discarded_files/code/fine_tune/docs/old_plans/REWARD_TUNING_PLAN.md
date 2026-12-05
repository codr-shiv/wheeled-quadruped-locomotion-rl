# Run B reward search: the complete process (branch `constrained_test`, 2026-11-28)

> **SUPERSEDED in part (2026-12-01, branch `fine_tuning` brought to the `scratch_run` curriculum).** Kept for the
> design ideas only. Where this file disagrees with the following, the following wins:
> - **Motor law:** official XTerra leg curve with **flipped braking** (`xterra2026`) in training AND every evaluation;
>   never the DC law (`dc` / `auto`) or `xterra2026_dcbrake` for gates. Wheels: DC law (14 N·m, 45 rad/s).
> - **No governor** in any export (`--slowdown` is forbidden). The only output modification is the zero-command
>   wheel lock (`export.wheel_lock` in `configs/pipeline.yaml`).
> - **Task / start point:** the E2E stages (`xTerra-Mjlab-Velocity-Dhav1w-E2E-*`), warm-started from a checkpoint the
>   pipeline produced (`logs/pipeline/<stage>/selected/`), with curriculum carry. Never `Deploy-Ride` or B 500.
> - **Paths:** the vendored evaluator `third_party/xterra_ultimate_test/` and `train/eval/`; never
>   `~/xterra_ultimate_test` or `~/interiit/xterra_ultimate_test`.
> - **Reward scales:** from `configs/pipeline.yaml` (`fine_tune.scales`), applied at the end of `e2e_env_cfg()`;
>   never an environment variable (`XT_REWARD_SCALES` is scrubbed by the pipeline).
> - **Reproducible:** screens via `train/branches/launch_screen.py`; the chosen scales go into the config and the
>   pipeline trains the fine-tune stage itself. Top-speed veto = REF - 0.1 (no 5.0 floor).
> - **Compute:** <= ~10 CPU sim workers, <= 2 GPU trainings. **Std < 0.3** convergence stays the LAST training step.
> - Current procedure: `docs/handover/e2e_live/FINE_TUNE_STAGE.md`.


> **Superseded for execution by [`FINE_TUNING_RUNBOOK.md`](FINE_TUNING_RUNBOOK.md) (2026-11-29, single GPU).** This file planned for 4 GPUs and has errors listed in the runbook's Appendix B (warm start does not carry the curriculum or optimizer; `impact_response.py` is not in the repo; `full9` duplicates `cruise55`).

For branch **`constrained_test`**: run B (`xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride`), 34 reward terms, actor history
6 frames (360 in / 16 out). This file lives untracked in the `cg_implementation` checkout until it is copied to
`constrained_test`. It replaces an earlier draft written against the wrong branch.

Submission is due **2026-12-03**, with a large margin wanted: **freeze on the evening of 1 Dec**.

---

## Part 1. The differences, in plain words

### 1.1 The two branches

| | `cg_implementation` (checked out on this laptop) | `constrained_test` (the live code) |
|---|---|---|
| Lineage | one-shot CG curriculum, window-RNN actor | Deploy family: run A → run B, MLP actor |
| Reward terms | 45 (`reward_weights.py`) | **34** (`deploy_env_cfg.py`, `_rewards()` plus the per-stage additions) |
| Actor input | 3,000 | **360 = 6 frames × 60** |
| Best policy | — | **B 500**, submitted; candidate `b500_gov_hold06` (governor hold 0.6 s), not submitted |
| Eval tools | `cg_goal_probe.py` | `deploy_audit.py` (307 checks), `terrain_headless.py` (Terrain.py, 24 seeds), `speed_probe.py`, `gov_analysis.py` |

Everything below is for `constrained_test`.

### 1.2 Reward tuning vs. the hardware-curve shift

These are two different knobs.

| | **Reward tuning** (this document) | **Hardware-curve shift** (`handover/HANDOVER.md` §6) |
|---|---|---|
| What changes | what the policy is **paid for** (weights of the 34 terms) | the **motor model** in training: the leg torque–speed limit blends from the DC law to the official o40 curve |
| What it can fix | behaviour inside the robot's physical limits: falls, trips, governor slow-downs, recovery, turning, jerk | the physical ceiling: under the DC law the knee runs at 0.89–0.92 of no-load speed and saturates 16–29 % of the time at 5.5 m/s. Reward tuning **cannot** remove that wall (run S tried: the knee just saturated more, 16 → 37 %) |
| Expected gain | fewer falls / trips, better recovery; top speed about the same | **before the deadline (Phase 1, cap fixed at 5.5): no extra speed.** A policy as safe on the official curve as B is on the DC law (B on the official curve today: 5/72 falls vs. 3/72). Top speed 5.8–6.3 m/s only comes in Phase 2 (cap 5.5 → 7.0), which needs Phase 1 accepted first and realistically lands after the deadline |
| Risk | low: same physics; every candidate is 500 iterations from B 500, the same recipe that made A 500 and B 500 | medium: new actuator code (Phase 0) and a 1,600–2,600-iteration run |
| Matters on the leaderboard if | the organisers' simulation uses the **DC law** (what training and the audit use today) | the organisers' simulation uses the **official curve** |

**Which motor curve the organisers' simulation uses is the open question in HANDOVER §5.** It decides which knob
matters more.

### 1.3 The two options for the GPUs

| | **Option A: both** (1 GPU shift, 3 GPUs rewards) | **Option B: rewards only** (4 GPUs) |
|---|---|---|
| Covers | both answers to the motor-curve question | the DC-law answer only |
| Reward search speed | waves of 3: round 1 takes 3 waves | waves of 4: round 1 takes 3 waves, with spare slots |
| Extra code | actuator blend + tests (HANDOVER §6 Phase 0) **plus** the reward hook | the reward hook only |
| Combining the two later | a reward winner tuned on the DC law is not guaranteed to carry over to the shifted policy. Combining = one more shift run with the winning multipliers (~3–5 h). Only if there is time before the freeze; otherwise pick one, by the organisers' answer | nothing to combine |
| Choose it when | the organisers have not answered, or answered "official curve" | the organisers answered "DC law" |

---

## Part 2. The facts this process is built on

All from `constrained_test` (DEPLOYABILITY_RESEARCH.md §11.14–11.16, HANDOVER.md):

1. **500 iterations from a good checkpoint is the right length.** Run A (from v7 5000) and run B (from A 500) both
   had flat training curves from ~300 iterations, and the best checkpoint was **500** both times:
   * A: 1/48 falls on 12 seeds, vs. 6/48 at 1,000;
   * B: 2/48, vs. 4/48 at 1,500 and 3/48 at 2,500.

   So every candidate is 500 iterations warm-started from B 500. Longer runs are not used.
2. **Fall counts are very noisy.** B vs. A on 36 seeds: 9/144 vs. 10/144, p = 1.0. B vs. v7: p = 0.10. Falls can
   veto a candidate, but they cannot rank 8 candidates. Ranking uses continuous metrics that move more reliably:
   * governor trips per minute;
   * mean speed through the obstacle course;
   * peak roll/pitch rate after impacts;
   * top speed;
   * time back to speed after a trip.
3. **More effort/smoothness penalty hurt** (runs C / C2). Leg rate, acceleration and power hinges plus a heave
   penalty took falls from 2/32 to 15/32 and the 10 kg top speed from 5.12 to 3.18 m/s. So "effort ×2" is
   not tested again.
4. **Some terms are close to inert.**
   * `stumble_reflex` (+2.0) earns 0.001–0.002 per second: its detector almost never fires.
   * `joint_power` is ~0.1 % of the forward reward.
   * `action_rate_l2` is dominated by exploration noise.
5. **B's remaining falls are low-speed trips in a disturbed state** (1.2–2.5 m/s, a front wheel against a 7–10 cm
   obstacle while the command is still 4.5–5.5). They are not high-speed impacts.
6. **Weights are already overridden by environment variables** (`XT_RIDE_WEIGHT`, `XT_SMOOTH_*`), so a group-multiplier
   variable follows an existing pattern.
7. **Rules** (HANDOVER §1, the user's memory):
   * discuss before training;
   * gate every 500 iterations;
   * ≤ ~14 CPU simulation workers in total (`OMP_NUM_THREADS=1`);
   * never two audits sharing `scene_flat.xml` at once;
   * training as `systemd-run --user` units;
   * never stop someone else's GPU job;
   * do not change the URDF/MJCF, PD gains, policy I/O, stance or posture;
   * commit only when asked;
   * do not commit `candidates/`.

---

## Part 3. The groups (34 terms)

Each tunable group gets one multiplier **a**. Inside a group every weight is multiplied by the same a, so the
ratios inside the group stay as they are. Tracking is the **anchor** (a = 1 always): PPO normalises advantages,
so only weights *relative to tracking* matter. Constraints stay fixed because they protect the gate.

| Group | a | Terms (today's weight) | Role |
|---|---|---|---|
| **G0 tracking** | 1 (anchor) | `track_lin_vel_x_exp` (+2), `track_lin_vel_x_progress` (+2), `track_lin_vel_y_exp` (+2), `track_ang_vel_z_exp` (+3) | what the robot is for |
| **G1 body stability** | a₁ | `lin_vel_z_l2` (−2), `ang_vel_xy_l2` (−0.05), `flat_orientation_l2` (−2), `upward` (+1), `nose_down_rate` (−0.4), `ride_attitude_rate` (−2.462), `cg_circle` (−1), `cg_rate` (−1) | steady body, the run-B suspension |
| **G2 posture** | a₂ | `joint_pos_penalty` (−1), `joint_deviation_hip` (−0.1), `joint_mirror` (−0.05), `stand_still` (−2) | how far the legs may leave the stance |
| **G3 gait / obstacles** | a₃ | `feet_air_time_step` (+1), `feet_air_time_variance` (−1), `diagonal_pair_gait` (+1.2), `stroke_headroom` (+0.7), `stumble_reflex` (+2) | stepping, stroking, lifting over obstacles |
| **G4 effort / smoothness** | a₄ | `joint_torques_l2` (−2.5e-5), `joint_acc_l2` (−2.5e-7), `joint_acc_wheel_l2` (−2.5e-9), `joint_power` (−2e-5), `action_rate_l2` (−0.01), `smoothness_legs` (−0.01), `contact_forces` (−1.5e-4) | effort and jerk |
| **C constraints** | fixed | `base_height` (−100), `cg_outside` (−10), `joint_pos_limits` (−5), `soft_torque_limit` (−5), `undesired_contacts` (−1), `self_clearance` (−1) | limits the audit checks |

4 + 8 + 4 + 5 + 7 + 6 = 34. Step 5 checks these groups against data (the correlation idea) before round 1.

---

## Part 4. The process, step by step

Every step lists its purpose, the exact actions, its output, the time it takes, and what to do if it fails.
"GPU-h" = hours of one GPU.

### Step 0. Answer the motor-curve question (today, first thing)

* **Purpose:** choose option A or B (Part 1.3).
* **Action:** ask the organisers: "Does the simulation evaluation use the DC torque–speed law from the starter, or
  the official o40 curve published on 27 Nov?"
* **If no answer by the start of round 1:** run option A (it covers both answers). Switch the shift GPU to reward
  candidates as soon as "DC law" comes back.

### Step 1. Lock the fallback submission (today)

* **Purpose:** from this moment a good submission exists. Nothing below can leave you worse off.
* **Which:** `candidates/b500_gov_hold06`. It has the same weights as the submitted B 500 and only the governor
  hold changed, 1.0 → 0.6 s. Evidence on 72 Terrain runs:
  * falls 2/72 vs. 7/72;
  * back to speed after a trip 2.46 vs. 2.96 s;
  * audit 276/307, identical.
* **Action** (candidate NOTES.md):
  1. copy `final.pt`, `final_nogov.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml` into `submission/`;
  2. update `MODEL_CARD.md`;
  3. run `python scripts/export_final.py --check submission/final.pt`;
  4. commit, when the user says so.
* **Output:** the fallback F. Every later candidate is compared against F on the **same seeds**.
* **Time:** ~30 min (CPU).

### Step 2. Prepare the training machine (today)

1. Check out `constrained_test` (HEAD `ecda6fc`). If the handover patch is not in that commit, apply it.
   Then run `python -m unittest tests/test_deploy_terms.py tests/test_deploy_audit.py`: **70 tests OK**.
2. Copy `handover/tools/*` to `outputs/runc/`. Fix the hard-coded paths: `/home/robotics/...`, the Python path.
   `~/xterra_ultimate_test` must exist (Terrain.py).
3. Run `nvidia-smi`: 4 GPUs, each free. Note whether any GPU is used by someone else's job (never stop it).
4. Count CPU cores (`nproc`). Training processes use CPU too. The gate (audit + speed probe + Terrain) uses 6–8
   workers. **Budget: at most 14 simulation workers in total**, so only **one gate at a time**.
5. **Speed benchmark:** start 3 (option A) or 4 (option B) trainings at once, 20 iterations each,
   `NUM_ENVS=4096`, and read the s/it.
   * Reference: 4.8–7 s/it alone on an A4000 (it throttles at 93 °C).
   * If 4 at once is more than 1.5× slower per run, run waves of 3.
   * If a GPU cannot fit 4,096 envs, **every** run uses the same lower count, so the comparison stays fair.
6. **Output:** a short note: GPU list, s/it alone vs. together, the chosen wave width.

### Step 3. Write the code (today; CPU only)

Three small pieces, each with a test.

**3a. Group multipliers: `XT_REWARD_SCALES`**, at the end of `dhav1w_deploy_ride_env_cfg()` (same pattern as
`XT_RIDE_WEIGHT`):

```python
GROUPS = {"G1": [...8 names...], "G2": [...], "G3": [...], "G4": [...]}   # Part 3, the single source
path = os.environ.get("XT_REWARD_SCALES")
if path:
    scales = json.load(open(path))          # e.g. {"G1": 0.5} or {"G1": 0.5, "joint_power": 0.0}
    for key, m in scales.items():
        for name in GROUPS.get(key, [key]):  # a group name or a single term name
            cfg.rewards[name].weight *= m
```

* Write the final weight table into the run directory (`reward_weights.json`), so every run records what it
  trained with.
* Unknown names are an error, never ignored.
* **Tests:**
  * no variable → the config is bit-identical to today's;
  * `{"G1": 0.5}` → exactly the 8 G1 weights halve, nothing else changes;
  * the curriculum still reads `track_*` and `_xt_trk_x_unscaled`, which G0 never changes.

**3b. A queue for the runs: `outputs/runc/rs_queue.sh`**

One job = one candidate. Each GPU takes the next job:

```bash
XT_REWARD_SCALES=outputs/rs/R1-1.json RUN_NAME=rs_R1-1 DEVICE=cuda:$G NUM_ENVS=4096 MAX_ITER=501 \
  TASK=xTerra-Mjlab-Velocity-Dhav1w-Deploy-Ride EXPERIMENT=mjlab/dhav1w/rs FOREGROUND=1 \
  scripts/train_hs_dhav1w.sh --warm_start submission/final_weights.pt --seed 1
```

* Each GPU's loop runs as its own `systemd-run --user` unit, so it survives the app closing.
* `XT_WARM_STD_SCALE` and `XT_ENTROPY_COEF` are unset (run B's PPO settings).
* **Same seed (1) for every candidate.** The difference between candidates is then the weights, not the
  randomness. CTRL′ uses seed 2 to measure that randomness.
* Checkpoints every 100 iterations (`save_interval=100`). `model_500.pt` is the candidate; `model_300.pt` is kept
  as a second option.
* **Note:** the warm start loads B 500's curriculum state, so the speed cap stays where B left it (5.5).

**3c. A gate queue, `outputs/runc/rs_gate.sh RUN_DIR N`** (generalised from `gate_watch_s.sh`)

* One gate at a time, and never two audits at once. The steps:
  1. export with the governor: `export_deploy.py --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`. Check its
     `forward clamp` line;
  2. `deploy_audit.py --workers 6`, with LOST / GAIN against F;
  3. `speed_probe.py --cmds 4 5 5.5 9 --payloads 0 10`;
  4. `terrain_headless.py --scen cruise55 stopgo steer4 full9 --seeds 12 --seed0 200 --workers 8 --save-logs`;
  5. `gov_analysis.py` per schedule.
* 12 seeds in the screen. 36 seeds only for finalists (step 10).
* It ends with the Terrain.py command for that checkpoint (HANDOVER rule).
* **Output per gate:** `analysis/audit/rs/<candidate>/<N>/` with `audit.json`, `speedprobe.json`, `terrain12.json`
  and `scorecard.json` (step 8).

**3d. Smoke test:** one job, 3 iterations, then a gate on `model_0` / `model_3`. All files appear, and F's
scorecard is reproduced.

### Step 4. Measure the gate time (today, with the smoke test)

* One gate on F tells you how long a gate takes. Estimated 20–40 min; it is CPU-bound.
* Gates run one after another, so **gates, not GPUs, can become the bottleneck**. 9 runs × 1 gate ≈ 3–6 h of CPU.
* If a gate takes more than 45 min, drop the speed probe from the screen gate (finalists only) and use 8 seeds.

### Step 5. Check the groups against data (the correlation step; today, ~1 GPU-h + CPU)

**Purpose:** your idea of building groups from correlations, done cheaply, so the groups reflect what the terms
actually do in run B.

1. Roll out B 500 (stochastic policy, like training) in the Ride env:
   * 1,024 envs × ~1,000 steps, no learning;
   * record every term's **unweighted** value per step;
   * also record the command (vx, vy, wz), terrain column/row, payload and friction.
2. **Reward budget:** for each term, its share of |total reward| per second, overall and per command band (0–2,
   2–3.44, 3.44–5.5 m/s, turning, sideways). This confirms which terms are inert or dominant
   (Part 2, item 4).
3. **Partial correlation:**
   * per-episode sums of every term;
   * regress out the commands, terrain and payload (otherwise everything correlates through the commanded speed);
   * Spearman correlation of what is left, giving a 34 × 34 matrix, then hierarchical clustering (average linkage,
     distance 1 − ρ).
4. **Rules for changing Part 3:**
   * Two terms with ρ > 0.85 inside one group → fine, no change.
   * A term whose strongest correlation (|ρ| > 0.5) is with another group, and weak with its own → move it.
   * A term whose share is < 0.5 % in every band → mark "inert". It stays in its group (scaling it does nothing),
     and the analysis notes it as a removal candidate after the deadline.
   * **Do not split or add groups now.** The number of candidates must stay fixed for the schedule.
5. **Time box:** if this is not finished by the time the controls (step 6) finish, use Part 3 as it is.
6. **Output:** `analysis/reward_tuning/structure/` with the budget table, the correlation heatmap, the dendrogram,
   and the final group table.

### Step 6. Controls: the noise measurement (tonight, wave 0)

| Job | Weights | Seed | Why |
|---|---|---|---|
| **CTRL** | all ×1 (B's weights) | 1 | B 500 trained 500 more iterations with nothing changed. **The reference every candidate must beat.** History says it may come out slightly worse than B 500, which is exactly why candidates are compared with it and not with B 500 alone |
| **CTRL′** | all ×1 | 2 | the same with other randomness. **\|CTRL − CTRL′\| on each metric = the noise.** A candidate's difference smaller than that is not real |

Both are gated at 500 (and 300).

* **If CTRL is clearly worse than F** (falls up by 4 or more on 48 runs, or an audit check LOST): extra training
  from B 500 damages the policy by itself. Then lower the round length to 300 iterations and pick at 300.
* **If both collapse:** stop the reward search and keep F.

### Step 7. Round 1, the screen (29 Nov): each group moved alone

All jobs: 500 iterations from B 500, seed 1, gated at 500. The 300 checkpoint is kept, and gated only if the
candidate reaches the finals; this halves the gate load.

| Job | a₁ body | a₂ posture | a₃ gait | a₄ effort | Hypothesis |
|---|---|---|---|---|---|
| R1-1 | **2** | 1 | 1 | 1 | a steadier body: fewer trips and governor slow-downs, maybe slower |
| R1-2 | **0.5** | 1 | 1 | 1 | a freer body: faster, maybe more trips (undoes part of run B's ride effect, a useful check) |
| R1-3 | 1 | **2** | 1 | 1 | legs held closer to the stance: steadier, maybe worse at obstacles |
| R1-4 | 1 | **0.5** | 1 | 1 | legs free to reach: better obstacle and turn handling, maybe untidier |
| R1-5 | 1 | 1 | **2** | 1 | more stepping, stroking and lifting: aimed at the low-speed front-wheel trips |
| R1-6 | 1 | 1 | **0.5** | 1 | more pure rolling: smoother, maybe more trips at obstacles |
| R1-7 | 1 | 1 | 1 | **0.5** | less effort cost: freer knee and thigh motion, maybe more power and jerk |

Not tested: effort ×2 (runs C / C2 already showed that direction hurts).

**Waves:**

| | Option B (4 GPUs) | Option A (3 GPUs for rewards) |
|---|---|---|
| Wave 0 (tonight) | CTRL, CTRL′, R1-1, R1-2 | CTRL, CTRL′, R1-1 |
| Wave 1 | R1-3, R1-4, R1-5, R1-6 | R1-2, R1-3, R1-4 |
| Wave 2 | R1-7 + 3 spare slots (re-run anything that crashed; otherwise R1-5 with seed 2, if R1-5 looks like the winner) | R1-5, R1-6, R1-7 |

* One wave = 500 iterations × 5–7 s ≈ 45–60 min, plus slowdown from the GPUs running together.
* Gates queue behind it: a wave's gates can run while the next wave trains (CPU limit permitting).
* **Round 1 total ≈ 3 waves ≈ 4–6 h of training**, plus gates.

### Step 8. Scoring

Every gate writes a scorecard against **F** and **CTRL**, on identical seeds.

| | Metric | Source | Role |
|---|---|---|---|
| **V1** | any audit check LOST vs. F in yaw, sideways, push or stand | `deploy_audit.py` | **veto** |
| **V2** | flat top speed (0 kg and 10 kg) < 5.0 m/s | audit / `speed_probe.py` | **veto** (the team's floor) |
| **V3** | Terrain falls on 48 runs (12 seeds × 4 schedules) ≥ CTRL + 4 | `terrain_headless.py` | **veto** (only a clear increase counts; falls are noisy) |
| **V4** | any self-collision | audit / Terrain | **veto** (unranked on the leaderboard) |
| S1 | governor trips per minute, full throttle | `gov_analysis.py` | score |
| S2 | mean speed through the obstacle course, full throttle | `gov_analysis.py` | score |
| S3 | median time back to speed after a trip | `gov_analysis.py` | score |
| S4 | flat top speed, 0 / 10 kg | `speed_probe.py` | score |
| S5 | turn tracking (`steer4` heading error, audit turn checks) | Terrain / audit | score |
| — | falls (paired with CTRL, same seeds) | Terrain | tie-break, and reported |
| — | audit total, power, jerk, knee saturation | audit / probe | reported |

**Rules:**

* **Noise per metric:** n = |CTRL − CTRL′|, with a floor (trips 0.5/min, speed 0.05 m/s, recovery 0.1 s,
  top speed 0.05 m/s).
* **A direction "wins"** if it passes V1–V4, improves **at least 2 of S1–S5** by more than 2n against CTRL, and
  worsens none by more than 2n.
* **A group "matters"** if one of its directions wins. For R1-7, a group with only one direction tested, the same
  rule applies to that direction.
* **Output:** `analysis/reward_tuning/round1.md`, one table with every candidate × every metric. Decisions are
  written out in words.

### Step 9. Round 2, combine the winners (30 Nov, one wave)

Again 500 iterations from B 500, seed 1. CTRL from round 1 is still the reference: same start, same length, same
seed. Nothing is re-run.

| Situation after round 1 | R2-a | R2-b | R2-c (R2-d with 4 GPUs) |
|---|---|---|---|
| **2 or more groups won** | every winning direction together | R2-a with the strongest group one step further (×4 or ×0.25) | the two strongest winners only (does adding the weaker ones help or hurt?) |
| **Exactly 1 group won** | that direction again with seed 2 (is it real?) | one step further (×4 or ×0.25) | a half step (×1.41 or ×0.71) |
| **No group won** | **stop the reward search. Keep F.** Report: the weights are not the lever under the DC law. Spare GPUs go to the shift track | | |

"Strongest" = the largest summed improvement over S1–S5 in units of noise.
Each run is gated at 500, with the same scorecard.

### Step 10. The final selection (30 Nov evening → 1 Dec midday)

1. **Finalists:** the best 2 of all round 1 and round 2 candidates, by the step 8 score among those that passed the
   vetoes. Gate their 300 checkpoints too (12 seeds) and take the better of 300 and 500.
2. **The full gate for finalists, F and CTRL** (overnight; CPU-bound, so queue it):
   * **Terrain, 36 seeds × 4 schedules = 144 runs**, the same seeds for all. Paired falls: count the seeds where
     one fell and the other did not (as in §11.15). McNemar p-value against F;
   * the audit **under both motor laws** (`--actuator-model xterra2026` as well). The rule is no LOST check
     under either law;
   * `speed_probe.py` under both laws: top speed and knee saturation;
   * `impact_response.py` (as in §11.15b): peak attitude rate after impacts, share of impacts that trip the
     governor.
3. **The user's visual check** in Terrain.py for the top finalist and F, side by side:
   `cd ~/xterra_ultimate_test && <python> scripts/Terrain.py --model <ABS>/export/final.pt --gamma 1.0`.
   This catches odd gaits that the numbers miss.
4. **Replace F only if all of these hold:**
   * falls on 144 runs ≤ F's;
   * no audit check LOST under either motor law;
   * flat top speed ≥ 5.0 m/s and not more than 0.1 m/s below F;
   * trips per minute ≤ F's;
   * better than F on at least 2 of S1–S5 beyond noise;
   * the user's visual check is OK.
5. Otherwise **F stays**. That is a valid outcome, not a failure.

### Step 11. Submission (1 Dec, until the freeze in the evening)

1. Export the winner: `export_deploy.py <ckpt> --out submission_new --lat-acc 2.943 --slowdown 3.0,0.6,1.5,1.5`.
   Check the forward clamp line.
2. Copy `final.pt`, `final_nogov.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml` into `submission/`.
3. Run `python scripts/export_final.py --check submission/final.pt`. The **committed code must load these
   weights**; nothing in the network changed, only the reward weights.
4. `MODEL_CARD.md`: the task, the scale JSON used, the starting checkpoint B 500, the iteration, the 144-run
   results against F.
5. Commit (when the user says so), with the scale JSON and the `XT_REWARD_SCALES` code. That makes the policy
   reproducible from the commit.
6. **Freeze on the evening of 1 Dec.** After that, only checks.

### Step 12. 2–3 Dec

* **2 Dec:** a clean checkout of the submitted commit on another directory → `export_final.py --check` → one
  Terrain.py run → done.
* **3 Dec:** buffer only. No training, no swaps.

---

## Part 5. Option A only: the shift track on GPU 4

This follows HANDOVER §6 exactly; it is summarised here so the schedule is complete.

| When | What |
|---|---|
| 28 Nov | **Phase 0, no training.** `XtBlendDcMotorActuator` for hip/thigh/knee (plain and delayed configs). Per-env `xt_alpha`, set at reset to U(0, a_max); a curriculum term that owns a_max and is saved in `xt_curriculum`. Tests: a = 0 bit-identical to the DC law; a = 1 matches `_actuator.py` xterra2026; braking and wheels unchanged; the in-place update reaches the fused tensor; the config diff vs. `Deploy-Ride` shows only the actuator and the new event/curriculum. Sim sanity at a_max = 0 and 1. **Show the user, get a go.** |
| 29–30 Nov | **Phase 1.** `Deploy-HwShift` from `submission/final_weights.pt`. 100 iterations at a_max = 0 (reference), then +0.1 per level when falls, tracking and band error hold against the reference. ~1,600–2,600 iterations ≈ 3–5 h, plus 300–500 at a_max = 1. Gates every 500 iterations and at a_max 0.5 / 1.0, under **both** motor laws |
| 30 Nov evening | Phase 1 acceptance (HANDOVER §6): on the official curve falls ≤ 5/72 and audit ≥ 276 with no LOST check, top speed ≥ 5.33; on the DC law falls ≤ 3/72 and no LOST check |
| 1 Dec, only if time | **Combine:** one shift run from the shift winner with the reward winner's `XT_REWARD_SCALES`, 500 iterations, then the full gate. Otherwise choose between the reward winner and the shift winner by the organisers' answer |

Phase 2 (speed on the hardware curve) is post-deadline.

---

## Part 6. Timeline

| Date | GPUs | CPU / people |
|---|---|---|
| **28 Nov** | benchmark (20 it); step 5 rollouts (1 GPU-h); **wave 0 tonight** (CTRL, CTRL′, R1-1, R1-2) | step 0 question; step 1 lock F; steps 2–4 setup, code, tests, gate timing; option A: shift Phase 0 code |
| **29 Nov** | waves 1 and 2 of round 1; option A: shift Phase 1 starts after the user's go | gates queue; step 5 analysis; round 1 table by the evening |
| **30 Nov** | round 2 (one wave, morning); option A: shift continues | round 2 gates; **finalists' 144-run gates overnight** |
| **1 Dec** | idle, or the optional combine run | final selection by midday; step 11; **freeze in the evening** |
| **2 Dec** | — | clean-checkout check |
| **3 Dec** | — | buffer |

GPU use: about 12–14 runs × ~1 h, plus the shift. That fits inside about 3 days with more than half of the time
spare, as asked.

---

## Part 7. What can go wrong, and what to do

| Risk | Sign | Action |
|---|---|---|
| Extra training from B 500 hurts by itself | CTRL worse than F | 300-iteration rounds; select at 300 (step 6) |
| GPUs slow each other down or overheat | the benchmark shows > 1.5× slower | waves of 3; every run still gets 500 iterations, so the comparison stays fair |
| Gates are the bottleneck | gate > 45 min | screen gate without the speed probe, 8 seeds; full gate for finalists only |
| Two audits collide on `scene_flat.xml` | odd audit totals (e.g. 261/284) | one gate at a time (the queue enforces it) |
| A lucky candidate wins on noise | wins only on falls, or by < 2n | the step 8 rules: ≥ 2 continuous metrics beyond noise; 144-run paired check for finalists |
| Reward tuned on the DC law, scored on the official curve | the organisers answer "official curve" | option A covers it; finalists are always audited under both laws |
| A machine reboot | jobs stop | systemd units; the queue resumes from the last checkpoint (as `run_s_watchdog.sh`); keep the lock files out of `/tmp` (a reboot cleared them once, §11.15b) |
| Running late | round 2 not done by the evening of 30 Nov | skip round 2; finalists from round 1 only; the freeze does not move |

---

## Part 8. After the deadline

The fuller method stays valid for later:

* gradient-based grouping (which terms push the policy the same way);
* dual ascent for the constraint terms;
* in-process PBT with per-member curricula;
* level-2 splits of the most sensitive groups;
* Bayesian optimisation when only 2–3 groups matter.

Start it from whatever round 1 showed: the groups that mattered are the ones worth splitting.
