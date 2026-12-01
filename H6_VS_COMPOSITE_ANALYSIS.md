# Why H6 standalone beats the composite (H6 + H50 + our inputs)

2026-11-29. Read from the GitHub branch tips, cloned into `compare_h6_h50/`:

| Name | Branch | Commit | What it is |
|---|---|---|---|
| **H6** | `constrained_test` | `221259d` (2026-11-28 "Baseline") | 6-frame MLP. Shipped model: Stage 2 (`Deploy-HwDR`, run `s2_v1`), iteration 700 |
| **H50** | `cg_implementation` | `5652d36` (2026-11-27) | 50-frame CG model, one-shot v2, 36 terms |
| **Composite** | `doomsday` | `9a65fc5` (2026-11-27) | From-scratch run implementing CURRICULUM_PLAN v2.6 + REWARD_REFERENCE v2.4, 44 terms |

**Sources.**
- H6's numbers come from its committed training logs (`submission/training_logs/`) and `RUN_REPORT.md`.
- The composite's numbers come from `doomsday/TRAINING_LOG.md`, which stops at iteration 2,516.
- I did not have the composite's TensorBoard files or the checkpoint you drove, so composite statements marked *(check)* need its log (section 6).

---

## 1. Short answer

1. **You are right: H6 has no fall penalty.** Its 34 reward terms contain no termination term, and its shipped training config confirms this (`params/env.yaml`, `XT_TERM_PEN` = 0).
2. **But H6 is not "free to fall".** Its `upward` term pays a constant +4/s while upright. That makes it an alive bonus. A fall costs H6 the reward it would have collected afterwards, about **12-21 reward units** per fall. That cost is small, smooth and proportional.
3. **The composite has the fall penalty, and it is huge: −250 per fall.** That is 12-20× H6's implicit cost, and about 50× H50's actual fall penalty, which works out to −5 (section 2.2). It also has no alive bonus, and **five** ways to "fall" instead of three.
4. **H6 already ran the experiment you are asking about.** On 2026-11-28 it added a termination penalty of −60 per fall (run v4). The result was **DEGRADED and rejected**: falls 19/144 against 6, yaw error doubled, leg power +20 %, 13 audit checks lost (RUN_REPORT §"v4 (termination penalty) gate 500"). The composite's −250 is four times that.
5. **The fall penalty is the biggest single difference, but not the only one.** The composite is also:
   - a single from-scratch run with a slow speed curriculum (capped at 1.6 m/s when the log ends);
   - trained against 2× the real rolling resistance;
   - built on narrower reward kernels;
   - a much heavier network with less exploration.

   H6 is the product of ~25,000 iterations of warm-started stages, each picked by 36-96-seed stress tests, and now held near a vetted policy by a KL anchor. Section 3 has the full list.

---

## 2. The fall penalty and the alive reward, in numbers

### 2.1 What each policy pays for a fall

The reward manager adds `weight × f × dt` each step (dt = 0.02 s, γ = 0.99, so the discount horizon is ~100 steps = 2 s).

| | H6 | H50 | Composite |
|---|---|---|---|
| Explicit fall term | **none** | `fall` = mjlab `is_terminated`, weight −250 → −250 × 1 × 0.02 = **−5 per fall** (its own comment: "-5 + the rest of it") | `fall` = terminated **/ dt**, weight −250 → **−250 per fall** |
| Alive-type bonus | `upward` = (1 − g_z)² = **+4/s upright**; measured 3.35/s = **39 % of all positive reward** | `cg_zone_reward` +1 inside 5 cm (an alive bonus in practice) | `cg_xy_zone_reward` +1 to +1.5 inside 7 cm; **`upward` removed** (RR drops it as "an alive bonus") |
| Implicit cost (lost future reward) | ~10.5 reward/s net × 2 s ≈ **21 units** (RUN_REPORT); measured net +5.8/s at iteration 700 → ≥ 12 units | positive mean → a few units | depends on the sign of the mean reward *(check)*; with 44 terms, mostly penalties, it may be near zero or negative |
| **Total cost of a fall** | **≈ 12-21** | **≈ 5 + a few** | **≈ 250** |

**H6 measured, iteration 700** (console log, per second):
- positive: upward 3.35, yaw 1.93, vy 1.50, vx 1.12, progress 0.61, gait/stroke 0.1 → **+8.6/s**;
- penalties: **−2.8/s**;
- mean episode reward +116;
- terminations per log window: fell_over 0, base_contact 0, self_collision 0.17.

### 2.2 Why a bigger fall penalty made things worse, not safer

- **Scale.** The composite's −250 is worth 25-30 s of the most positive reward it can earn per second (~9-19/s), so it is bigger than a whole 14 s episode's income. The critic's value is then mostly "probability of falling × 250".
- **The policy learns caution.** Advantages are normalised per batch, so the tracking and speed signals become small next to the fall signal. Any action that raises the fall risk even slightly, such as more speed, a sharper turn or a leg stroke, looks bad. The policy settles into a cautious, slow optimum.
- **Exploration.** The composite's leg and wheel noise is also capped low (section 3, row 9), so the policy cannot explore its way out of that optimum.
- **H6's own experiment** (RUN_REPORT, Fix 3 → v4) showed the same thing with only −60:
  - the penalty "moved the trade-off; it did not stop the drift";
  - falls 19/144 against 6;
  - yaw μ 0.4 error 0.14 → 0.24;
  - leg power +20 %;
  - 13 audit checks lost.
- **What actually fixed H6's drift** was a **KL anchor** to a vetted reference policy (`anchored_ppo.py`, β 0.1): falls back to the best's level, faster everywhere. The anchor is still in the shipped run.
- **H6's implicit cost is proportional.** It is about 2 s of the reward the robot is earning right now. At speed the robot earns more, so a fall costs more. The composite's −250 is the same whether the robot was creeping or sprinting.

### 2.3 Is the alive reward hurting?

**In H6: no. It is the reason the missing fall penalty doesn't matter.**
- A constant +4/s does not change which actions are better while the robot is alive. Its only effect is to make ending the episode cost about γ/(1 − γ) × 0.08 ≈ 8 units, on top of the lost tracking reward. That is the fall penalty, delivered smoothly.
- It also keeps H6's mean reward clearly positive (+5.8/s), so dying early never pays. That is the failure that made the reference add `fall` in the first place: "early runs learned that falling paid until a fall cost existed".
- **One known downside.** An alive bonus pays survival without progress, so at hard commands the policy can choose "slow and alive". H6 saw this as "give up at its own cap" (v7, §11.12a). It countered it with the capped linear progress term (`track_lin_vel_x_progress`), which keeps paying every m/s gained.

**In the composite: the problem is that it is missing.**
- With 44 terms, mostly penalties, and no alive bonus, the mean reward can go negative. Then falling early would pay, so a big explicit fall penalty becomes necessary, and it brings the over-caution described in 2.2.
- H6 avoided the whole chain by keeping penalties small (−2.8/s in total) and paying a steady alive bonus.

### 2.4 The composite also counts more things as a fall

| Termination | H6 | H50 | Composite |
|---|---|---|---|
| Tilt | > 70° (no penalty) | > 70° | **> 52°**, −250 |
| Trunk on the ground | yes | yes | yes, −250 |
| Hip / thigh / calf on the ground | **no**: −1 penalty, episode continues | yes | **yes, −250** |
| Self-contact | yes (no penalty) | yes | yes, −250 |
| CG below max(0.24, h0 − 0.08) for 3 steps | no | no | **yes, −250** |
| Front trunk edge < 0.192 m above terrain (ray-cast) | no | no | **yes, −250** |
| Root state blow-up | yes (failure) | yes (failure) | time-out |

- H6 keeps training through 52-70° tilts and leg scrapes, so it learns to recover from them.
- The composite ends those episodes and charges −250. It never practises recovery, and it learns to stay far from any state near a trigger.
- The two ray-cast triggers (CG floor, front edge) can fire on obstacles where the robot would have been fine *(check: termination breakdown)*.

---

## 3. Every other objective difference

Ranked by likely effect on speed and stability.

| # | Item | H6 | Composite | Effect |
|---|---|---|---|---|
| 1 | **How it was trained** | Chain of warm-started stages: S1 (best 6000), S2 6000, obstacle, speed v1-v7 (with restarts from the best stable checkpoint), run A 500, run B 500, HwCurve 700, HwDR 700. **≈ 25,000+ iterations.** Every hand-off picked by 36-96-seed Terrain.py stress tests. KL anchor (β 0.1) to the previous best since 2026-11-28 | **One from-scratch run.** Last logged at 2,516 iterations. "Never a warm start" is a rule. Best models picked by the goal watcher | H6 had about 10× more training and human selection at every step. RUN_REPORT shows robustness swings from checkpoint to checkpoint ("lottery": 8 to 57 falls/144), so selection matters as much as training |
| 2 | **Speed curriculum** | Run B onwards: command range −1.5..5.5 m/s **from the start** (the policy was already fast) | cap_x starts at 1.0 m/s, +0.2 per step, **robust lock ≤ 2.0 m/s** until rho ≥ 0.5. Promotion needs falls, slow-band error, standing drift, flight, diagonal share and the noise watch all to pass. **At 2,516 iterations: S2, cap_x 1.6 m/s** | The composite is slow **by design** until late stages. If the checkpoint you drove is from S1-S3, it has never been commanded fast *(check: stage and cap_x of that checkpoint)* |
| 3 | **Fall cost** | ≈ 12-21, implicit (section 2) | −250 explicit, 5 triggers | Over-caution; no recovery practice |
| 4 | **Rolling resistance** | MuJoCo rolling friction 0.01, randomised 0.001-0.025 (the evaluator's own value) | Drag c = **0.213 × F_n** from iteration 0. That is 2× the coast-down fit (0.112) and 2× the physical 0.01 rolling friction (0.116 equivalent). Chosen to match locked-leg top speed | The composite trains in a "stickier" world: lower wheel-only speed (v_roll 3.08 vs 3.44 m/s), more wheel effort, a larger CoT penalty for the same driving. The likely cause of part of the "slow" |
| 5 | **Tracking kernels** | All exp(−4e²), std 0.5 m/s (or rad/s): wide | x: std 0.25 × command, floor 0.1; **y: std 0.08-0.15**; yaw: 0.1-0.8. Tracking terms multiplied by a progress factor P | Narrow kernels pay almost nothing far from the target, so there is no gradient from a standstill. The composite log already hit this twice: no turning (change 2) and sideways flat (flagged, not fixed) |
| 6 | **Reward count and coupling** | 34 terms; penalties −2.8/s total, mostly small | 44 terms, shared gates (leg_need, hip_need, G_gait, P, yaw gate), 13 penalties under one shared **cap of 60/s** | Many interacting gates make reward-hacking holes (the log found standing creep and the turn-cancel). When penalties hit the cap, they stop distinguishing bad from worse states |
| 7 | **Network** | Stock MLP 512-256-128 on 6 frames (360 inputs) | 3,000 inputs. Two CNN predictors (P1, P2) with their own optimisers, LSTM(128) on 6 frames, command feed-forward head, and **P2 blended into the actor mid-training** | The composite's actor input changes during training (blend), and there is far more to learn from scratch. H6 kept 360 inputs by team rule (§10 of its research notes) |
| 8 | **Speed of training** | ~2.0 s per iteration | 11.3-12.9 s per iteration | For the same hours, H6 does ~6× more iterations |
| 9 | **Exploration settings** | entropy 0.01; desired_kl 0.01; std cap 4.0 | entropy 0.005 → 0.0012 by 3,000; desired_kl **0.005**; std cap legs 2.0, **wheels 1.0** (log: "wheel action noise at its 1.0 cap; the noise watch is blocking promotions") | Half the KL step, less entropy, capped wheel noise: slower learning, less exploration of fast behaviour |
| 10 | **Task difficulty from scratch** | Payload −1..+12 kg, corner lane 30 % (PS case: 10 kg at ±7, +14 cm); pushes on the base | Payload 0-12 kg with COM up to **±10 cm xy, +18 cm z** (beyond the PS); 60 % of pushes on legs and wheels; slopes 20°; kerbs 7-13 cm; step-downs; gyro tails | The composite must solve a harder task, from scratch, with less training |
| 11 | **Deployment wrapper** | `final.pt` = clamp + **IMU slow-down governor** (vx ≤ 3 m/s for 0.6 s when roll/pitch rate > 1.5 rad/s) | 3 m/s² shaper + clamps; **GOVERNOR = False** | It helps H6 in tests, but H6's sensitivity sweep shows **no significant change without it** (`raw_nogov.json`), so it is not the main reason |
| 12 | **Self-collision** | Real contacts (conaffinity 1) + termination + 2 cm barrier | Same, + 4 cm barrier (2 cm thigh-trunk) | Similar. A wider barrier costs some agility |

---

## 4. What H6 is doing right (the transferable lessons)

1. **The fall cost is proportional and small.** An alive bonus plus lost future reward (~2 s of income); no fixed big number. H6 tested a fixed penalty and rejected it.
2. **The mean reward stays clearly positive.** Penalties total −2.8/s against +8.6/s positive.
3. **Wide kernels.** Every tracking term has a slope from far away. A linear progress term pays every m/s up to the command.
4. **Few, ungated terms.** Gating is limited to a handful of simple conditions (vx_cmd > 3.44, stumble windows).
5. **Terminate only on real failures** (70°, trunk contact, self-contact). Leg scrapes are penalised, and the robot keeps going.
6. **Warm-started stages, each changing one thing**, judged on Terrain.py stress tests with many seeds, the best checkpoint carried forward, regressions rolled back ("rule C").
7. **KL anchor to the vetted policy** when fine-tuning (β 0.1), so new rewards change behaviour only where they pay enough.
8. **Physics matched to the evaluator** (rolling friction 0.01, wheel solimp 0.001, conaffinity 1), not a fitted drag.

## 5. What is going wrong in the composite

1. The fall cost (−250 × 5 triggers) plus the missing alive bonus → a risk-averse, slow optimum, and no practice at recovery.
2. The curriculum holds speed low for thousands of iterations. Stage exits depend on many health tests, and two of them already stalled the run (standing creep: rho at 0 for 116 decisions; no turning).
3. The training world has 2× the real rolling drag.
4. Narrow kernels with no slope from a standstill. Two found so far (yaw, sideways).
5. Doing everything at once from scratch: a 3,000-input network with predictors, harder DR, 44 coupled terms, ~6× slower iterations, and lower exploration.
6. No equivalent of H6's selection loop: many-seed Terrain.py run-offs at every hand-off.

The design took "the best parts" of H6 and H50 as **reward terms**. What made H6 good is mostly **outside the reward table**:
- the small, proportional fall cost;
- the training path (warm-started stages, stress-test selection, the anchor);
- wide kernels;
- evaluator-matched physics.

The composite did not take those over.

---

## 6. Checks that would confirm this (please send the composite's log)

From the composite run's console log at the checkpoint you drove (the same block as H6's "Learning iteration N"):

| Check | What it confirms |
|---|---|
| `mean reward` and the sum of the positive vs negative `Episode_Reward/*` | Whether the composite's mean reward is near zero or negative (2.3) |
| `Episode_Reward/fall` against the forward-speed group | How dominant the −250 is |
| `mean value loss` (H6: 0.27) | Critic struggling with the −250 targets |
| `Episode_Termination/*` breakdown | How many "falls" are `cg_below_floor` / `front_edge_low` / leg contact rather than real falls |
| Stage, cap_x, rho, row_cap of that checkpoint | Whether it was ever commanded fast (row 2 of section 3) |
| Penalty cap scale (share of steps where the 60/s cap binds) | Saturated penalties |
| Leg / wheel action std | Exploration capped |

**Fair side-by-side test.** Run Terrain.py on the same seeds with H6's `final_nogov.pt` and the composite's export, so neither side has a governor.

**Cheapest A/B on the composite**, one change at a time and resumed from the same checkpoint:
1. fall −250 → about −20 per fall (H6's implicit level), and put `upward` (+1) back;
2. rolling drag c 0.213 → 0.112, or the evaluator's rolling friction;
3. cap_x curriculum: lift the robust lock.
