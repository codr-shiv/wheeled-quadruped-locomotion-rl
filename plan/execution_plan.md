# Execution plan v2: 6 m/s on DHAV-Hy

**Branch:** `approach/hs_speed`. **Baseline:** commit `217a2a6`, the teammate's E2 work ported unchanged.
**Target:** leaderboard-estimate (E-LB) above 5.15 m/s, then **6.0 m/s**, with 0 falls, 10 kg payload, and the hidden simulation test in mind.
**Fixed rules:**
- hardware constants never change
- the actor's input is the 57/60-input frame, term-major, oldest first; only history length may change
- the policy is a TorchScript `final.pt` + `deploy.yaml` from the same commit
- 50 Hz control on a Pi 5-class computer
- **no submissions until you decide**

Companion files: [plan_6mps.md](plan_6mps.md) (physics and reasoning), [results.md](results.md) (every run), `../takeaways/` (one analysis per paper).

---

## 0. What we know, and from where
| # | Fact | Source | Consequence |
|---|---|---|---|
| K1 | Rolling tops out at **3.08 m/s** (plain MuJoCo) to 3.44 m/s (theory); a wheel in contact above about 3.9 m/s **brakes** (5 → 3.08 m/s in 0.8 s) | `dhav1w_constants.py`; teammate audit E3 | 6 m/s needs the legs to propel |
| K2 | xTerra's baseline runs **5.54 m/s**, and team 7882 5.15, in xTerra's own evaluator | README leaderboard | Above 3.44 m/s is physically possible in the scoring simulator |
| K3 | `wheel_air_dwell` (−1.0) penalises any wheel in the air beyond 10 ms, never relaxed for forward speed | `phase1_env_cfg.py:245`, `rewards.py:1399` | Explains why every run so far plateaus at the wheel limit with idle legs |
| K4 | `deploy.yaml` is written once, at the **start** of training (range ±0.5) | `rl/runner.py:78` | Must be fixed at export, or a fast policy probably scores about 0.5 |
| K5 | The tracking kernel std must be tied to the speed cap, or the gradient vanishes and standing still wins | repo comment `phase1_highspeed_env_cfg.py:167` | Every ladder change also rescales std_max and the progress cap |
| K6 | The baselines **drift off the track**: 1798 had 83/128 out of bounds at a 4 m/s command, 2098 all 128 | teammate eval | Fix drift before chasing speed |
| K7 | Commands near the current speed: +1.4 m/s and a smoother body; fixed acceleration schedules collapse training | BlackPanther2 2609.13289 | ACS, not fixed ramps, for training commands |
| K8 | Train the command range **beyond** the target (Hound: 7.0 to run 6.5); tracking weight rises with speed; torque balance gave +0.5 m/s on the real robot | Hound 2312.17507 | Ladder to 7.0; speed-scaled tracking; load balancing |
| K9 | Velocity estimation is the strongest single ablation; 3.75 m/s with an MLP estimator | Ji 2202.05481; MUJICA | Estimator inside `final.pt` |
| K10 | Too much randomisation makes the policy slow (5.3 vs 5.45 m/s) | HACL 2505.18429; xTerra README | Speed stages on flat ground with stock randomisation; robustness as a separate fine-tune |
| K11 | Wheeled-legged RL: 5.0 m/s ≈ 79% of the no-load limit; the policy rolls by default and steps when needed; a velocity projection bonus helps | Lee 2024 2405.01792 | Rolling remains the base below 3.4 m/s |
| K12 | Gait structure without a clock: same-side pair phase-offset reward → rotary gallop at 6.9 m/s | S-Cheetah 2605.27909 | Contract-safe gait shaping for the leg regime |
| K13 | Morphological symmetry: 30-50% lower cost of transport, steadier gaits; a gait clock is **not** scorable through xTerra's evaluator | 2403.10723 | Symmetry reward yes; clock only if xTerra agrees |
| K14 | Wheel-placement target p_hip + 0.5·v ("critical for high-speed stability"); power-variance penalty | HWS s10846 | Stability rewards for a wheeled robot |
| K15 | Rolling overloads the hips; leg-effort std fixes the heat | Go2-W 2606.21387 | Real-robot (60% of score) safety |
| K16 | ≥ 25 steps per update; best batch 100-200k with 2048-4096 robots | Rudin 2109.11978 | 4096 × 24 = 98k now; test 48 steps or 8192 robots |
| K17 | Left-right mirror augmentation fixes asymmetric behaviour; rsl_rl 5.4 has the hook (`self.symmetry` in the PPO update) | Mittal 2403.04359; `atros_ppo.py` | Cheap drift fix |
| K18 | Constraints as terminations: two-line PPO change, strong limit adherence | CaT 2403.18765 | Safety for the hidden test |
| K19 | Lean into turns θ* = −v·ψ̇/g; 44% less load transfer | Racing 2606.26313 | Turning at speed (scored) |
| K20 | Hard posture penalties at sprint speed (orientation −5 → −100); terminate at 45° | BlackPanther2; compendium | Stage II regularisers |
| K21 | Longer history helps implicit inference (TCN, 15 frames); history length is allowed to change | Lee 2020 2010.11251; xTerra README §8 | History 6 → 10/15 as one step |
| K22 | Joint-torque offsets as light randomisation | ERFI campanaro24 | Robustness without slowing |
| K23 | Push 250 N × 0.1 s ≈ 0.8 m/s kick at 32 kg, 1.1 m/s at 22 kg; hidden simulation test 25% of score and a safety gate | compendium | Test pushes at every payload |
| K24 | A real-time kernel bounds Pi 5 jitter; inference must be measured | 2604.19275 | Timing check per architecture |
| K25 | Mechanical-power reward makes gaits emerge per speed band | Fu 2111.01674 | Option in the gait-shaping arms; cost of transport |
| K26 | Stall penalty at the start line; exclude wheels from action-rate terms; wheel feed-forward v_cmd/r | compendium (Chamorro, robot_lab) | Start-line and wheel tricks |

---

## 1. Strategy: two tracks running at once
The crux (breaking the wheel ceiling) is too important to start only after a week of Phase A. Two A100s, so two tracks:

- **Track M (mainline), GPU 0:** validated, sequential steps. Each change is proven against a paired control (protocol §2), then becomes the new champion. This produces the reliable policy.
- **Track X (exploration), GPU 1:** high-risk, high-payoff probes of the leg regime **from day 1**:
  - speed-gated air penalties
  - ladder to 7
  - gait-shaping arms
  - stroke versus wheels-locked

  X probes don't need full paired validation to continue. They answer feasibility questions fast. **Anything X finds is brought into M through the full protocol.**

If S00d shows two 4096-robot runs fit on one 40 GB A100 at more than 70% of single-run speed, each track runs 2 jobs per GPU (4 at once).

---

## 1A. Experimental design v3: screen → interactions → combine → confirm
*Replaces one-at-a-time sequential acceptance for factors that don't depend on each other. Sequential order is kept only where a factor can't work without another (enablers).*

**Stage 1: screening (main effects).** Every independent factor runs as its own arm **from the same parent** (champion v0 = the better of R0 and 1798), with **one shared control**, 2 seeds each, the same N iterations, and the same evaluation.
- **Block A, wheel regime, continuation (`--resume`):**
  - A1 mirror augmentation
  - A2 ACS
  - A3 standing-start ramp + 10% zero commands
  - A4 speed-scaled tracking weight + projection bonus
  - A5 wheel-placement penalty
  - A6 power-variance penalty
  - A6′ leg-effort std (alternative to A6)
  - A7 posture scaled with speed + 45° termination
  - A8 wheels excluded from action-rate terms + stall penalty
- **Block N, network changes, from scratch (`--warm_start` isn't possible), own from-scratch control:**
  - N1 PRPN velocity estimator
  - N1′ + wheel-ground distance head
  - N2 history 10 frames
- **Block B, leg regime.** The enabler **B0 = ladder to 7.0 + speed-gated air penalties**. B0 is screened first against the plain ladder to 7.0 (the K3 test). Then, **from the B0 parent**:
  - B1 gallop pair reward
  - B2 trot contact reward
  - B3 morphological symmetry with bound pairing
  - B4 mechanical-power penalty
  - B5 contact-velocity penalty
  - B6 PPO with 48 steps per update or 8192 robots

**Effect size and importance.** For each arm: Δ = arm − control on E-LB, E-SW at fixed commands, 100 m time and the guard metrics, as a mean over seeds with the seed spread from R0. **Importance rank = Δ on the primary metric, shown with its uncertainty.** An arm is **positive** if Δ exceeds 2 × the seed spread and no guard fails, **neutral** if it's inside the noise, **negative** otherwise. The rankings go straight into the report.

**Stage 2: interaction check (positive factors only).** Take the top k (k ≤ 5) positive factors in a block and run a **2^(k−1) fractional factorial**: 8 runs for k = 4, or 16 for k = 5. This estimates the main effects again in combination, plus the pairwise interactions with the largest suspected clash: A1 × B1 (mirror against gallop lead) and A7 × B1-B3 (posture against bounding). If a pair clashes, the weaker factor is dropped or reduced.

**Stage 3: grand combination.**
- **G-cont:** all surviving factors at once, continued from champion v0 (fast).
- **G-scratch:** the same recipe trained **from scratch**, 3 seeds, full schedule with staged ladder warm starts (clean history; the candidate for the final policy).
- **Combination wins only if** G beats the **best single arm** by the threshold. Otherwise use the best subset found in Stage 2.

**Stage 4: confirmation.**
- **Leave-one-out:** retrain G minus each factor (1 seed each). A factor whose removal doesn't hurt is dropped (simpler is better on hardware).
- The full battery (E-PL, E-PU, E-YAW, E-T) runs on the final recipe.

**The sequence across blocks:**
1. Screen A, N and B0 at the same time.
2. Combine A + N into **grand-A** (the wheel-regime champion, gate A).
3. Screen B1-B6 on **grand-A + B0**.
4. Combine into **grand-AB** (gate B).
5. Phase C staging and robustness factors (S3a-S3f) are screened the same way on grand-AB → **grand final** (gate C).

**Fallback, distillation ("ensemble"):** if no single recipe covers both regimes (grand-A rolls cleanly; the B champion is fast but unstable at low speed), train a student `final.pt` to imitate the wheel specialist below 3.4 m/s and the leg specialist above it, with the same 360-input contract (Fu 2021 distillation; DAgger as in Lee 2020).

## 2. Validation protocol (applies to every arm and every comparison)
1. **One change = one new registered task**, inheriting the last accepted one; rejected tasks remain, unused. One commit per step: `S<nn>: <change> (<paper>)`.
2. **Paired continuation:** the parent is the current champion.
   - **Control:** parent + N iterations, no change.
   - **Candidate:** parent + N iterations, with the change.
   - Both use `--resume`, which restores the curriculum state from `ckpt["xt_curriculum"]`.
   - Steps that change the network or observation use `--warm_start` with a matching from-scratch control.
3. **N = 1500 iterations by default** (recalibrated after R0). **2 seeds per arm**; a third seed to break a tie.
4. **The last checkpoint is evaluated**, never the best one.
5. **Accept** when:
   - E-LB is ≥ 0.15 m/s above the control on both seeds (robustness steps: ≥ 50% fall reduction instead)
   - 100 m falls/out-of-bounds ≤ control + 2/128
   - turning and sideways error ≤ +20%
   - final σ ≤ +20%
   - no self-collision
6. Every run goes in `results.md`, accepted or not.

## 3. Evaluation battery
| ID | Test | Implementation |
|---|---|---|
| **E-LB** | Command = the `deploy.yaml` `lin_vel_x` maximum, flat ground, standing start, 8 s: speed and fall | `eval.sbatch` dash mode (S00c) |
| **E-ACC** | BlackPanther2 protocol: ramp the command at 4 m/s² to the maximum, hold 5 s, decelerate; record speed, J = ∫(ω_pitch² + ω_roll²) | S00c |
| **E-SW** | Forward sweep 0.5-7.0 m/s: max vx without falling | `eval_hs_dhav1w.sh --axes forward --vx …` |
| **E-100** | 100 m from rest, 128 robots: time, falls, out of bounds, drift | teammate's `eval_corrected_suite.py` |
| **E-OFF** | xTerra's default battery (forward, lateral, yaw, pose) | `eval_hs_dhav1w.sh` |
| **E-PL** | E-LB with a 10 kg payload at the centre-of-mass corners (±7 cm in x and y, +14 cm in z) | flag in S00c |
| **E-PU** | 250 N, 0.1 s side push at 0, 2 m/s and max, at 0 and 10 kg | flag (Phase C) |
| **E-YAW** | Yaw-rate steps at top speed: tracking error, load-transfer ratio (K19) | flag (Phase C) |
| **E-CoT** | Cost of transport at 1, 3 m/s and max (PS definition) | from E-SW logs |
| **E-GC** | Gait consistency and wheel contact pattern above 3.4 m/s (2403.10723 metrics) | from E-SW logs (Phase B) |
| **E-H** | Training health: final σ, torque-saturation share, wheel air time, ladder level, estimator error | TensorBoard / metrics |
| **E-T** | ARM single-thread inference time of `final.pt` (K24) | per new network |

Evaluations run on the CPU partition (`small`), 8 cores each, many in parallel within the 160-core account limit. They never use the GPUs.

---

## 4. Steps

### S00: infrastructure (no behaviour change; validated by checks, not by A/B)
| ID | Work | Check |
|---|---|---|
| S00a | Export writes the final ladder cap from `xt_curriculum` into `deploy.yaml` (K4) | `model_1798` exports with its trained cap |
| S00b | Exporter for the stock MLP + ATRos `as_jit()`; bring in the newer `main`'s `export_final.py` contract | `--check` passes for both; `eval_hs_dhav1w.sh submission/final.pt` runs |
| S00c | Evaluation: E-LB, E-ACC, E-PL modes + a results summary line | Re-measure 1798 and 2098; numbers consistent with the teammate's report |
| S00d | `train.sbatch` (task, seed, iterations, `--resume`/`--warm_start`, run name with commit) + `eval.sbatch` in `ws_hs2`; **throughput benchmark**: 4096 vs 8192 robots; 1 vs 2 runs per GPU | Smoke runs; steps/s table in `results.md` |
| S00f | **Monitoring:** `monitor.py` (L1 lines and kill rules, run every 200 iterations by a light CPU job) + `quick_eval.sbatch` (L2, every 500 iterations) + a progress-chart script (L4) | Alarm fires on a deliberately broken smoke run |
| S00e | **Logging:** wheel rim speed vs ground speed, per-wheel air time, per-motor peak torque share, brake-regime fraction (wheel above 45 rad/s while in contact) | Visible in TensorBoard |

### S01: R0, the control from scratch (Track M)
Baseline-E2 task, 2 seeds, up to 6000 iterations (stop when ladder and reward flatten). **Champion v0** = the better of R0-best and 1798, by E-LB and E-100.

### Phase A: master the wheel regime, Track M (gate A: E-LB ≥ 3.3, 0 falls, out-of-bounds ≤ 2/128)
| Step | Change (exact) | Source |
|---|---|---|
| S02 | **Left-right mirror augmentation**: swap FL↔FR and RL↔RR in every 16-wide block of all 6 history frames; negate hip-abduction joints, lateral velocity, yaw rate and the roll-related components of angular velocity and gravity; same mapping for actions; rsl_rl `symmetry_cfg` (augmentation, no mirror loss) | K17, K6 |
| S03 | **ACS**: forward commands ~ U[v_now − 1, v_now + 1] ∩ [−0.5, ladder cap]; keep the 25% at-cap lane | K7 |
| S04 | **Standing starts**: 75% of episodes start from rest with the command ramped over 1 s; **10% zero-command episodes** (stand at the calibrated pose; xTerra README) | K8; Ji |
| S05 | **Speed-scaled tracking weight**: w_track × (1 + v_cmd / 3) + **velocity projection bonus** v_cmd·v (small) | K8, K11 |
| S06 | **Wheel-placement penalty** Σ‖p_hip + 0.5·v_cmd − p_wheel‖²_xy | K14 |
| S07 | **Load balance**: motor power-variance penalty; ablate against leg-effort std (2 arms) | K14, K15, K8 |
| S08 | **Velocity estimator**: PRPN velocity head (α 2.0) on the champion's network; ablate against + **wheel-ground distance** head (MUJICA) | K9 |
| S09 | **History 6 → 10 frames** (same layout; estimator input grows) | K21 |
| S10 | **Posture at speed**: orientation and roll/pitch-rate weights scaled up with v_cmd (×1 → ×10 at the cap); training termination at 45° | K20 |
| S11 | **Exclude wheels from action-rate terms** + **stall penalty** (−1 when the speed stays below 0.1 m/s under a command above 0.5 m/s for longer than 1 s) | K26 |

### Phase B: break the wheel ceiling (Track X from day 1; adopted into M at gate A) (gate B: E-LB ≥ 4.5, 0 falls)
| Step | Change | Source |
|---|---|---|
| X0 / S12 | **Ladder → 7.0** (+0.5 rungs: 3.5, 4.0, …, 7.0) with std_max = 0.4·7 and progress cap 7.5. **The control for Phase B**; expected to plateau about 3.4 | K8, K5 |
| X1 / S13 | **Speed-gated air penalties**: `wheel_air_dwell`, `wheel_contact_cycles`, `soft_landing` × g(v_cmd), with g = 1 below 3.0 m/s, linear to 0 at 3.6 m/s | K3 |
| X2 / S14 | **Gait shaping, four arms × 2 seeds** (on top of X1): (i) clock-free rotary-gallop pair reward, gated above 3.4 m/s, δ*_front = 0.1, δ*_rear = 0.1, σ = 0.05 (K12); (ii) Hound trot contact reward, gated (K8); (iii) morphological symmetry with bound pairing (K13); (iv) mechanical-power penalty only (gaits emerge per speed, K25) | K12, K13, K25 |
| X3 / S15 | **Contact-velocity penalty** at wheel touchdown (−6‖v_z‖²), replacing the gated `soft_landing` above 3.4 m/s | K8 |
| X4 / S16 | **PPO for the new regime:** 48 steps per update or 8192 robots (from S00d), learning-rate floor 1e-4 instead of 1e-5 (adaptive KL was falling to 1e-5 at iteration 0 in the smoke run) | K16 |
| X5 | **Decision tree, from S00e logs:** brake fraction high → stance wheels over-speeding → arm (i) with a lower stance wheel speed target. Legs saturated → power balance. Pitch diverging → S10 weights. Stroke never appears → **wheels-locked legged gait**: wheel target 0 rad/s while in stance above 4 m/s, as a reward term (K1, plan §1) | plan_6mps §1 |
| X6 | **Mechanism probe** (one run, early): scripted stroke in mjlab with the repo's gains (plan_6mps 0.4) to confirm that stance wheels drive rather than brake when the hub sweeps backward | K1 |

### Phase C: 4.5 → 6.0 m/s, then hardening (gate C: E-LB ≥ 6.0, 0 falls over 100 dashes at 0 and 10 kg; E-PU, E-PL, E-YAW pass)
| Step | Change | Source |
|---|---|---|
| S17… | **Staged warm starts every +0.5 m/s of the ladder top**, each run until ladder and reward flatten | xTerra README; BlackPanther2 |
| S2x | Stage II regularisers one by one: joint acceleration, roll/pitch rate (BlackPanther2 values scaled to 22 kg) | K20 |
| S3a | **Robustness fine-tune**: full terrain mix (rough ≤ 0.10 m, 25° slopes, no 2 m drop) + payload corners + pushes up to 350 N | K10, K23 |
| S3b | **CaT** hard constraints: base/thigh/calf contact; orientation beyond 45° | K18 |
| S3c | **Lean into turns** θ* = −v·ψ̇/g reward during yaw commands above 2 m/s | K19 |
| S3d | **ERFI-50** joint-torque offsets (about 25% of joint limits) as an alternative to wider payload randomisation | K22 |
| S3e | Real-robot hygiene: leg-effort std; `stand_still` at the calibrated pose; final σ check | K15 |
| S3f | E-T inference timing on ARM; export and `--check`; clean-checkout evaluation | K24 |

---

## 5. Compute schedule (2 × A100-40GB, 160 CPU cores, shared with the teammate)
Run counts (v3 design): Block A = 10 arms + control → **22 runs**; Block N = 4 → **8 runs**; B0 vs ladder-only = **4 runs**; Block B = 6 arms + B0 control → **14 runs**; each Stage 2 factorial **8-16 runs**; each grand = **2 + 3 runs**; leave-one-out about **k runs**. **Total about 90-110 runs**, mostly 1500-iteration continuations. That's the load the HPC can actually absorb, and why the parallel design pays off.

| Days | GPU queue (both GPUs, filled continuously; 4 slots if 2 runs per GPU) | CPU |
|---|---|---|
| 1 | S00 infrastructure + monitoring; throughput benchmark; X6 mechanism probe | re-evaluate 1798/2098 |
| 1-3 | **R0** × 2 seeds (from scratch; measures the seed spread) ‖ **B0 vs ladder-only** from 1798 (K3 test, 2 seeds) | battery as checkpoints land |
| 3-6 | **Block A screening** (22 runs, all from champion v0) ‖ **Block N** from scratch (8 runs) | L2 quick evaluation every 500 iterations, all runs |
| 6-8 | **Stage 2 factorial, A + N** (8-16 runs) → **grand-A** cont + scratch → **gate A** | L4 progress chart |
| 8-11 | **Block B screening** on grand-A + B0 (14 runs) | E-GC gait analysis |
| 11-13 | **Stage 2 factorial, B** → **grand-AB** → **gate B** | |
| 13-20 | Phase C: ladder staging to 7.0 on grand-AB (3 seeds) ‖ screen robustness factors S3a-S3e on grand-AB | E-PU/E-PL/E-YAW |
| 20-24 | **Grand final from scratch** (3 seeds) + leave-one-out → **gate C** | full battery, E-T |
| 24+ | Spare seeds, distillation fallback if needed, report figures | |

The day-9 W1 kill rule now applies to the **B0 vs ladder-only** result (days 1-3) and Block B screening (days 8-11): if B0 shows no E-SW > 3.6 m/s by day 6, the locked-wheel route joins Block B as an extra arm.

- **Run sizing:** 4096 robots × 24 steps (or the S00d winner); checkpoint every 100 iterations; continuation N = 1500; from scratch up to 6000.
- **If 2 runs per GPU fit:** each cell above runs 2 jobs, about 2× pace. Use that headroom for seeds, not for skipping controls.
- **Teammate:** agree the split up front. If they hold a GPU, Track X pauses before Track M does.

## 6. Known weak points (the plan isn't foolproof), and their mitigations
| # | Weak point | Why it could fail | Mitigation built into the plan |
|---|---|---|---|
| W1 | **The leg-propulsion mechanism is unproven.** K2 shows above 3.44 m/s is possible, not *how*. | Our stroke idea may be wrong, or the simulator's way may not be learnable with our rewards | X6 mechanism probe on day 1. **Kill rule:** if no Track X run shows E-SW > 3.6 m/s by day 9, switch to the wheels-locked legged route (X5) and test both in parallel |
| W2 | **E-LB may not equal the real score** (K4 is a hypothesis; no submissions to confirm it) | The leaderboard may command differently | Ask xTerra (Q3); also report E-SW and fixed-command speeds, so no decision rests on E-LB alone |
| W3 | **E-LB depends on the trained cap.** A policy with a higher ladder cap gets commanded faster, so two policies get compared at different commands | A better policy could look worse | Every comparison also reports **E-SW at fixed commands** (3.0, 3.4, 4.0 … m/s), matched between control and candidate |
| W4 | **The curriculum can block the leg regime.** `tracking_gated_speed_levels` promotes only at relative error ≤ 0.25. At a 5 m/s rung a wheel-capped 3.4 m/s gives 0.32, so the ladder sticks at 4.5 and high commands come only from the 25% lane | Phase B arms may never train enough at 5-7 m/s | Monitor the ladder level (§7 L1). Track X: raise the at-cap lane to 40% and add a stuck-ladder alarm. If needed, an X step relaxes promotion at high rungs (a logged choice) |
| W5b | **Effects aren't additive** (v3 design) | Grand combination worse than the best single arm | Stage 2 factorial for interactions; grand must beat the best single arm; leave-one-out |
| W5 | **Changes interact.** Greedy, sequential acceptance can lock in a step that later blocks another: posture tightening (S10) can suppress bounding pitch; mirror augmentation (S02) changes how a gallop picks its lead leg | Local optimum | **Leave-one-out check at each gate:** retrain the gate recipe minus each accepted step (1 seed). Any step whose removal *helps* gets dropped. Track X starts from champions *before* S10 |
| W6 | **Too little statistical power.** 2 seeds with a 0.15 m/s threshold, but seed-to-seed spread is unknown | False accepts or rejects | R0's two seeds measure the spread. **Threshold = max(0.15, 2 × that spread)**; third seed for ties |
| W7 | **1500 iterations may be too short** for reward-shape changes (S05-S07, X1-X2) | Good ideas rejected early | §7 L2 learning-trajectory checks. If the candidate's curve is still rising past the control's at 1500, extend both arms to 3000 before deciding |
| W8 | **Gap between the training simulator and the evaluator** (MuJoCo-Warp in mjlab against xTerra's CPU MuJoCo; the teammate added a timestep override). S-Cheetah lost 13-20% between engines | Training numbers flatter us | Decisions use **xTerra's evaluator only** (E-LB, E-SW, E-OFF), never training-reward numbers |
| W9 | **Simulator exploitation at speed** (BlackPanther2 warns policies exploit non-physical behaviour) | Fast in simulation, invalid physically, and likely to fail the hidden test | S00e physics-consistency logs; a torque-speed envelope check per champion; E-OFF must not regress |
| W10 | **Reward hacking** of the new shaping terms (gallop reward, projection bonus) | Gait reward up, speed flat | Accept only on evaluator metrics, never shaping-reward values; E-GC shows the gait actually performed |
| W11 | **The teammate's evaluation scripts are unverified** | Wrong numbers | S00c validates them against xTerra's `eval_hs_dhav1w.sh` on the same checkpoints |
| W12 | **Infrastructure:** shared GPUs, HPC downtime, account removed 15 Dec | Lost time or data | Agreed GPU split; rsync every champion and `results.md` to the laptop daily |
| W13 | **Real robot (60%)** | A 6 m/s legged gait may not transfer | Out of scope for the leaderboard goal. Keep the gate A candidate (rolling, about 3.3 m/s) as the safe real-robot fallback |

## 7. Progress checkpoints: are we going forward or backward?
Five levels, from minutes to weeks. Each has a fixed signal and a fixed action.

**L1: in-run health (automatic; a monitor script writes one line per run every 200 iterations)**
| Signal | Healthy | Alarm → action |
|---|---|---|
| Ladder level / speed cap | rising, or flat at the top | flat for > 1000 iterations below the top → flag (W4) |
| Mean episode reward | rising or flat | falls > 20% from its peak for 500 iterations → flag; collapse → kill and log |
| Fall (non-timeout) rate | ≤ 10% | > 30% for 300 iterations → kill (as `run_all_v2`'s early stop did) |
| Action σ | falling or flat | rising for 1000 iterations → flag |
| Brake fraction, air time (Track X) | air time rises **only** at commands above 3.4 m/s | air time at low commands → flag (gate leak) |
| NaN / out-of-bounds spikes | none | any → kill |

**L2: learning trajectory on the real metric (automatic, during runs)**
- Every 500 iterations, a CPU job runs a **quick evaluation** (E-LB + E-SW at 3.0/3.4/4.0/5.0/6.0 m/s, 16 robots, about 3 min) on the newest checkpoint.
- Each run gets a curve of the real metric against iterations, plotted next to its control's curve.
- **Read:** the candidate above the control at 1000 iterations and still widening means forward. Below at 1000 and narrowing means likely reject, so stop the run early and free the GPU.

**L3: step decision (per step)**
- The acceptance rule (§2), with the W3/W6/W7 refinements. The result goes in `results.md`.

**L4: champion progression (after every accepted step)**
- Re-run the full battery on the **new champion and all previous champions** (CPU, cheap).
- A **progress chart** (E-LB, E-SW top speed, 100 m time, falls, cost of transport against champion number) must be monotonic in the primary metric, with no guard getting worse than gate tolerance.
- **Backward detected** (a guard regresses across 2 champions): stop new steps, find the step that caused it, and roll the champion back.

**L5: phase milestones (dated; the overall direction)**
| Day | Must be true | If not |
|---|---|---|
| 2 | S00 checks pass; 1798 and 2098 re-measured; throughput known | fix infrastructure before any A/B |
| 3 | R0 reproduces about 1798; X6 probe answered | debug the pipeline; if X6 says wheels brake under a stroke, prioritise the locked-wheel route |
| 5 | Mainline champion ≥ 1798 + mirror fix (out-of-bounds ≤ 10/128 at a 4 m/s command); a Track X run shows wheel air time > 0 above 3.4 m/s | re-examine K3 gating and the curriculum (W4) |
| 9 | **Track X: E-SW > 3.6 m/s** in at least one run | W1 kill rule → locked-wheel route on both GPUs |
| 12 | Gate A (≥ 3.3, clean) | continue Phase A, but move Track X results into the mainline anyway |
| 16 | Gate B (≥ 4.5) | review the decision tree; extend Phase B; consider asking xTerra about the clock (Q1) |
| 24 | Gate C (≥ 6.0) or a clear stall diagnosis | best candidate so far is the final; document the ceiling with evidence |

A one-page status (champion, latest L2 curves, milestone status) goes into `results.md` after every L4 update, so progress is visible at a glance.

## 8. Questions for xTerra (they affect design; none is a submission)
1. Can the evaluator and robot runtime supply a **gait-phase clock**? This unlocks the full method of 2403.10723.
2. Why was the HIM estimator removed from the stack (`sim2sim` docstring)?
3. Leaderboard protocol: which command, and from standing start or not? (This tests K4 without a submission.)
4. Energy definition for cost of transport (mechanical or electrical).

## 9. Report outputs, built as we go (10% of the score)
- **Ablation table:** `results.md` (every step, control against candidate, 2 seeds).
- **Physics section:** wheel ceiling (K1), braking, stroke mechanism with S00e telemetry.
- **Figures:** E-SW curves per champion; gait diagrams above 3.4 m/s; 100 m time over steps.
- **Literature mapping:** each accepted step cites its paper (`takeaways/`).
