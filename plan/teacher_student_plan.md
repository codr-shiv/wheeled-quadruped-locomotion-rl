# Experiment D: privileged teacher → blind student (plan, 2026-11-07)

Code: `xterra_teacher/` (a copy of the main repo at 15069db; D lives only in new files plus the partial warm start in `rl/runner.py`). Branch `approach/teacher_student`. HPC folder `ws_hs2/xterra_teacher`.

## Literature basis (validated results only)
| Paper | Result we use |
|---|---|
| Lee et al. 2020, *Learning quadrupedal locomotion over challenging terrain* (arXiv 2010.11251) | A privileged teacher (contacts, terrain samples **around the feet**, friction, disturbances) distilled into a blind proprioceptive student, with zero-shot transfer to natural terrain. The student imitates actions **and** latent features from a long history. |
| RMA, Kumar et al. 2021 (arXiv 2107.04034) | Privileged factors go through a **low-dimensional encoder z** (8-dim). The student's adaptation module regresses z from history. Adapts to payload and friction in a fraction of a second. |
| ROA, Fu et al. 2022, *Deep Whole-Body Control* (arXiv 2210.10044) | Regularised online adaptation: train the privileged encoder and the history adapter **together**, so the teacher's latent stays predictable from proprioception (closes the imitation gap). |
| CTS, Wang et al. 2024 (arXiv 2405.10830) | Concurrent teacher-student with RL objectives for the student: **up to 20% lower velocity-tracking error than two-stage teacher-student**. Pure imitation is limited by the observation gap. |
| DreamWaQ, Nahrendra et al. 2023 (arXiv 2301.10602) | Asymmetric actor-critic with an estimator; behaviour cloning limits a student to the teacher's action supervision. |
| Walk These Ways, Margolis & Agrawal 2022 (arXiv 2212.03238) | Gait clock and contact-schedule rewards produce structured gaits; the clock is a policy input (teacher-only here). |
| Concurrent estimator, Ji et al. 2022 (arXiv 2202.05481) | Base-velocity estimation is the most important privileged quantity (largest ablation drop). |

## Stage 1: teacher (built and tested 2026-11-07)
- **Environment:** B0 G2: all PS randomisation (payload, COM, force push + swaying payload via the fall gate, friction 0.2–1.2, motor strength, leg and wheel delays, noise, encoder bias, terrain), ACS plus the tracking-gated ladder to 6 m/s, the dash lane, capped progress, and G2's gait-regime rewards (stroke, slip, impact, torque margin, leg-ground, joint limits).
- **Extra inputs** (group `teacher`, 66, no noise):
  - **gait clock** (10): sin/cos of each leg's trot phase, frequency 3.5 → 5 Hz rising with the commanded speed, the regime weight. The frequency is a deterministic function of the command, so the student can reproduce it.
  - **privileged** (20): true base velocity (Ji: the most important), wheel contacts and air times, friction, payload mass, COM offset, motor strength, external force.
  - **local terrain under each wheel** (36 = 4 × 3 × 3 rays). A look-ahead map was rejected: a blind student can't infer terrain ahead (imitation gap).
- **Network:** `TeacherModel`. Privileged state and terrain go through an encoder 56 → 128 → 64 → **z 16** (RMA/Lee bottleneck). Proprioception (360) and the clock bypass it. Then the MLP 512-256-128 → 16.
- **Warm start from the rolling baseline:** the first-layer columns for the clock and z start at zero, and the encoder starts fresh, so at step 0 the teacher is exactly the rolling policy.
- **Extra rewards** (gait regime only): `contact_schedule` (wheel contact matches the clock), `leg_speed_contribution` (Taksh: speed above the stance wheels' ground speed).
- **Mirror loss:** off for the teacher (its extra inputs have no mirror map yet).
- **Logs:** `teacher_diag/schedule_match`, `leg_contrib_mps`, `diag_sync`, `freq_hz`.

## Stage 2: student (to build while the teacher trains)
1. **DAgger distillation** (rsl_rl `Distillation` / `DistillationRunner`):
   - the student acts, the teacher labels, the loss is MSE on actions;
   - the student is the blind 360-input MLP, **warm-started from the rolling baseline**, with the mirror loss on (its inputs have the mirror map).
2. **Auxiliary latent regression** (RMA, Lee):
   - the student also predicts the teacher's z (16) from its history, so it learns the privileged summary and not just the actions;
   - this needs a small student head that's dropped at export; or the z-predictor can be kept inside `final.pt`, which is allowed if it reads the same 360 inputs.
3. **RL fine-tuning of the student** (CTS, DreamWaQ):
   - PPO on the same rewards, starting from the distilled student, with the privileged critic (asymmetric);
   - this recovers what imitation can't (the observation gap).
4. **Ablation: student history 6 vs 15 frames** (Lee: long history). The README allows any history length, but 15 frames loses the baseline warm start.

## Gates (the student must beat the rolling baseline on all of these)
- **The battery** (now with tracking, marble, sway, weak motors, drift).
- **Top sustained speed > 3.25 m/s.**
- **Gait diagnostics at 4.5+ m/s** (Taksh's spec): diagonal sync ≥ 0.8, duty 0.45–0.6, stride frequency 3.5–5 Hz, stance slip < 0.2 m/s, leg contribution ≥ 1.0 m/s.

## Teacher checks to read in its log
- **Gait forming:** `teacher_diag/schedule_match` rising toward ≥ 0.8.
- **Legs adding speed:** `teacher_diag/leg_contrib_mps` > 0.5 at the top of the ladder.
- **Speed ladder:** the cap climbing past 3.5 toward 6.
- **Robustness:** the push gate (`dist_f`) rising; flat survival ≥ 0.85.

## Robustness upgrade (2026-11-07, 23:xx)
The teacher sees the randomised parameters, so it trains over a **wider envelope than the PS** (RMA: a privileged base policy over wide ranges). Every widened end is still reached through the fall gate.

| | PS / doubt session | B0 baseline | Teacher |
|---|---|---|---|
| Payload | ≥ 10 kg | up to +12.7 kg | up to **+15 kg** |
| COM | ±7 x/y, +14 z cm | ±7.5, +15 | **±10, +18** (gated) |
| Push | 250 N × 0.1 s | ≤ 300 N max (gated) | **≤ 350 N max** (gated) |
| Swaying payload | 0–5 kg swinging | ≤ 24 N (5 kg) | **≤ 1.6× (~8 kg)** (gated) |
| Friction | unknown / marble | 0.2–1.2 | **0.15–1.5** |
| Motor strength | battery sag | 0.85–1.0 | **0.75–1.05** |
| PD gains | unit variation | — | **× 0.85–1.15 (new)** |

- **Noise on privileged inputs** (±0.05) and terrain (±0.02 m), as Lee et al. do for the teacher's height samples.
- **Privileged-information dropout** (Kamienny et al., arXiv 2005.09220): 10% of episodes hide the privileged block for the whole episode, so the teacher also learns to act from proprioception alone. It's in the environment, not the network: in-network dropout draws a different mask in PPO's update and corrupts the likelihood ratios.
