# Stride-roll task: why the two-fold run stalled, and what changed

Task id: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-StrideRoll`.

**Source:** the Server 1 ("wheel-cap line") of the Stride-Roll Implementation Plan (Nov 7, 2026).

**Tuning:** `config/dhav1w/stride_roll_cfg.py`.

**Policy contract:** unchanged — actor 360-d, critic 414-d, 16 actions, same gains and scales, ±45 rad/s wheel clip. `export_final.py` and `deploy.yaml` work as before.

## 1. Diagnosis of the two-fold run (`twofold_6k`, `model_5999`)

| Finding | Evidence |
|---|---|
| Top speed 3.17 m/s = the rolling ceiling. The legs never stepped. | xTerra evaluator, flat: commands 4.5/5/6 → 3.16/3.17/3.18 m/s. The wheels sat at 38.4 rad/s, where the DC-motor envelope meets the load. `wheel_air_dwell` stayed ~0. |
| The policy runs ~25–30% under the command at **every** speed | Evaluator: 1.0→0.76, 2.0→1.39, 3.0→2.03, 4.0→2.90. Training sim, top band: target 3.85 → ~2.9 m/s. The same ratio in both, so it isn't a sim-to-sim gap. |
| Not caused by wheel contact or timestep | Re-running the evaluator with training's wheel contact (condim 3, μ 0.6, no rolling friction) or with the 5 ms training step gives the same speeds (A/B test). The policy *chooses* low wheel speeds; the wheels don't slip. |
| **Cause 1, hedging:** heavy domain randomization on a blind policy | By the end, training covered: friction ~0.2–1.4, +11 kg payload, 255 N pushes, terrain level 13/19. The policy can't tell which world it's in, so it picked one conservative speed (~75%). This is the README's warning: "the policy hedges across every world, which means slow". |
| **Cause 2, nothing taught the gait:** no reward paid for a stride, and nothing made rolling insufficient | Penalties on lifted wheels were only relaxed above 3.4 m/s, so the policy had to discover a coordinated diagonal gait by chance, at the most dangerous speeds. |
| Lateral and yaw caps never grew (stuck at 0.5) | The yaw error of 0.20 rad/s sat just above the 0.15 bar; lateral was never learned |

## 2. What the stride-roll task does instead

**Gait:** each wheel keeps rolling in stance while its leg sweeps it backward relative to the body. Then `v_body = ω·r + v_sweep`. Diagonal pairs (FL+RR, FR+RL) alternate, trot-like, never all four airborne. xTerra's own robot does this in its demo video.

1. **Flat ground, nominal physics.**
   - No payload, no pushes, friction 0.6–1.0, no terrain.
   - Kept: encoder bias, observation noise, actuator delay.
   - Robustness (payload, pushes, wide friction, 10 cm obstacles) becomes a final stage once the gait exists, warm-started from this run.
2. **Wheel-cap ladder.** A training-only clip of the wheel velocity *target* (`mdp/wheel_cap_action.py`). xTerra's wheel loop and motor model are untouched.

   | Step | ω_cap (rad/s) | Cap speed (m/s) | Command cap (m/s) |
   |---|---|---|---|
   | 0 | 16 | 1.38 | 2.18 |
   | 1–5 | 20 … 36 | 1.72 … 3.10 | cap speed + 0.93 … 1.47 |
   | 6 | 40 | 3.44 | 5.04 |
   | 7 | none (unmodified task) | — | 5.5 |

   - **Promotion** (`mdp/stride_curriculum.py`): on settled steps whose target exceeds cap speed + 0.25 m/s (plan: 0.3), the robots must actually go faster than that, which is impossible by rolling. Falls must stay under 5%. Six consecutive passing decisions (~90 iterations) are required.
   - **Why this works:** every step is a scaled copy of the 3.44 m/s problem, so the stride is learned first at slow, safe speeds.
3. **One reward, two weight sets** (`mdp/stride_terms.py`), blended by a gate on the commanded forward speed: `g = clip((|vx_cmd| − v_lo)/(v_hi − v_lo), 0, 1)`, `w = (1−g)·w_roll + g·w_stride`. The band follows the ladder (`v_lo = 0.8 × cap speed`, `v_hi = cap speed`), and is 2.8–3.3 m/s once the cap is gone.

   | Term | Roll weight | Stride weight | What it pays for |
   |---|---|---|---|
   | `speed_linear` = min(v, v_cmd)/v_cmd | 0 | +1.5 | going as fast as commanded |
   | `leg_speed_contribution` = clip(v − mean_stance ω r, 0, 3)/3 | 0 | +1.0 | speed the legs add (0 for pure rolling) |
   | `stance_slip` = Σ stance ‖contact-point velocity‖² | −0.1 | −1.0 | keeps the above honest: skidding also makes v > ωr |
   | `stance_sweep` | 0 | +0.5 | stance wheels moving back relative to the body |
   | `diagonal_sync`, `diagonal_alternation` | 0 | +0.5 each | the trot contact pattern |
   | `swing_time_band` (0.06–0.14 s air time) | 0 | +0.3 | 4–5 Hz strides |
   | `touchdown_speed_match` | 0 | −0.2 | wheel spun to the ground speed it lands on |
   | `flat_orientation` / `base_height` | −2.5 / −10 | −1.0 / −2.0 | looser in the stride regime |
   | `wheel_air_dwell`, touchdown rate | −1.0, −0.005 | 0 | lifting wheels allowed in the stride regime |
   | leg posture and leg smoothness terms | as before | ×0.3 | legs free to swing |
   | `cost_of_transport` | −0.4 | −0.1 | |

   Every other term (tracking, progress capped at the command, yaw, fall −5, self-collision, NaN guard) is the same as in the two-fold task.

**Kept from the two-fold task:**
- the command generator (ramp, ACS leash, 20% standing-start dash lane, slow and standing lanes, speed-dependent yaw cap);
- the 70° fall termination;
- the NaN guard;
- the `deploy.yaml` refresh.

Lateral (±0.5 m/s) and yaw (±1.0 rad/s) ranges are fixed rather than gated.

## 3. Not done yet (plan items)
- **Server 2 (imitation of a scripted Phase 0 gait):** needs the probe first.
- **High-pass pitch/roll-rate penalty and torque spread:** not added.
- **Final robustness stage:** payload, pushes, friction 0.2–1.2, obstacles. Run it as a warm start from this run's best checkpoint.

## 4. What to watch (`Curriculum/stride_ladder/*`)

| Signal | Meaning |
|---|---|
| `step`, `wheel_cap` | ladder progress |
| `above_vx` vs `cap_speed` + 0.25 | the promotion signal |
| `above_leg_contrib` | m/s the legs add on above-cap commands; must grow > 0 |
| `above_alternation` | trot pattern; rises toward 1 when a stride exists |
| `above_falls` | must stay < 0.05 |
| `Episode_Reward/leg_speed_contribution`, `stance_slip` | gait and slip in training |

If `step` stays at 0 for ~2,000 iterations with `above_leg_contrib` ≈ 0, the stride isn't being discovered. The plan's fallback is imitation (Server 2).
