# Phase 0 v2: implementation plan (latest Stride-Roll doc)

Source: `resources/new/Stride-Roll Implementation Plan-latest.pdf` (Taksh, 7 Nov 2026), "Phase 0: scripted stride-roll probe".
**What Phase 0 is now:** not a gate. It builds the **imitation reference cycle** for Server 2. If no setting is usable, Server 2 runs reward-only.
**Compute:** CPU only, on the HPC `small` partition. It doesn't touch the rolling baseline run.
**Rules we add on top of the doc:** no self-collision, and only the wheels may touch the ground (whole run, start-up included).

## 0. What the doc fixes (we don't change these)
| Item | Value |
|---|---|
| Gait | trot: FL+RR and FR+RL in anti-phase, φ_i = 2πft + π·[i ∈ {FR, RL}] |
| Stance | thigh θ₀ + A(1 − 2s), forward to back; knee at stand angle; wheel (v_cmd − v_sweep)/r, v_sweep = 0.374·dθ/dt |
| Swing | thigh back forward on a half-cosine; knee flex K_lift·sin(πs); wheel pre-spun to touchdown speed |
| Stabilisers | yaw rate → differential wheel speed (P); roll → hip abduction (P) |
| **New: gravity feedforward** | stance targets offset by estimated load torque ÷ kp, **plus height and pitch feedback** |
| Actions | (target − default) / action scale (legs 0.125/0.25/0.25 rad, wheels 5 rad/s per unit) |
| Start | roll up to 3.0 m/s over 2 s, then the stride starts |
| Grid (144) | f 3.5/4.0/4.5/5.0 Hz · A 0.25/0.35/0.45 rad · ω 30/33/36 rad/s · D 0.5/0.55 · K 0.2/0.35 rad |
| Runs | 12 s each, flat, nominal physics, at xTerra's default step **and** 5 ms |
| Usable reference | best setting holds the trot-roll **10 s without a fall**, **achieved thigh amplitude within 30%** of the command, **leg contribution (v_x − ωr in stance) > 0.5 m/s**. Speed > 3.44 not required |
| Outputs | best 5 settings; reference cycle (q, q̇, wheel speed vs phase); thigh/knee torque use vs the gait spec; video; failure reasons if it fails |

## 1. Controller (`scripts/stride_probe/stride_cpg_policy.py`)
Keep v1 reproducible: new behaviour sits behind parameters, and the v1 defaults are unchanged.
1. **Stance gravity feedforward**
   - Load per stance leg: F_z = m·g / n_stance, where n_stance comes from the phase (2 in the trot, 4 during the roll-up).
   - Joint torques: τ = Jᵀ[0, F_z] from the planar thigh/knee Jacobian at the commanded angles. Link lengths come from the MJCF.
   - Target offset: Δq = τ / kp (kp 40), applied to thigh and knee in stance only.
   - **Calibration check:** at the stand pose with 4 legs loaded, the measured droop (q − q_target) must drop to near 0. If the Jacobian model misfits, fall back to the measured standing droop × 4/n_stance.
2. **Height feedback:** estimate base height from stance-leg FK plus pitch (from projected gravity). Feed back k_h·(h_ref − h_est) as a vertical hub correction, mapped to thigh/knee through the same Jacobian.
3. **Pitch feedback:** pitch from projected gravity g_x. Differential vertical correction between front and rear stance legs (±k_p·pitch·L_body/2), so the body stays level.
4. **Observation decoding:** read joint positions and gravity from the 360-wide observation, checked against `deploy.yaml` scales (the same check the v1 yaw/roll stabilisers use). The doc says "nothing else is closed-loop", but the new version explicitly adds height and pitch feedback.
5. **Gains** k_h, k_p, and the stand height h_ref are **not given by the doc** (see decisions):
   - a small pre-sweep on one centre setting (f 4.0, A 0.35, ω 33, D 0.5, K 0.35): k_h ∈ {0, 0.5, 1.0} × k_p ∈ {0, 0.5, 1.0}, both timesteps;
   - pick the most stable, then fix it for the 144.

## 2. Sweep (`scripts/stride_probe/sweep.py`, new `--grid v2`)
- `GRID_V2` is exactly the doc's 144, plus rolling-only controls at ω 30/33/36. That's 150 settings × 2 timesteps = 300 rollouts.
- Timing: 2 s roll-up (doc), 1 s fade-in, 10 s held stride = 13 s per rollout. The doc says 12 s; the extra second is the fade-in, so the 10 s hold is measured after it.
- **Roll-up versus the wheels-only rule.** The v1 2 s roll-up touched the rear calves; v2's pitch feedback is active during the roll-up to counter that.
  - First run the doc's 2 s.
  - If the roll-up itself breaks the rule (checked on the controls), switch to the shortest of 3/4/6 s that keeps the controls clean, and report it as a deviation.
- Output goes to a new folder (`analysis/stride_probe_v2/`). The v1 results and `ref_cycle` files stay untouched and are **not** used as the reference.

## 3. Logging per rollout (the new pass criteria, plus the doc's gait metrics)
Over the 10 s held window:
| Metric | Definition | Use |
|---|---|---|
| fell / self / leg_ground | 70° fall, self-contact count, non-wheel ground contact | must be 0 |
| **trot held** | diagonal sync ½([c_FL = c_RR] + [c_FR = c_RL]) mean ≥ 0.75, and never all four airborne | "holds the trot-roll" (operationalised) |
| **thigh amplitude ratio** | measured half peak-to-peak of each thigh per stride, mean over strides and legs, ÷ A | usable if within 0.7–1.3 |
| **leg contribution** | mean over steps with ≥1 stance leg of v_x − mean_stance(ω_i·r) | usable if > 0.5 m/s |
| diagonal alternation | share of steps with exactly one diagonal in stance | diagnostic |
| duty, stride frequency | measured from contact edges | diagnostic (doc: duty ≈ 0.5, 3.5–5 Hz) |
| swing time | air time per swing | diagnostic (doc band 0.06–0.14 s) |
| stance slip | mean ‖p_i,xy‖ for stance wheels | diagnostic (< 0.2 m/s at 4.5+) |
| touchdown mismatch | |ω_i·r − u_i,x| at touchdown | failure reason "wheel slip at touchdown" |
| swing clearance | min wheel height during swing; wheel contact during swing ("scuff") | failure reason "knee too slow" |
| pitch RMS, height error | from base state | failure reason "pitch instability" |
| thigh/knee torque | peak and mean ÷ DC-motor τ_avail(q̇), thigh speed in stance | checks the spec (thigh 5–6.5 rad/s, 26–28 N·m available) |
| vx best 5 s, mean vx | as before | information only (speed not required) |

**Automatic failure reason** per setting: the first failed criterion, plus which of {knee too slow, wheel slip at touchdown, pitch instability, amplitude shortfall, collapse} the diagnostics point to.

## 4. Choosing the "best" and the outputs
- **Usable** = all usable-reference criteria met at **both** timesteps, plus our two hard rules.
- **Ranking among usable settings** (not specified by the doc, see decisions): highest leg contribution (worst case over timesteps), ties broken by mean vx.
- **Outputs to `analysis/stride_probe_v2/`:**
  - `sweep.csv` (all rows and metrics);
  - `best.json` (best 5 with their metrics, verdict USABLE / NOT USABLE);
  - `ref_cycle_dt{0.0005,0.005}.npz` (fresh, from the v2 best);
  - `torque_check.csv` (measured vs the doc's first-order numbers);
  - `failures.csv` (reason per setting).
- **Video:** `video.py --best-json analysis/stride_probe_v2/best.json` renders real-time, slow-motion, and the rolling control into `phase0_videos/v2/`.

## 5. Tests before any HPC run (local, CPU)
1. Gravity feedforward: standing droop with feedforward is ≤ 25% of the droop without it, on each thigh and knee.
2. Sign checks: a pitched-down body makes the feedback raise the front (and vice versa); a lowered body makes it extend the legs.
3. Metrics on synthetic signals: amplitude ratio on a known sine = 1.0; leg contribution = 0 for pure rolling (the doc asks for this); diagonal sync = 1 for a perfect trot.
4. Controls: rolling-only rollouts give leg contribution ≈ 0 and no non-wheel contact.
5. Smoke run: `--quick` (one setting + controls) at both timesteps, end to end, including the reference-cycle file and the video.

## 6. HPC run (you run it)
- Commit and rsync (laptop), then check `cat .commit`.
- Gain pre-sweep (about 18 rollouts), then the 300-rollout sweep:
  - `GRID=v2 OUT=analysis/stride_probe_v2 sbatch --job-name=stride_v2 scripts/hpc/stride_probe.sbatch`
  - CPU, 15 workers, about 30–45 min.
- Bring results down with rsync, render the video locally, and report.

## 7. Decisions to confirm (not fixed by the doc)
1. **"Holds the trot-roll"** = diagonal sync ≥ 0.75 and never all four airborne. 0.75 is borrowed from the doc's Server-1 cap rule.
2. **Gains** k_h, k_p from the 9-point pre-sweep. h_ref = the nominal stand height.
3. **"Best"** = highest leg contribution among usable settings.
4. **Roll-up:** the doc's 2 s, unless it breaks the wheels-only rule, in which case the shortest clean one, reported as a deviation.
5. **Run length:** 13 s instead of 12, so the full 10 s hold comes after the 1 s fade-in.
