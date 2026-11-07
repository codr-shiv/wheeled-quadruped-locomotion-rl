# Two-fold curriculum + shared environment fixes

Task id: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold`.

**Policy contract:** unchanged — actor 360-d, critic 414-d, action 16-d. Gains, scales, clips, actuators, MJCF and URDF are untouched. The stock `export_final.py` still applies.

**Tuning:** every value lives in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/twofold_curriculum_cfg.py`.

## Files

| File | What |
|---|---|
| `config/dhav1w/twofold_curriculum_cfg.py` | The tuning file. `TwoFoldCurriculumCfg` holds the curriculum; `CommonFixesCfg` holds the shared fixes, each with an on/off flag. |
| `config/dhav1w/highspeed_twofold_env_cfg.py` | The env builder. `apply_common_fixes()` is curriculum-agnostic: the grid branch can call it in one line to train in the same environment. |
| `mdp/twofold_commands.py` | Fold 2: the command generator (ramp, leash, dash lane, delayed yaw, speed caps) and the gate statistics. |
| `mdp/twofold_curriculum.py` | Folds 1 + 3: range gates and the robustness level; also the tracking-based terrain curriculum. |
| `mdp/common_fix_rewards.py` | Speed-gated anti-lift terms, segment-aware progress / averaged tracking, and the mini-task reward fixes. |
| `mdp/disturbances.py` | The PS push: a horizontal force for 0.1 s. |
| `rl/runner.py` | `deploy.yaml` refreshed at every save, plus `params/deploy_model_<N>.yaml`. |
| `scripts/export_final.py` | Prefers the checkpoint's own `deploy_model_<N>.yaml`. |
| `tests/test_twofold_curriculum.py` | 24 CPU tests (`PYTHONPATH=. python -m unittest tests.test_twofold_curriculum`). |

## Changes and the evidence for each

### Leg propulsion
- **The problem:** rolling tops out at 3.44 m/s (40 rad/s × 0.086 m). Beyond that, the body moves at *wheel rim speed + the backward sweep of the leg*. A stroke is ~0.2–0.3 m long, so each leg must lift and swing forward to repeat it: a gait with short wheel air phases. xTerra's 5.54 m/s reference policy shows it can be done.
- **What blocked it:** `wheel_air_dwell` says *"forward speed does not relax it"*. Together with the touchdown, ground-reaction-force and joint-deviation penalties, it makes the stride gait a net loss.
- **The fix:** these terms fade with the **commanded** forward speed between 2.5 and 3.4 m/s, so they stay at full strength while standing and at low speed.
- **Command range:** the forward limit is 6 m/s.

### Two-fold curriculum
| Fold | Change | Evidence |
|---|---|---|
| 1 | Independent forward / lateral / yaw ranges, each widening only when tracking at its top edge is good | Paper 4 (S-Cheetah) |
| 1 | The forward gate also requires: top-band falls ≤ 15%, slow-command error ≤ 0.25 m/s, and standing speed ≤ 0.25 m/s | The mini-task's cap rose while slow commands overspeed 3× and standing drifted backward at 2 m/s |
| 1 | Pass threshold = max(20%·target, 0.15 m/s); 2 consecutive passes to expand; retreat beyond max(35%, 0.3 m/s) or 30% falls | The mini-task's relative-only bar stalled; noisy single decisions |
| 1 | Yaw cap \|ω\| ≤ max(0.3, 3.0/\|v_x\|) | Rollover: g·0.198 m half-track / ~0.55 m COM height (with payload) ≈ 3.5 m/s², below friction (5.9) |
| 2 | Ramp toward a target at a randomized acceleration (1–4 m/s²) | Paper 4 |
| 2 | Leash: while accelerating, the command leads the actual speed by ≤ 1 m/s (75% of segments) | Paper 1 ACS; Paper 1's open-loop-ramp ablation collapsed training |
| 2 | Dash lane: 20% of episodes start with a step to 70–100% of the cap | The hardware run starts standing, driven from a radio stick |
| 2 | Delayed yaw, 1–3 s (50% of segments) | Paper 4; yaw at speed is judged |
| 2 | Heading control off | The radio commands a yaw *rate* |
| 2 | Slow lane 15%, probe lane 5% | Mini-task 8.1 |
| 2 | Base pose pinned to nominal above 2.5 m/s | The dash runs at the nominal stance |
| 3 | Payload COM ±2.5 → ±7 cm (x/y), +10 → +14 cm (z); push force 50–120 → 150–300 N; friction 0.3–1.2 → 0.15–1.5 | The problem statement. Raised only on healthy decisions, and fully only once cap_x ≥ 3.4 m/s, because too much DR lowers peak performance (Paper 1 Sec. II, Paper 5, README) |

**Gate statistics** are taken against the *target*, only after a 1.5 m/s² ramp could have finished, plus 1.5 s. So acceleration transients don't count, while being unable to reach the target does.

**Stub-fleet check** (`sim_curriculum` in the tests' spirit):
- a rolling-only robot drives cap_x up to ~4.8 m/s and holds there, keeping pressure on for leg propulsion;
- a robot able to reach 6.5 m/s drives it to the 6.0 m/s limit.

### Rewards
| Change | Why |
|---|---|
| `directional_progress` → segment-aware version, paid ≤ \|cmd\| | The original starts a new "leg" on any command change. Under ramps it reset every step and paid **zero** (verified in a test). The mini-task bug: overspeed paid more than tracking. |
| Averaged-velocity term → segment-aware version | The original reset its 1 s EMA every step under ramps. The average matters for strides, whose speed oscillates within a stride. |
| Linear forward kernel, scale = \|cmd\| + 1 | A fixed 6 m/s scale leaves only 1/6 per m/s of pull at slow commands (mini-task 8.1) |
| Linear yaw kernel (weight 1.0, scale 1.0) | The yaw exp kernel has no gradient beyond ~0.5 rad/s of error. In the mini-task this term took turning from 0 to ±0.98 rad/s |
| Cost-of-transport penalty P/(m g max(v, 0.5)), weight −0.4 | CoT is judged. A per-second power penalty grows with speed and would fight leg propulsion |
| 70° tilt termination + −5 per fall | Matches the hardware safety trip. Phase1 had removed the orientation termination. Mini-task: a −0.5 penalty let falling pay |
| Hip deviation −0.4, base height −15 | Mini-task policies settled 7–16 cm low; the README requires the INIT_STATE stance |
| Clamps on `no_command_motion`, `lin_vel_z`, `base_height`, `soft_landing` | Mini-task 7 and 8.2 |
| Self-collision count, weight −1 | Scored by the evaluator; see below |

### Simulation
- **Self-collision:** robot geoms now use conaffinity 1, as in the MJCF. The evaluator counts robot-robot contacts, but training had them disabled, so legs passed through each other.
- **Push:** a 250 N-class horizontal force for 0.1 s at +0.1 m (PS), every 4–8 s. It replaces the velocity kicks every 1–3 s.
- **Friction:** sampled at every reset, so the curriculum can widen it during training.
- **Terrain:**

  | Type | Share |
  |---|---|
  | flat | 25% |
  | random rough ≤ 10 cm | 30% |
  | 20° slopes, up and down | 2 × 10% |
  | discrete obstacles ≤ 10 cm | 15% |
  | drop 0.1–0.3 m (team decision: no 2 m cliff) | 10% |

- **Terrain promotion:** tracking-based, comparing actual displacement with commanded displacement (mini-task fix 1). With mjlab's version, a perfect tracker was promoted in 0.2% of episodes.

### NaN guard (`mdp/nan_guard.py`)
Every actor and critic observation term is wrapped:
- non-finite values are replaced (NaN → 0, ±inf → ±100);
- the env is reset on the next step through the `nonfinite_obs` termination, which counts as a time-out, so there's no fall penalty;
- the first 20 events are printed as `[NAN-GUARD] …`, with the term, env, terrain and root state.

**Why:** a 4096-env run crashed at ~300 iterations on rsl_rl's `check_nan`, with a NaN in the *critic* group. Only critic-only terms (contact forces, IMU linear velocity, terrain rays) can produce that, and they are physics-derived. The cause is a rare solver blow-up that `bad_root_state` didn't catch in time.

**Watch:** `Episode_Termination/nonfinite_obs` should stay near 0. If it doesn't, grep the log for `NAN-GUARD`.

### deploy.yaml
The trained velocity envelope in `deploy.yaml` was written once, at the start of training, with the *starting* range, and the controller clamps operator input to it. It is now refreshed at every save, with a per-checkpoint copy that the exporter uses. The speed-dependent yaw cap is not represented in it; record it in `MODEL_CARD.md`.

## Not done (needs a decision or xTerra input)
- **History length / estimator:** the team rule fixes the actor at 360-d.
- **Paper 1's refined motor envelope, wheel actuator delay:** hardware-coupled, so ask xTerra first.
- **Paper 1's stage-II reward weights:** add after the first run shows where stability fails.
