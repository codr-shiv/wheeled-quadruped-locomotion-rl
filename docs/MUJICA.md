# MUJICA on DHAV-Hy

Implementation of *MUJICA: Multi-skill Unified Joint Integration of Control
Architecture for Wheeled-Legged Robots* (Li et al., arXiv 2605.13058), adapted to
the high-speed challenge: maximum forward speed, no falls, no self-collisions,
no yaw/lateral drift.

## Tasks

| Task id | Stage | What trains |
|---|---|---|
| `xTerra-Mjlab-Velocity-Mujica-Dhav1w` | S1 | low-level multi-skill policy + estimator (P3O) |
| `xTerra-Mjlab-Velocity-Mujica-Selector-Dhav1w` | S2 | skill selector over the frozen S1 policy |

```bash
scripts/train_mujica_dhav1w.sh                                  # S1, 1024 envs, 30k it
STAGE=selector LOWLEVEL=logs/.../model_N.pt scripts/train_mujica_dhav1w.sh   # S2 (optional)
python scripts/export_final.py logs/.../model_N.pt [--selector]  # -> submission/final.pt
python scripts/export_final.py --check submission/final.pt
scripts/eval_hs_dhav1w.sh submission/final.pt
python -m pytest tests/test_mujica.py                         # env-free unit checks
```

## Paper → code

| MUJICA component | Where |
|---|---|
| Online encoder `f_t = GRU(NN(o_{t-H:t}))` → `[v̂, ĉ, û, ê]` (Eq. 5) | `rl/mujica/networks.py:MujicaEstimator` |
| Reference encoder on `o_{t+1}`, SwAV loss (Eq. 6) | `ReferenceEncoder`, `SwAVLoss`, `sinkhorn_knopp` |
| `L_Pred = MSE(v) + BCE(c) + MSE(u)` (Eq. 7) | `rl/mujica/algorithm.py:MujicaP3O.update` |
| Actor on `[o_t, f_t, ζ]`, asymmetric critics | `MujicaActor`; reward critic + multi-head constraint critic (`MLPModel`) |
| P3O loss (Eq. 8–10) | `MujicaP3O.update` (`p3o/*` in TensorBoard) |
| Constraints: DC-motor torque–speed, thigh/calf collision (Table I) | `mdp/mujica.py:cost_dc_motor`, `cost_body_contact` |
| Rewards `R_cmdv`, `R_cmdω`, `R_gravity`, `R_poserr` (Table I) | `track_lin_vel_xy_exp`, `track_ang_vel_z_exp`, `gravity_alignment_exp`, `stand_pose_exp` |
| Skill indicator ζ: locomotion / fall recovery (2 s fall + 4 s recovery) | `get_skill`, `reset_recovery_state`, `skill_time_out` |
| Skill selector, Training S2 | `rl/mujica/selector.py`, selector task |
| Curriculum: progress on tracking, regress when distance ≪ theoretical | `speed_cap_from_tracking`, mjlab `terrain_levels_vel` |
| Domain randomization (Table II) | friction, payload/COM, pushes, 250 N shoves, motor-gain ×[0.8,1.2], delay |

## Deliberate deviations (and why)

* **Stateless GRU.** The GRU runs over the H-frame window from a zero state on
  every call instead of carrying `f_{t-1}`: `final.pt` must be a pure function
  of the observation history (submission contract). The deployed input is the
  unchanged 6×60 term-major history, so `deploy.yaml` and the evaluator need no
  changes; a `policy_architecture` block is added for information only.
* **ζ is internal.** The evaluator builds only the standard observation, so the
  skill indicator is baked into the export (`--skill 0`, locomotion) or chosen
  by the embedded selector (`--selector`).
* **DC-motor constraint on the 12 leg joints.** A wheel commanded past its
  reachable speed is full throttle, not an unsafe current; leg saturation is.
* **Extra constraints** for the challenge rules: self-collision (zero
  tolerance), tilt > 40° (margin before the 70° fall), soft joint limits.
* **Self-collisions are simulated.** The evaluator's raw MJCF lets robot geoms
  collide with each other and flags any such contact; the stock training model
  had `conaffinity=0`, hiding every self-collision from training. The MUJICA
  env uses `conaffinity=1` and a self-collision sensor.
* **Speed and drift.** `R_cmdv` uses a command-proportional kernel width (a
  fixed one is flat at 6 m/s); a linear `forward_progress` term keeps pulling
  past the 3.44 m/s rolling limit; wheel-lift is penalized only below 3 m/s and
  short strides are rewarded above 3.2 m/s; the speed cap ramps to 7 m/s as
  tracking allows. Drift is attacked three ways: fixed-width `v_y` and `ω_z`
  kernels, an integrated heading-error penalty, and a sagittal mirror loss on
  the policy (`rl/mujica/symmetry.py`).
* **Zero-command stance.** Penalizes deviation from `INIT_STATE` at zero
  command (README §5).

## What to watch in TensorBoard

`Curriculum/speed_cap_x` (should climb past 3.4), `Episode_Metrics/cost_*`
and `Loss/p3o/rate_*` (constraint rates vs. limits; self-collision must go to
~0), `Loss/diag/est_vel_rmse` (velocity estimate quality),
`Episode_Termination/*`, `Loss/mirror`.

## HPC (20k iterations)

```bash
bash scripts/hpc/setup_env.sh                    # once; CUDA_TAG=cu126 if the driver is older
sbatch scripts/hpc/train_mujica.sbatch        # or: bash scripts/hpc/train_mujica.sbatch
```

Training stops on wall clock (`XTERRA_WALLCLOCK_S`, default 3.75 h) and saves
the current policy, then the job exports `<run>/export/final.pt`, runs
`--check` and a flat speed/yaw sweep. Checkpoints also carry the *trained*
command envelope: `params/deploy.yaml` and the exported `deploy.yaml` get the
curriculum's reached `twist_command` (otherwise they would show the 1.5 m/s
starting range). Robots that outrun the terrain grid are truncated
(`out_of_terrain_bounds`, time-out), not penalized as failures.

## Post-mortem: the first HPC run (model_3400) stood still

**Symptom.** At every command (0.5–7 m/s) the robot did not move (vx ≈ 0);
after 3,400 iterations the PPO learning rate had collapsed to 1e-5, action std
had grown to 2.2 (wheels 4.0), and the speed curriculum never left 1.5 m/s.

**Root cause.** mjlab resolves a `SceneEntityCfg` only when it is passed in a
term's `params`. Three MUJICA terms used a leg-only selector as a Python
*default argument*, which stays unresolved, so `joint_ids == slice(None)` =
all 16 joints. `zero_command_stance` therefore penalized the squared
**accumulated wheel rotation** (tens to hundreds of rad) whenever the command
was zero — −5.15/s in a 150-iteration repro, 8× all tracking rewards together.
The optimal policy under that reward never turns its wheels. The same bug
zeroed the recovery skill's `stand_pose` reward. Smoke tests (8-step episodes)
could not show it: the wheels barely turn in 8 steps.

**Fixes.**
* Leg joints are resolved by name in `mdp/mujica.py:_leg_ids` (fails loudly if
  it does not find exactly 12 non-wheel joints); no default selectors remain.
  Regression test: `tests/test_mujica.py::test_posture_terms_ignore_wheel_rotation`.
* Reward balance: `action_rate` −0.05→−0.01, `smoothness` −0.02→−0.005,
  `wheel_action_rate` −0.005→−0.001 (they were ~4× the tracking rewards even
  without the bug); `R_cmdv` kernel floor 0.25→0.5 m/s (the paper/legged_gym
  width; 0.25 gives e⁻¹⁰ ≈ 0 gradient from standstill at 0.8 m/s).
* P3O kappa now ramps only for constraints that are actually violated.
* Speed curriculum: one change per 1,200 env steps (50 iterations) at most; it
  previously jumped 2.3→3.5 m/s in 20 iterations and the fleet fell.

**Validation (1024 envs, local RTX 3050, 300 iterations):** reward −0.08 →
+18, action std 1.00 → 0.79, at-cap tracking error 1.01 → 0.18, speed cap
1.5 → 3.5 m/s by iteration 200 — versus stuck at 1.5 m/s for 3,400 HPC
iterations before the fix.

**Second defect found during validation: no yaw tracking.** After the fix the
robot drove straight with near-zero drift but ignored yaw commands entirely
(ω_z = +1 commanded at 1 m/s → +0.02 rad/s). Both yaw signals saturate at the
error a non-turning policy starts from: `track_ang_vel_z` used σ = 0.3 rad/s
(exp(−1/0.09) ≈ 1.5e-5 at a 1 rad/s error — no gradient), and `heading_drift`
clamps its error at 0.5 rad. Fix: σ_yaw = 0.5 (paper/legged_gym width) plus
`yaw_rate_error` = −0.5·|ω_cmd − ω_z|, a non-saturating L1 term (the yaw
analogue of `forward_progress`). `heading_drift` stays for straight-line
precision. Measured effect: yaw tracking is learned, but after forward speed —
at 300 iterations the response was still ~0, by 700 iterations
`track_ang_vel_z` had doubled (0.40 → 0.77/s) and the robot turned at
+0.25 rad/s for a +1 rad/s command at 1 m/s. Watch
`Episode_Reward/track_ang_vel_z` on the full run; if it plateaus below ~1.0/s,
raise its weight.

## Going past the 3.44 m/s rolling limit

Wheels cap rolling at 40 rad/s × 0.086 m = 3.44 m/s **relative to the axle**.
The body goes faster only if stance axles move backward relative to the body:
`v_body = v_rim − v_axle_rel`. On DHAV-Hy `dx_axle/dθ_thigh = −0.354 m/rad`, so a
stance thigh sweeping at 6 rad/s (a third of its no-load speed, 27 N·m still
available) adds 2.1 m/s → ~5.6 m/s; 9 rad/s → ~6.6 m/s. The gait is a skating
stroke: wheel down while the leg sweeps back, wheel up while it swings forward.

| Term | Role |
|---|---|
| `stance_sweep` (+1.5, full cycle) | per wheel, body frame: **in contact** pays `−v_axle_rel_x` (backward stroke +, forward drag −); **in the air** pays `+v_axle_rel_x` (forward swing +, backward −). Only "down going back, up going forward" scores; wiggling with the wheel down nets zero. Active when commanded > 3.2 m/s and moving > 2 m/s. The stance-only version (no swing credit) never started a stroke in 500 iterations: lifting a wheel earned nothing until a whole cycle existed. |
| `excess_speed` (+1.5) | unnormalized m/s above 3.0 m/s (up to the command): every extra m/s past the wheels is worth the same at any command. |
| `stride_air_time` (+0.5) | pays min(air time, 0.08 s)/0.08 per touchdown above 3.2 m/s, never negative (the earlier (air − target) form penalized the brief lifts that start a stroke). |
| `wheel_air_low_speed` (−0.5) | unchanged: no leg lifting below 3 m/s (stable rolling where rolling suffices). |
| `lin_vel_z`, `ang_vel_xy` | ×0.25 above 3.2 m/s — a stroke needs some bounce and pitch rate. |
| Dash lane | at-cap envs get `v_y = 0`, yaw ×0.3; lateral command shrinks with speed (`1 − 0.15·v_x`, ≥ 0.3). |
| Curriculum | 0.2 relative-error promotion holds the cap ≈ 4 m/s (just above what wheels can do) until the stroke is found; `XTERRA_SPEED_CAP_START` starts staged runs higher. |
| DC-motor limit | 3 % → 5 % of leg-joint samples (the stroke runs the thighs harder; still a hard constraint). |

Unchanged on purpose: tilt cost (> 40°), 60° fall termination, trunk-contact
termination, self-collision (zero tolerance), heading/yaw/lateral drift terms,
mirror loss.

### Drift control at speed (after the stroke appeared)

The stroke gait first drifted in the evaluator (vy +0.27 m/s, ω_z −0.10 rad/s
at 6 m/s after 400 iterations; then −0.05..−0.07 rad/s yaw at 1–2 m/s). Fixes:
non-saturating L1 terms on every drift axis (`yaw_rate_error` −1.0,
`lateral_vel_error` −0.5, `heading_drift` −2.0), and the wheel contact model of
the evaluator's MJCF in training (`condim 6`, torsional 0.02 / rolling 0.01,
randomized 0.005–0.04 / 0.002–0.02) — torsional friction resists yaw, and its
absence in training made straight-line behaviour depend on contact physics the
policy had never seen.

### Symmetric stroke, command-capped stroke, rolling stance

* `lr_symmetry` (−1.0): on straight commands (|v_y|, |ω_z| < 0.2) mirrored legs
  hold mirrored angles (hips opposite, thigh/calf equal). A left/right-symmetric
  body produces no net yaw torque or side force, so the stroke (which becomes a
  bound: front pair together, rear pair together) cannot drift; at low speed it
  keeps wheel loading even. Measured without it: a trot-like stroke drifted
  v_y −0.21 m/s, ω_z +0.1 rad/s at 4–7 m/s.
* `rolling_stance` (−0.5): below 3 m/s legs stay near the calibrated stance (a
  stroke-trained policy rolled crouched and unevenly loaded under 10 kg, 5× the
  wheel slip, +0.15 rad/s yaw).
* `stance_sweep` pays only while below the command (fades over the last 0.5 m/s):
  uncapped it overshot 4.0 → 4.7 m/s.
* (TRIED AND REVERTED — kept for the record) Transition band (rolling → stroke, 3–4 m/s): `rolling_stance` gate aligned to
  the stroke gate (3.2 m/s; a 3.0–3.2 band had no posture term), a 10 %
  "transition lane" of straight 2.5–4.5 m/s commands (uniform sampling under a
  6 m/s cap rarely trains it), and `yaw_rate_error` −2.0. Before: 4 m/s
  straight drifted 20.7 m sideways over 15 s in the evaluator while 7 m/s
  drifted 1.0 m over 82 m. Result: top speed 5.77 → 5.58, drift at 7 m/s worse,
  mid band unchanged — reverted; the committed config is the one that produced
  the stroke4 checkpoint. Mid-band (3–4 m/s) yaw drift ≈ 0.05 rad/s remains the
  known open issue.

### Local validation protocol (before any HPC run)

`scratchpad check.sh`-style battery on the organisers' evaluator for every
candidate: flat sweep 0–7 m/s (vx, vy, ω_z, falls), yaw test (in place and at
1–2 m/s), the same sweep with a 10 kg payload, and `sim2sim_mujoco_dhav1w.py
--analyze` 15 s runs at 3/4/7 m/s (+12 kg) for self-contact pairs and
world-frame drift.
