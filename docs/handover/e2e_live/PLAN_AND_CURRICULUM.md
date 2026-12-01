# Current plan and curriculum (2026-11-29 21:40, branch `scratch_run`)

Every number below is read from `configs/pipeline.yaml` (the only settings file), the stage builder
`xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py`, the robot constants
`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, or the orchestrator `train/run_pipeline.py`. Each stage's
fully resolved environment and PPO settings are saved by the trainer in `<run dir>/params/{env,agent}.yaml` and the
stage's environment variables in `logs/pipeline/<stage>/stage_env.json`. Reproducibility status and gaps:
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

**Reproduce the whole run:** `train/launch.sh` (systemd unit `xt-e2e` → `train/run_pipeline.py run`). `python
train/run_pipeline.py plan` prints every stage's resolved command and environment without running anything.

## 1. Fixed for the whole run (never changed by a stage)

| what | value | source |
|---|---|---|
| Policy | MLP 360 → 512 → 256 → 128 → 16, ELU; 6 × 60 history, term-major, oldest first; 50 Hz | `runners/policy.py` |
| Critic | privileged 414-d (adds base linear velocity, height scan, wheel air time / contact / forces); training only | `config/dhav1w/env_cfgs.py` |
| PPO | 4096 envs, 24 steps/env/iteration, lr 1e-3 adaptive (KL 0.01), 5 epochs, 8 minibatches, γ 0.99, λ 0.95, entropy 0.01, clip 0.2, symmetry data augmentation (left/right mirror) | `config/dhav1w/rl_cfg.py` |
| Seed | 42 (training), terrain generator 42 | `pipeline.yaml` `seed` |
| Leg motor | official XTerra curve τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²), knee 2τ(2ω), **flipped braking** in all four quadrants, from iteration 0 | constants `XT_*`, `actuator_curves.py` |
| Wheels | DC law, 14 N·m, 45 rad/s; rolling limit 3.44 m/s | constants |
| PD gains, efforts, armature, stance (0.44049 m), action scales, collision model | constants only; enforced by `tests/test_constants_consistency.py` | constants |
| Terrain | 10 × 6 grid of 10 m tiles: flat 10 %, rough 20 %, sharp boxes 70 % (2.5-12 cm × (0.2 + 0.8 × level)); terrain-level curriculum (mjlab `terrain_levels_vel`), carried across stages | `deploy_env_cfg.py` `_FAST_OBSTACLE_TERRAIN` |
| Payload box | uniform pseudo-inertia (α −0.07..0.49, COM ±4.5 cm xy, −3..+10 cm z), 20 % zero-payload robots | `deploy_env_cfg.py` `PAYLOAD_*` |
| Pushes | lateral impulse 50-300 N × 0.08-0.12 s, every 4-8 s, 70 % lateral (S0-S3; S4 replaces it) | `push_base` |
| Lateral-acceleration envelope | 2.943 m/s² (in training and in the export) | `deploy_env_cfg.py`, `export_deploy.py` |
| Rewards | best_s2's s2_v1 set (verified by a resolved-config diff), incl. the **CG bound** novelty: `cg_circle` −1 (r 7 cm), `cg_rate` −1, `cg_outside` −10 | `pipeline.yaml` `reward.cg`, `deploy_terms.cg_guard` |
| Terminations | 70° tilt, trunk contact, **self-collision** (leg body vs robot), off-grid (time-out), NaN guard (time-out) | `deploy_env_cfg.py` |
| Warm start | every stage from the previous stage's **selected** checkpoint; actor + critic; command / ADR curriculum and terrain levels carried (`XT_CARRY_CURRICULUM=1`); optimizer and iteration reset | `stage_env()` |

## 2. Stage curriculum

| stage | adds on top of the previous stage | cap / min iterations | exit | state |
|---|---|---|---|---|
| **S0 foundation** | from scratch; commands start vx ±1, vy ±0.5, yaw ±1 and widen (legged_gym rule: tracking > 0.8 × weight) to vx −1.5..3.44 (wheel limit), vy ±1, yaw ±1.5; per-wheel friction 0.3-1.6 re-sampled every 2.5-4 s; **no fall penalty** | 9000 / 6000 | vx and vy at target for 1000 iterations (`exit_axes`), never before 6000 | **done**: model_6000, 53/288 |
| **S1 speed** | **fall penalty −250 per fall** (70° tilt or trunk contact); vy ±1 and yaw ±1.5 held fixed; forward cap 3.44 → 5.5 in 0.25 m/s steps with hysteresis (promote: pooled top-band error < 0.20 over 3 windows; demote > 0.30; floor 3.44); friction 0.15-1.6 | **6000** / 5000 (cut from 8000 by the user) | cap at 5.5 for 1500 iterations (not reached: plateau 4.44) | **done**: model_500, 97/288, cap 4.19 |
| **S2 corner payload** | corner lane: 30 % of payload draws = 8-12 kg at a random ±7 / ±7 cm corner, 10-16 cm up; forward cap frozen at S1's (4.19); KL anchor β 0.1 to S1's selection | 3000 / 1500 | 2 gates without improvement after 1500 | **running** (gates: 500 → 45/72, 1000 → 40/72) |
| **S3 motor / sensor DR** | Akkaya ADR (relative scoring vs 10 % reference robots, t 0.80 / 0.95, p_b 0.5, m 240) over kp, kd ±25 %, effort 0.85-1.15, motor noise ≤ 0.08, link mass ±8 %, damping ±15 %, wheel spin / roll friction, observation noise ×1-1.5 | 3500 / 1500 | ADR complete for 500 iterations | pending |
| **S4 forces anywhere** | `omni_forces`, one disturbance per event (every 4-8 s): push 50 %, leg / wheel kick 25 %, sustained pull 25 %; ADR over push offset 0-1 (trunk point), vertical share 0-0.7, kick 0-100 N, pull 0-60 N; S3 DR frozen at reached ranges; **S4 guard** (turn yaw ≤ S3 + 0.03, cruise ≥ S3 − 5 %, falls not significantly worse; else the widest passing gate, else S3 with forces nominal) | 3000 / 1500 | ADR complete for 500 iterations | pending |
| **S5 latency** | total sensor → actuation latency ADR 20 → 40 ms (Δ 5 ms): observation delay on gyro / gravity / joint pos / vel (one 20 ms tick with prob 0.5 above 25 ms) + leg actuator lag 1-8 substeps, wheels 0-8, held per episode; 30 % of robots kept in the nominal band; DR + forces frozen | 5000 / 2000 | ADR complete for 1000 iterations | pending |
| **S6 speed polish** | wide forward-tracking kernel (std 2, weight 3); latency frozen; forward cap raised **+0.25 m/s per step from S1's cap: 4.44, 4.69, 4.94, 5.19, 5.44, 5.69, 5.94**, 500 iterations each; each step gated against the S5 winner (no smoothness / clearance audit check lost, falls not significantly worse (Wilson), no more falls at 40 ms); the first rejected step ends S6 | 3500 (7 × 500) | cap steps | pending |
| **final** | fresh Terrain.py seeds 300-395 and 400-495: S5 winner and accepted S6 step, each at its own cap and at the lower clamps 3.44 / 3.8 m/s (and the other candidate's cap); bar = best_s2 raw on the same seeds; ships the fastest variant with fall rate ≤ the bar (else the one with fewest falls, flagged); exports `final.pt`, `deploy.yaml`, `submission/`; evaluation (audit under both laws, speed probe 0 / 10 kg, latency 0/20/40/60 ms, starter eval) → `logs/eval/EVALUATION.md`, `MODEL_CARD.md` | — | — | pending (code loaded 21:40) |

Budget 33,000 iterations (sum of caps). Rough timeline at ~2.0 s/iteration plus gates and selections: S2 ends
~23:00-00:00, S3 ~02:00, S4 ~04:00, S5 ~07:00-08:00, S6 ~6-7 h, `final` ~1-2 h → `final.pt` 2026-11-30 afternoon /
evening.

## 3. Gates, selection, safety (every stage)

- **Gate every 500 iterations** on CPU (12 workers) while the GPU trains: export (clamp at the stage cap + lateral
  envelope), deployability audit (307 checks, training law), speed probe (4.0 / 5.0 / 5.5 m/s at 0 / 10 kg),
  headless **Terrain.py gamma 1** (10 kg corner payload, ~10 cm obstacles, 250 N shoves every 6 s, per-wheel
  friction shifts, motor / sensor DR) on 24 seeds × cruise55 / stop-go / steer4 = 72 runs, pinned to `6f3d298`.
  From S5 on also at 40 ms and 20 + 20 ms latency. A 0-run gate is invalid (retried 3×).
- **Selection at stage end:** the top 3 gated checkpoints (audit-clean preferred) on 96 seeds (200-295, 288 runs);
  checkpoints whose flat 0 kg speed at the top command is below the wheel limit are skipped from S1 on (`gates.min_top_speed_0kg`, added 21:40 after S2 model_1000 stopped stroking); fewest falls wins; frozen with its cap and ADR ranges to `logs/pipeline/<stage>/selected/`.
- **Hard failure** (median value loss > 5× stage median AND std +25 % AND real degradation, or reward < 50 % of
  peak) ends the stage at the last good checkpoint. **S0 pilot** at 1000 (ranges widening, episodes lengthening).
- **Resume** after any crash or stop from the last checkpoint (100-iteration saves), curriculum + terrain restored.

## 4. Changes proposed today, NOT yet in the plan (each needs the user's go)

| # | change | evidence | status | where it would go in |
|---|---|---|---|---|
| A | `corner_lane` 0.3 → 0.6 | Terrain.py ablation: no payload 0/16 falls vs 12/16 | **rejected 22:12**: branch 33/72 vs live S2 gate 1500 22/72 (bar ≤ ~11); stays 0.3 (`analysis/corner_lane_test/README.md`) | — (per-stage `corner_lane` map supported if ever needed) |
| B | self-collision: no separate reward fix; S6 acceptance adds the probe's wheel-wheel rate | 65 % of self-contacts are the stumble collapse (calf on its own hip, trunk 16 cm low, 26° tilt) = the fall mechanism; 14 % front-rear wheel at speed; 13 % thigh-trunk in turns; policies did not get worse, S1's env (yaw ±1.5, friction 0.15) did (SELFCOL_DIAGNOSIS.md) | diagnosed | collapse: via A + S3; wheel-wheel: `s6_accepts` |
| C | `final()` clamp variants | safety net, measured on fresh seeds | **in the run since 21:40** (restart after S2 model_1600, logged, provenance recorded) | final |

Once approved, each change is written into `configs/pipeline.yaml` (or code), logged as a `[decision]` line in
`logs/pipeline/pipeline.log` with the orchestrator stopped, and captured by the next stage's provenance. That keeps
`train/run_pipeline.py run` = the run that produced `final.pt`.


## Update 2026-11-30 02:31: S5 is now latency steps (P3)
S5 no longer widens latency by ADR. It runs `latency.steps`: ceilings **25, 30, 35, 40 ms**, 500 iterations each, robots
U(20 ms, ceiling) with ~30 % in the nominal 5-20 ms band (sensor tick + leg/wheel lag split unchanged,
`split_loop_latency`). Each step warm-starts from the last accepted step (the S4 winner first) and is kept only if, on
the same 288 broad-screen selection runs: 0 ms falls not significantly worse (Wilson), 0 ms obstacle cruise at most 3 %
slower, falls at 40 ms not higher (`s5_accepts`). The first rejected step ends S5; its winner is the last accepted step
and S6 trains with that latency range (`S5/carried_ranges.json` `loop_latency_ms`). Selection inside each step is P2's
(0 ms + 40 ms, candidates significantly worse than the reference at 40 ms dropped). Stage tags `S5_25` ... `S5_40`.
GPU smoke: ceiling 30 -> total 5-30 ms (47 % <= 20 ms), 40 -> 5-40 ms (38 % <= 20 ms).


## Chain from 2026-12-01 (supersedes the S5 / S6 sections above; user scope: up to the end of S4V)

`train/run_pipeline.py run` with `configs/pipeline.yaml` trains, gates, selects and freezes, in order:

| stage | warm start | iterations (min) | anchor | what it adds | acceptance |
|---|---|---|---|---|---|
| S0-S4 | (as before) | frozen | | foundation, speed, payload, motor/sensor ADR, forces | unchanged |
| S4S | S4 m1500 | 2000 (1000) | 0.1 to S4 | pyramid slopes, slope-gated posture relaxation, contact-point CG guard | done: m1000 |
| **S4T** | S4S m1000 | 2000 (1000), exit gates_flat_2 | 0.1 to S4S | tilted gravity per robot (30 % of robots on a sustained incline U(0, 25 deg), any direction), `stand_hold` 3 (T30 values) | slope battery 15/20/25 deg 0 falls / 0 self-contacts; 25 deg uphill no fall; broad 288 not worse than S4 (Wilson); audit drift < 0.05 with the lock |
| **S4V** | S4T winner | 1000 (500), exit gates_flat_2 | 0.3 to S4T | cap 6.5, ACS (+1 m/s), wide x kernel + 20 % at-cap lane (branch G), same-side clearance floor 4 cm; tilt slopes, stand_hold, CG guard carried | `s4v_accepts` vs S4T (SLOPE_PLAN.md 10.3): falls, slopes, cross gap, audit not worse; same-side gap >= 4 cm, 0 wheel contacts; flat top speed above S4T beyond noise |

- **Every pipeline export carries the zero-command wheel lock** (`export.wheel_lock`, `run_pipeline.export_flags`):
  the gates, the selection and any later final judge exactly the `final.pt` that would ship (SLOPE_ROOT_CAUSE.md 16).
- **Slope battery in gates / selection: 15 / 20 / 25 deg only** (`gates.slope_angles`, the user's <= 25 deg scope).
- S4V's values are fixed by 400-iteration screens first (SLOPE_PLAN.md 10.4, offline `branch_*` runs, per-run config
  copies), written to the config as a `[decision]` line; then the pipeline trains S4V itself.
- **Out of scope until the user decides:** latency stage, fine-tuning, std convergence (< 0.3), `final`
  (`final.enabled: false`). The run stops after S4V.

## Chain as run, 2026-12-01 (what `run_pipeline.py run` with today's `configs/pipeline.yaml` reproduces)
Every value below is in `configs/pipeline.yaml`; the screens that chose them are offline `branch_*` runs whose only
output is the value (each pick is a `[decision]` line in `logs/pipeline/pipeline.log`, with its rule in the pick script).

| stage | warm | iterations (min) / exit | anchor | settings chosen | chosen by |
|---|---|---|---|---|---|
| S4T | S4S m1000 | 2000 (1000) / gates_flat_2 | 0.1 to S4S | `slope_tilt`: tilt share 0.3, U(0, 25 deg); `stand_hold` 3; **`yaw_track` {std 0.25, weight 4.5}** (track_ang_vel_z_exp, S4T+) | T30 validation (12-01 02:30); yaw screen Y3 vs Y45 (`train/branches/pick_yaw_and_launch.py`, 08:32) |
| S4V | S4T winner | **2000** (500) / gates_flat_2 | 0.3 to S4T | `speed`: cap 6.5, ACS +1.0 m/s, **`same_side.enabled: false`** (variant G: today's 2 cm rule), `thigh_drive` 0 | S4V screens G / 4 / 4a / 4t (`train/branches/pick_s4v_and_launch.py`, 11:42); iterations 1000 -> 2000 by the user (12:13) |

- **Exports (gates, selection, final):** `export.wheel_lock` {cmd_eps 0.05, **w_eps 8.0**, brake_k 0}
  (SLOPE_ROOT_CAUSE.md 16, 18).
- **Gates:**
  - slope battery 15 / 20 / 25 deg (`gates.slope_angles`);
  - the last checkpoint is gated too (`gates.gate_last` [S4T, S4V]).
- **S4V acceptance vs S4T (`s4v_accepts`):**
  - falls (288) not significantly worse;
  - slope falls not higher;
  - same-side gap >= 4 cm;
  - **same-side wheel contacts (`ww_probe`, S4V env at cap 6.5) not above S4T's beyond Poisson noise** (`gates.s4v_ww`);
  - flat top speed > S4T + 0.1 m/s.
- **This live S4V run** was stopped cleanly after model_800 and resumed with the 2000 cap (run dirs `..._e2e_S4V` and
  `..._e2e_S4V_r1`); a fresh run trains the same 2000-iteration stage in one go (same procedure, not bit-identical).
- **Archived, not in the lineage:** `logs/pipeline/_superseded_20261201_0832_S4T_v1_no_yaw/` (the first S4T, yaw_track off).
- **After S4V the run stops.** Fine-tuning, std convergence (< 0.3) and `final` are the user's next decisions.
- **Open items:**
  - holding still at zero command on slopes (slides 0.1-0.5 m/s, SLOPE_ROOT_CAUSE.md 18);
  - turning while driving on slopes (25 deg across: 0, SLOPE_ROOT_CAUSE.md 19).
- **Update 12:37:**
  - S4V iterations 4000, run to plateau.
  - New rule `gates.speed_progress` {stages [S4V], cmd 6.0, min_gain 0.1}:
    - a gate that is faster at cmd 6.0 also counts as progress, as long as stability holds (falls not
      significantly worse, slope falls not higher);
    - S4V selection picks the fastest checkpoint at cmd 6.0 among those as stable as the most stable one.
  - The live run resumed from model_1300 (run dirs `_e2e_S4V`, `_r1`, `_r2`).
