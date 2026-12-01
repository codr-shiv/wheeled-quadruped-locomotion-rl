# Curriculum: `constrained_test` vs `cg_implementation`

Sources read for this document:

| Branch | Commit | Files |
|---|---|---|
| `constrained_test` | `bc02cdb` | `DEPLOYABILITY_RESEARCH.md`, `config/dhav1w/deploy_env_cfg.py`, `mdp/deploy_terms.py` (`command_levels_tracking`, `widen_ranges`, `band_level_decision`), `mdp/commands.py` (`XTerraVelocityCommand`, `DeployRampVelocityCommand`), `mdp/curriculums.py`, mjlab `terrain_levels_vel` |
| `cg_implementation` | `5652d36` | `config/dhav1w/env_cfg.py` (`TWOFOLD`, `TERRAIN_CFG`), `mdp/twofold_curriculum.py`, `mdp/twofold_commands.py`, `mdp/curriculums.py` (`one_shot_curriculum`, `OneShotStageCfg`, `cap_ceiling`, `cg_band_calibration`), `terrains/kerb_terrain.py`, `docs/ONE_SHOT_V2_PLAN.md` |

"Curriculum" here means everything that changes **what the policy is asked to do** during training: the command
ranges, how commands are sampled and shaped, the terrain difficulty, the domain-randomisation strength, and (on
`cg_implementation`) the stage machine. Reward weights are mentioned only where the curriculum reads them.

Time units: 50 Hz control, so 1 step = 0.02 s. `cg_implementation` runs 24 steps per PPO iteration;
the `constrained_test` doc's "3 windows ≈ 125 iterations" implies the same scale (one episode ≈ 42 iterations).

---

## 0. The two philosophies in one paragraph each

**`constrained_test` (Deploy tasks).** Pass the organisers' *deployability gate* first, then add speed. The
curriculum is the legged_gym recipe, kept deliberately simple: a fleet-wide command range that widens by fixed
steps when the mean episode tracking reward exceeds 0.8 × its weight, plus mjlab's distance-based terrain
levels. Each research finding produced a **new task** (Deploy → Step → Obstacle → Speed → Speed2 → Speed3 →
Speed4 → ObstacleFast → Ride), each warm-started from the best checkpoint of the previous one, and each judged
**outside training** by the MuJoCo deployability audit plus the Terrain.py stress test. The training
curriculum only decides command ranges and terrain rows. Robustness (pushes, payload, friction) is constant
from iteration 0.

**`cg_implementation` (One-shot v2).** One launch from scratch to 20,000 iterations. A **stage machine**
(S1 stand → S2 roll → S3 trot → S4 speed → S5 polish) wraps a **two-fold curriculum**:
- Fold 1: per-axis gates with expand / hold / retreat.
- Fold 2: a command generator with ramps, a leash, and nine sampling lanes.
- Fold 3: a robustness level `rho` that scales payload COM offset, push force and friction range together.

The gates measure tracking on **settled steps against the target**, plus falls, slow-speed overspeed and
standing drift. Terrain uses a **tracking-based** promotion rule, capped per stage. A MuJoCo goal watcher
outside training writes a **cap ceiling** that training reads back.

---

## 1. `constrained_test` curriculum in detail

### 1.1 The command curriculum: `command_levels_tracking` (legged_gym form)

One fleet-wide box of ranges `(lin_vel_x, lin_vel_y, ang_vel_z)`. All envs sample uniformly inside it at every
resample (fixed `resampling_time_range = (10, 10)` s).

**When it decides.** Once per episode length (`common_step_counter − last_step ≥ max_episode_length`), on the
envs being reset at that step. It reads the reward manager's dt-scaled episode sums **before** they are zeroed.

**Base rule (Stage 1 Deploy):**

```
lin = mean(episode_sum[lin_term][env_ids]) / episode_length_s
ang = mean(episode_sum[ang_term][env_ids]) / episode_length_s
if lin > 0.8 * w_lin:  widen lin_vel_x and lin_vel_y by one step
if ang > 0.8 * w_ang:  widen ang_vel_z by one step
```

`widen_ranges` moves both edges outward by the step, clipped to the axis maximum:
`(lo, hi) → (max(lo − step, lo_max), min(hi + step, hi_max))`. There is **no demotion** in the base rule.

| Axis | Start (`CMD_START`) | Max (`CMD_MAX`) | Step (`CMD_STEP`) |
|---|---|---|---|
| vx | ±1.0 m/s | −1.5 … +3.44 m/s (wheel rolling limit: 40 rad/s × 0.086 m) | 0.5 m/s |
| vy | ±0.5 m/s | ±1.0 m/s | 0.25 m/s |
| yaw | ±1.0 rad/s | ±1.5 rad/s | 0.25 rad/s |

Promotion signals per task:

| Task | Linear signal | Lateral signal | Yaw signal |
|---|---|---|---|
| Deploy (Stage 1) | `track_lin_vel_xy_exp` (w 3.0, σ²=0.25), x and y together | (same term) | `track_ang_vel_z_exp` (w 1.5) |
| Step (Stage 2) onwards | `track_lin_vel_x_exp` (w 2.0) for x only | `track_lin_vel_y_exp` (w 2.0) widens vy on its own (`lat_term`) | `track_ang_vel_z_exp` (w 3.0) |

Stage 2 split the axes because in the combined xy kernel the vx error masked the vy error.

**Command lanes in Stage 1:** 15 % standing envs (`rel_standing_envs = 0.15`). At-cap, probe and low-speed lanes
are off. The pose command is pinned to nominal stance (0.44049 m, zero pitch and roll) for every env.

### 1.2 The terrain curriculum: mjlab `terrain_levels_vel`

Per env, at reset:
- **promote** one row if the distance from the tile origin is greater than half the tile size (4 m on 8 m
  tiles, 5 m on the 10 m tiles of ObstacleFast);
- **demote** one row if the distance is less than `0.5 × |cmd_xy| × episode_length_s` (and it was not promoted);
- nothing on the very first reset.

Every env starts at row 0 (`max_init_terrain_level = 0`).

| Task(s) | Grid | Sub-terrains (proportion), difficulty scaling |
|---|---|---|
| Deploy, Step | 8 × 8 m tiles, 10 rows × 2 cols, 25 m border | flat 0.5; random rough 0.5 (noise 0.5 → 10 cm) |
| Obstacle, Speed, Speed2–4 | 8 × 8 m, 10 rows × 3 cols, 25 m border | flat 0.2; rough 0.3; **sharp boxes 0.5** (40 boxes, 0.15–1.5 × 0.15–2.5 m, random yaw, height 2.5→12 cm, i.e. 2.4 cm at row 0 to 12 cm at row 9) |
| ObstacleFast (run A), Ride (run B) | **10 × 10 m, 10 rows × 6 cols, 10 m border** (100 × 60 m) | flat 0.1; rough 0.2; **four box columns 0.7 total** (60 boxes each, same sizes and heights); plus an `off_grid` time-out reset |

The terrain curriculum is decoupled from the command curriculum (`speed_from_terrain_level`, which tied the
forward cap to the mean terrain level, belongs to the organisers' Phase1 task and is **not** used in the Deploy
tasks).

**Known weakness (doc 11.13b).** At 5 m/s an episode covers about 100 m, so with 8 m tiles high-speed envs
spent 49 % of their time on the flat border and only 21 % on obstacle tiles. Run A's larger grid plus the
off-grid reset raised on-obstacle time to 71.6 % (border 1.3 %).

### 1.3 Domain randomisation: constant, not curriculum

Fixed from iteration 0 in every Deploy task:
- wheel friction 0.3–1.6, sampled once per episode for all wheels;
- payload −1 … +12 kg, base COM ±4.5 cm in x/y and −3 … +10 cm in z (≈ 10 kg at ±7 / +14 cm);
- lateral pushes of 50–300 N × 0.08–0.12 s, every 4–8 s, at all speeds.

The one change is in run A / run B (`WHEEL_MU_RANGE`): **per-wheel friction 0.15–1.6, re-sampled every
2.5–4 s**, matching Terrain.py (γ = 1). It removed all push-roll falls (6 → 0, p = 0.03).

### 1.4 Stage-by-stage evolution of the curriculum

Each stage is its own registered task, warm-started from the previous stage's best audited checkpoint.

#### Stage 1: `Deploy` (doc §5–6)
- Curriculum as in 1.1–1.2: vx to 3.44 m/s (wheels only), vy ±1.0, yaw ±1.5, rough terrain to 10 cm.
- **Commands are step changes** (mjlab default, no ramp): this trains the harder sudden-command case.
- Result: best `model_6000` (audit 279/307). It failed turning in place on μ ≥ 1.0, sideways leg targets
  were jerky, and the hips spread in turns.

#### Stage 2: `Deploy-Step` (doc §7)
- The command curriculum is now **per axis**: vy widens on its own tracking term.
- The rewards that shape stepping (gated `feet_air_time`, air-time variance) apply only inside the
  "trot lanes": |vx_cmd| < 1 m/s and (|vy_cmd| ≥ 0.2 or |wz_cmd| ≥ 0.3).
- Symmetry augmentation was added.

#### Obstacle stage: `Deploy-Obstacle` (doc §10)
- Terrain adds **sharp-edged boxes (50 % of tiles)** under the terrain curriculum. That is the obstacle
  curriculum: no obstacle-specific reward, only exposure graded by row (the legged_gym / wheeled-ANYmal
  method).
- Wheel contact stiffness set to the evaluation MJCF value (`solimp` width 0.001 instead of 0.023).
- Commands unchanged.

#### Speed stage: `Deploy-Speed` (doc §11, §11.2)
- `maxima.lin_vel_x` raised to **5.5 m/s**.
- **Fine steps above the wheel limit:** `fine_steps = {lin_vel_x: (3.44, 0.25)}`. Below 3.44 the step is
  0.5; at or above it the upper edge grows 0.25 at a time (the lower edge still uses 0.5).
- **At-cap lane:** `rel_atcap_envs = 0.2`, `atcap_band_frac = 0.1`. 20 % of non-standing envs get
  vx ∈ [0.9·cap, cap] at each resample, so the top of the range is actually practised. Uniform sampling
  from −1.5 to cap puts only about 7 % of samples near the cap.
- **Command ramp** (`DeployRampVelocityCommand`, §11.6, after Hound):
  - after each resample, vx and vy ramp linearly to the new value over **1 s**, from 0 at episode start,
    otherwise from the previous command;
  - **20 % of envs keep instant steps** (`rel_step_envs = 0.2`);
  - yaw, heading control and standing envs are not ramped.
- **Promotion on unscaled tracking** (§11.3 fix):
  - the forward reward is now speed-scaled, up to ×2 at 5.5 m/s;
  - comparing the scaled sum with 0.8 × weight let the cap reach 5.5 by iteration 1000 while true
    tracking was 55–60 %;
  - the curriculum now reads the unscaled kernel (`lin_unscaled_attr = "_xt_trk_x_unscaled"`).
- **Top-band promotion above 3.44 m/s** (§11.4 fix):
  - Above `x_band_from = 3.44`, vx no longer promotes on the fleet-average reward; easy sub-3.44 commands
    made that average pass while top speeds were untracked.
  - It promotes on the **top-band relative error** instead: Σ|err| / Σ|cmd| over steps whose |cmd_x| exceeds
    `min(max(0.75·cap, 0.5), 0.9·cap)`.
  - Promote if the error is < 0.20 (Lee et al. success criterion) with ≥ 500 band steps.
  - Probe envs never count in the band.

#### Speed2: `Deploy-Speed2`, v6 (doc §11.7)
- **Fix C, pooled band statistics** (`pool_band = True`):
  - The top-band check used to read only the handful of envs resetting on the check step. Every promotion
    (3.75 → 5.5) came from a lucky 0.005–0.18 reading while the fleet value was about 0.9.
  - The band counts are now **accumulated over every reset since the last check** and cleared after each
    check.
- **Fix B, lateral-acceleration command envelope:**
  - Rule: `|wz| ≤ 2.943 / |vx|` (0.3 g, the friction floor, ≈ 0.6 × the static rollover limit with the
    10 kg payload).
  - It is applied to the training command after the ramp and heading control, in every env, so physically
    impossible turn-at-speed samples are never shown.
  - It binds only above |vx| = 1.96 m/s. Resulting yaw limits: 0.85 / 0.65 / 0.53 rad/s at 3.44 / 4.5 /
    5.5 m/s.
- Fix A is a reward, not part of the curriculum: capped linear forward progress.

#### Speed3: `Deploy-Speed3`, v7 (doc §11.11)
- `maxima.lin_vel_x` = **6.0 m/s**.
- **Turn-in-place rehearsal lane:**
  - `rel_turn_envs = 0.1`: 10 % of free envs (not standing, heading, at-cap, probe or world-frame) get
    vx = vy = 0 and |wz| ~ U[0.5, yaw cap], either sign.
  - It was meant to stop v6 forgetting high-friction spot turns.
  - Measured: it did not prevent the switch into the leg-assisted turn mode (§11.11b, §11.11g). The cause is
    the yaw reward against posture at high μ, not sampling.
- **Measured flaw, the noise ratchet (§11.11e):**
  - Each pooled window holds about one episode of resets, so its error is noisy around 0.20–0.29.
  - Any window below 0.20 promotes, and nothing demotes, so the cap ratchets up to the maximum.
  - The cap reached 6.0 by iteration 2000 while the band error was 0.27–0.29. v7 5000 then learned to
    **give up at its own cap**: commanded 6.0 m/s, it drove 3.3 m/s.

#### Speed4: `Deploy-Speed4`, v8 (doc §11.12)
- **Hysteresis with demotion** (`band_level_decision`):
  - keep a list of valid windows at the current level (≥ 500 band steps each);
  - judge the **mean of the last `k = 3` windows** (≈ 125 iterations);
  - promote one fine step (0.25) when the mean is < 0.20; **demote one fine step when it is > 0.30**;
    hold between 0.20 and 0.30;
  - never demote below **5.0 m/s** (`x_band_floor`, the team's top-speed floor);
  - the window list restarts after every level change, and windows are saved in the checkpoint
    (`xt_curriculum`).
- The exported command clamp defaults to the checkpoint's own curriculum cap.
- Tested on unit tests and a 330-iteration smoke run. The research log shows no full training run with it:
  the next runs (A, B) fixed the cap instead.

#### Run A: `Deploy-ObstacleFast` (doc §11.13, §11.15a)
- **No speed curriculum:**
  - forward command fixed at −1.5 … 5.5 m/s from the start (5.5 = the deployed clamp);
  - `command_levels.maxima` = the same fixed box, so it cannot ratchet;
  - vy and yaw maxima as before.
- Terrain grid, friction re-sampling and off-grid reset as described in 1.2–1.3.
- Turn lane, lateral-acceleration envelope and progress reward inherited from Speed3.
- Warm start from v7 5000; 2,501 iterations. Selected iteration 500: 10/144 falls (v7 5000: 18/144).

#### Run B: `Deploy-Ride` (doc §11.14–11.15b)
- Curriculum identical to run A. The change is a reward: the attitude-rate penalty, gated by an edge strike
  and calibrated to about 12 % of forward reward.
- Selected iteration 500 (**submitted best**): 9/144 falls. The governor trips on 19 % of impacts (A: 52 %),
  and median course speed is 3.85 m/s.

### 1.5 Deployment-side "curriculum" (export, not training)
- **Command clamp** to the trained range (Stage 3 onward) and the lateral-acceleration envelope in the export.
- **IMU slow-down governor** (`--slowdown 3.0,1.0,1.5,1.5`):
  - if the newest |roll rate| or |pitch rate| exceeds 1.5 rad/s, cap vx at 3.0 m/s;
  - hold for 1 s, then release at 1.5 m/s²;
  - each history frame carries the command applied at that time.

  At 5 m/s commands it cut falls about 3× (5/40 vs 10/20); no benefit at 4 m/s.

### 1.6 Selection and gating (outside training)
- Checkpoints are chosen by the **deployability audit** (22 MuJoCo scenarios, ~300 checks) plus the
  **Terrain.py stress test** (in-range schedules, `in_fast`, `in_fast_long`, `in_fast_yaw`, `in_random`;
  4 seeds per gate, 12 for the run-off, 36 for the decision), plus a **speed sweep** that flags give-up
  (more command, less speed).
- Gates every 2000 iterations (500 from v8). Stop rule: two gates without improvement → stop, diagnose,
  restart from the best stable checkpoint.

### 1.7 Summary table: `constrained_test`

| Element | Value / rule |
|---|---|
| Scope | one fleet-wide command box, per-task fixed DR, per-env terrain rows |
| Command decision cadence | once per episode length (~1 episode) |
| Promotion signal ≤ 3.44 m/s | episode tracking reward > 0.8 × weight (per axis from Stage 2) |
| Promotion signal > 3.44 m/s | pooled top-band relative error < 0.20 (≥ 500 steps); Speed4: 3-window mean, demote > 0.30, floor 5.0 |
| Steps | vx 0.5 (0.25 above 3.44), vy 0.25, yaw 0.25 |
| Forward max | 3.44 (Deploy–Obstacle) → 5.5 (Speed, Speed2) → 6.0 (Speed3/4) → fixed 5.5 (A, B) |
| Lanes | standing 15 %; at-cap 20 % (band 10 %) from Speed; turn-in-place 10 % from Speed3 |
| Command shaping | step commands (Stage 1–Obstacle); 1 s ramp with 20 % steps from Speed; lat-acc envelope 0.3 g from Speed2 |
| Terrain | mjlab distance rule; rough to 10 cm, then boxes 2.4 → 12 cm; big obstacle grid in A/B |
| DR | constant; per-wheel friction re-sampled every 2.5–4 s only in A/B |
| Stages | separate tasks, warm starts, gate-driven by external audit + stress |

---

## 2. `cg_implementation` curriculum in detail

The curriculum dictionary in `env_cfg.py` runs four terms in this order at every reset:

1. `one_shot` → `one_shot_curriculum`: the stage machine, which calls `twofold_command_curriculum`.
2. `terrain_levels` → `terrain_levels_tracking` (`max_row_until_unlock = 5`, `max_row = 10`).
3. `monitor` → `one_shot_monitor` (logging only).
4. `cg_band` → `cg_band_calibration`: CG-height limit curves, re-measured every 250 iterations.

All state lives in `env._xt_speed_twofold` and `env._xt_speed_stage`; the runner saves every `_xt_speed*`
attribute in the checkpoint, so `--resume` restores caps, `rho`, streaks and the stage.

### 2.1 Fold 1: per-axis gate decisions (`twofold_command_curriculum` + `decide_axis`)

**Cadence.** Every `decision_interval_steps = 350` control steps (7 s = one command segment ≈ 14.6 iterations).
Between decisions, the gate sums are collected from every **finished episode**. Two masks apply:

| Mask | Rule | Used for |
|---|---|---|
| Fall-rate mask | terrain row ≤ `gate_max_terrain_row = 10`, and terrain not in `("drop", "obstacles", "kerbs")` | fall rate |
| Tracking mask | the fall-rate mask, narrowed to `gate_track_terrains = ("flat",)` | every tracking error |

So **all speed and turn gates are judged on flat tiles only**; falls are judged on flat, rough and slopes.

**`decide_axis` rule**, for one axis with mean error `e`, mean target `t` and sample count `n`:

```
if n < min_cnt:                        wait (or retreat if force_retreat)
if force_retreat or e > max(down_rel·t, down_abs):   cap -= step (never below start), streak = 0   "retreat"
if extra_ok and e <= max(up_rel·t, up_abs):
    streak += 1; if streak >= passes_to_expand (2): cap += step (never above limit)  "expand"
    else "pass"
else: streak = 0                                                                        "hold"
```

Two consecutive passing decisions are needed to expand. Retreat is immediate.

| Axis | Start | Limit | Step | Min samples | Pass bar | Retreat bar | Extra conditions |
|---|---|---|---|---|---|---|---|
| vx (`cap_x`) | 1.0 | `x_limit` = 10.0 (cut by the stage and the MuJoCo ceiling, 2.4) | 0.2 | 2000 top-band steps | e ≤ max(0.20·t, 0.15) | e > max(0.35·t, 0.30), **or** fall fraction > 0.30 (≥ 50 episodes) | falls ≤ 0.15 (0.08 once cap ≥ 3.4); slow band err ≤ 0.25 m/s; standing speed ≤ 0.25 m/s; robust-first lock (2.3) |
| vy (`cap_y`) | 0.3 | 2.0 | 0.1 | 500 | e ≤ max(0.30·t, 0.10) | none | none |
| yaw (`cap_yaw`) | 0.3 | 2.0 | 0.1 | 500 | e ≤ max(0.25·t, 0.15) | e > max(0.45·t, 0.30), **or** small turns e > max(0.30·t, 0.10) | expand only if small turns e ≤ max(0.20·t, 0.08) |
| yaw, **current config** | — | — | — | — | — | — | **`yaw_cap_fixed = True` forces `cap_yaw = 2.0` after every decision** (user, 2026-11-26) |

Reverse speed: `lin_vel_x = (−min(cap_x, 2.0), cap_x)`, so reverse grows with the forward cap up to 2 m/s.

**What the gate statistics measure** (accumulated per step by `TwoFoldVelocityCommand._update_metrics`; only
**settled** steps, i.e. after `|Δvx| / 1.5 m/s² + 1.5 s` since the resample, and never probe envs):

| Key | Selection | Error measured |
|---|---|---|
| `hi_*` (forward top band) | moving, **target** vx > min(max(0.75·cap_x, 0.5), 0.9·cap_x) | \|target_x − v_x\|; judged against the target, so an unreachable target fails |
| `lo_*` (slow band) | \|target_xy\| ∈ [0.15, 0.5] m/s | \|target_xy − v_xy\| (overspeed watch) |
| `st_*` (standing) | standing env, command ramped to zero | \|v_xy\| (drift) |
| `y_*` (lateral top band) | \|cmd_y\| > min(max(0.75·cap_y, 0.2), 0.9·cap_y), cmd at its target | \|cmd_y − EMA₀.₅ₛ(v_y)\| |
| `yaw_*` (yaw top band) | yaw delay over, cmd at its capped target, \|cmd_z\| > min(max(0.75·cap_yaw, 0.3), 0.9·cap_yaw) | \|cmd_z − EMA₀.₅ₛ(ω_z)\| |
| `ylo_*` (small turns) | \|cmd_z\| ∈ [0.15, 0.6], \|cmd_x\| ≤ 2 m/s | same EMA error |
| `fyaw_*` (turns at speed) | v_x > 3.5, \|cmd_z\| ≥ 0.15 | same; chart only, never gates |

The 0.5 s EMA on v_y and ω_z was added because the stepping gait wobbles both by about ±0.15. Without it, the
cap_y and cap_yaw gates never passed.

### 2.2 Fold 2: the command generator (`TwoFoldVelocityCommand`)

Each resample (every **7 s**, two segments per **14 s** episode) draws a **target**. The command the policy sees
then moves toward the target.

**Sampling order and lanes.** The parent xTerra lanes run first; each later lane overrides some envs. Lane
fractions are therefore nominal: later lanes take only from envs not already claimed.

| # | Lane | Share | When | Target | Leashed | Certifies (counts in gates) |
|---|---|---|---|---|---|---|
| 1 | standing | 40 % in S1, then 15 % | every resample | 0 | – | standing gate only |
| 2 | at-cap (xTerra) | 35 %, band 10 % | every resample | vx ∈ [0.9·cap_x, cap_x], y and yaw as sampled | 75 % chance | yes |
| 3 | low-speed (xTerra) | 15 % | every resample | \|v_xy\| rescaled to the low-speed range | 75 % | yes |
| 4 | probe (xTerra) | 5 % | every resample | one axis above its cap (≤ min(1.2·cap, cap + 0.5)) | 75 % | **no** |
| 5 | **dash** | 20 % of episode starts | episode start | straight vx ∈ [0.7, 1.0]·cap_x, **instant step**, y = yaw = 0 | **no** | yes |
| 6 | **full-stick** | 10 % of starts, **from S2** | episode start | straight vx = min(x_limit, cap_x + 3.0), instant step | no | **no** (marked probe) |
| 7 | **skate** | 10 %, **from S3** | every resample | straight vx ∈ [cap_x + 0.25, cap_x + 1.0] (clipped to the limit) | **yes** | no |
| 8 | **turn** | 20 % | every resample | half lateral (vx 0–0.5, vy ±(0.1–1.0)·cap_y), half yaw (vx 0–2, wz ±(0.1–1.0)·cap_yaw) | 75 % | yes |
| 9 | **speed-turn** (fix B, 2026-11-26) | 15 %, when cap_x > 1 | every resample | vx ∈ [min(3, cap_x), cap_x], wz ±0.3–0.8 rad/s | **yes** | no |
| 10 | fast-turn | 40 % of dash and skate envs | with them | adds wz ±(0.3–1.0)·cap_yaw | as the parent lane | as the parent lane |
| 11 | kerb clamp | every env on a `kerbs` tile | every resample | forward target clamped to ≤ **2.5 m/s** (`kerb_vx_max`) | – | – |

Heading-controlled envs and world-frame envs are disabled: the radio commands a yaw rate. Every episode starts
from rest (`init_velocity_prob = 0`).

**Shaping, applied every step:**
- **Ramp.** vx moves toward the target at `accel_x` ∈ U[1, 4] m/s² (drawn per segment); vy at 2 m/s²; yaw at
  `accel_yaw` ∈ U[1, 4] rad/s². The command continues from its previous value, or starts at 0 on a new episode.
  Dash and full-stick envs are set to the target instantly.
- **Leash** (75 % of segments, plus every skate and speed-turn env): while accelerating away from zero, the
  forward command may lead the actual speed by at most **1.0 m/s**. Braking is a plain ramp, and the leash
  never flips the sign.
- **Delayed yaw.** In 50 % of segments with a yaw target, the yaw starts 1–3 s late, so turns begin once
  forward speed is established.
- **Speed-dependent yaw cap:** `|wz| ≤ clip(3.0 / |vx|, 0.3, cap_yaw)`. That is 3 m/s² of lateral
  acceleration (the quasi-static rollover limit with the +14 cm payload ≈ 3.5 m/s², with margin): 1.0 rad/s at
  3 m/s and 0.6 rad/s at 5 m/s.
- **Lateral fade with speed:** `|vy| ≤ cap_y × clip(1 − (|vx| − 1.5)/2.0, 0.2, 1)`. Full lateral below
  1.5 m/s, down to 20 % at 3.5 m/s and above.
- **Pose pin:** the base-pose (crouch) command is zeroed whenever |cmd_x| or |target_x| exceeds 2.5 m/s.
  Otherwise height is drawn in −15 … +5 cm every 10 s.

### 2.3 Fold 3: robustness level `rho`

`rho` ∈ [0, 1] linearly interpolates three DR ranges (`_apply`, every reset):

| Quantity | rho = 0 | rho = 1 | At the current hold rho = 0.85 |
|---|---|---|---|
| Payload COM x/y | ±2.5 cm | ±10 cm | ±8.9 cm |
| Payload COM z max | +10 cm | +18 cm | +16.8 cm |
| Push force | 50–120 N | 150–300 N | 135–273 N |
| Wheel friction | 0.3–1.2 | 0.15–1.25 | 0.17–1.24 |

Fixed regardless of `rho`:
- payload 0–12 kg, 30 % unloaded, re-drawn for the whole fleet every 4–6 s;
- 20 % of friction draws are "high grip" 1.0–1.5, and 50 % are per-wheel;
- omnidirectional pushes on any body every 2.5–6 s (40 % on the base, 20 % long 0.3–1.0 s pushes at 0.35×).

**How `rho` moves** (on decisions with ≥ 2000 top-band steps):
- **Down** by 0.025 if the fall fraction is > 0.25 (≥ 50 episodes).
- **Up** by 0.025 if healthy, meaning all of these hold:
  - the forward gate passed or held within its pass bar;
  - the fall fraction is ≤ 0.12;
  - the slow band and standing are within their limits.
- Ceiling: `rho_max = 0.85` (user hold since 2026-11-25, "until CG and falls recover").

**Robust-first lock** (`rho_first = True`):
- `cap_x` may not pass **2.0 m/s** until speed unlocks: `rho ≥ 0.8`, or the lock has held for
  `lock_max_decisions = 60` decisions (≈ 875 iterations), whichever comes first.
- The unlock latches.
- While speed is locked, terrain may not climb above row 5 (`max_row_until_unlock = 5`).

### 2.4 The stage machine: `one_shot_curriculum` (S1–S5)

It runs before the two-fold decision and constrains it. Decisions happen at the same 350-step cadence.

| Stage | What it constrains | Exit condition (or timeout) |
|---|---|---|
| **S1 stand** | `x_limit = 1.0`; `rho ≤ 0.5`; terrain ≤ row 2; standing 40 %; no full-stick, no skate | 2 consecutive decisions with standing falls ≤ 5 %, all falls ≤ 5 %, standing thigh+calf error ≤ 0.05 rad, `rho` at 0.5, P2 predictor blend started — **or 1,500 iterations** |
| **S2 roll** | terrain ≤ row 5; standing 15 %; full-stick lane on | `cap_x ≥ 3.2` and `rho ≥ 0.8` and the deployability gate and yaw error ≤ 70 % of the command — **or 3,000 iterations** |
| **S3 trot** | terrain ≤ row 10; skate lane on | `cap_x ≥ 3.6` and diagonal share ≥ 0.8 (of two-wheels-in-air steps at > 3 m/s) and the deployability gate and kerb success ≥ 80 % — **or 3,000 iterations** |
| **S4 speed** | as S3 | `cap_x` unchanged for 80 decisions (plateau, ≈ 1,170 iterations) |
| **S5 polish** | as S3 | final stage |

**Deployability gate** (needed to leave S2 and S3), from fleet snapshots of moving envs:
- ≤ 5 % with the CG more than 5 cm below stance;
- ≤ 1 % with a self-gap below 2 cm;
- ≥ 90 % with the CG at least 15 cm behind the front contact line;
- ≥ 95 % with the CG within 8 cm of the trunk centre.

**MuJoCo cap ceiling** (from S2 on):
- The goal watcher writes `cap_ceiling.txt` from the best recent MuJoCo flat top speed plus a margin.
- Training sets `x_limit = min(x_limit, max(ceiling, current cap_x))`. The ceiling **blocks growth but never
  pulls an existing cap down**.

### 2.5 Terrain curriculum: `terrain_levels_tracking`

Per env, at reset:
- `expected` = the integrated **commanded** world displacement (`expected_net_dx/dy`, using the actual yaw);
- `rel` = max(‖moved − expected‖ − 0.71 m, 0) / ‖expected‖;
- judged only if ‖expected‖ ≥ 2 m;
- **promote** if judged, not fallen, and `rel < 0.2`;
- **demote** on a fall or if `rel > 0.5`;
- row caps:
  - the stage row (S1: 2, S2: 5, S3+: 10);
  - row 5 while speed is locked;
  - hard ceiling **row 10**, because above it the policy traded flat top speed for rough-terrain caution.

The reason for this rule: mjlab's distance rule (> 12 m on 24 m tiles) almost never promoted, because two 7 s
segments in random directions don't add up to 12 m.

Grid: **24 × 24 m tiles, 20 rows × 10 columns, 150 m border** (10 m/s × 14 s). No stairs anywhere.

| Sub-terrain | Share | Difficulty range (row 0 → 19; rows are capped at 10, i.e. difficulty ≈ 0.53) |
|---|---|---|
| flat | 0.20 | — (the only tiles the tracking gates read) |
| random rough | 0.15 | noise 0.5 → 10 cm |
| pyramid slope | 0.075 | 0 → 20° |
| inverted pyramid slope | 0.075 | 0 → 20° |
| discrete obstacles | 0.15 | 4 → 14 cm, 150 obstacles 0.4–1.2 m wide |
| **kerb rings** | 0.25 | concentric square kerbs around the spawn, 30 cm wide, every 2.5 m, height **7 → 13 cm** (10 cm at difficulty 0.5); forward commands on them clamped to 2.5 m/s |
| drop platforms | 0.10 | 5 → 10 cm step-downs |

Kerb success (episodes on kerb tiles without a fall) is a stage-exit condition for S3. Kerbs, obstacles and
drops are excluded from every gate statistic.

### 2.6 CG band recalibration (`cg_band_calibration`)

Every 250 iterations:
1. The CG-height limit curves (`h_lo`, `h_safe`, `h_limit` per speed bin) are re-estimated from the training
   fleet's own data, as P(fall within 1 s | speed, CG height).
2. They are written to `$XTERRA_CG_BAND`, and the CG actor's Layer C reads them.

Safe-update rules: 50/50 blend, ≤ 1.5 cm per update (`h_lo` ≤ 1 cm, and it can only rise), minimum data per bin.
This is a curriculum on the **safety envelope**, not on the task.

### 2.7 Summary table: `cg_implementation`

| Element | Value / rule |
|---|---|
| Scope | one launch, five gated stages, two-fold command curriculum, robustness level, terrain, CG band |
| Command decision cadence | every 350 steps (7 s, ≈ 15 iterations), 2 passes to expand, immediate retreat |
| Forward gate | settled top-band error vs **target** ≤ max(0.20·t, 0.15) on flat tiles, plus falls, slow band and standing guards |
| Demotion | yes, on every axis with a retreat rule (vx error or falls; yaw large/small turns) |
| Steps | vx 0.2, vy 0.1, yaw 0.1 (yaw now fixed at 2.0) |
| Forward max | 1.0 in S1, then up to 10.0, limited by the MuJoCo ceiling |
| Lanes | standing, at-cap, low-speed, probe, dash, full-stick, skate, turn, speed-turn, fast-turn; kerb clamp |
| Command shaping | per-segment ramp 1–4 m/s², leash 1 m/s, delayed yaw, yaw ≤ 3/\|vx\|, vy fades with speed, pose pin |
| Terrain | tracking-based promote/demote, 7 types incl. kerb rings, stage-capped rows, ceiling row 10 |
| DR | `rho` 0 → 0.85 scales COM shift, push force, friction; payload, pushes everywhere from iteration 0 |
| Gating | inside training (stage machine, deployability gate) plus the outside MuJoCo goal watcher (ceiling, best model) |

---

## 3. Side-by-side comparison

| Topic | `constrained_test` | `cg_implementation` | Consequence |
|---|---|---|---|
| Structure | a sequence of tasks, warm-started | one run, stage machine | constrained_test can change anything between stages; cg must get the schedule right in advance |
| Promotion statistic (normal speeds) | mean episode tracking **reward** > 0.8 × weight | mean settled tracking **error** vs target, per axis | a reward-based gate depends on kernel width and weights; an error-based gate does not. **Retuning reward weights shifts the constrained_test curriculum, not the cg one** |
| Top-speed statistic | pooled top-band relative error, 3-window mean (Speed4) | top-band error per 7 s decision, 2 passes | both moved to band errors after finding that fleet averages promote too early |
| Demotion | none until Speed4 (band only, floor 5.0); terrain rows demote | every axis retreats; `rho` retreats; terrain demotes on falls | without demotion the cap ratchets on noise (v7 → 6.0 and give-up) |
| Decision frequency | ~1 per episode (~40 iterations) | every 7 s (~15 iterations) | cg reacts faster but each decision has fewer samples (needs 2000 band steps) |
| Fall gating of speed | none in training (external stress test) | fall fraction ≤ 8–15 % to expand; > 30 % forces retreat | cg cannot buy speed with falls; constrained_test relied on gate checkpoints |
| Speed above the wheel limit | 0.25 steps; at-cap 20 %; ramp; later fixed range 5.5 | 0.2 steps; at-cap 35 %; skate, full-stick, dash lanes beyond the cap; MuJoCo ceiling | cg always shows commands above the cap (probe, full-stick, skate) without certifying them |
| Command shaping | 1 s ramp (80 %) / step (20 %); lat-acc 0.3 g | per-segment accel 1–4 m/s², leash 1 m/s, dash steps, delayed yaw, lat-acc 3 m/s² (≈ 0.31 g), vy fade | cg trains more acceleration profiles; the leash keeps targets reachable |
| Yaw curriculum | widened on reward (±1.0 → ±1.5); turn-in-place lane 10 % | gated with small-turn retreat; **now fixed at ±2.0**; turn lane 20 %; speed-turn lane 15 % | both found the yaw cap or skill collapsing; cg removed the yaw curriculum, constrained_test kept it narrow |
| Lateral | ±0.5 → ±1.0, stepping rewarded only in trot lanes | 0.3 → 2.0, fades with speed | cg asks for far more lateral speed |
| Robustness DR | full strength from iteration 0 | grows with `rho`, held at 0.85, robust-first lock before 2 m/s | constrained_test starts from warm starts that already have robustness; cg learns from scratch, so it ramps |
| Terrain promotion | mjlab distance rule (half a tile) | displacement vs commanded displacement | cg's rule works with turns and short segments; mjlab's under-promotes with random directions |
| Obstacles | boxes 2.4 → 12 cm graded by row; huge box grid for high-speed exposure | discrete obstacles 4 → 14 cm, kerb rings 7 → 13 cm, drops; rows capped at 10; kerb speed clamped to 2.5 | constrained_test trained obstacles **at speed** (run A: 72 % of fast time on boxes); cg never shows kerbs above 2.5 m/s (the stall you saw in MuJoCo) |
| Friction | 0.3–1.6 per episode; per-wheel 0.15–1.6 every 2.5–4 s in A/B | 0.3–1.2 → 0.15–1.25 per reset, 50 % per-wheel, 20 % high grip | constrained_test's mid-episode change removed push-roll falls; cg samples per reset only |
| Evaluation in the loop | none; external audit + stress decide everything | MuJoCo ceiling feeds back into `x_limit` | cg's training is partly steered by MuJoCo; constrained_test's is not |

---

## 4. Lessons both branches learned (and where they agree)

1. **Fleet averages promote too early.**
   - constrained_test §11.4: mean reward passed while top speeds were untracked.
   - cg: gates moved to top-band errors, judged against the target on settled steps.
   - Both now judge the cap on samples near the cap.
2. **No demotion means noise ratchets the cap.**
   - constrained_test v7 hit 6.0 at a 0.27–0.29 band error and learned to give up at the cap.
   - cg has retreat on every axis from the start.
3. **Speed-scaled rewards must not feed the gate.** constrained_test §11.3 fixed this with unscaled tracking.
   cg's gates never read rewards.
4. **Turning collapses or switches mode under speed curricula.**
   - constrained_test: turn-in-place flips between skid-steer and the leg-assisted mode, and the rehearsal
     lane did not fix it.
   - cg: the cap ran 0.3 → 2.0 and spot turns dropped. The small-turn retreat then pinned it at 0.3, so it was
     finally fixed at 2.0 with a speed-turn lane.
5. **Obstacles at speed need exposure at speed.**
   - constrained_test made the grid big enough that fast envs stay on boxes (run A).
   - cg clamps kerb tiles to 2.5 m/s, so it has no high-speed obstacle exposure. That is the open
     "stall on obstacles" item. The user's direction: let the policy adapt in training, no new reward.
6. **The physical turn envelope belongs in the command sampler.** constrained_test uses 0.3 g / |vx|; cg uses
   3.0 m/s² / |vx| with a 0.3 rad/s floor. Both ensure impossible turns are never asked.
7. **Every episode starting from rest.** Hound's ramp (constrained_test) and the dash / full-stick lanes (cg)
   both train the stick being pushed from a standstill.

## 5. What this means for tuning reward weights

- **On `constrained_test`, weights and the curriculum are coupled.** Promotion compares the episode reward with
  0.8 × its own weight. Changing a tracking weight doesn't move that bar, but changing **other** weights changes
  how well the policy tracks, and so how fast the ranges open. Below 3.44 m/s, changing the tracking kernel σ
  directly changes the bar.
- **On `cg_implementation`, the gates read tracking errors, not rewards**, so weight changes affect the
  curriculum only through behaviour. Two things should still be frozen for a fair weight search:
  - the caps: pin `cap_x`, `cap_y`, `cap_yaw` and `rho`;
  - the lane mix.

  Otherwise two weight sets end up being trained on different command distributions.
- Either way, rank weight sets with the MuJoCo goal checks (or constrained_test's audit and stress test), not
  with training reward.
