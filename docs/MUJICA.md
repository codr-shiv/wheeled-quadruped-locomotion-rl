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

## HPC (fixed 4 h slot)

```bash
bash scripts/hpc/setup_env.sh                    # once; CUDA_TAG=cu126 if the driver is older
sbatch scripts/hpc/train_mujica_4h.sbatch        # or: bash scripts/hpc/train_mujica_4h.sbatch
```

Training stops on wall clock (`XTERRA_WALLCLOCK_S`, default 3.75 h) and saves
the current policy, then the job exports `<run>/export/final.pt`, runs
`--check` and a flat speed/yaw sweep. Checkpoints also carry the *trained*
command envelope: `params/deploy.yaml` and the exported `deploy.yaml` get the
curriculum's reached `twist_command` (otherwise they would show the 1.5 m/s
starting range). Robots that outrun the terrain grid are truncated
(`out_of_terrain_bounds`, time-out), not penalized as failures.
