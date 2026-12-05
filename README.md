# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped. It runs at 50 Hz: 360-d
input (6 x 60 history of joint states and IMU, the provided layout), 16-d output (12 leg position targets, 4 wheel
velocity targets). Everything is trained end to end from iteration 0 by one command (`train/run_all.py`).

**Wheels (xTerra, 2026-12-03):** the wheels' actual top speed is **33-35 rad/s**: the simulation uses 35 rad/s actual /
38.85 rad/s no-load (rolling limit 3.01 m/s) and trains on a per-robot band of 33-35 rad/s. Stages S0 -> SX (steps 0-13)
were trained before the change, on the earlier 40 rad/s wheels (3.44 m/s); `train/run_all.py` rebuilds exactly those
stages on those wheels (`XT_WHEEL_ERA=w40`) and every later step on the new ones.

**Status (2026-12-05):** the curriculum is S0 -> ... -> S75 -> **E75** -> **C75** (stage names: `logs/STAGE_NAMES.md`).
E75 (step 18, edge-case stage on S75_300, 400 it) is trained; model_399 is used (user). C75 (step 19, action-std
convergence of E75_399, 1200 it) has not been run. Off the path, kept, not deleted: the robustness
fine-tunes on S70 / S75 (code `discarded/finetune_after_hi75_20261205/`, logs `discarded_logs/`) and the earlier
action-std tests on S75 (`discarded_logs/actionreduction_on_hi75_20261205/`). **The `final.pt` / `deploy.yaml` /
`submission/` at the root are still the r01/m1 export of the discarded S70 fine-tune** (a copy is in
`discarded/finetune_after_hi75_20261205/submission_r01m1_hi7_finetune/`); `python train/run_all.py --export` exports C75
once it is selected.

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | the policy (TorchScript: zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.0, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor), loadable by `runners/` |
| `runners/` | `policy.py` (architecture MLP 360-512-256-128-16, ELU, loader), `run_policy.py` (50 Hz inference loop, observation builder from `deploy.yaml`) |
| `train/`, `configs/` | training: `train/run_all.py` (the whole curriculum), `train/run_pipeline.py` (stages S0-S4V), `train/branches/launch_speedlane.sh` (stages S5A .. E75), `train/branches/launch_conv2.sh` (C75), `scripts/mjlab/train.py` (PPO); environment, reward, curriculum and domain-randomisation code in `xterra_loco/`; every value in `configs/pipeline.yaml` and `configs/branches/speed6_*.yaml`; seeds in the configs / `run_all.py` |
| `logs/` | `pipeline/<S0..S4V>/` and `speed6/<08_S5A..19_C75>/`: every training run of the path (TensorBoard events, resolved params, console log, the checkpoint the next stage started from), gates and evaluations; `tensorboard/curriculum/`: **one continuous TensorBoard run from S0 iteration 0 to S75 (iteration 19 911)**; `eval/` (written by `run_all.py --export`): speed, CoT, push recovery, payload of `final.pt`; `_discarded/`: runs not on the path |
| `discarded/` | code taken off the path, kept for the record (`finetune_after_hi75_20261205/`: the robustness fine-tune suite, its PBT task code, tests, docs and its r01/m1 export) |
| `discarded_logs/` | logs of runs off the path (fine-tunes, action-std tests on S75, the TensorBoard run before the stage rename), kept |
| `report/` | technical report (`team8914_technical_report.pdf`; source in `report/`) |
| `presentation/` | novelty presentation (`team8914_novelty_presentation.pdf`) |
| `submission/` | `final.pt`, `deploy.yaml`, `agent.yaml`, `final_weights.pt`, `MODEL_CARD.md` (copies of the shipped policy) |
| `tests/` | `pytest tests/` (constants, motor law, environment, pipeline, export) |
| `third_party/xterra_ultimate_test/` | the team's Terrain.py stress test, vendored (commit 6f3d298) with one recorded patch: the 35 rad/s wheels (`PINNED_COMMIT`) |
| `delete.md` | code files found unused (not deleted) |

## Setup

```bash
conda create -n dhav python=3.12 && conda activate dhav
pip install -e . && pip install -r requirements.txt      # mjlab 1.5.3, rsl_rl, torch (CUDA)
OMP_NUM_THREADS=1 python -m pytest -q tests/              # CPU tests
```

## Training: one command (from iteration 0 to C75)

```bash
python train/run_all.py --dry          # the plan and which steps are already done
python train/run_all.py --from-zero    # move existing outputs aside, then train everything (~1.5 days, 1 GPU)
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --export       # + evaluate C75 and export it to final.pt / submission/
```

The curriculum (each step warm-starts from the previous step's selected checkpoint):

| # | stage | iterations | what it adds |
|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 000 | (40 rad/s wheels) foundation, speed to the 3.44 m/s rolling limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)); S4V selected model_3000 |
| 8 | S5A | 400 | (40 rad/s wheels, through 13) dash episodes + speed lane (cap 6.5) |
| 9 | S5P | 400 | payload-aware critic |
| 10 | S6 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | S7 | 400 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | S8 | 400 | sustained-torque / thigh-drive weights retuned |
| 13 | SX | 400 | stage 5 (tall boxes on all box columns), KL anchor 0.3 to S8 at every command |
| 14 | SW1 | 500 (model_300 used) | 35 rad/s wheels from here: per-robot wheel top speed 35 -> U(33, 35) rad/s over 300 it, half the robots through wheel damping, half through the motor's no-load speed; reward / command gates moved from 3.01 to 2.924 m/s; KL anchor 0.2 to SX |
| 15 | SW2 | 400 (model_300) | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, anchor 0.25 to SW1 |
| 16 | S70 | 300 (model_299) | the SW2 setup at cap 7.0 ([docs/speed6/REPRODUCE_SX_TO_S75.md](docs/speed6/REPRODUCE_SX_TO_S75.md)) |
| 17 | S75 | 500 (model_300) | the S70 setup at cap 7.5, KL anchor 0.25 to S70 ([docs/speed6/REPRODUCE_SX_TO_S75.md](docs/speed6/REPRODUCE_SX_TO_S75.md) stage 4) |
| 18 | E75 | 400 (model_399) | edge cases on S75_300: exact +20 ms sensor delay on half the robots, extra self-clearance pairs (left-right calves / wheel-calf, same-side wheel-hip), 3D pyramid slopes <= 25 deg, fast multi-directional box and slope lanes with random spawn yaw; cap 7.5, KL anchor 0.35 to S75 ([docs/speed6/REPRODUCE_SX_TO_C75.md](docs/speed6/REPRODUCE_SX_TO_C75.md) 4B) |
| 19 | C75 | 1200 (not run yet) | action-std convergence of E75's selected checkpoint: std -> 0.25 over 1000 it, held to 1200, KL anchor 0.3 at the current std, exploration noise moved into the environment, entropy 0 (same doc, stage 5) |

Stages 8-13: [docs/speed6/SPEED6_REBUILD.md](docs/speed6/SPEED6_REBUILD.md). TensorBoard of the whole path:
`tensorboard --logdir logs/tensorboard` (run `curriculum`; `Pipeline/stage` marks the stages; rebuilt by
`python train/branches/tb_sync_final.py`).

## Robot and motor model (all values in `dhav1w_constants.py`)

- Leg joints follow the **official XTerra leg curve** from iteration 0: tau(w) = min(38.71, 53.34 - 0.9759 w -
  0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped (Review Meet
  1); motor noise and effort scale randomised in S3. Wheels: DC law, 14 N.m, 38.85 rad/s no-load, 35 rad/s actual
  (3.01 m/s; organisers 2026-12-03); training samples 33-35 rad/s per robot; evaluation on 34 rad/s (`XT_EVAL_WHEEL_WMAX`).
- PD gains, efforts, armature, stance, action scales and the collision model (conaffinity 1, wheel condim 6,
  solimp width 0.001, as the evaluation MJCF) are never changed; `tests/test_constants_consistency.py` enforces it.

## Evaluation

```bash
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt      # loads, 360 -> 16
# every command below runs on 34 rad/s wheels with XT_EVAL_WHEEL_WMAX=34 (XT_EVAL_WHEEL_MODE=damping | vnl); unset = 35 rad/s
XT_EVAL_WHEEL_WMAX=34 XT_ACT_LAW=xterra2026 python train/eval/terrain_broad.py --models final.pt --scen cruise55 stopgo steer4 \
    --seeds 96 --seed0 200 --workers 8 --out broad.json                                     # 288 Terrain.py runs
XT_EVAL_WHEEL_WMAX=34 python scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --out audit/  # deployability audit
XT_EVAL_WHEEL_WMAX=34 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0                  # watch it (MuJoCo GUI)
```

Results of `final.pt`: `logs/eval/EVALUATION.md`, written by `python train/run_all.py --export` (not present while the
root `final.pt` is still the discarded fine-tune's export).

## Novelty: the centre-of-gravity bound on the stroking gait

Above the wheels' rolling limit (3.01 m/s) the extra speed comes from leg strokes on driven wheels, which no published RL
controller does. Strokes need leg freedom, which lets the body's mass swing off its support. Three reward terms bound
the whole-robot COM ground projection against the four-wheel axle rectangle: quadratic outside a 7 cm circle around
its centre, linear in the offset rate, and a large penalty outside the rectangle. In the earlier lineage this cut the
COM offset at a 5 m/s command from 29.6 to 4.5 cm. Formulation and evidence:
`xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py` (`cg_guard`) and the technical report.

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
