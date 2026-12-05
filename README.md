# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped. It runs at 50 Hz: 360-d
input (6 x 60 history of joint states and IMU, the provided layout), 16-d output (12 leg position targets, 4 wheel
velocity targets). Everything is trained end to end from iteration 0 by one command (`train/run_all.py`).

**Wheels (xTerra, 2026-12-03):** the wheels' actual top speed is **33-35 rad/s**: the simulation uses 35 rad/s actual /
38.85 rad/s no-load (rolling limit 3.01 m/s) and trains on a per-robot band of 33-35 rad/s. Stages S0 -> sx (steps 0-13)
were trained before the change, on the earlier 40 rad/s wheels (3.44 m/s); `train/run_all.py` rebuilds exactly those
stages on those wheels (`XT_WHEEL_ERA=w40`) and every later step on the new ones.

**Status (2026-12-06):** the trained path is S0 -> ... -> S4V -> s5a -> s5p -> s6 -> s7 -> s8 -> sx -> sw1 -> sw2 ->
s70 -> s75 (step 17, cap 7.5) -> **r75** (step 18, robustness stage, trained 2026-12-06; checkpoint selection by its
gate in progress). Step 19 (action-std reduction) is not trained yet, so **no policy is shipped at the root**: the
earlier r01/m1 export (a fine-tune of s70, off this path) and every other run that is not on the S0 -> r75 path are in
`discarded_files/` and `discarded_logs/`.

Stage names (renamed 2026-12-06; folders, run names, configs, logs and TensorBoard all use them): A2 -> s5a, P -> s5p,
stage1 -> s6, stage2 -> s7, stage4 -> s8, X2 -> sx, wheel_m4 -> sw1, wheel_m5 -> sw2, hi7 -> s70, hi75 -> s75
(S0 ... S4V unchanged). Checkpoints and TensorBoard event files are byte-identical to training; only folder and run
names changed.

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | (not present until step 19 is exported) the policy (TorchScript: zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.5, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor), loadable by `runners/` |
| `runners/` | `policy.py` (architecture MLP 360-512-256-128-16, ELU, loader), `run_policy.py` (50 Hz inference loop, observation builder from `deploy.yaml`) |
| `train/`, `configs/`, `r75/` | training: `train/run_all.py` (the whole curriculum), `train/run_pipeline.py` (stages S0-S4V), `train/branches/launch_speedlane.sh` / `launch_conv2.sh` (speed-6 stages, std reduction), `r75/` (step 18 robustness stage: config, gate, probes, tests; README there), `scripts/mjlab/train.py` (PPO); environment, reward, curriculum and domain-randomisation code in `xterra_loco/`; every value in `configs/pipeline.yaml`, `configs/branches/speed6_*.yaml` and `r75/r75.yaml`; seeds in the configs / `run_all.py` |
| `logs/` | `pipeline/<S0..S4V>/` and `speed6/<s5a..s75, r75>/` (later `19_std/`): every training run of the path (TensorBoard events, resolved params, console log, the checkpoint the next stage started from), gates and evaluations (`speed6/r75/eval/`: the r75 gate vs s75_300); `tensorboard/curriculum/`: **one continuous TensorBoard run from S0 iteration 0 to the last trained step**; `speed6/eval/`: the evaluation gates of s6, s7, s8, sx and S4V |
| `report/` | technical report (`team8914_technical_report.pdf`; source in `report/`) |
| `presentation/` | novelty presentation (`team8914_novelty_presentation.pdf`) |
| `submission/` | (written with the export) `final.pt`, `deploy.yaml`, `agent.yaml`, `final_weights.pt`, `MODEL_CARD.md` |
| `tests/` | `pytest tests/ r75/tests/` (constants, motor law, environment, pipeline, export; r75 stage and gate) |
| `third_party/xterra_ultimate_test/` | the team's Terrain.py stress test, vendored (commit 6f3d298) with one recorded patch: the 35 rad/s wheels (`PINNED_COMMIT`) |
| `delete.md` | code files found unused; moved (not deleted) to `discarded_files/code/` |
| `discarded_logs/`, `discarded_files/` | everything not on the S0 -> r75 path (including the PBT fine-tune code, `discarded_files/code/fine_tune/`) (failed / side runs, the std-reduction test, the hw-readiness suite, earlier exports); each has a README |

## Setup

```bash
conda create -n dhav python=3.12 && conda activate dhav
pip install -e . && pip install -r requirements.txt      # mjlab 1.5.3, rsl_rl, torch (CUDA)
OMP_NUM_THREADS=1 python -m pytest -q tests/ r75/tests/   # CPU tests
```

## Training: one command (from iteration 0 to final.pt)

```bash
python train/run_all.py --dry          # the plan and which steps are already done
python train/run_all.py --from-zero    # move existing outputs aside, then train everything (~1.5 days, 1 GPU)
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --stop-after chain   # S0 -> r75 only (steps 0-18)
```

The curriculum (each step warm-starts from the previous step's selected checkpoint):

| # | stage | iterations | what it adds |
|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 000 | (40 rad/s wheels) foundation, speed to the 3.44 m/s rolling limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)); S4V selected model_3000 |
| 8 | s5a | 400 | (40 rad/s wheels, through 13) dash episodes + speed lane (cap 6.5) |
| 9 | s5p | 400 | payload-aware critic |
| 10 | s6 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | s7 | 400 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | s8 | 400 | sustained-torque / thigh-drive weights retuned |
| 13 | sx | 400 | stage 5 (tall boxes on all box columns), KL anchor 0.3 to s8 at every command |
| 14 | sw1 | 500 (model_300 used) | 35 rad/s wheels from here: per-robot wheel top speed 35 -> U(33, 35) rad/s over 300 it, half the robots through wheel damping, half through the motor's no-load speed; reward / command gates moved from 3.01 to 2.924 m/s; KL anchor 0.2 to sx |
| 15 | sw2 | 400 (model_300) | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, anchor 0.25 to sw1 |
| 16 | s70 | 300 (model_299) | the sw2 setup at cap 7.0 ([docs/speed6/REPRODUCE_SX_TO_S70.md](docs/speed6/REPRODUCE_SX_TO_S70.md)) |
| 17 | s75 | 500 (model_300) | the s70 setup at cap 7.5, KL anchor 0.25 to s70 ([docs/speed6/REPRODUCE_SX_TO_S70.md](docs/speed6/REPRODUCE_SX_TO_S70.md) stage 4) |
| 18 | r75 | 400 | robustness without speed loss on s75_300 (`r75/r75.yaml`, [r75/README.md](r75/README.md)): +20 ms sensor delay on half the robots, extra self-clearance pairs, pyramid slopes <= 25 deg, command-gap lane (instant commands far above the robot's speed, flat / rough), downhill braking lane, slippery wheels on inclines, fast turns on boxes for moving robots; KL anchor 0.35 to s75, cap 7.5; checkpoint chosen by `r75/eval_r75.py` (no speed loss vs s75, fewer falls) |
| 19 | std reduction | 1200 | action std -> 0.25 (< 0.3) in r75's environment (conv2, anchor beta 3.0); checkpoint 1000 chosen by the r75 gate with the std limit |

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

Results of `final.pt`: `logs/eval/EVALUATION.md` (written with the export of step 19).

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
