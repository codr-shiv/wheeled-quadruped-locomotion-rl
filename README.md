# DHAV-Hy high-speed locomotion: team 8914

One blind (proprioception-only) RL policy for xTerra's DHAV-Hy wheeled-legged quadruped. It runs at 50 Hz: 360-d
input (6 x 60 history of joint states and IMU, the provided layout), 16-d output (12 leg position targets, 4 wheel
velocity targets). Everything is trained end to end from iteration 0 by one command (`train/run_all.py`).

**Wheels (xTerra, 2026-12-03):** the wheels' actual top speed is **33-35 rad/s**: the simulation uses 35 rad/s actual /
38.85 rad/s no-load (rolling limit 3.01 m/s) and trains on a per-robot band of 33-35 rad/s. Stages S0 -> X2 (steps 0-13)
were trained before the change, on the earlier 40 rad/s wheels (3.44 m/s); `train/run_all.py` rebuilds exactly those
stages on those wheels (`XT_WHEEL_ERA=w40`) and every later step on the new ones.

**final.pt (2026-12-04)** = step 17's **r01/m1 model_300** (hi7 + 300 iterations of the robustness fine-tune, G1 x1.4),
wrapped with a zero-command wheel lock, a heading hold (gain 2.0) and a command clamp (vx -1.5..7.0 m/s, vy ±1.0 m/s,
wz ±1.5 rad/s) + lateral-acceleration envelope. On 34 rad/s wheels: Terrain.py broad screen (10 kg at the four corners,
random friction) **10/288 falls** (fresh seeds 12/288; hi7: 19 and 12); flat speed at cmd 6.0 / 6.5 / 7.0 m/s
5.99 / 6.30 / 6.57 (0 kg) and 5.66 / 5.73 / 5.33 m/s (10 kg); all 250 N pushes recovered; slopes 15-33° 0/72 falls;
deploy audit 270/307, 0 self-contacts. **Mean action std 1.85: the action-std reduction (step 19) is not applied
yet.** Full evaluation: [logs/eval/EVALUATION.md](logs/eval/EVALUATION.md); card: [submission/MODEL_CARD.md](submission/MODEL_CARD.md).

## Repository layout (endterm guidelines, section 2)

| path | contents |
|---|---|
| `final.pt` | the policy (TorchScript: zero-command wheel lock + heading hold (gain 2.0) + command clamp (vx -1.5..7.0, vy ±1.0, wz ±1.5 m/s, rad/s) + lateral-acceleration envelope + actor), loadable by `runners/` |
| `runners/` | `policy.py` (architecture MLP 360-512-256-128-16, ELU, loader), `run_policy.py` (50 Hz inference loop, observation builder from `deploy.yaml`) |
| `train/`, `configs/`, `fine_tune/`, `fine_tune_speed/` | training: `train/run_all.py` (the whole curriculum), `train/run_pipeline.py` (stages S0-S4V), `train/branches/launch_speedlane.sh` / `launch_conv2.sh` (speed-6 stages, std reduction), `fine_tune/` (robustness fine-tune, step 17) and `fine_tune_speed/` (speed fine-tune, step 18), `scripts/mjlab/train.py` (PPO); environment, reward, curriculum and domain-randomisation code in `xterra_loco/`; every value in `configs/pipeline.yaml` and `configs/branches/speed6_*.yaml`; seeds in the configs / `run_all.py` |
| `logs/` | `pipeline/<S0..S4V>/` and `speed6/<08..19>/`: every training run of the path (TensorBoard events, resolved params, console log, the checkpoint the next stage started from), gates and evaluations; fine-tunes: the winner's segments in order; `tensorboard/curriculum/`: **one continuous TensorBoard run from S0 iteration 0 to the last trained step**; `eval/`: speed, CoT, push recovery, payload of `final.pt` |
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

## Training: one command (from iteration 0 to final.pt)

```bash
python train/run_all.py --dry          # the plan and which steps are already done
python train/run_all.py --from-zero    # move existing outputs aside, then train everything (~1.5 days, 1 GPU)
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --stop-after chain   # S0 -> hi7 only
python train/run_all.py --ship 17_finetune   # the current final.pt: S0 -> hi7 -> step 17 (r01/m1) -> evaluation -> export
```

The curriculum (each step warm-starts from the previous step's selected checkpoint):

| # | stage | iterations | what it adds |
|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 000 | (40 rad/s wheels) foundation, speed to the 3.44 m/s rolling limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)); S4V selected model_3000 |
| 8 | A2 | 400 | (40 rad/s wheels, through 13) dash episodes + speed lane (cap 6.5) |
| 9 | P | 400 | payload-aware critic |
| 10 | stage1 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | stage2 | 400 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | stage4 | 400 | sustained-torque / thigh-drive weights retuned |
| 13 | X2 | 400 | stage 5 (tall boxes on all box columns), KL anchor 0.3 to stage4 at every command |
| 14 | wheel_m4 | 500 (model_300 used) | 35 rad/s wheels from here: per-robot wheel top speed 35 -> U(33, 35) rad/s over 300 it, half the robots through wheel damping, half through the motor's no-load speed; reward / command gates moved from 3.01 to 2.924 m/s; KL anchor 0.2 to X2 |
| 15 | wheel_m5 | 400 (model_300) | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, anchor 0.25 to m4 |
| 16 | hi7 | 300 (model_299) | the m5 setup at cap 7.0 ([docs/speed6/REPRODUCE_X2_TO_HI7.md](docs/speed6/REPRODUCE_X2_TO_HI7.md)) |
| 17 | robustness fine-tune | rounds of 5 x 500 | population search over reward-group scales on hi7 (`fine_tune/robustmaxnew.yaml`): falls / audit / torque / self-contact bounds, robustness first, speed breaks ties; each member's checkpoint picked by 250 N push tests, 144 Terrain.py runs and speed. Ran 2 rounds; **shipped: r01/m1 model_300** (user's pick, lineage `fine_tune/lineage_hi7.json`, replayed by `run_all.py`) |
| 18 | speed fine-tune | rounds of 5 x 500 | the same search with speed as the objective and every robustness bound kept vs step 17 (`fine_tune_speed/`), plus a thigh-led stroke (`thigh_legs`) and a knee speed wall (`knee_wall`) |
| 19 | std reduction | 1200 | action std -> 0.25 (< 0.3) in the start model's own environment; checkpoint 1000 / 1100 / 1199 chosen against the start model's bounds |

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

Results of `final.pt`: [logs/eval/EVALUATION.md](logs/eval/EVALUATION.md).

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
