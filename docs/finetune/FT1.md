# FT1: robustness fine-tune of S75_300 (step 18, final.pt)

FT1 is the first fine-tune stage after the curriculum (S0 -> ... -> S75). Its selected checkpoint, model_300, is the
submitted `final.pt`. Logs: `logs/finetune/FT1/` (layout in `logs/README.md`).

## What it is

On 2026-12-05 the team ran a second, independent copy of the `robustmaxnew` population search (method:
`robustmaxnew_method.md`; instructions: commit 055e690 `finetune_running_instruction.md`) on the GPU3 machine
(RTX A6000). Round 1, member m1 trained 501 PPO iterations from S75_300 with one reward group up-weighted. The
search's Stage A evaluation kept model_300 over model_500 (fewest falls: 3/144 vs 23/144 Terrain.py runs, no failed
250 N push; `logs/finetune/FT1/gpu3_r01_m1/eval/stage_a/selection.json`). The search was not continued, so FT1 is
the only fine-tune stage.

| setting | value | source |
|---|---|---|
| start (warm start, actor + critic, curriculum and terrain carried) | S75_300, sha256 02f40d16... | `gpu3_r01_m1/instruction.json` parent |
| KL anchor | beta 0.15 to S75_300, every command | `work/launch.json` |
| task | `xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT` = S4V's environment + the config's speed6 block, reward groups scaled | `e2e_env_cfg.pbt_env_cfg` |
| config | `configs/branches/FT1.yaml` = `SW2.yaml` (S75's) + `wheel_adapt.bias: 2.0` + `fine_tune` block | see below |
| reward scales | G1 x1.4 (attitude / CG: lin_vel_z_l2, ang_vel_xy_l2, flat_orientation_l2, upward, nose_down_rate, ride_attitude_rate, cg_circle, cg_rate) | `instruction.json` |
| forces | frozen at S4V's carried ranges (kick 0-20 N, pull 0-12 N, push offset 0-0.2 m), no force ADR | `fine_tune.freeze_forces` |
| speed cap | 7.0 m/s | `XT_E2E_CAP` |
| wheels | organisers' 33-35 rad/s, weighted toward 35 (bias 2.0) | `FT1.yaml` |
| iterations / seed / robots | 501 / 3001 / 4096 | `work/launch.json` |
| used next | model_300 (start of C75) | Stage A |

## Reproduce

`python train/run_all.py` runs it as step 3 after S75 (`run_all.FT`), through `train/branches/launch_finetune.sh`
with the same environment variables GPU3's worker set:

```bash
bash train/branches/launch_finetune.sh FT1 configs/branches/FT1.yaml logs/speed6/17_S75/selected/model_300.pt \
  0.15 501 7 logs/speed6/17_S75/selected/model_300.pt 3001
```

`run_all.py --export` then evaluates model_300 and its start S75_300 with the same battery and flags
(`train/branches/eval_ft.py`) and exports final.pt (clamp vx -1.5..7.0 = the trained range, heading hold k 2.0,
lateral envelope 2.943, zero-command wheel lock).

## How the rebuild was checked (GPU3's config was never committed)

GPU3 cloned `final_submission` at commit 055e690 and ran a local config (`robustmaxnew7`: the gpu2 search config at
cap 7.0). That code and config are rebuilt here; `tests/test_finetune_stage.py` pins them to GPU3's own records:

- `FT1.yaml`'s data equals 055e690's `speed6_robusthope.yaml` plus the worker's `fine_tune` block (the per-member
  `work/pipeline.yaml`); it is `SW2.yaml` + bias 2.0 + that block.
- The PBT task code (`REWARD_GROUPS`, `apply_reward_scales`, `pbt_env_cfg`, frozen-force path) is 055e690's, unchanged.
- The full environment config built with this repository's code equals the one built with an untouched 055e690
  checkout, except E75 command fields that are present only in the newer code and set to 0 / off (they skip their
  code and draw no random numbers). The PPO config is identical.
- The 41 `[XT_PBT_SCALES]` / `[XT_PBT_FORCES]` lines (every reward weight after scaling, the frozen force ranges) that
  the rebuilt config prints equal the ones at the top of GPU3's `train.log`.
- `launch.json` (task, iterations, seed, robots, cap, anchor, carried ranges) equals `run_all.FT` and the launcher.
- The exported actor gives the same outputs as GPU3's own actor-only export (max difference 0.0).

Not returned from GPU3 and therefore rebuilt: the TensorBoard event file (from `train.log`, every printed scalar at
its printed precision; `train/branches/tb_from_console.py`, checked against S75's real event file) and
`params/env.yaml` (generated from 055e690's code and the config). The checkpoint, `agent.yaml`, `deploy.yaml`, the
console log and all evaluation files are GPU3's originals.

## Results (GPU3's search evaluation, wheels capped at 34 rad/s)

| measure | FT1 model_300 |
|---|---|
| mean action std | 1.82 (no action-std convergence stage after FT1; organiser guideline < 0.3) |
| Terrain.py broad screen, 10 kg at a corner (seeds 200+ / fresh 800+) | 13/288 + 13/288 falls |
| flat speed probe, cmd 6.0 / 6.5 / 7.0, 0 kg | 6.04 / 6.41 / 6.60 m/s |
| flat speed probe, cmd 6.0 / 6.5 / 7.0, 10 kg | 5.70 / 5.77 / 5.04 m/s |
| deploy audit | 276/307 checks, 0 falls, 0 self-contacts |
| sustained thigh torque at 7.0 m/s | 27.3 N.m |

The submission battery (same as the earlier final.pt evaluations) is `logs/eval/EVALUATION.md`, written by
`python train/run_all.py --export`.
