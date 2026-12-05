# Action-std reduction test on hi75_300 (2026-12-05, 14:01-16:54)

Organisers: mean action std in training < 0.3. hi75_300 (`logs/speed6/17_wheel_m5_hi75/selected/model_300.pt`, sha
02f40d16..., std 1.874) was taken to std 0.25 with conv2 (`train/branches/launch_actionreduction.sh <b3|b03>` ->
`launch_conv2.sh`): AnchoredPPO anchor to hi75 at the current std, exploration noise moved into the env (k 1.0),
entropy 0, std geometric 1.874 -> 0.25 over 1000 it, held to 1200; hi75's env (`configs/branches/speed6_wheel_m5.yaml`,
E2E-S4V, cap 7.5, S4V carried ranges, seed 42, 4096 envs, 35 rad/s wheels). Two arms, identical except the anchor:

| arm | beta | run |
|---|---|---|
| method A `b3` | 3.0 | `runs/2026-12-05_14-01-26_ar_b3_hi75` (anchor loss flat ~0.006) |
| method B `b03` | 0.3 | `runs/2026-12-05_14-01-27_ar_b03_hi75` (anchor loss up to 0.073 at it 1000, 0.058 at 1199) |

Each run keeps events, params and model_1000 / model_1199 (std 0.250). Battery (`train/branches/eval_actionreduction.py`,
same seeds for all; `eval/<tag>/metrics.json`, `eval/selection.json`): Terrain.py 288 screen (seeds 200-295) + 288
fresh (300-395), all with 10 kg at a corner; speed probe 5.5-7.5 m/s 0/10 kg; organiser starter evaluator step commands
3-7.5 m/s 0/10 kg; deploy audit; slopes 15/20/25 deg; 5 s torque RMS.

| | hi75 (`eval/start`) | b3_m1000 | b3_m1199 | b03_m1000 | b03_m1199 |
|---|---|---|---|---|---|
| falls screen + fresh (576) | 36 + 40 = 76 | 46 + 36 = 82 | 48 + 40 = 88 | 49 + 42 = 91 | 42 + 31 = 73 |
| audit / 307 | 275 | 276 | 277 | 273 | 274 |
| worst speed-cell change | - | -0.07 | -0.01 | -0.15 | -0.05 |
| vetoes (limits: falls <= start + 2, cells >= -0.10) | - | falls | falls | falls, 10 kg @7.5 | none (CHOSEN) |

Full 462-scenario hardware-readiness suite (`train/eval/hw_readiness_eval.py`, copied from branch
`feat/hw-readiness-eval-viewer`): `logs/hw_eval_20261205/` (hi75, b3_m1000, b03_m1199, and the Lim_33-35
submission hi75_edge_v2_300 for comparison). Not exported; nothing here is on the curriculum (`train/run_all.py`).
