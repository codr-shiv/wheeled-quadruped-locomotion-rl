# Model card: final.pt (team 8914)

**What it is:** one blind PPO policy (MLP 360-512-256-128-16, ELU), 50 Hz, 6 x 60 proprioceptive history -> 12 leg
position targets + 4 wheel velocity targets. `final.pt` = TorchScript of the zero-command wheel lock, the heading hold
(gain 2.0, yaw integrated from the gyro; only when moving with zero yaw command), the command clamp (vx -1.5..7.0 m/s,
vy ±1.0 m/s, wz ±1.5 rad/s = the trained range), the lateral-acceleration envelope (2.943 m/s^2) and the actor.

**Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> A2 -> P -> stage1 (m200) -> stage2 -> stage4
-> X2 (m399) -> **wheel34 (m400 = `logs/speed6/14_wheel34/selected/model_400.pt`)**: X2 adapted to the new wheel top
speed of 33-35 rad/s (xTerra hardware notice, 2026-12-03). One command: `python train/run_all.py --skip-std`. Leg motor
model: the posted o40 curve (`xterra2026`, flipped braking); wheels 14 N*m, 45 rad/s no-load, actual top speed
U(32.5, 35.5) rad/s in training, 34 rad/s in the evaluation below.

| measure (simulation, wheels 34 rad/s) | value |
|---|---|
| mean action std at the end of training | 1.595 (**the std reduction for the new wheels is not applied yet**; guideline < 0.3) |
| flat speed cmd 5.5 / 6.0 / 6.5 / 7.0, 0 kg | 5.56 / 5.80 / 5.84 / 5.32 m/s |
| flat speed cmd 5.5 / 6.0 / 6.5 / 7.0, 10 kg | 5.15 / 4.56 / 4.17 / 3.90 m/s |
| flat speed cmd 6.5 on 33 / 35 rad/s wheels, 0 kg | 5.54 / 5.97 m/s |
| Terrain.py broad screen (seeds 200-295, 10 kg corner payload, random wheel friction) | **1/288 falls** (X2 m399 on 40 rad/s wheels: 5/288) |
| slope battery (15-33 deg, 0 / 10 kg) | 0/120 falls, 0 self-contacts, 470/500 checks |
| deploy audit | 279/307 (X2: 276/307), 0 falls, 0 self-contacts |
| worst 5 s motor-side torque RMS | 25.73 N*m (thigh, 5.5 m/s, 10 kg) |
| 100 m at cmd 5.5 / 6.5 (0 kg, torque RMS probe) | 20.3 s / 19.3 s |

**Known limits:** speed is below X2 on the old wheels (0 kg cmd 6.5: 5.84 vs 6.42 m/s). With 10 kg and commands of 6.0
m/s and above, the policy shortens its leg stroke and slows down (4.17 m/s at cmd 6.5): it was never trained with a
command more than ~1 m/s above its own speed. Analysis and fixes in progress:
`docs/handover/e2e_live/WHEEL34_IMPROVEMENT_PLAN.md`. Evaluation details: `logs/eval/EVALUATION.md`.
