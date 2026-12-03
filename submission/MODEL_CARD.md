# Model card: final.pt (team 8914)

**What it is:** one blind PPO policy (MLP 360-512-256-128-16, ELU), 50 Hz, 6 x 60 proprioceptive history -> 12 leg
position targets + 4 wheel velocity targets. `final.pt` = TorchScript of the zero-command wheel lock, the heading hold (gain 2.0, yaw integrated from the gyro;
only when moving with zero yaw command), the command clamp (vx -1.5..7.0 m/s, vy ±1.0 m/s, wz ±1.5 rad/s = the
trained range), the lateral-acceleration envelope (2.943 m/s^2) and the actor.

**Lineage:** S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V (model_3000) -> A2 -> P -> stage1 (m200) -> stage2 -> stage4
-> X2 (m399) -> action-std reduction (m999 = `logs/speed6/14_x2_std/selected/model_999.pt`). One command:
`python train/run_all.py`. Leg motor model: the posted o40 curve (`xterra2026`, flipped braking); wheels 14 N*m / 45 rad/s.

| measure (simulation) | value |
|---|---|
| mean action std at the end of training | 0.250 (< 0.3) |
| flat speed cmd 5.5 / 6.0 / 6.5 / 7.0, 0 kg | 5.68 / 6.06 / 6.37 / 6.62 m/s |
| flat speed cmd 5.5 / 6.0 / 6.5 / 7.0, 10 kg | 5.55 / 5.80 / 5.79 / 5.29 m/s |
| Terrain.py broad screen (seeds 200-295, 10 kg corner payload, random wheel friction) | 7/288 falls (6/288 before the heading hold) |
| 864 fresh runs (seeds 600 / 700 / 1700; before the heading hold) | 22/864 falls, 1.61 trips/min |
| worst 5 s motor-side torque RMS | 27.44 N*m (thigh, 6.5 m/s, 10 kg) |
| deploy audit | 279/307, min self-clearance gap 11.7 mm (18.5 mm before the heading hold) |
| slope battery (15-25 deg) | 0/72 falls, 6/7 targets |

**Known limits:** the std reduction raised the fresh-seed fall rate from 0.9 % (X2, 8/864) to 2.5 %; most falls
come with the 10 kg payload at a front corner after a trip above 4 m/s. Evaluation details: `logs/eval/EVALUATION.md`.
