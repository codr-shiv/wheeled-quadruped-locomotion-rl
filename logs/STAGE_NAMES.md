# Stage names

Every stage folder, run folder, run name, config file and TensorBoard tag uses these names (renamed 2026-12-05). Text
inside the logged files (train.log, params/*.yaml, evaluation files) uses them too; the TensorBoard event files are
binary and keep the run names they were written with (earlier name in the last column).

| step | name | stage folder | config | run name (earlier run name) |
|---|---|---|---|---|
| 0-7 | S0 .. S4V | logs/pipeline/<stage> | configs/pipeline.yaml | e2e_<stage> |
| 8 | S5A | logs/speed6/08_S5A | configs/branches/S5A.yaml | S5A (branch_speed6_A2) |
| 9 | S5P | logs/speed6/09_S5P | configs/branches/S5P.yaml | S5P (branch_speed6_P) |
| 10 | S6 | logs/speed6/10_S6 | configs/branches/S6.yaml | S6 (branch_speed6_stage1) |
| 11 | S7 | logs/speed6/11_S7 | configs/branches/S7.yaml | S7 (branch_speed6_stage2) |
| 12 | S8 | logs/speed6/12_S8 | configs/branches/S8.yaml | S8 (branch_speed6_stage4) |
| 13 | SX | logs/speed6/13_SX | configs/branches/SX.yaml | SX (branch_speed6_x2_anchor399) |
| 14 | SW1 | logs/speed6/14_SW1 | configs/branches/SW1.yaml | SW1 (branch_speed6_wheel_m4) |
| 15 | SW2 | logs/speed6/15_SW2 | configs/branches/SW2.yaml | SW2 (branch_speed6_wheel_m5) |
| 16 | S70 | logs/speed6/16_S70 | configs/branches/SW2.yaml, cap 7.0 | S70 (branch_speed6_wheel_m5_hi7) |
| 17 | S75 | logs/speed6/17_S75 | configs/branches/SW2.yaml, cap 7.5 | S75 (branch_speed6_wheel_m5_hi75) |
| 18 | E75 | logs/speed6/18_E75 | configs/branches/E75.yaml, cap 7.5 | E75 (branch_speed6_wheel_m5_hi75_edge_v2; "edge_v2") |
| 19 | C75 | logs/speed6/19_C75 | configs/branches/E75.yaml, cap 7.5 + train/branches/launch_conv2.sh (beta 3.0, method A) | C75 (C75A) |

E75 was trained from a byte-identical copy of S75's model_300 (sha256 02f40d16...); its logs name that copy's path as
`logs/speed6/17_S75/selected/model_300.pt`. Evaluation folders: logs/speed6/eval/S6_m200, S7_m399, S8_m399, SX_m399,
S70_m299 (earlier stage1_m200, stage2_m399, stage4_m399, x2_m399, hi7_m299).

Configs not on the path, kept as test fixtures: `configs/branches/speed6_stage3.yaml` (an ablation of S7),
`configs/branches/speed6_wheel_m2.yaml` (a wheel-limit attempt before SW1); `logs/pipeline/_superseded_*`: earlier
pipeline branches kept as fixtures of tests/test_speed_branches.py.
