# Deep analysis: 2026-11-07_14-00-11_twofold_6k

- source of scalars: TensorBoard event files; 114 tags; about 12544 iterations; smoothing window 313
- wall time covered 3.55 h, median 2.09 s per iteration
- median throughput 35,935 env steps/s

## 1. Has it converged? (the README's five signals; heuristic)

| signal | flat? | detail |
|---|---|---|
| episode reward flat | yes | trend flat |
| per-term rewards flat (>= 80% of terms) | yes | 27/29 terms flat |
| episode length flat | yes | trend flat |
| action std flat | yes | trend flat |
| curriculum levels flat | yes | cap_x flat, mean flat |

5/5 signals are flat. The README says a run flat on all of them is finished; a stalled curriculum can also look flat while being stuck, so check section 3.

## 2. Milestones (iteration of first crossing)

- return reached 50% of its total gain: iteration 302
- return reached 90% of its total gain: iteration 416
- episode length reached 90% of its final level: iteration 168
- fall share first at or below 10%: iteration 0
- cap_x first >= 1.4: iteration 262
- cap_x first >= 2.0: iteration 321
- cap_x first >= 3.0: iteration 467
- cap_x first >= 3.44: iteration 554
- cap_x first >= 4.0: iteration 613
- mean terrain level first >= 5: iteration 492
- mean terrain level first >= 10: iteration 1614

## 3. Curriculum

- cap_x: 1.00 -> 4.20 (max 4.20), 38 retreat(s)
- cap_y: has not moved from 0.50 for the whole run
- cap_yaw: has not moved from 0.50 for the whole run
- forward gate over the last 20%: hold 100%
- terrain levels (lowest first): random_rough 12.4, flat 12.6, obstacles 12.7, drop 12.8, hf_pyramid_slope 13.0, hf_pyramid_slope_inv 14.9
- top band: error 0.98 m/s on a target of 3.85 m/s (26%); the rolling limit is 3.44 m/s, so targets above it rely on the legs

## 4. Early / middle / late thirds

| metric | early | middle | late |
|---|---|---|---|
| return | 16.87 | 21.44 | 22.21 |
| episode length | 663.9 | 686.6 | 688.7 |
| action std | 0.6403 | 0.6684 | 0.6762 |
| cap_x | 3.388 | 4.07 | 4.2 |
| hi_err | 0.7844 | 0.9105 | 0.9439 |
| hi_falls | 0.0611 | 0.03901 | 0.03202 |
| lo_err | 0.2278 | 0.1932 | 0.1809 |
| terrain mean | 7.05 | 11.94 | 12.9 |
| env steps/s | 3.539e+04 | 3.536e+04 | 3.549e+04 |
| velocity error xy | 0.9035 | 1.016 | 1.044 |
| fall share | 0.1002 | 0.04668 | 0.0385 |

## 5. Reward terms (per-episode mean, last 10%)

Biggest penalties: smoothness -0.448, base_height -0.407, action_rate -0.381, cost_of_transport -0.273, joint_pos_penalty -0.238, joint_deviation_hip -0.176

Biggest rewards: directional_progress 1.314, track_ang_vel_z_lin 0.822, track_lin_vel_x 0.669, track_lin_vel_y 0.494, track_ang_vel_z 0.372, track_lin_vel_y_lin 0.280

Penalties still getting worse: none

Rewards still rising: none

Terms whose changes track return changes most (correlation only): smoothness +0.96, action_rate +0.96, ang_vel_xy +0.95, wheel_air_dwell +0.95, ground_reaction_force_moving +0.91

## 6. Stability

- sudden return drops (heuristic: block means falling more than 3 robust sigmas): near iteration 600 (-2.16)
- nonfinite_obs: nonzero in 0 of 6000 iterations (max 0.0000)
- bad_root_state: nonzero in 22 of 6000 iterations (max 0.0435)
- [NAN-GUARD] events in the stdout log: 0
- tracebacks in the stdout log: 0

## 7. Checkpoints

- actor: relative weight change per 100 iterations went from 0.1826 (early) to 0.0404 (late); late-stage update direction consistency (cosine) -0.02
- critic: relative weight change per 100 iterations went from 0.2662 (early) to 0.0216 (late); late-stage update direction consistency (cosine) -0.02

## 8. Speed sweep

no sweep CSV given (use --sweep).

## 9. Eval forward sweep

no eval runs.csv found (run scripts/eval_hs_dhav1w.sh, or pass --eval-runs).

Output files: deep_report.pdf (all figures), numbered PNGs, all_scalars_summary.csv, milestones.csv, phases.csv.
