# Literature takeaways for DHAV-Hy high-speed locomotion

One file per document in `resources/` (41 PDFs → 38 files; duplicates and the two versions of the Hound paper are merged). Each file gives:
- what the paper did
- the exact numbers and settings it reports
- **what can be implemented in our repo without breaking xTerra's rules**
- which details the paper leaves out
- proposed experiments, each changing one thing against a control

Nothing here has been implemented yet. These are analyses for planning.

## The rules every proposal is checked against
1. **Hardware constants never change.** No edits to `dhav1w_constants.py`, the MJCF, PD gains, torque or velocity limits, or masses.
2. **The policy's input is fixed:** the 57/60-input frame (with the pose command), term-major, oldest first. Only the **history length** may change. xTerra's evaluator (`scripts/sim2sim_mujoco_dhav1w.py`) can't build any other input. Anything extra (gait clock, skill flag, residuals, filtered inputs) is **not scorable** unless xTerra agrees.
3. **Anything that only affects training is free:** rewards, curricula, command sampling, randomisation, PPO settings, auxiliary losses, critic inputs.
4. **Extra networks are allowed inside `final.pt`** (an estimator, a residual) if they read the same input and the TorchScript keeps the contract.
5. **50 Hz control on Raspberry Pi 5-class hardware.** Keep networks small and measure inference time.

## Ranking by usefulness for the top-speed goal
| Rank | File | Why it matters |
|---|---|---|
| ★★★ | [2609.13289_speed_limit_actuator_acs](2609.13289_speed_limit_actuator_acs.md) | ACS (commands near the current speed) + two-stage curriculum; the 11.65 m/s world record. Ablations show ACS gives +1.4 m/s. |
| ★★★ | [2312.17507_actuator_constrained_rl_hound](2312.17507_actuator_constrained_rl_hound.md) | Command ramp from standstill, continued-state episodes, tracking weights that grow with speed; motor limits proven necessary (4.5 → 6.5 m/s) |
| ★★★ | [2405.01792_lee24_wheeled_legged_navigation_locomotion](2405.01792_lee24_wheeled_legged_navigation_locomotion.md) | The benchmark: a wheeled-legged robot at 5.0 m/s ≈ 79% of its no-load rolling limit. Hybrid gait emerges with no gait prior. |
| ★★★ | [2505.18429_hacl_history_aware_curriculum](2505.18429_hacl_history_aware_curriculum.md) | A curriculum-only speed method: 6.7 m/s in simulation. Also: wider randomisation made it slower. |
| ★★★ | [2202.05481_concurrent_policy_state_estimator](2202.05481_concurrent_policy_state_estimator.md) | Simplest estimator (velocity matters most); sigmoid command curriculum; 3.75 m/s |
| ★★★ | [s10846_heavy_wheeled_legged_hws](s10846_heavy_wheeled_legged_hws.md) | Wheeled-legged at 3.8 m/s; **wheel-placement** and **power-variance** rewards for high-speed stability |
| ★★☆ | [2312.11460_him_hybrid_internal_model](2312.11460_him_hybrid_internal_model.md) | Reference estimator (velocity + contrastive latent). xTerra once had and removed a HIM estimator. |
| ★★☆ | [2403.10723_symmetry_guided_gaits](2403.10723_symmetry_guided_gaits.md) | Gait symmetry rewards. Morphological symmetry is usable now; the gait clock depends on xTerra. |
| ★★☆ | [2212.03238_walk_these_ways](2212.03238_walk_these_ways.md) | Gait-parameter rewards (contact schedule, footswing, Raibert) need a **clock input**, so they're for the Phase 3 teacher only; thigh/calf collision and joint-limit terms are in G2; `r_task·exp(0.02·r_aux)` composition |
| ★★☆ | [2605.27909_s_cheetah_active_spine_gallop](2605.27909_s_cheetah_active_spine_gallop.md) | **Clock-free gallop reward** (contact phase offsets), range curriculum, acceleration-limited command |
| ★★☆ | [2605.13058_mujica_wheeled_legged_multiskill](2605.13058_mujica_wheeled_legged_multiskill.md) | GRU estimator on a Go2-W with a 6-frame history (wheel-ground distance target); P3O constraints |
| ★★☆ | [2403.04359_symmetry_considerations_task_symmetric_policies](2403.04359_symmetry_considerations_task_symmetric_policies.md) | Left-right mirror augmentation in rsl_rl; fixes turning imbalance |
| ★★☆ | [2403.18765_cat_constraints_as_terminations](2403.18765_cat_constraints_as_terminations.md) | Two-line safety constraints in PPO; aimed at no falls |
| ★★☆ | [2606.21387_go2w_long_distance_navigation](2606.21387_go2w_long_distance_navigation.md) | Leg-effort balance reward; hip overheating on wheeled robots |
| ★★☆ | [2109.11978_rudin_massively_parallel_rl](2109.11978_rudin_massively_parallel_rl.md) | Explains the stack's defaults **and the cause of the stock speed ceiling** (speed cap tied to terrain level) |
| ★★☆ | [dhav_hy_research_compendium](dhav_hy_research_compendium.md) | Team survey: reward catalogue, wheel tricks, evaluation suite (some assumptions superseded) |
| ★☆☆ | [2606.26313_racing_wheeled_quadruped_roll_mpc](2606.26313_racing_wheeled_quadruped_roll_mpc.md) | Lean into turns (θ* = −v·ψ̇/g) for turning at speed |
| ★☆☆ | [campanaro24_erfi_minimal_randomization](campanaro24_erfi_minimal_randomization.md) | Joint-torque offsets as lightweight randomisation |
| ★☆☆ | [2010.11251_lee20_challenging_terrain](2010.11251_lee20_challenging_terrain.md) | Teacher-student, TCN; history-length experiment |
| ★☆☆ | [2111.01674_energy_minimization_emergent_gaits](2111.01674_energy_minimization_emergent_gaits.md) | Mechanical-power reward → gaits; cost-of-transport lever |
| ★☆☆ | [2308.12517_rewards_and_constraints](2308.12517_rewards_and_constraints.md) | Constraint-based reward design (IPO) |
| ★☆☆ | [machines14_00568_contrastive_history_wheel_legged](machines14_00568_contrastive_history_wheel_legged.md) | HIM-style estimator confirmed on a wheel-legged robot |
| ★☆☆ | [frobt_1788395_sparse_moe_bipedal_wheel_legged](frobt_1788395_sparse_moe_bipedal_wheel_legged.md) | Single-network MoE actor (learned gate, no mode input), so it's PS-legal. A **contingency** if R1b forgets low-speed rolling as the ladder climbs; use a soft gate, not Top-1 |
| ★☆☆ | [2510.09980_atros_wheeled_legged_energy](2510.09980_atros_wheeled_legged_energy.md) | Thin; **a teammate is already implementing it** |
| ★☆☆ | [2507.07825_dynamic_load_adaptation](2507.07825_dynamic_load_adaptation.md), [2505.00488_mule_load_adaptation](2505.00488_mule_load_adaptation.md), [2107.04034_rma_rapid_motor_adaptation](2107.04034_rma_rapid_motor_adaptation.md) | Payload adaptation (robustness, not speed) |
| ★☆☆ | [2604.19275_preempt_rt_raspberry_pi5](2604.19275_preempt_rt_raspberry_pi5.md) | Deployment: real-time kernel, inference-time check |
| ☆☆☆ | [2203.15103_amp_adversarial_motion_priors](2203.15103_amp_adversarial_motion_priors.md) | Needs reference motions we don't have |
| ☆☆☆ | [2608.24217_caro_contact_agnostic_residual_observation](2608.24217_caro_contact_agnostic_residual_observation.md) | Needs an extra input; blocked by the contract |
| ☆☆☆ | [1809.03557](1809.03557_keep_rollin_wheeled_anymal.md), [1909.07193](1909.07193_rolling_in_the_deep_hybrid_to.md), [2010.06322](2010.06322_whole_body_mpc_gait_generation.md), [bjelonic22](bjelonic22_offline_motion_libraries_mpc.md), [2003.01440](2003.01440_hybrid_wheeled_jumping_robot.md), [hidalgo](hidalgo_hybrid_wheeled_leg_rover_kinematics.md) | Model-based or kinematic background |
| ☆☆☆ | [2502.07380](2502.07380_wheeled_lab_sim2real.md), [2610.02728](2610.02728_mini_q_continuous_rotation_quadruped.md), [misc](misc_quaternions_and_rivr_news.md) | Background only |

## What the literature agrees on (with sources)
1. **The command curriculum is the first lever.** Every fast result widens the speed command gradually, based on performance: Hound, BlackPanther2, HACL, Ji, S-Cheetah. DHAV's stock curriculum ties the speed cap to terrain level (Rudin-style distance promotion), which caps it at 0.5-1.0 m/s.
2. **Commands should follow the robot, not jump.** ACS (±1 m/s around the current speed), Hound's 1 s ramp from standstill, S-Cheetah's a_max ramp. Fixed acceleration schedules **collapsed** training in the BlackPanther2 ablation.
3. **Estimating self-velocity matters most.** Ji 2022 and MUJICA ablations; HIM, ATRos.
4. **Spread the load across motors.** Hound's gait reward (+0.5 m/s on the real robot), power variance (HWS), leg-effort std (Go2-W).
5. **Too much randomisation makes the policy slow.** HACL's ablation; xTerra's README.
6. **Wheels have a hard ceiling.** About 79% of no-load speed in practice (Lee 2024). For DHAV that's roughly 3.0-3.4 m/s on wheels, so going faster means **legs must propel**. That's the open problem and the leaderboard's deciding factor (xTerra's baseline: 5.54 m/s).

## Experiment roadmap (one change per run; same seed, robot count, iterations and evaluation)
**Every run reports:**
- max vx without falling and the leaderboard estimate (command = `lin_vel_x` max)
- RMSNE tracking error
- cost of transport at 1 and 3 m/s and at max
- falls with 10 kg and centre-of-mass corners, and after the 250 N push
- action noise σ, torque rates, and per-motor peak torque share

| Phase | Run | Change (paper) | Depends on |
|---|---|---|---|
| 0 | **E0** | Stock repo: **control** for everything | — |
| 1 · curriculum | J1 | Sigmoid command curriculum + 10% zero commands (2202.05481) | E0 |
| | H1 | Range growth ±0.5 on success (2505.18429) | E0 |
| | A1 | ACS Δv = 1 m/s (2609.13289) | E0 |
| | K1 | 1 s command ramp from standstill + range above target (2312.17507) | E0 |
| 2 · stability | W1 / W2 / N1 | Wheel placement / power variance / leg-effort std (s10846, 2606.21387) | best of phase 1 |
| | Y1 | Left-right mirror augmentation (2403.04359) | best of phase 1 |
| 3 · estimator | I1 → I2 | Velocity head → + contrastive latent (2312.11460, 2202.05481) | best of phase 2 |
| 4 · beyond 3.44 m/s | A2 | Stage 2: command ceiling above 3.44, warm start (2609.13289) | phase 3 |
| | C2 / S1 | Speed-gated gallop pair reward / morphological symmetry (2605.27909, 2403.10723) | A2 |
| | S3 | Gait clock + temporal symmetry (2403.10723) | **xTerra's answer on the clock** |
| 5 · safety | T1 | CaT hard constraints (2403.18765) | best policy |

Within a phase, runs are independent and can run two at a time on the HPC's 2 A100s.

## Open decisions
1. **Ask xTerra:** can the evaluator and robot runtime supply a phase clock? (This decides experiment S3.)
2. **Coordinate with the teammate** working on ATRos/HIM on the shared HPC account, to avoid duplicate estimator runs.
