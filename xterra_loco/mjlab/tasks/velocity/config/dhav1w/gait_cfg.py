"""THE tuning file for ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Gait``. Edit values here only.

Every value carries its source: a run number (runs 1-22, ``IMPLEMENTATION_GUIDE.md``
section 10), a one-change test (``ABLATION_REPORT.md``), a playbook section
(``RETRAINING_PLAYBOOK.md``, "PB x.y") or a paper. Nothing here touches the robot:
masses, gains, action scales, limits and the 360-in / 16-out contract are fixed.

Five objects:

* ``CurriculumCfg``  the two-fold curriculum. Fold 1: per-axis command caps with a
  banded gate, behind a speed lock that waits for the robustness level ``rho``.
  Fold 2: the command generator (ramp, leash, lanes). Fold 3: ``rho`` widens
  payload COM, pushes and friction from easy values to ``RobustCfg``'s limits.
* ``RobustCfg``      how far randomisation goes, beyond the problem statement (PS).
  ``WIDE_ROBUST`` is the wider set to switch to once top speed is secure.
* ``RewardCfg``      reward weights and shapes (PB section 8 rules).
* ``DriftCfg``       world-frame tracking, the heading hold in the loop, the tight
  straight-line yaw term and symmetry (PB section 6.4-6.5).
* ``SimCfg``         decimation and physics step (policy at 50 Hz).
* ``PpoCfg``         the PPO settings that differ from the stock runner.

TensorBoard: ``Curriculum/twofold/*`` (cap_x, rho, speed_unlocked, hi_falls ...),
``Curriculum/drift/*`` (heading-hold correction, world-frame error, yaw gate).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass
class CurriculumCfg:
    # ---- hard limits ------------------------------------------------------------
    x_limit: float = 7.5  # run 9: past 7 m/s; realistic ceiling 7.1-7.3 (PB 2)
    x_reverse_limit: float = 2.0  # the official sweep goes to -2 m/s
    y_limit: float = 1.0
    yaw_limit: float = 2.0  # the official sweep goes to +-2 rad/s

    # ---- starting caps and steps --------------------------------------------------
    x_start: float = 1.0
    y_start: float = 0.5
    yaw_start: float = 0.5
    x_step: float = 0.2
    y_step: float = 0.1
    yaw_step: float = 0.1

    # ---- Fold 1: decisions ----------------------------------------------------------
    decision_interval_steps: int = 350  # 7 s, one command segment
    min_band_steps: int = 2000  # env-steps of top-band evidence per decision
    min_lo_steps: int = 500
    min_stand_steps: int = 500
    passes_to_expand: int = 2  # consecutive passing decisions before a step
    # Forward gate: pass if mean |err| <= max(rel * target, abs) on settled steps.
    x_up_rel: float = 0.14  # PB rule 10: 12-14 %; at 20 % the cap ran away (run 10b, run 12)
    x_up_abs: float = 0.15  # floor so low caps are not judged too strictly
    x_down_rel: float = 0.35
    x_down_abs: float = 0.30
    max_fall_frac: float = 0.15  # top-band episodes ending in a fall
    max_fall_frac_fast: float = 0.08  # above fast_cap_x: any fall scores zero on hardware (run 14)
    fast_cap_x: float = 3.4
    retreat_fall_frac: float = 0.30
    min_fall_episodes: int = 50
    lo_err_max: float = 0.25  # slow commands must not overspeed (mini-task 8.1)
    stand_speed_max: float = 0.25  # standing must not drift (mini-task 8.2)
    gate_max_terrain_row: int = 9
    gate_exclude_terrains: tuple[str, ...] = ("drop", "obstacles", "stairs")  # run 15: stairs too
    y_up_rel: float = 0.30
    y_up_abs: float = 0.10
    yaw_up_rel: float = 0.30
    yaw_up_abs: float = 0.15

    # ---- Fold 2: command generator ----------------------------------------------------
    accel_x_range: tuple[float, float] = (1.0, 4.0)  # m/s^2 per segment (S-Cheetah)
    accel_y: float = 2.0
    accel_yaw_range: tuple[float, float] = (1.0, 4.0)
    leash_frac: float = 0.75  # PB 4: 90 % made it worse
    leash_dv: float = 1.0  # m/s the command may lead the measured speed (ACS)
    dash_frac: float = 0.20  # instant full-stick starts; never remove (PB rule 13, run 19)
    dash_target_frac: tuple[float, float] = (0.7, 1.0)  # of cap_x
    delayed_yaw_frac: float = 0.5
    yaw_delay_s: tuple[float, float] = (1.0, 3.0)
    skate_frac: float = 0.10  # straight targets past rolling; only after the speed unlock (PB 13 stage B)
    skate_vx_range: tuple[float, float] = (3.6, 4.5)
    turn_frac: float = 0.10  # pure lateral / pure yaw lane; 20 % cost top speed (run 7)
    step_frac: float = 0.15  # segments that jump with no ramp or leash (run 20; ablation: +0.05 m/s)
    stop_frac: float = 0.08  # fast robots whose stick is released to zero (run 20)
    stop_min_vx: float = 3.5
    atcap_frac: float = 0.35  # share commanded at the top of the forward range (run 7)
    lowspeed_frac: float = 0.15  # slow commands thinned out otherwise (mini-task 8.1)
    probe_frac: float = 0.05  # a little above the cap, never certified
    # Speed-dependent caps: |w| <= max(floor, a_lat / |vx|); rollover with the +14 cm
    # payload at about 3.5 m/s^2 lateral, 3.0 for margin.
    yaw_lat_accel: float = 3.0
    yaw_cap_floor: float = 0.3
    vy_full_below: float = 1.5
    vy_fade_width: float = 2.0
    vy_min_scale: float = 0.2
    pin_pose_above_vx: float = 2.5  # the dash runs at nominal stance
    settle_accel: float = 1.5  # m/s^2 assumed when deciding a step is settled
    settle_margin_s: float = 1.5
    lo_band: tuple[float, float] = (0.15, 0.5)
    # Stairs column (run 15): commands stay low there; excluded from every gate.
    stairs_cmd_vx: tuple[float, float] = (-1.0, 1.5)
    stairs_cmd_vy: float = 0.5
    stairs_cmd_yaw: float = 0.5

    # ---- Fold 3: robustness level rho --------------------------------------------------
    # Robust first (runs 1-3, PB 5.1): speed is held at rho_full_before_cap_x while rho
    # rises; it unlocks at rho_unlock_at or after lock_max_decisions held decisions, and
    # latches. Terrain stays at row <= terrain_max_row_until_unlock until then.
    rho_first: bool = True
    rho_full_before_cap_x: float = 2.0
    rho_unlock_at: float = 0.8
    lock_max_decisions: int = 60  # about 875 iterations at 4096 envs x 24 steps
    rho_step: float = 0.025  # run 1 failed at 0.05 with terrain ramping at the same time
    terrain_max_row_until_unlock: int = 5
    rho_healthy_fall_frac: float = 0.12  # run 14
    rho_retreat_fall_frac: float = 0.25
    rho_min_cap_x: float = 2.0  # unused while rho_first (kept for rho_ceiling)
    rho_full_cap_x: float = 3.4
    # rho = 0 -> 1 endpoints. The rho = 1 ends are overwritten from RobustCfg.
    com_xy_range: tuple[float, float] = (0.025, 0.07)
    com_z_max_range: tuple[float, float] = (0.10, 0.14)
    push_force_lo_range: tuple[float, float] = (50.0, 250.0)  # N
    push_force_hi_range: tuple[float, float] = (120.0, 300.0)
    friction_lo_range: tuple[float, float] = (0.4, 0.25)
    friction_hi_range: tuple[float, float] = (1.0, 1.25)

    # ---- episode -------------------------------------------------------------------------
    episode_length_s: float = 14.0
    resampling_s: float = 7.0
    terrain_border_m: float = 110.0  # 7.5 m/s x 14 s = 105 m
    track_std_k: float = 0.25  # run 11: sharper speed kernel
    track_avg_std_ratio: float = 0.675

    @property
    def track_std_max_x(self) -> float:
        return self.track_std_k * self.x_limit

    @property
    def track_avg_std_max(self) -> float:
        return self.track_std_max_x * self.track_avg_std_ratio


@dataclass
class RobustCfg:
    """Randomisation, beyond the PS. COM, push and friction reach these at rho = 1."""

    payload_min_kg: float = 0.0  # run 20: 6 kg minimum cost speed
    payload_max_kg: float = 12.0  # PS: at least 10 kg
    payload_zero_frac: float = 0.40  # ablation: free (-0.01 / +0.02 m/s)
    com_xy_max: float = 0.07  # m either way; PS 0.07. Side COM drives drift (PB 6.1)
    com_z_max: float = 0.14  # m up; PS 0.14
    push_force_min: float = 250.0  # N for 0.1 s; PS 250 lateral
    push_force_max: float = 300.0
    friction_min: float = 0.25  # PB 7: 0.15 cost top speed; 0.3 still gives 1.7 m/s
    friction_max: float = 1.25  # Chamorro 2402.06143: high friction teaches grip-climbing
    obstacle_height_m: tuple[float, float] = (0.02, 0.10)  # PS: about 10 cm
    stairs_step_m: tuple[float, float] = (0.03, 0.12)  # run 15; leaderboard fall on 8-10 cm
    stairs_share: float = 0.10  # PB 7: about 10 % of robots
    gyro_noise: float = 0.05  # rad/s; 0.2 was far too high (BMI088 about 0.002); ablation: free
    stick_noise: float = 0.05  # radio jitter on the observed command; ablation: free
    soft_ground: bool = True  # contact time constant 0.02-0.08 s; free (ablation)
    soft_time_const: tuple[float, float] = (0.02, 0.08)  # Singh et al. arXiv 2504.13619
    # Grass rolling drag: the main speed cost (-0.26 m/s, ablation). OFF until a late
    # one-change test (stage E) shows no loss, then weak: Crr 0.02-0.03, 75 % hard ground.
    grass_drag: bool = False
    grass_crr: tuple[float, float] = (0.02, 0.03)  # Pytka et al., Sensors 2019
    grass_hard_frac: float = 0.75


WIDE_ROBUST = replace(RobustCfg(), com_xy_max=0.10, com_z_max=0.18, obstacle_height_m=(0.02, 0.12))


@dataclass
class RewardCfg:
    """Weights are per second (mjlab multiplies by dt). Rule numbers: PB section 8."""

    # ---- tracking: wide + linear kernels on every axis (rule 4) -----------------------
    w_track_x_lin: float = 0.3  # body-frame linear forward kernel, scale max(1, |cmd|+1)
    w_track_avg: float = 0.5
    w_track_y_lin: float = 1.2  # run 11: 0.8 -> 1.2
    w_track_yaw: float = 1.5  # run 5: exp kernel 1.0 -> 1.5
    w_track_yaw_lin: float = 3.0  # run 11: turning reached only 0.27 of 0.5 at 1.5
    yaw_std: tuple[float, float] = (0.3, 0.8)  # run 5: 0.1-0.25 gave no gradient
    w_filtered_tracking: float = 0.5  # AMP roller skating, arXiv 2607.10815
    filtered_alpha: float = 0.1
    w_low_speed_precision: float = 0.5  # run 5
    low_speed_sigma: float = 0.15
    low_speed_max_cmd: float = 3.0
    w_low_speed_linear: float = 4.0  # run 11: accuracy first, no speed cost (PB 5.4)
    low_speed_linear_scale: float = 1.0  # width = max(1 m/s, 0.3 |cmd|)
    low_speed_linear_scale_k: float = 0.3
    w_position_goal: float = 2.0  # Chamorro et al. arXiv 2402.06143
    goal_window_s: float = 2.0
    goal_sigma_m: float = 1.0
    goal_e_max_m: float = 5.0
    w_position_progress: float = 0.5
    position_progress_clip: float = 2.0
    w_stall: float = -1.0
    stall_speed: float = 0.1
    stall_dist: float = 0.5
    stall_cmd: float = 0.3

    # ---- speed past rolling (stage B / D) -------------------------------------------
    w_speed_beyond_rolling: float = 2.0  # run 6; pays nothing below 3.4 m/s commands
    v_roll: float = 3.2
    w_coordinated_stroke: float = 5.0  # run 14: mean over all four legs
    coord_v_max: float = 3.5
    coord_sigma_z: float = 0.8  # run 12
    coord_ramp: tuple[float, float] = (3.4, 4.0)
    coord_body_ramp: tuple[float, float] = (3.2, 3.8)
    w_stance_push: float = 0.3  # run 5
    push_v_max: float = 2.0
    push_wheel_speed: tuple[float, float] = (34.0, 40.0)
    push_min_cmd: float = 1.0
    w_stride_air: float = 0.25  # run 14
    stride_air_threshold_s: float = 0.10
    stride_air_max_s: float = 0.30
    stride_air_gate: tuple[float, float] = (3.0, 3.6)
    w_utility_swing: float = 0.5  # Bjelonic et al. arXiv 2010.06322
    lam_par: float = 0.20
    lam_perp: float = 0.10
    u_bar: float = 0.25
    w_neighbor_swing: float = -0.5
    w_diagonal_stroke: float = 0.2  # run 5
    diagonal_gate: tuple[float, float] = (3.0, 3.6)
    w_touchdown_slip: float = -0.02  # run 1 (skate): -0.05 punished the lifts skating needs
    touchdown_slip_clip: float = 3.0
    touchdown_min_air_s: float = 0.05
    touchdown_gate: tuple[float, float] = (2.0, 3.0)

    # ---- nominal wheel velocity (Yang et al. arXiv 2601.10723, eq. 3) ------------------
    # Differential-drive wheel speeds (v_x - y_i w_z) / R as a prior on the wheel targets:
    # yaw by wheel-speed difference, equal speeds on straight commands. Their ablation
    # without it tracked forward speed and yaw rate worse. Fades out past rolling.
    w_wheel_nominal: float = 0.5
    wheel_nominal_sigma: float = 5.0  # rad/s, one wheel action unit (0.43 m/s at the rim)
    wheel_nominal_fade: tuple[float, float] = (3.0, 3.6)  # m/s of forward command

    # ---- motor abuse and safety (rule 11) --------------------------------------------------
    w_joint_stop: float = -5.0  # run 8: moved the stroke from knee to thigh
    joint_stop_margin: float = 0.1
    w_joint_overspeed: float = -2.0  # run 8
    overspeed_frac: float = 0.9
    # Yang et al. arXiv 2601.10723 (Table II): collision -2 per body part in contact. Self
    # contact is counted on the leaderboard (thigh on base at a 3.0 m/s command, PB 7);
    # hip / thigh / calf / trunk corners on the terrain started the stairs flips (run 15).
    w_self_collision: float = -2.0
    w_body_contact: float = -2.0
    fall_termination_deg: float = 70.0  # hardware trip
    w_fall: float = -250.0  # x dt 0.02 = -5 per fall
    w_alive: float = 0.5  # rule 3: SKATER 0.15, AMP skating 0.5
    w_stopping_speed: float = -1.0  # run 20: the only setting that stops at both loads
    stand_still_scale: float = 15.0  # run 20; free but did not improve the pose (ablation)

    # ---- posture, smoothness, efficiency -------------------------------------------------
    w_hip_dev: float = -0.4
    w_base_height: float = -15.0
    hip_relax_at_speed: float = 0.5  # run 3: 0.9 let the legs close in and roll over
    speed_gate: tuple[float, float] = (2.5, 3.4)  # anti-lift terms relax over these commands
    relax_air_dwell: float = 0.9
    relax_touchdown: float = 0.9
    relax_grf: float = 0.5
    relax_joint_pos_moving: float = 0.8
    stall_relax: float = 0.85  # step onto obstacles at low speed
    stall_relax_hold_s: float = 0.30
    stall_relax_speed: float = 0.20
    air_dwell_agility_relax: float = 0.8  # run 6: sidestepping needed four penalties relaxed
    agility_vy_ref: float = 0.4
    agility_relax_hip: float = 0.8
    agility_relax_joint_pos: float = 0.7
    agility_relax_touchdown: float = 0.8
    agility_relax_utility: float = 0.8
    smoothness_scale: float = 0.75  # run 2
    action_relax: float = 0.6  # run 13: eased above 4 m/s commands only
    action_relax_ramp: tuple[float, float] = (4.0, 5.5)
    ang_vel_xy_k: float = 3.0
    ang_vel_xy_ramp: tuple[float, float] = (2.0, 5.0)
    w_stance_width: float = -1.0  # SKATER arXiv 2601.04948
    stance_near_m: float = 0.30
    stance_far_m: float = 0.55
    w_cot: float = -0.4  # cost of transport is judged
    cot_v_floor: float = 0.5
    cot_clip: float = 3.0
    cot_cmd_ramp: tuple[float, float] = (3.5, 4.5)  # run 6: eased per robot by its command
    cot_dip_scale: float = 0.3
    cot_phase_caps: tuple[float, float, float] = (3.0, 3.4, 5.0)
    robot_mass_kg: float = 22.914


@dataclass
class DriftCfg:
    """PB 6.5: drift measures on from iteration 0."""

    # World-frame vector velocity tracking (PB 6.4): e = v_w - R(psi_ref) cmd_xy.
    w_world_exp: float = 2.5  # replaces the body-frame x / y exp kernels (1.0 + 1.5)
    world_std_k: float = 0.25
    world_std_min: float = 0.3
    world_std_max: float = 1.875
    w_world_lin: float = 1.0
    world_lin_v_floor: float = 1.0
    # Yaw gate k on |e|: lo / hi = abs + rel * |cmd_xy| m/s (2.05 / 4.1 at 7 m/s).
    gate_lo_abs: float = 0.3
    gate_lo_rel: float = 0.25
    gate_hi_abs: float = 0.6
    gate_hi_rel: float = 0.5
    # Heading hold in the loop (PB 6.3, 6.5 item 2; Rudin et al. arXiv 2109.11978): the
    # same PI correction as the deployed wrapper, on the yaw-rate command the policy sees,
    # from an IMU-only heading estimate (exact Euler rate from gyro and gravity).
    heading_hold: bool = True
    hh_kp: float = 2.0
    hh_ki: float = 0.5
    hh_limit: float = 0.3  # rad/s
    hh_deadband: float = 0.1  # rad/s of driver yaw; above stick_noise so jitter keeps it on
    hh_min_speed: float = 0.3  # m/s commanded
    # Tight straight-line yaw term (PB 6.5 item 3): exp(-(wz_f - cmd_wz_f)^2 / sigma^2)
    # on the yaw rate filtered over tau, only when the driver commands no turn, paid in
    # full only at >= speed_ratio of the commanded speed (rule 5), not gated by k.
    w_straight_yaw: float = 2.5  # run 22 weight for its straight-line term
    straight_sigma: float = 0.05  # rad/s: the measured bias is about 0.04 (PB 6.1)
    straight_tau_s: float = 1.0
    straight_speed_ratio: float = 0.85
    straight_ramp: tuple[float, float] = (0.3, 0.6)  # m/s: every speed (rule 6)
    # Left-right mirror data augmentation from scratch (Mittal et al. arXiv 2403.04359;
    # Su et al. arXiv 2403.17320). Safe from scratch; collapsed only on a lopsided donor.
    symmetry: bool = True


@dataclass
class SimCfg:
    """Physics stepping. The policy runs at 50 Hz (PS): decimation x sim_dt = 0.02 s."""

    decimation: int = 2  # README 6: "Keep decimation at 2 or 4. We use 2." (starter code: 4 at 0.005 s)
    sim_dt: float = 0.01  # s; the checks also run 0.0005 and 0.005 / 0.01 s (PB 3.2)


@dataclass
class PpoCfg:
    entropy_coef: float = 0.005  # rule 2: start near 0.005, lower it when std climbs
    std_max: float = 2.0  # skate runner cap; with no cap wheel std reached 84
    save_interval: int = 100
    num_steps_per_env: int = 24


@dataclass
class GaitCfg:
    curriculum: CurriculumCfg = field(default_factory=CurriculumCfg)
    robust: RobustCfg = field(default_factory=RobustCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    drift: DriftCfg = field(default_factory=DriftCfg)
    sim: SimCfg = field(default_factory=SimCfg)
    ppo: PpoCfg = field(default_factory=PpoCfg)


GAIT = GaitCfg()
