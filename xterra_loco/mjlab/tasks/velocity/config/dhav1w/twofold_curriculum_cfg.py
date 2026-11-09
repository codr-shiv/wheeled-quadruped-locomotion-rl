"""THE tuning file for the two-fold curriculum task. Edit values here only.

Two config objects:

* ``TwoFoldCurriculumCfg`` -- the command curriculum (our part).
  Fold 1 (range curriculum, after S-Cheetah / Paper 4): independent forward,
  lateral and yaw ranges that widen when tracking near their edge is good.
  Patched with a banded gate (the top band must track AND the slow band and
  standing must not regress), absolute+relative thresholds, consecutive passes,
  retreat on failure, and a speed-dependent yaw cap.
  Fold 2 (command generator): commands ramp toward a target at a randomized
  acceleration (Paper 4); in most envs the forward command is leashed to the
  robot's actual speed (Paper 1's ACS); some envs get unleashed ramps or a
  standing-start step (the hardware dash, driven from a radio stick); the yaw
  target can start after a random delay (Paper 4).
  Fold 3 (robustness): payload COM, push force and friction width widen with a
  level ``rho`` that only advances while the speed gate is healthy.

* ``CommonFixesCfg`` -- environment fixes shared with any curriculum (rewards,
  terminations, self-collision, disturbances, terrain). Each has a flag so it
  can be ablated, and each cites the evidence it rests on.

How to read a run in TensorBoard (``Curriculum/twofold/*``):
  cap_x           forward command ceiling unlocked so far (the main curve).
  hi_err / hi_tgt  mean |target - v| and mean target in the top band.
  hi_falls        fall fraction of episodes that reached the top band.
  lo_err          mean slow-command error (overspeed watch).
  stand_speed     mean speed while commanded to stand.
  rho             robustness level (0 = xTerra's original DR, 1 = full PS).
If cap_x stalls just below 3.4 m/s, the robot is at the wheel ceiling: look at
hi_err (it should still pass up to ~4.5 m/s while rolling) and at whether the
speed-gated anti-lift terms are active (Episode_Reward/wheel_air_dwell).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TwoFoldCurriculumCfg:
    # ---- hard limits (the range never passes these) --------------------------
    # 6.0 m/s: above xTerra's 5.54 m/s reference policy. Rolling alone stops at
    # 3.44 m/s (40 rad/s x 0.086 m); the rest must come from the legs.
    x_limit: float = 7.5  # run 9: 6.0 -> 7.5 (goal: past 7 m/s)
    x_reverse_limit: float = 2.0  # reverse grows with cap_x up to this (eval sweeps -2)
    y_limit: float = 1.0
    yaw_limit: float = 2.0  # eval sweeps +-2 rad/s; the yaw gate decides if we get there

    # ---- starting caps ------------------------------------------------------
    x_start: float = 1.0
    y_start: float = 0.5
    yaw_start: float = 0.5

    # ---- steps --------------------------------------------------------------
    x_step: float = 0.2
    y_step: float = 0.1
    yaw_step: float = 0.1

    # ---- decision cadence (Fold 1) -------------------------------------------
    # 350 control steps = 7 s = one command segment (the mini-task value).
    decision_interval_steps: int = 350
    min_band_steps: int = 2000  # env-steps of top-band evidence per decision
    min_lo_steps: int = 500
    min_stand_steps: int = 500
    passes_to_expand: int = 2  # consecutive passing decisions before a step

    # ---- forward gate (top band) ----------------------------------------------
    # Pass if mean|err| <= max(rel * mean_target, abs). The mini-task's at-cap
    # error floor was 16-21% measured over whole episodes (transients included);
    # here only settled steps count, so 20% is the same bar with margin.
    # The absolute floor keeps low caps from being judged unfairly strictly
    # (mini-task 8.4: a relative-only bar stalled at 0.26-0.30 vs 0.25).
    x_up_rel: float = 0.14  # run 10b: 0.20 -> 0.12 (the cap raced ahead of the robot); run 12: 0.14 so it cannot stall at 5.8
    x_up_abs: float = 0.15
    x_down_rel: float = 0.35
    x_down_abs: float = 0.30
    max_fall_frac: float = 0.15  # top-band episodes ending in a fall (MT + grid)
    # Stricter fall limit once cap_x reaches fast_cap_x (any fall on hardware
    # scores zero). Equal to max_fall_frac here, so TwoFold is unchanged.
    max_fall_frac_fast: float = 0.15
    fast_cap_x: float = 3.4
    retreat_fall_frac: float = 0.30
    min_fall_episodes: int = 50  # top-band episodes needed before a fall rate counts
    # Regression guards (mini-task 8.1 / 8.2): the cap must not rise while slow
    # commands overspeed or standing drifts.
    lo_err_max: float = 0.25  # m/s, mean |err| on 0.15-0.5 m/s commands
    stand_speed_max: float = 0.25  # m/s, mean |v_xy| while commanded zero
    # Gate evidence only from easier ground (as the grid branch does).
    gate_max_terrain_row: int = 9
    gate_exclude_terrains: tuple[str, ...] = ("drop", "obstacles")

    # ---- lateral / yaw gates ---------------------------------------------------
    y_up_rel: float = 0.30
    y_up_abs: float = 0.10
    yaw_up_rel: float = 0.30
    yaw_up_abs: float = 0.15

    # ---- Fold 2: command generator --------------------------------------------
    accel_x_range: tuple[float, float] = (1.0, 4.0)  # m/s^2, sampled per segment
    accel_y: float = 2.0  # m/s^2
    accel_yaw_range: tuple[float, float] = (1.0, 4.0)  # rad/s^2
    leash_frac: float = 0.75  # envs whose forward command is leashed (ACS)
    leash_dv: float = 1.0  # m/s; Paper 1 uses 1.0
    dash_frac: float = 0.20  # episode-start envs given a standing-start step
    dash_target_frac: tuple[float, float] = (0.7, 1.0)  # of cap_x
    delayed_yaw_frac: float = 0.5
    # Skate-practice lane (0 here; the skate task turns it on): this share of
    # moving envs gets a straight-line target above the rolling limit from
    # iteration 0, leashed to the robot's speed. Excluded from every gate (like
    # the probe lane), so its falls never hold back rho or the cap.
    skate_frac: float = 0.0
    skate_vx_range: tuple[float, float] = (3.6, 4.5)
    # Turn lane (0 here; the skate task sets it): pure lateral or pure yaw
    # targets for this share of moving envs, counted in the y / yaw gates.
    turn_frac: float = 0.0
    # Run 20: share of segments whose command jumps with no ramp or leash, and share of
    # robots above stop_min_vx whose stick is released to zero. Set by the skate task.
    step_frac: float = 0.0
    stop_frac: float = 0.0
    stop_min_vx: float = 3.5
    yaw_delay_s: tuple[float, float] = (1.0, 3.0)
    # Speed-dependent yaw cap: |w| <= max(floor, a_lat / |vx|). Quasi-static
    # rollover with the +14 cm payload: g * 0.198 m half-track / ~0.55 m COM
    # height ~= 3.5 m/s^2, below the friction limit (0.6 g = 5.9). 3.0 = margin.
    yaw_lat_accel: float = 3.0
    yaw_cap_floor: float = 0.3
    # Lateral is judged at low speed only; at speed it needs stepping.
    vy_full_below: float = 1.5  # m/s of |vx|
    vy_fade_width: float = 2.0
    vy_min_scale: float = 0.2
    # Pin the base-pose command to nominal at speed: the dash runs at nominal
    # stance, and a -0.30 m crouch command at 5 m/s is not a useful target.
    pin_pose_above_vx: float = 2.5
    # Scoring: count a step only after the ramp could have finished.
    settle_accel: float = 1.5  # m/s^2 assumed for the settle time
    settle_margin_s: float = 1.5
    lo_band: tuple[float, float] = (0.15, 0.5)

    # ---- Fold 3: robustness level rho ------------------------------------------
    rho_min_cap_x: float = 2.0  # rho starts once the policy is competent
    rho_full_cap_x: float = 3.4  # rho may reach 1 only once cap_x reaches rolling top speed
    rho_step: float = 0.05
    rho_healthy_fall_frac: float = 0.10
    rho_retreat_fall_frac: float = 0.25
    # Robust first (off here, on in the skate task): rho rises to 1 on healthy
    # decisions regardless of speed, and cap_x may not expand past
    # rho_full_before_cap_x until rho == 1. Speed is then earned under the full
    # problem-statement randomisation.
    rho_first: bool = False
    rho_full_before_cap_x: float = 2.0
    # Anti-stall (skate task): speed unlocks once rho >= rho_unlock_at, or after
    # lock_max_decisions decisions held at the lock, whichever comes first. The
    # unlock latches, so a later rho retreat does not lock speed again. rho
    # itself keeps rising to 1 afterwards. 0 disables the timeout.
    rho_unlock_at: float = 1.0
    lock_max_decisions: int = 0
    # rho = 0 reproduces xTerra's payload COM band; rho = 1 is the PS band.
    com_xy_range: tuple[float, float] = (0.025, 0.07)
    com_z_max_range: tuple[float, float] = (0.10, 0.14)
    push_force_lo_range: tuple[float, float] = (50.0, 150.0)  # N, at rho 0 -> 1
    push_force_hi_range: tuple[float, float] = (120.0, 300.0)  # PS: 250 N
    friction_lo_range: tuple[float, float] = (0.3, 0.15)
    friction_hi_range: tuple[float, float] = (1.2, 1.5)

    # ---- environment -------------------------------------------------------------
    episode_length_s: float = 14.0
    resampling_s: float = 7.0
    # 7.5 m/s x 14 s = 105 m; an edge-row spawn has 12 m + border to the world edge.
    terrain_border_m: float = 110.0  # run 9: 7.5 m/s x 14 s = 105 m

    # ---- tracking-reward values tied to the HARD limit --------------------------
    # std = clip(k |cmd|, std_min, std_max) never reaches std_max while
    # |cmd| <= x_limit, so a static value tied to the limit keeps the kernel
    # alive everywhere (cfg warning in phase1_highspeed_env_cfg.py).
    track_std_k: float = 0.25  # run 11: 0.4 -> 0.25, sharper reward near the commanded speed
    track_avg_std_ratio: float = 0.675

    @property
    def track_std_max_x(self) -> float:
        return self.track_std_k * self.x_limit

    @property
    def track_avg_std_max(self) -> float:
        return self.track_std_max_x * self.track_avg_std_ratio


@dataclass
class CommonFixesCfg:
    # ---- leg propulsion: speed-gated anti-lift terms -----------------------------
    # Above 3.44 m/s only leg strokes add speed, and a stroke needs a short wheel
    # air phase. These terms are scaled by 1 - relax * ramp(|cmd_vx|; lo, hi).
    # Gated on the COMMAND, so they stay at full strength at low speed.
    speed_gate: bool = True
    speed_gate_lo: float = 2.5
    speed_gate_hi: float = 3.4
    relax_air_dwell: float = 0.9
    relax_touchdown: float = 0.9
    relax_grf: float = 0.5
    relax_joint_pos_moving: float = 0.8

    # ---- reward fixes from the mini-task ----------------------------------------
    progress_capped_to_cmd: bool = True  # MT bug: overspeed paid more than tracking
    yaw_lin: bool = True
    w_yaw_lin: float = 1.0
    yaw_lin_scale: float = 1.0
    x_lin_percmd: bool = True  # scale = max(1, |cmd_x| + 1): stronger slow pull (MT 8.1)
    cot_penalty: bool = True
    w_cot: float = -0.4  # ~= MT's validated -1e-3/W at 1.5 m/s, but per metre
    cot_v_floor: float = 0.5
    cot_clip: float = 3.0
    robot_mass_kg: float = 22.914
    fall_termination_deg: float = 70.0  # hardware safety trip
    w_fall: float = -250.0  # x dt 0.02 = -5 per fall (MT: -0.5 let falling pay)
    w_hip_dev: float = -0.4
    w_base_height: float = -15.0
    clamps: bool = True

    # ---- self-collision (eval counts it; training had it disabled) ----------------
    self_collision: bool = True
    w_self_collision: float = -1.0

    # ---- disturbances ---------------------------------------------------------------
    # Replace 1-3 s velocity kicks with the PS push: a horizontal force for 0.1 s,
    # applied 0.1 m above the trunk COM (payload height), mostly lateral.
    push_impulse: bool = True
    push_cooldown_s: tuple[float, float] = (4.0, 8.0)
    push_duration_s: tuple[float, float] = (0.08, 0.12)
    push_lateral_frac: float = 0.7
    push_offset_z: float = 0.1
    friction_reset_mode: bool = True  # so rho can widen it during training

    # ---- terrain ----------------------------------------------------------------------
    terrain: bool = True
    slope_deg: float = 20.0
    drop_range_m: tuple[float, float] = (0.1, 0.3)  # team decision: no 2 m cliff
    obstacle_height_m: tuple[float, float] = (0.02, 0.10)  # PS: ~10 cm obstacles
    tracking_terrain_curriculum: bool = True


@dataclass
class SkateCfg:
    """The skate task: TwoFold plus leg-propulsion and obstacle terms.

    Task ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-Skate``. Terms live in
    ``mdp/skate_rewards.py``; the reasoning is in section 8 of
    HIGH_SPEED_LOCOMOTION_IMPLEMENTATION_PLAN.md. Every term has a flag for
    ablation. Weights are per second (mjlab multiplies by dt).

    TensorBoard: ``Episode_Reward/leg_utility_swing`` turning positive means
    legs step when out of reach; ``stance_leg_push`` rising above 0 needs
    commands past ~3 m/s, so it stays 0 until cap_x gets there.
    """

    # ---- Bjelonic 2010.06322: kinematic leg utility --------------------------
    # u = 1 - sqrt((ex/lam_par)^2 + (ey/lam_perp)^2), e = axle offset from the
    # default-stance axle position in the base frame. Leg reach along x at the
    # 0.35 m stance depth is ~0.3 m, so u hits 0 at 0.20 m of sweep.
    utility: bool = True
    lam_par: float = 0.20  # m, along the rolling direction (base x)
    lam_perp: float = 0.10  # m, lateral
    u_bar: float = 0.25  # swing threshold
    w_utility_swing: float = 0.5
    neighbor_rule: bool = True
    w_neighbor_swing: float = -0.5
    # Pays a diagonal pair (FL+RR / FR+RL) airborne together, ramping in over
    # 3.0 -> 3.6 m/s forward command: the trot that neighbor_swing allows.
    diagonal_stroke: bool = True
    # Run 4: halved (0.2 -> 0.1) so the policy picks its own gait at speed;
    # the dense speed term below pays any gait equally.
    w_diagonal_stroke: float = 0.2  # run 5: back to run 3's value (skill retention)
    diagonal_gate: tuple[float, float] = (3.0, 3.6)

    # ---- ours: stance stroke past the rolling ceiling ------------------------
    stance_push: bool = True
    w_stance_push: float = 0.3  # run 5: back to run 3's value (skill retention)
    push_v_max: float = 2.0  # m/s rearward axle speed that saturates the term

    # ---- Chamorro 2402.06143: position-based task -----------------------------
    position_goal: bool = True
    w_position_goal: float = 2.0
    goal_window_s: float = 2.0  # T_r: paid in the last T_r s of each segment
    goal_sigma_m: float = 1.0  # paper: 1 / (1 + |e|^2)
    goal_e_max_m: float = 5.0  # clip on the accumulated error
    stall: bool = True
    w_stall: float = -1.0
    stall_speed: float = 0.1  # m/s (paper)
    stall_dist: float = 0.5  # m behind the goal (paper)
    stall_cmd: float = 0.3  # m/s: only when moving is commanded

    # ---- stepping at low speed: relax the anti-lift penalty while stalled ----
    # xr.wheel_air_dwell already implements this; these are its parameters.
    stall_relax: float = 0.85
    stall_relax_hold_s: float = 0.30
    stall_relax_speed: float = 0.20  # m/s projected speed counted as stalled

    # ---- swizzle: hip posture penalty relaxed at speed ------------------------
    # Uses CommonFixesCfg.speed_gate_lo/hi (2.5 -> 3.4 m/s command).
    hip_gate: bool = True
    # Run 3: at 0.9 the legs closed in at speed and the robot rolled over.
    relax_hip: float = 0.5

    # ---- Chamorro: high friction teaches non-transferable grip-climbing --------
    friction_hi_range: tuple[float, float] = (1.2, 1.25)  # TwoFold default (1.2, 1.5)

    # ---- robustness before speed (problem statement operating conditions) -----
    # PS: payload >= 10 kg on top, COM +-7 cm xy / +14 cm z, 250 N x 0.1 s push,
    # unknown friction, ~10 cm obstacles. COM, push and friction reach the PS
    # values at rho = 1 (TwoFoldCurriculumCfg ranges); payload mass is full from
    # the start. Speed past rho_full_before_cap_x waits for rho = 1.
    robust_first: bool = True
    rho_full_before_cap_x: float = 2.0
    # Run 1: rho 0 -> 0.8 in ~700 iterations while the terrain level climbed
    # 0.9 -> 8.2 at the same time; reward fell at every check. One ramp at a
    # time now: half the rho step, and terrain held at row <= 5 (of 20) until
    # speed unlocks.
    rho_step: float = 0.025
    terrain_max_row_until_unlock: int = 5
    # Never stall at the lock overnight: unlock at rho 0.8, or after 60 held
    # decisions (~875 iterations at 4096 envs x 24 steps), whichever is first.
    rho_unlock_at: float = 0.8
    lock_max_decisions: int = 60
    rho_healthy_fall_frac: float = 0.12  # rho keeps rising up to 12 % top-band falls (TwoFold: 0.10)

    # ---- skate-practice lane: practise strokes from iteration 0 ----------------
    # 10 % of moving envs get 3.6-4.5 m/s straight-line targets (leashed: the
    # command leads the robot's actual speed by at most 1 m/s). Their CoT
    # penalty uses cot_dip_scale. Excluded from every curriculum gate.
    skate_frac: float = 0.10
    skate_vx_range: tuple[float, float] = (3.6, 4.5)
    payload_max_kg: float = 12.0  # added to the 7.312 kg trunk; PS minimum 10 kg + margin
    payload_min_kg: float = 0.0  # run 20: 6 cost speed; run 21: 0
    payload_zero_frac: float = 0.40  # run 21: 0.40, unloaded top speed stays practised
    max_fall_frac_fast: float = 0.08  # forward gate above fast_cap_x (3.4 m/s)

    # ---- dense rewards ----------------------------------------------------------
    # Potential-based shaping on the Chamorro position error: (|e|_prev - |e|)/dt,
    # paid every step, so catching up after an obstacle is rewarded at once.
    position_progress: bool = True
    w_position_progress: float = 0.5
    position_progress_clip: float = 2.0  # m/s
    # stance_leg_push gate: per-wheel speed ramp. The stroke only pays on a
    # grounded wheel near its 40 rad/s limit, i.e. when the wheel cannot push.
    push_wheel_speed: tuple[float, float] = (34.0, 40.0)  # rad/s
    push_min_cmd: float = 1.0  # m/s forward command

    # ---- cost of transport: eased while skating is discovered --------------------
    # CoT weight x scale(cap_x): 1 up to 3.0 m/s, down to cot_dip_scale at 3.4,
    # back to 1 at 5.0. Rolling stays efficient; strokes are cheap while learned.
    cot_phase: bool = True
    # Run 6: ease CoT per robot by its own forward command instead of by the
    # global cap (full price up to 3.5 m/s, x cot_dip_scale at 4.5 m/s and up).
    cot_by_command: bool = True
    cot_cmd_ramp: tuple[float, float] = (3.5, 4.5)
    cot_dip_scale: float = 0.3
    cot_phase_caps: tuple[float, float, float] = (3.0, 3.4, 5.0)

    # ---- landing: a wheel should touch down spinning at ground speed -------------
    # Above 45 rad/s (3.87 m/s rolling) the wheel motor can only brake, so a
    # grounded hub must stay slow while the body is fast; a slipping landing
    # wastes energy and jolts the trunk.
    touchdown_slip: bool = True
    # Run 1 (skate_overnight): at -0.05, counting every landing, this became the
    # fastest-growing penalty (-0.10 -> -0.32) as terrain got rougher, punishing
    # bounces and the very lifts skating needs. Now: lower weight, only landings
    # after >= 0.05 s of air (real strides), ramped in from 2.0 to 3.0 m/s.
    w_touchdown_slip: float = -0.02  # x (sum over wheels of |slip| m/s at touchdown) / dt
    touchdown_slip_clip: float = 3.0
    touchdown_min_air_s: float = 0.05
    touchdown_gate: tuple[float, float] = (2.0, 3.0)
    wheel_radius: float = 0.086

    # ---- stride air time (legged_gym feet_air_time; Rapid Locomotion) ---------
    # At touchdown pays clamp(t_air - 0.10, 0, 0.30) s, ramped in over 3.0 -> 3.6
    # m/s forward command: real recovery strides, not micro-hops or hanging.
    stride_air: bool = True
    w_stride_air: float = 0.25  # run 14: 0.5 -> 0.25, 53 % of the time at 7 m/s no wheel was down
    stride_air_threshold_s: float = 0.10
    stride_air_max_s: float = 0.30
    stride_air_gate: tuple[float, float] = (3.0, 3.6)

    # ---- smoothness penalties x this factor ----------------------------------
    # Run 1: smoothness + action-rate penalties grew to ~-1.0/s, as large as the
    # main tracking term, so the reward was dominated by penalties. Validated
    # high-speed recipes keep them ~1-5 % of tracking (Rapid Locomotion: action
    # rate -2e-4 vs tracking +0.02). Halved here; leg and wheel groups alike.
    # Run 2: with x0.5 the action std rose fastest (0.55 -> 0.78 in 300
    # iterations); the entropy fix is in rl_cfg.dhav1w_skate_ppo_runner_cfg.
    # 0.75 keeps part of the cut while restoring some pressure against jitter.
    smoothness_scale: float = 0.75
    # Run 13: leg action_rate/smoothness eased at high forward commands, so a faster
    # stroke is not charged at full price. Below action_relax_ramp[0] nothing changes.
    action_relax: float = 0.6
    action_relax_ramp: tuple[float, float] = (4.0, 5.5)

    # ---- alive bonus (both PPO skating papers: SKATER 0.15, AMP skating 0.5) --
    # Run 1 ended with a negative mean reward per step; then ending an episode
    # early (a fall) stops a stream of negative reward, which works against the
    # fall penalty. A constant bonus keeps every surviving step positive.
    # ---- stance width (SKATER / AMP roller skating feet too near / too far) -----
    stance_width: bool = True
    w_stance_width: float = -1.0  # per pair, saturating; default width 0.395 m
    stance_near_m: float = 0.30
    stance_far_m: float = 0.55

    # ---- dense speed above rolling (run 4) ---------------------------------
    # clamp((v - 3.2)/(cmd - 3.2), 0, 1) for commands > 3.4 m/s: linear credit
    # for every m/s past rolling speed, capped at the command.
    speed_beyond_rolling: bool = True
    w_speed_beyond_rolling: float = 2.0  # run 6: 1.0 -> 2.0, stronger pull past 5 m/s
    v_roll: float = 3.2

    # ---- lateral and yaw (run 5) ------------------------------------------------
    # xTerra's evaluator on run 4's best (iteration 5,900): ~0 m/s sideways at
    # every lateral command and 0.0-0.2 rad/s at yaw commands up to 2 rad/s; the
    # y / yaw caps never left their starting +-0.5. Cause: the y and yaw exp
    # kernels had std_max 0.25 / std_min 0.1, so a robot not moving sideways at a
    # 0.5 m/s command scored exp(-(0.5/0.2)^2) ~ 0.002: no gradient at all.
    lateral_yaw: bool = True
    y_std_min: float = 0.3
    y_std_max: float = 0.5
    yaw_std_min: float = 0.3
    yaw_std_max: float = 0.8
    w_track_y: float = 1.5  # exp kernel (was 1.0)
    w_track_y_lin: float = 1.2  # linear kernel (was 0.3; run 11: 0.8 -> 1.2)
    w_track_yaw: float = 1.5  # exp kernel (was 1.0)
    w_track_yaw_lin: float = 3.0  # linear kernel (was 1.0; run 11: 1.5 -> 3.0, turning reached only 0.27 of 0.5)
    # Sideways motion with non-steerable wheels needs stepping: relax the wheel
    # air-dwell penalty more under lateral / yaw commands (was 0.5 at |vy| 0.7).
    air_dwell_agility_relax: float = 0.8
    air_dwell_vy_ref: float = 0.4
    # Run 6: run 5 still had 0 m/s sideways. Hip deviation, joint-pose, wheel
    # touchdown and the "needless step" part of leg utility were relaxed only by
    # FORWARD speed, so a sidestep paid four penalties. Relax them by the
    # lateral / yaw command too (agility = |vy|/0.4 + |wz|/2.0, clamped to 1).
    agility_relax_hip: float = 0.8
    agility_relax_joint_pos: float = 0.7
    agility_relax_touchdown: float = 0.8
    agility_relax_utility: float = 0.8
    # A lane of pure lateral / pure yaw commands, so they are practised and the
    # y / yaw gates get evidence. Share of moving envs, per resample.
    # Run 7: 0.20 -> 0.10. In run 6 sideways was learned (0 -> 0.46 m/s by
    # iteration 6,900) but measured max speed slid 4.92 -> ~4.7 m/s while 20 %
    # of the fleet practised turning/sideways; the share goes to the at-cap lane.
    turn_lane_frac: float = 0.10
    # Share of envs commanded at the top of the forward range (phase1: 0.25).
    atcap_frac: float = 0.35

    # ---- low-speed precision (run 5) ---------------------------------------------
    # Measured 14 % slow at 1-3 m/s commands. exp(-(|e_xy| / 0.15)^2) for command
    # speeds 0.1-3.0 m/s: sharp credit for hitting slow commands exactly.
    low_speed_precision: bool = True
    w_low_speed_precision: float = 0.5
    low_speed_sigma: float = 0.15
    low_speed_max_cmd: float = 3.0

    # ---- run 8: linear low-speed tracking ------------------------------------------
    # Run 7 still ran ~13 % slow at 1-5 m/s (2.31 at a 3 m/s command): the exp
    # kernels are flat near the target and low_speed_precision (sigma 0.15) is
    # dead beyond ~0.3 m/s of error. clamp(1 - |e_xy| / scale, 0, 1) pays the same
    # for every 0.1 m/s closed, for commands 0.1-4.0 m/s.
    low_speed_linear: bool = True
    # Run 9: every speed (max_cmd = the speed limit), weight 1.0 -> 2.0. A 5 m/s
    # command reached only 4.41 at run 8's 7,200; width = max(1 m/s, 0.3 |cmd|)
    # keeps a slope when a high command is far off target.
    w_low_speed_linear: float = 4.0  # run 11: 2.0 -> 4.0, accuracy first
    low_speed_linear_scale: float = 1.0  # m/s: width floor
    low_speed_linear_scale_k: float = 0.3  # width grows with the command above 3.3 m/s
    low_speed_linear_max_cmd: float = 7.5  # run 8: 4.0

    # ---- run 9: thigh stroke ----------------------------------------------------
    # Pays the rearward hub speed the THIGH produces on a grounded wheel at its
    # speed limit (see skate_rewards.thigh_stroke), for commands ramping in over
    # thigh_stroke_ramp. The calf caps skating near 4.9 m/s; the thigh can sweep
    # the hub at over 4 m/s, which a 7 m/s run needs (7 - 3.44 = 3.56 m/s).
    # Run 10: OFF. It paid the thigh's share alone, and at 6 m/s the front knees
    # pushed the hub forward against the thigh for 57-74 % of stance.
    thigh_stroke: bool = False
    w_thigh_stroke: float = 0.5
    thigh_stroke_v_max: float = 3.0  # m/s of thigh-driven sweep that saturates the term
    thigh_stroke_ramp: tuple[float, float] = (3.4, 4.0)

    # ---- run 10: coordinated stroke (thigh + knee together) ------------------------
    # Pays the hub's REAL rearward speed relative to the body (all leg joints
    # together) on a grounded wheel at its limit, discounted by exp(-(v_z/0.3)^2)
    # so the sweep has to run flat along the ground. A thigh swing the knee
    # cancels earns nothing. The joint-stop and calf-overspeed penalties still
    # steer the work from the knee to the thigh.
    coordinated_stroke: bool = True
    w_coordinated_stroke: float = 5.0  # run 13: 2.5; run 14: 5.0 with the mean over all four legs
    coord_v_max: float = 3.5  # m/s of rearward hub sweep that saturates the term
    coord_sigma_z: float = 0.8  # run 12: 0.3 -> 0.8 (measured 0.5 m/s RMS left the term at ~0)
    coord_ramp: tuple[float, float] = (3.4, 4.0)
    coord_body_ramp: tuple[float, float] = (3.2, 3.8)  # body speed: past rolling, a sweep is real

    # ---- run 8: joint stops and joint speed (physics untouched) -----------------
    # At a 6 m/s command the calves (no-load 9.52 rad/s, half the thigh's 19.03)
    # ran at 102-127 % of no-load and pressed into the straight-leg stop, while
    # the thighs had about 2x speed headroom. Top speed stalled at ~4.9 m/s.
    # Charge for the last `joint_stop_margin` rad of every leg joint's range and
    # for leg joint speed above `overspeed_frac` of its motor's no-load speed, so
    # the stroke moves from the calf to the thigh.
    joint_stop: bool = True
    w_joint_stop: float = -5.0  # per rad inside the margin, summed over leg joints
    joint_stop_margin: float = 0.1  # rad
    joint_overspeed: bool = True
    w_joint_overspeed: float = -2.0  # per unit of no-load-speed fraction above the knee
    overspeed_frac: float = 0.9

    # ---- run 8: heading hold ------------------------------------------------------
    # At 4.5-6 m/s run 7 drifted 4-21 m sideways in 10-12 s (direction varies):
    # each stroke twists the body a little and nothing charged for the summed
    # heading change. Penalty = |heading - (segment start + integrated commanded
    # yaw rate)|, capped at heading_hold_clip rad, for forward commands ramping in
    # over heading_hold_ramp m/s.
    heading_hold: bool = True
    w_heading_hold: float = -3.0  # run 20-21: -5 lost speed; run 22: -3, now from 0.3 m/s

    # ---- run 14: straight-line bias -------------------------------------------------
    # exp(-(wz_f/0.10)^2 - (vy_f/0.20)^2) on straight commands from 2.5-3.5 m/s,
    # with yaw rate and sideways speed filtered over 0.5 s.
    straight_bias: bool = True
    w_straight_bias: float = 2.5  # run 20-21: 4.0 lost speed; run 22: 2.5, paid only at commanded speed
    straight_bias_tau_s: float = 1.0  # run 14: 0.5; run 20: 1.0, a steady bias shows over several strides
    straight_bias_sigma_wz: float = 0.05  # rad/s; run 14: 0.10; run 20: 0.05 (the drift is about 0.05 rad/s)
    heading_keep_straight: bool = True  # reference kept across consecutive straight segments
    straight_bias_speed_gate: float = 0.85  # full pay only at 85 % of the commanded speed or more
    straight_bias_ramp: tuple[float, float] = (0.3, 0.6)  # run 22: was (2.5, 3.5); drift at low speed was untrained
    heading_hold_ramp: tuple[float, float] = (0.3, 0.6)  # run 22: was (2.0, 3.0)
    heading_hold_clip: float = 0.5  # rad

    # ---- run 20: robust real-run behaviour, from the suite results on iteration 10,100 --
    step_segment_frac: float = 0.15  # run 20: 0.25; command segments that jump instantly (radio stick)
    stop_segment_frac: float = 0.08  # run 20: 0.15; fast robots whose stick is released to zero
    stick_noise: float = 0.05  # radio jitter on the observed command, m/s and rad/s
    gyro_noise: float = 0.05  # rad/s; was 0.2. A BMI088 datasheet gives about 0.002 at 32 Hz
    w_stopping_speed: float = -1.0  # m/s still moving while the command is zero
    # Grass (Singh et al. arXiv 2504.13619 for softness; Stinton via Pytka 2019 for drag).
    soft_ground: bool = True
    soft_time_const: tuple[float, float] = (0.02, 0.08)  # s; 0.02 is the model's stiff default
    grass_drag: bool = True
    grass_crr: tuple[float, float] = (0.02, 0.06)  # run 20: up to 0.12 cost speed
    grass_hard_frac: float = 0.60  # run 20: 0.35; episodes with no rolling drag
    stand_still_scale: float = 15.0  # was 3: pose held under payload at zero command
    # ---- run 21: spread the work across all four legs, at fast commands only -----------
    # Wheels landing outside these windows pay per landing. Hub x relative to the hip:
    # front wheels land about 20 cm ahead today, rear wheels at or behind the hip.
    landing_window: bool = False  # run 21: on, landing got worse (19.6 to 23.1 cm); off until speed holds
    w_landing_window: float = -1.0  # run 18 used -2 and kerb falls rose
    landing_front_max: float = 0.15  # m ahead of the hip
    landing_rear_min: float = 0.05  # m ahead of the hip
    landing_min_air_s: float = 0.04
    landing_ramp: tuple[float, float] = (4.5, 5.5)
    # Left-right difference in ground time (FL-FR, RL-RR) on straight fast commands.
    stance_balance: bool = False  # run 21: on; off until speed holds
    w_stance_balance: float = -3.0  # run 18 used -2, too weak to even out the front pair
    stance_balance_tau_s: float = 1.0
    stance_balance_ramp: tuple[float, float] = (4.5, 5.5)
    # Speed rewards score against the real target once the robot is this fast (run 18).
    speed_ref_target_ramp: tuple[float, float] | None = (4.5, 5.5)

    alive_bonus: bool = True
    w_alive: float = 0.5

    # ---- filtered forward tracking (AMP-PPO roller skating, 2607.10815) ---------
    filtered_tracking: bool = True
    w_filtered_tracking: float = 0.5
    filtered_alpha: float = 0.1  # v_f = 0.9 v_f + 0.1 v at 50 Hz (~0.2 s time constant)

    # ---- stability at speed ------------------------------------------------------
    ang_vel_xy_speed_scale: bool = True
    ang_vel_xy_k: float = 3.0  # roll/pitch-rate penalty x3 at full ramp
    ang_vel_xy_ramp: tuple[float, float] = (2.0, 5.0)  # m/s forward command


@dataclass
class RobustMarginCfg:
    """How far training goes beyond the problem statement. Edit values here only.

    The problem statement is a minimum, so training covers more than it asks. Each
    limit is reached at full robustness level (rho = 1). Too much randomisation can
    cost top speed (README section 6; Tao et al., arXiv 2609.13289), so check the
    speed guard after widening any of these.
    """

    payload_max_kg: float = 12.0  # problem statement: at least 10
    com_xy_max: float = 0.07  # m, either way; problem statement: 0.07
    com_z_max: float = 0.14  # m, upward; problem statement: 0.14
    push_force_max: float = 300.0  # N for 0.1 s; problem statement: 250
    obstacle_height_max: float = 0.10  # m; problem statement: about 0.10
    friction_min: float = 0.15
    friction_max: float = 1.25


ABLATIONS = ("control", "heading", "commands", "grass", "payload", "noise", "stand", "target")


def apply_ablation(sk: "SkateCfg", name: str) -> None:
    """One-change tests: restore the settings of iteration 10,100, then add back one group.

    ``control`` adds nothing. Set with the ``XT_ABLATION`` environment variable, read when
    the task is built, so one run can test one group against the same starting checkpoint.
    """
    if name not in ABLATIONS:
        raise ValueError(f"unknown ablation {name!r}; choose from {ABLATIONS}")
    target = sk.speed_ref_target_ramp
    sk.w_heading_hold, sk.heading_hold_ramp = -2.5, (2.0, 3.0)
    sk.w_straight_bias, sk.straight_bias_tau_s, sk.straight_bias_sigma_wz = 1.5, 0.5, 0.10
    sk.straight_bias_ramp, sk.straight_bias_speed_gate = (2.5, 3.5), 0.0
    sk.heading_keep_straight = False
    sk.step_segment_frac = sk.stop_segment_frac = sk.w_stopping_speed = 0.0
    sk.soft_ground = sk.grass_drag = False
    sk.payload_min_kg, sk.payload_zero_frac = -1.0, 0.10
    sk.gyro_noise, sk.stick_noise = 0.2, 0.0
    sk.stand_still_scale = 3.0
    sk.speed_ref_target_ramp = None
    sk.landing_window = sk.stance_balance = False
    if name == "heading":
        sk.w_heading_hold, sk.heading_hold_ramp = -3.0, (0.3, 0.6)
        sk.w_straight_bias, sk.straight_bias_tau_s, sk.straight_bias_sigma_wz = 2.5, 1.0, 0.05
        sk.straight_bias_ramp, sk.straight_bias_speed_gate = (0.3, 0.6), 0.85
        sk.heading_keep_straight = True
    elif name == "commands":
        sk.step_segment_frac, sk.stop_segment_frac, sk.w_stopping_speed = 0.15, 0.08, -1.0
    elif name == "grass":
        sk.soft_ground = sk.grass_drag = True
    elif name == "payload":
        sk.payload_min_kg, sk.payload_zero_frac = 0.0, 0.40
    elif name == "noise":
        sk.gyro_noise, sk.stick_noise = 0.05, 0.05
    elif name == "stand":
        sk.stand_still_scale = 15.0
    elif name == "target":
        sk.speed_ref_target_ramp = target


TWOFOLD_CURRICULUM = TwoFoldCurriculumCfg()
COMMON_FIXES = CommonFixesCfg()
SKATE = SkateCfg()
ROBUST_MARGIN = RobustMarginCfg()
# The wider limits to use once top speed is secure: pass as ``margin=WIDE_MARGIN``.
WIDE_MARGIN = RobustMarginCfg(com_xy_max=0.10, com_z_max=0.18, obstacle_height_max=0.12)
