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
    # Optional: judge the speed-tracking evidence (hi/lo/y/yaw errors, standing) only on these
    # sub-terrains, while the fall rate still uses every env the mask above admits. None = same mask.
    gate_track_terrains: tuple[str, ...] | None = None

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
    # Agility-practice lane (0 here; CG-V2 sets it): this share of moving envs gets a pure spot
    # turn (vx = vy = 0, |wz| in agility_wz_range) or a pure sidestep (vx = wz = 0, |vy| in
    # agility_vy_range) WHATEVER the y / yaw caps are, and is excluded from every gate (probe), like
    # the skate lane. CG-V2 r2 at 2,100: cap_yaw never left 0.5 (yaw error 58 % vs the 50 % bar) and
    # the policy did not skid-steer at all, while at 0.5 rad/s standing still already earns most of
    # the linear yaw kernel. Real spot-turn magnitudes make the reward gap large enough to learn.
    agility_frac: float = 0.0
    agility_yaw_share: float = 0.6  # rest are sidesteps
    agility_wz_range: tuple[float, float] = (0.6, 2.0)  # rad/s
    agility_vy_range: tuple[float, float] = (0.25, 0.5)  # m/s
    # Full-stick lane (0 here; Skate10 sets it): at episode start, this share of
    # moving envs gets an instant straight step to fullstick_vx (None = x_limit)
    # whatever the current cap is, unleashed, excluded from every gate.
    fullstick_frac: float = 0.0
    fullstick_vx: float | None = None
    # If set, the full-stick target is min(x_limit, cap_x + fullstick_margin)
    # instead of a fixed value (from-scratch runs: beyond reach, but not absurdly).
    fullstick_margin: float | None = None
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
    payload_min_kg: float = -1.0
    payload_zero_frac: float = 0.10  # unloaded envs (TwoFold: 0.20)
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
    w_heading_hold: float = -2.5  # run 12: -1 -> -2.5

    # ---- run 14: straight-line bias -------------------------------------------------
    # exp(-(wz_f/0.10)^2 - (vy_f/0.20)^2) on straight commands from 2.5-3.5 m/s,
    # with yaw rate and sideways speed filtered over 0.5 s.
    straight_bias: bool = True
    w_straight_bias: float = 1.5
    straight_bias_tau_s: float = 0.5
    straight_bias_ramp: tuple[float, float] = (2.5, 3.5)
    heading_hold_ramp: tuple[float, float] = (2.0, 3.0)
    heading_hold_clip: float = 0.5  # rad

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
class Finetune10Cfg:
    """Skate10: the fine-tune from run 14's iteration 10,100 (task ``...-TwoFold-Skate10``).

    Resumed from 10,100 (weights, iteration and curriculum state; the actor and
    critic gain zero-initialised inputs, so the policy is unchanged at the first
    step). Terms live in ``mdp/finetune10.py``; the estimator and the mirror in
    ``rl/estimator.py`` and ``mdp/symmetry.py``. Measured reasons (2026-11-13,
    xTerra's MuJoCo driver, 10,100 + heading hold): an instant 10 m/s command
    tips it over in 1.2 s and 8-9.2 m/s with 10 kg puts the front knees on the
    ground; turning reaches 0.21 rad/s at 6 m/s for a 0.5 command, with 25-45
    deg of roll; the yaw cap never left 0.5 rad/s.
    """

    # ---- speed: train to 10 m/s, deploy clamp = cap reached (<= 10) -----------
    x_limit: float = 10.0
    terrain_border_m: float = 150.0  # 10 m/s x 14 s = 140 m
    max_lin_vel: float = 14.0  # bad_root_state (solver escape) above 10 m/s
    fullstick_frac: float = 0.05  # instant step to x_limit from rest, not gated

    # ---- turning, in stages: cap 0.5 -> 4.0 rad/s in 0.1 steps ------------------
    # Spot and slow turns can reach 2-4 rad/s; at speed the rollover limit
    # (yaw_lat_accel / |vx|) binds: ~0.6 rad/s at 5 m/s, ~0.3 at 10 m/s.
    yaw_limit: float = 4.0
    yaw_step: float = 0.1
    # TwoFold 0.30 never passed (51 % error at cap 0.5); 0.35 still never passed in
    # 2,500 iterations of Skate10P (error 0.20-0.25 rad/s at a ~0.45 target), so
    # the turning stages never started. 14 Nov rerun: 0.50.
    yaw_up_rel: float = 0.50

    # ---- knee: never on the ground ------------------------------------------------
    knee_termination: bool = True  # thigh / knee / upper shin on the ground = fall
    knee_contact_force_n: float = 1.0
    w_knee_clearance: float = -3.0
    knee_radius_m: float = 0.12  # inflation radius above the local ground (0.08 -> 0.12: scratch run crouched to 5 cm)
    knee_offset_m: float = 0.03  # knee geometry below the calf_link origin

    # ---- turning at speed ----------------------------------------------------------
    lean: bool = True
    lean_k: float = 0.6  # fraction of the full coordinated lean atan(v w / g)
    lean_max_rad: float = 0.25
    heading_all_speeds: bool = True
    heading_gate: tuple[float, float] = (0.1, 0.5)  # command magnitude ramp

    # ---- learned heading hold: heading error in the wheel slots -------------------
    heading_slots: bool = True
    k_slot: float = 2.0  # slot value = k_slot * e  (e clipped to +-e_max rad)
    heading_e_max: float = 0.5
    gyro_bias: float = 0.01  # rad/s per axis, per episode (actor gyro + integrator)

    # ---- kachua terms ---------------------------------------------------------------
    w_com_forward_progress: float = 1.0
    w_com_off_direction: float = -0.5
    w_self_collision_proximity: float = -2.0
    self_collision_min_m: float = 0.20

    # ---- load sharing: charge torque at the edge of the torque-speed curve ----------
    # 14 Nov: OFF. In the Skate10P fine-tune (10,300-12,600) it lowered front-thigh
    # effort (40 -> 30 % on the curve) without moving work to the rear thighs
    # (~6 % throughout), and top speed fell 5.95 -> 5.46 m/s after 10,800.
    w_actuator_saturation: float = 0.0  # per joint fully on the curve (12 leg joints); 0 = term not added
    saturation_start: float = 0.9

    # ---- estimator (velocity + payload) and privileged payload in the critic -------
    estimator: bool = True
    critic_payload: bool = True


@dataclass
class Predictor10Cfg:
    """Skate10P: Skate10 + the 50-frame CNN predictor (``rl/predictor.py``, guide section 19).

    The actor input becomes ``history_frames`` x 60 (deploy.yaml history_size);
    the LSTM keeps reading the newest 6 frames; the predictor reads all of them
    and feeds velocity, payload/COM, wheel contact and friction (+ confidence)
    to the actor head. Start from run 14's 10,100 (or a Skate10 checkpoint):
    the new head inputs start at zero weight, so the policy is unchanged.
    """

    history_frames: int = 50  # 1 s at 50 Hz, ~3 strides
    lstm_frames: int = 6
    predictor_channels: int = 64
    predictor_hidden: tuple[int, ...] = (256, 128)
    predictor_features: int = 0  # HistoryFeatures mode: 0 none, 1 basic (44)
    warmup_iters: int = 200  # policy + critic frozen, predictor learns
    predictor_lr: float = 1e-3
    friction_weight: float = 0.25
    critic_friction: bool = True  # privileged wheel friction for the critic


TWOFOLD_CURRICULUM = TwoFoldCurriculumCfg()
COMMON_FIXES = CommonFixesCfg()
SKATE = SkateCfg()
@dataclass
class FreshStartCfg:
    """privileged_predictor branch: Skate10P trained FROM SCRATCH (guide section 19.8).

    Same environment, rewards and 50-frame predictor architecture as Skate10P
    (the run-14 skate reward set + Finetune10Cfg), with the changes below for a
    policy that starts from nothing. The predictor is plugged in already trained
    (``XTERRA_PREDICTOR_INIT`` = the Skate10P warm-up checkpoint) and keeps
    training online.
    """

    # Full-stick lane relative to the cap: cap + 3 m/s (<= 10), so it is always
    # "beyond reach" without being a 10 m/s step on day one.
    fullstick_margin: float = 3.0
    # Exploration: run 14 ended at 0.0012 on a converged policy; a fresh policy
    # needs more (run 5's 0.0025). Initial std 1.0, cap 2.0 as run 14.
    entropy_coef: float = 0.0025
    # Whole-body progress as a main speed pull (kachua used +4 as its largest
    # positive term; ours shares the job with low_speed_linear 4.0 and
    # speed_beyond_rolling 2.0).
    w_com_forward_progress: float = 2.0
    # Drift and stance defaults the team adopted after runs 1-20
    # (memory: training defaults): heading hold -5, straight-line bias 4,
    # standing-pose penalty x15 when commanded to stand.
    w_heading_hold: float = -5.0
    w_straight_bias: float = 4.0
    stand_still_scale: float = 15.0
    # Payload: 0-12 kg, a quarter of robots unloaded (kachua SprintV3; run 20's
    # 6-12 kg mix cost speed, the PS needs >= 10 kg).
    payload_min_kg: float = 0.0
    payload_zero_frac: float = 0.25


FINETUNE10 = Finetune10Cfg()
FRESH_START = FreshStartCfg()
PREDICTOR10 = Predictor10Cfg()


@dataclass
class CgCfg:
    """CG task (``...-TwoFold-CG``): CG_IMPLEMENTATION_PLAN.md. Continues from 11,400
    (``models/final_weights.pt``). Terms: ``mdp/cg_terms.py``; physics wrapper and
    predictor P2: ``rl/cg_physics.py``, ``rl/cg_model.py``.

    Stages inside ONE run (``CgPPO``): 0 = P2 warm-up (policy, critic frozen; until the
    gates hold ``p2_streak`` iterations, between ``p2_min_iters`` and ``p2_max_iters``),
    1 = critic warm-up (``critic_iters``; policy frozen, new rewards on), 2 = fine-tune
    (everything trains; speed and turn curricula move; P1/P2 keep their own supervised
    losses and optimizers)."""

    # ---- stages ----
    p2_min_iters: int = 300
    p2_max_iters: int = 1500
    p2_streak: int = 50
    critic_iters: int = 150
    # ---- predictor P2 ----
    p2_channels: tuple[int, ...] = (96, 96, 64)
    p2_hidden: tuple[int, ...] = (256, 128)
    p2_lr: float = 1e-3
    p2_epochs: int = 2
    p2_mini_batches: int = 8
    p2_mu_weight: float = 0.25
    # P2 gates (corrected value = wrapper + P2, every speed band; velocity looser at 5-8 m/s)
    gate_vel_mps: float = 0.15
    gate_vel_fast_mps: float = 0.30
    gate_h_cm: float = 2.0
    gate_cg_xy_cm: float = 1.5
    gate_mass_kg: float = 1.0
    gate_contact_acc: float = 0.95
    gate_fn_frac: float = 0.15        # median |F_n error| / max(wheel load, m g / 4), loaded wheel-steps
    # gate_contact_acc is scored on unambiguous wheel-steps only (all or none of the 4 substeps loaded)
    gate_mu: float = 0.15
    # ---- rewards (section 6.1) ----
    w_band_inside: float = 0.5        # N1 constant
    w_band_violation: float = -1.0    # N2 proportional
    band_low_scale: float = 4.0       # below h_lo costs 4x more (no deep crouch: knees near the ground)
    band_h_lo_m: float = 0.28         # lower curve (was 0.24): moderate crouch, knee joint ~0.19 m up
    # ---- speed fix at 3,200 (speed flat at ~3.2 m/s for 1,500 its; peak 3.94 shows strokes exist) ----
    # Above fast_ramp_mps (measured forward speed) the floor eases to fast_h_lo_m and the crouch
    # multiplier to fast_low_scale, so the low leg stroke past the 3.44 m/s wheel limit is allowed.
    # Below 3.6 m/s (turning, obstacles) nothing changes. Knee clearance (0.12 m) stays.
    fast_h_lo_m: float | None = 0.24
    fast_low_scale: float = 1.0
    fast_ramp_mps: tuple[float, float] = (3.6, 4.4)
    # Stroke rewards (all gated to commands above ~3-3.6 m/s already): x2 / x2 / x1.6
    w_diagonal_stroke: float | None = 0.4    # was 0.2
    w_stance_leg_push: float | None = 0.6    # was 0.3
    w_stride_air_time: float | None = 0.4    # was 0.25
    # Forward gate: top-band error 0.158 of target at cap 4.4 (bar 0.14) -> the cap stalled
    # Fix at 12,200 (3rd): with flat-only tracking the cap rose 5.65 -> 5.85 and stalled again with the
    # flat-column error at 17.5-18 % under full randomisation (12 kg, mu 0.15, pushes), terrain 9+.
    # 0.20 lets it move; run 10b showed 0.20 can race ahead, but the MuJoCo ceiling (cap_ceiling.txt:
    # best goal speed + 0.5 m/s) now bounds it.
    x_up_rel: float | None = 0.20
    # ---- terrain ceiling (fix at 5,000) ----
    # Terrain level rose 0.8 -> 13 between 3,500 and 4,500 (rows 0-19). MuJoCo top speed peaked at 4,200
    # (terrain ~10: 4.84 m/s, 4.74 with 10 kg) and fell to 4.36 / 3.33 at 5,000 (terrain ~13). Hold every
    # terrain column at row < terrain_max_row (row 10: rough noise ~5.5 cm, obstacles ~6 cm, slope ~11 deg)
    # until speed has moved on; raise it later. None = no ceiling.
    terrain_max_row: int | None = 10
    # ---- per-wheel friction (added at 4,500) ----
    # Training gave all four wheels ONE friction; the xTerra terrain test uses uneven grip
    # (FL 0.35 / FR 0.95 / RL 0.60 / RR 0.25). This share of resets re-draws friction per wheel
    # from the same curriculum range (0.15-1.25 at rho 1). 0 = off (stock shared value).
    per_wheel_friction_frac: float = 0.5
    # ---- speed stability (fix at 4,800) ----
    # Goal checks swung 5.07 (4,400) -> 3.93 (4,600) -> 4.35 m/s (4,800) while terrain climbed back:
    # only the flat column (25 %) practises top speed on flat ground. Raise it; the other
    # sub-terrains are scaled down evenly. Halve PPO's KL target for steadier updates.
    flat_terrain_share: float | None = 0.40
    desired_kl: float | None = 0.005
    # ---- speed lanes (fix at 6,000) ----
    # Flat top speed plateaued at 4.7-4.95 m/s (5,000-5,800) with terrain at its ceiling. The skate
    # practice lane still drew 3.6-4.5 m/s targets, now below the policy's own top speed, and only
    # 5 % of envs got the full-stick step. Practise strokes above the current limit instead.
    lane_skate_vx_range: tuple[float, float] | None = (4.5, 6.5)
    lane_fullstick_frac: float | None = 0.10
    # ---- stride length (fix at 11,000; resumed from the best point, 4,400) ----
    # No checkpoint beat 4,400 (5.07 m/s) in 6,600 iterations. Over all 70 goal rollouts speed tracks
    # the rear-thigh stroke amplitude (r 0.77); calves already run at 100-105 % of no-load speed and
    # thighs at 20-40 %, and the faster checkpoints stride at a LOWER cadence (4.5 vs 5.4 Hz).
    # (1) Pay for flight time per stride (legged_gym feet air time): longer flight = longer stroke.
    # (2) Ease the vertical-bounce penalty at high commands (a flight stride moves the body up/down).
    # (3) Hold the forward cap at the MuJoCo goal speed + margin (XT_CAP_CEILING_FILE, written by
    #     scripts/cg_goal_probe.py watch): cap 6.0 sat ~1 m/s above the robot, where the leash
    #     flattens the forward reward.
    w_stride_air_time_fast: float | None = 1.0       # replaces w_stride_air_time (0.4) when set
    lin_vel_z_fast_relax: float | None = 0.6         # lin_vel_z x 0.4 above 5.5 m/s command (ramp 4.0-5.5)
    lin_vel_z_fast_ramp: tuple[float, float] = (4.0, 5.5)
    cap_ceiling_margin: float = 0.5                  # ceiling = best of last 3 goal checks + margin
    # ---- obstacles and turning (fix at 11,000, resumed from 11,000) ----
    # With 10 kg at the (+7, +-7, +14) cm corner, 4,400 fell on 10 cm curbs / a dense box field in 3 of 6
    # MuJoCo runs, 9,600 in 1 of 8, 11,000 in 0 of 8. Obstacle height scales with the terrain row
    # (2-10 cm over rows 0-19), so the row-10 ceiling (fix at 5,000) capped training at ~6 cm while the
    # problem statement scores ~10 cm. Raise only the obstacle column: 4-14 cm -> ~9-10 cm at row 10.
    obstacle_height_range: tuple[float, float] | None = (0.04, 0.14)
    # Turn commands are capped at yaw_lat_accel / |vx| (3 m/s^2: 0.46 rad/s at 6.5 m/s). Train at
    # 4 m/s^2 (lean + tip-margin terms guard the rollover); the deploy clamp stays at 3 until MuJoCo
    # checks with payload show the faster turns are safe.
    yaw_lat_accel_train: float | None = 4.0
    # ---- speed gate sees the whole fleet (fix at 12,200; resumed from 11,600) ----
    # The forward gate only counts envs on terrain rows <= gate_max_terrain_row (9), but the terrain
    # ceiling is row 10 (terrain_max_row). Once terrain reached it (mean 9.8, flat 9.9) the gate saw only
    # the demoted, struggling envs: top-band error 1.2-1.35 vs a 5.0 target, so cap_x froze at 5.45 from
    # 11,200 on although the robot ran 6.2 m/s (goal check at 7.0). With commands held at <= 5.45 the
    # top speed slid 6.20 -> 5.55 -> 5.53 -> 5.46. Count every row up to the ceiling.
    gate_max_terrain_row: int | None = 10
    # ---- speed gate judges tracking on flat ground (fix at 12,200, 2nd; resumed from 11,600) ----
    # With every row counted, cap_x rose once (5.45 -> 5.65) and froze again once terrain passed ~5:
    # tracking was averaged over rough ground and slopes under 12 kg payloads, pushes and mu down to
    # 0.15, so the top-band error stayed ~1.0-1.2 m/s at a 5.2 target (~20 %, threshold 17 %). Flat top
    # speed again converged to the cap (5.68, 5.44, 5.63). Judge tracking on the flat column only; the
    # fall rate still counts flat, rough and slopes, and the MuJoCo ceiling (best + 0.5) bounds the cap.
    gate_track_terrains: tuple[str, ...] | None = ("flat",)
    w_tip_lateral: float = -3.0       # N3
    w_tip_longitudinal: float = -1.5  # N4
    w_load_transfer: float = -1.0     # N5
    w_friction_use: float = -0.5      # N6
    w_self_collision_barrier: float = -2.0  # N7 (replaces self_collision_proximity)
    d_same_side_m: float = 0.19
    d_cross_m: float = 0.10
    lean_k0: float = 0.6              # N8 lean target ramp
    lean_k1: float = 0.9
    lean_ramp_iters: int = 1000
    lean_max_rad: float = 0.30
    base_height_relax: float = 0.7    # base_height x (1 - 0.7) above 3 m/s command
    stance_near_m: float = 0.22
    stance_band_m: float = 0.05
    hips_only_posture: bool = True    # joint_pos_penalty on hips only; thigh / calf free
    hip_clip_rad: float = 0.419       # N9: +-theta/2 of the 0.8378 rad hip limit (action clip)
    w_hip_excess: float = -2.0        # N9b: actual hip angle beyond the clip (scratch run: p99 rose to 0.73 rad)
    # ---- curriculum ----
    yaw_up_rel: float = 0.40
    x_limit: float = 10.0


CG = CgCfg()


@dataclass
class CgV2Cfg:
    """CG v2 (``...-TwoFold-CG-V2``, CG_V2_PLAN.md): the CG-Scratch task (CgCfg + FreshStartCfg,
    unchanged) plus the fixes for the 34,900 videos. Trained FROM SCRATCH. Terms in
    ``mdp/cg_v2_terms.py``; the curbs terrain in ``terrains/curb_terrain.py``. Nothing physical and
    no observation changes; the CG terms N1-N9 keep their weights. New penalties ramp in over
    ``ramp_iters`` fine-tune iterations; the self-collision termination is on from iteration 0."""

    ramp_iters: int = 500
    # Ramp the new terms from the first iteration of this run (warm start from 34,900, -CG-V2-FT task).
    ramp_from_start: bool = False
    # ---- A: legs and wheels apart (video 2) ----
    skin: bool = True                    # A1-A3: replaces N7 self_collision_barrier (1.8 cm margin)
    w_skin: float = -6.0
    skin_gap_same_m: float = 0.05        # same side: tyre gap where the barrier starts
    skin_gap_cross_m: float = 0.04       # left/right and diagonal: surface gap
    skin_width_m: float = 0.04
    skin_clip: float = 3.0
    virtual_collision: bool = True       # A4 (Q1): near-contact = very high penalty, no termination
    w_virtual_collision: float = -20.0   # per leg pair per step (x dt); ~a fall after 0.25 s
    virtual_gap_m: float = 0.015
    # Section 14 (user: hardware needs real clearance): ON, but armed only after the new terms have ramped in
    # (self_contact_after_ramp). Unarmed from iteration 0 it was a -250 cliff that cut 34,900's rear-thigh stroke
    # power 23 % (section 13). The knee_trunk barrier below covers the pair that fired (front calf vs trunk).
    self_contact_terminate: bool = True  # Q1: a REAL self-collision ends the episode (fall, -250)
    self_contact_after_ramp: bool = True
    # Section 19: armed adaptively after the ramp: once the training self-contact fraction (EMA ~50 its) stays
    # below self_contact_arm_rate for self_contact_arm_hold_iters, or at the latest after self_contact_arm_max_iters.
    self_contact_arm_rate: float | None = 2e-5
    self_contact_arm_hold_iters: int = 100
    self_contact_arm_max_iters: int = 3000
    # Smooth barrier on the upper-calf / trunk gap (cg_v2_terms.knee_trunk_clearance): the leg skin covers only
    # leg-leg pairs; 52 of 66 training self-contacts of 34,900 at 6 m/s were front calf vs trunk (MuJoCo eval
    # clearance of that pair 2.2 cm). Same shape and weight as the skin.
    knee_trunk: bool = True
    w_knee_trunk: float = -18.0  # section 19: -6 -> -18 (stronger barrier before the termination arms)
    knee_trunk_margin_m: float = 0.04
    knee_trunk_width_m: float = 0.04
    # ---- round 4 (section 15): rear-thigh drive, leg-sweep credit past the calf limit ----
    rear_thigh_drive: bool = True
    w_rear_thigh_drive: float = 5.0
    rear_thigh_p_ref_w: float = 300.0      # 40 Nm x 7.5 rad/s: reachable by the thigh motor
    rear_thigh_cmd_ramp: tuple[float, float] = (3.6, 4.4)
    stance_push_v_max: float | None = 4.0  # was SkateCfg.push_v_max 2.0 = the calf-limited sweep
    # ---- section 17 (user OK 2026-11-23): neighbour-legs rule faded out above the rolling regime ----
    # Section 18: OFF again. With it on (4c, 35,400 -> 35,600) flat speed fell 6.22 -> 5.97 m/s and MuJoCo
    # rear-thigh +power 74.4 -> 46.5 W while front-thigh work doubled: the rule was holding the rear-drive bound.
    neighbor_gate: bool = False
    neighbor_gate_cmd_ramp: tuple[float, float] = (3.6, 4.4)
    w_self_collision: float | None = -5.0  # real contact count (was -1); the termination charges the rest
    # Round 3 (section 12): OFF. Replayed under the CG-V2 rewards, 34,900's own 3 m/s cruise paid -7.4/step
    # here (wheelbase < 0.40 m while stroking), and the 3.0-3.6 m/s gate sits exactly where strokes must start:
    # both v2 runs stalled at cap_x 3.4-3.5. The skin term and the self-contact termination guard collisions.
    wheelbase: bool = False              # A5: same-side front-rear distance, slow commands only
    w_wheelbase: float = -2.0
    wheelbase_min_m: float = 0.40        # default stance ~0.54 m
    wheelbase_gate: tuple[float, float] = (3.0, 3.6)  # off above 3.6 m/s command (the gallop may close it)
    # Sideways / turn-in-place fix (2026-11-23, after 7,900 iterations): the wheelbase floor and the
    # adaptive track width forbade the moves 34,900 uses (spot turn: wheelbase 0.22-0.24 m; sidestep: track
    # 0.26-0.53 m). v2 at 7,700 reached 1-8 % of spot-turn and 0 % of sideways commands, 34,900 100 %.
    # Both terms are now scaled by 1 - relax x agility, agility = clamp(|vy|/vy_ref + |wz|/wz_ref, 0, 1),
    # as the run-6 sidestep relaxations. Straight driving and standing keep the full terms.
    wheelbase_agility_relax: float = 1.0
    stance_agility_relax: float = 1.0
    agility_vy_ref: float = 0.25         # m/s: a 0.25 m/s sideways command relaxes fully
    agility_wz_ref: float = 0.4          # rad/s: a 0.4 rad/s turn command relaxes fully
    # ---- B: trunk off the ground (video 3) ----
    trunk_clearance: bool = True         # B1-B2: lowest trunk point above the highest ground under it
    w_trunk_clearance: float = -5.0
    trunk_safe_m: float = 0.10           # 0 above 10 cm
    trunk_hard_m: float = 0.04           # steep below 4 cm
    trunk_hard_scale: float = 4.0
    trunk_contact_all_geoms: bool = True  # B3: the four under-trunk boxes end the episode too
    pose_height_range: tuple[float, float] | None = (-0.15, 0.05)  # B5 (Q4): crouch -0.30 -> -0.15 m
    curbs: bool = True                   # B6: full-width curb rings, one terrain column
    curbs_proportion: float = 0.10       # spawn share before the flat-share renormalisation
    curbs_height_range: tuple[float, float] = (0.04, 0.14)  # same as the obstacle column (~9 cm at row 10)
    # ---- C: joints by role (Q2: hip = lateral stance, thigh = stroke and lift, calf = as before) ----
    # Round 3 (section 12): OFF. Cost 34,900's gait -1.3/step at 3 m/s and -3.8 at 5 m/s (+-3 cm deadband);
    # the stock stance_width term (which 34,900 trained with) stays.
    stance_adaptive: bool = False        # C3: hips widen the track only when balance needs it
    w_stance_adaptive: float = -0.5
    stance_w0_m: float = 0.395           # default track
    stance_wmax_m: float = 0.50          # track at full balance demand (stance_width far limit 0.55 stays)
    stance_deadband_m: float = 0.03
    stance_band_m: float = 0.05
    thigh_stroke_share: bool = True      # C1: coordinated_stroke x (0.6 + 0.8 x thigh share)
    thigh_share_base: float = 0.6
    thigh_share_gain: float = 0.8
    stride_air_fast: bool = True         # C2: flight cap 0.30 -> 0.40 s above 4.5-5.0 m/s command
    stride_air_max_fast_s: float = 0.40
    stride_air_fast_ramp: tuple[float, float] = (4.5, 5.0)
    # C4 gait guard (Q3): monitor only (Curriculum/cg_v2/gait_*); no gait_match reward.

    # ---- Round 2 (2026-11-23, user points; CG_V2_PLAN.md section 9) ----
    # D. CG floor = robot height / 2 = 0.497 / 2 ~ 0.25 m at EVERY speed (was 0.28, eased to 0.24 above
    #    3.6-4.4 m/s), crouch cost x4 below it; above the fast ramp the x4 needs >= 2 wheels down (in
    #    flight tucked wheels make h read low; there it stays x1 as before). 34,900 in MuJoCo keeps its CG
    #    at 0.33-0.44 m (p01), so it pays nothing; v2 at 7,700 sank to 0.245 m with 10 kg.
    cg_floor_m: float | None = 0.25
    cg_floor_fast_scale_contact: float | None = 4.0
    # E. Dynamic CG point over the wheel contacts, by number of wheels down (user's choice):
    #    >= 3 down: inside the contact polygon with 2 cm margin; 2 down: within 0.30 m of their line
    #    (loose: 34,900's gallop sits 12-15 cm off it, up to ~0.30 m); flight: no rule.
    cg_over_contacts: bool = True
    w_cg_over_contacts: float = -2.0     # as N3/N4 (-3 / -1.5)
    # Section 16: +0.02 -> -0.04. A centred CG sits on the edge of any 3-wheel triangle (one leg lifted), so +2 cm
    # inside taxed every single-leg step (sidestep 0.16/step, 3 m/s turn 0.84) while 2 wheels got 30 cm; -4 cm keeps
    # charging real excursions (pushes / hard turns 4-9 cm outside) and frees normal steps (sidestep -> 0.01/step).
    support_margin_m: float = -0.04
    support_band_m: float = 0.05
    support_line_tol_m: float = 0.30
    support_line_band_m: float = 0.10
    support_line_w: float = 0.5
    # F. Bio-inspired rear drive: hind legs push, forelegs support and vault.
    #    - coordinated_stroke weights a grounded leg's rearward sweep (front, rear) = (0.7, 1.3) (mean 1,
    #      so an even four-leg push earns exactly what it did before);
    #    - front_thigh_economy: cost when the front share of thigh power (0.5 s average) exceeds 0.45 at
    #      commands above 3.6-4.4 m/s. 34,900: 0.33 at 5.8 m/s, 0.41-0.46 at 4.3-4.5 (no cost); v2 at
    #      7,700: 0.65 at 4 m/s.
    stroke_leg_w: tuple[float, float] = (0.7, 1.3)
    front_thigh_economy: bool = True
    w_front_thigh_economy: float = -1.0
    front_thigh_share_max: float = 0.45
    front_thigh_band: float = 0.15
    front_thigh_cmd_ramp: tuple[float, float] = (3.6, 4.4)
    front_thigh_tau_s: float = 0.5
    # ---- round 2b: agility-practice lane (TwoFoldCurriculumCfg.agility_frac) ----
    # Replay at 2,100 under the CG-V2 rewards: 34,900's spot turn scores 6.0/step vs 4.2 for
    # v2r2's standing still, its sidestep 11.5 vs 7.6, so no term blocks the skill; v2r2 never
    # practised it (yaw cap stuck at 0.5 rad/s). 0.06 of moving envs, gate-excluded.
    agility_lane_frac: float = 0.06
    # ---- round 2c: skid-steer shaping (cg_v2_terms.skid_steer_shaping, section 11) ----
    # Scripted sweep: +-3 rad/s left/right wheel targets give zero yaw (scrub deadzone), so small
    # exploratory differentials earn nothing from yaw tracking. Pays the opposite-sign wheel action
    # up to the measured need, only while the commanded spot turn is unmet. Max 1/step vs the ~2.8
    # yaw-tracking gain of a real turn, so tracking stays dominant.
    skid_steer_shaping: bool = False  # section 16: identically 0 once turning works (34,900 turns at 1.0); lane stays
    w_skid_steer: float = 1.0
    skid_vx_max: float = 0.4
    skid_wz_min: float = 0.2


CG_V2 = CgV2Cfg()
# Round 3 (section 12): fine-tune 34,900 with the v2 terms ramped in from the warm start.
CG_V2_FT = CgV2Cfg(ramp_from_start=True)
