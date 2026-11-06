"""THE tuning file for the grid curriculum. Edit values here and nowhere else.

Based on HACL, "History-Aware Curriculum Learning for Fast Locomotion"
(arXiv 2505.18429v2). The curriculum only decides which velocity command each
episode gets, so it never touches the policy: the actor stays 360-d in, 16-d
out, and the RNN below is training-only and is not part of ``final.pt``.

Values marked [paper] come from HACL. The paper does not state the others, so
they are our own starting points.

How to read a run in TensorBoard (``Curriculum/grid/*``):
  x_hi            highest forward command unlocked so far. The main curve.
  frontier_vx     forward speed actually reached on top-speed commands.
  gate_x_hi      latest top-speed tracking score, compared to gate_threshold.
  gate_n_x_hi     episodes collected towards the next x_hi decision.
And ``Best/*``: speed and falls per measurement, and the best speed so far.

  gate_x_hi_ratio speed reached / commanded, compared to gate_min_speed_ratio.
  gate_x_hi_falls fall rate, compared to gate_max_fall_frac.

If x_hi stalls:
  - gate_x_hi just under gate_threshold: lower gate_threshold or raise sigma_rel.
  - gate_x_hi_ratio or gate_x_hi_falls just missing: loosen the matching limit.
  - gate_n_x_hi rarely reaches gate_min_episodes: raise frontier_frac or
    gate_max_terrain_row, or lower gate_min_episodes.
  - stalled near 3.44 m/s (the wheel rolling ceiling): this is the expected top
    for rolling. Going further needs legs, a higher x_limit, and probably a look
    at the `wheel_air_dwell` reward in phase1_env_cfg.py.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GridCurriculumCfg:
    # ---- grid: bins per axis (vx, vy, yaw rate) ------------------------------
    x_bins: int = 20  # [paper]
    y_bins: int = 10  # [paper]
    yaw_bins: int = 20  # [paper]

    # ---- hard limits: the grid spans these and the range never passes them ---
    # Wheels alone top out near 3.44 m/s (40 rad/s x 0.086 m). With a 5.0 limit,
    # a run opened the range to 4.0 while reaching about 2.9, and speed and falls
    # then got worse. Raising this also retunes the reward values derived below,
    # and past 5.0 the terrain border may need to grow. Try a higher limit only
    # as a deliberate leg-propulsion experiment.
    x_limit: tuple[float, float] = (-2.0, 3.5)  # m/s
    y_limit: tuple[float, float] = (-1.0, 1.0)  # m/s
    yaw_limit: tuple[float, float] = (-1.0, 1.0)  # rad/s

    # ---- starting range (V in the paper) -------------------------------------
    x_start: tuple[float, float] = (-1.0, 1.0)  # [paper]
    y_start: tuple[float, float] = (-0.5, 0.5)
    yaw_start: tuple[float, float] = (-0.5, 0.5)

    # ---- how far an edge moves each time its gate passes ---------------------
    # 0.25 rather than the paper's 0.5: a 0.5 step from 3.0 would jump straight
    # across the 3.44 m/s rolling ceiling.
    x_step: float = 0.25  # m/s
    y_step: float = 0.1  # m/s
    yaw_step: float = 0.1  # rad/s

    # ---- gate: when does an edge move out? -----------------------------------
    # Mean tracking score (0-1) needed to expand. Scores count falls as zeros.
    # A 4096-env calibration plateaued near 0.52-0.56 at 1 m/s by iteration 160,
    # so 0.6 risked holding the range shut. Raise it if speed outruns control.
    gate_threshold: float = 0.5
    gate_min_episodes: int = 256  # episodes collected before each decision
    # x_hi must also pass these. The score alone let the range open at about 12%
    # speed error, which outran the robot.
    gate_min_speed_ratio: float = 0.92  # speed reached / speed commanded
    gate_max_fall_frac: float = 0.15
    # x_hi steps back down if either of these is crossed, so the fleet is not
    # stuck on commands it cannot do. It never goes below x_start.
    gate_retreat_score: float = 0.3
    gate_retreat_fall_frac: float = 0.30
    # Only episodes on easier ground count, so the hardest terrain cannot hold
    # back the speed range. Rows run 0-19.
    gate_max_terrain_row: int = 9
    gate_exclude_terrains: tuple[str, ...] = ("drop2m",)

    # ---- tracking score, which drives both the gate and the RNN --------------
    # score = exp(-(error / sigma)^2), sigma = max(sigma_rel * |cmd|, sigma_min).
    # At sigma_rel 0.25: 10% speed error scores 0.85, 20% scores 0.53.
    sigma_rel: float = 0.25
    sigma_min: float = 0.2  # keeps slow commands from being judged too harshly
    settle_s: float = 3.0  # ignore this much of each episode (acceleration)

    # ---- share of environments per sampling lane (the rest use the RNN) ------
    # Frontier: straight-line commands at the top of the forward range. This is
    # what keeps pressure on top speed, and it alone feeds the x_hi gate.
    frontier_frac: float = 0.30
    frontier_band: float = 0.25  # m/s below x_hi that frontier commands span
    uniform_frac: float = 0.10  # uniform over the whole range, for coverage
    standing_frac: float = 0.15  # zero command; the hardware dash starts standing
    heading_frac: float = 0.0  # heading-controller envs; these replace yaw bins

    # ---- bin weights ---------------------------------------------------------
    alpha: float = 0.8  # utility = alpha * r_lin + (1 - alpha) * r_ang
    kappa: float = 0.2  # [paper] weight learning rate
    epsilon: float = 1e-3  # [paper] sampling floor, so no bin is unreachable
    # A bin's weight rises when its predicted utility beats the active bins'
    # mean, and falls when below it. The paper adds raw utility, but positive
    # rewards would then drive every weight to 1 and turn sampling uniform.
    init_weight: float = 0.5

    # ---- history model (RNN) -------------------------------------------------
    rnn_type: str = "gru"  # "gru" | "rnn" | "lstm"; GRU was fastest in the paper
    rnn_hidden: int = 64
    head_hidden: int = 64
    rnn_lr: float = 1e-3
    update_every_episodes: int = 256  # finished episodes per RNN/weight update

    # ---- progress reporting and checkpoints ----------------------------------
    # Prints a "GRID SUMMARY" block to the console and the training log.
    print_every_iters: int = 20
    # Saved as model_<N>.pt. A checkpoint is about 9 MB, so 20,000 iterations
    # use about 1.8 GB at 100, or 9 GB at 20.
    checkpoint_every_iters: int = 100

    # ---- best policies, saved to <run>/best/ and <run>/best_fast/ --------------
    # Judged on forward speed actually reached on top-speed commands, on the
    # same easier terrain as the gates. Mean reward cannot be used: it can drop
    # as the range opens even while the policy improves.
    best_window_episodes: int = 512  # top-speed episodes per measurement
    # Any fall ends a hardware run, so a faster policy that falls more than this
    # never counts as best. Measured over the window above.
    best_max_fall_frac: float = 0.10
    # best_fast/ keeps the fastest policy under this looser limit, so a fast
    # policy that just misses the limit above (one measured 2.91 m/s at 10.1%
    # falls) is still there to evaluate.
    best_fast_max_fall_frac: float = 0.20
    best_min_improvement: float = 0.02  # m/s needed to replace the current best

    # ---- environment ---------------------------------------------------------
    # One bin holds for a whole episode [paper]. Every episode also starts from
    # rest, so the policy practices the hardware dash's acceleration throughout.
    episode_length_s: float = 14.0
    # 5 m/s x 14 s = 70 m, which outruns a 50 m apron from the edge rows.
    terrain_border_m: float = 80.0

    # ---- reward values tied to the forward limit (see the properties) --------
    track_std_k: float = 0.4  # tracking std = k * |cmd|, up to the derived max
    track_avg_std_ratio: float = 0.675  # avg-velocity std max, relative to x's

    @property
    def num_bins(self) -> int:
        return self.x_bins * self.y_bins * self.yaw_bins

    @property
    def track_std_max_x(self) -> float:
        """Keeps the tracking kernel alive at the top of the forward range."""
        return self.track_std_k * self.x_limit[1]

    @property
    def track_avg_std_max(self) -> float:
        return self.track_std_max_x * self.track_avg_std_ratio

    @property
    def max_forward_speed(self) -> float:
        """Pay `directional_progress` and the linear x kernel up to the limit."""
        return self.x_limit[1]


GRID_CURRICULUM = GridCurriculumCfg()
"""The values training uses."""
