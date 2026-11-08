"""THE tuning file for the stride-roll task (``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-StrideRoll``).

Implements the "Server 1" line of the Stride-Roll Implementation Plan (Nov 7, 2026):

* **Stride-roll gait.** Each wheel keeps rolling in stance while its leg sweeps it backward
  relative to the body, so ``v_body = omega_wheel * r + v_sweep``. Diagonal pairs (FL+RR,
  FR+RL) alternate stance and swing (a trot contact pattern, never all four airborne).
* **Reward**: one reward, two weight sets blended by a gate on the COMMANDED forward speed,
  ``g = clip((|vx_cmd| - v_lo) / (v_hi - v_lo), 0, 1)``, ``w = (1-g) w_roll + g w_stride``:
  rolling below the band, stride-roll above it.
* **Wheel-cap ladder**: a training-only clip of the wheel velocity targets to +-omega_cap
  (xTerra's wheel loop and motor model are untouched). Every step is a scaled copy of the
  3.44 m/s problem: any speed above omega_cap * r needs leg strokes. The cap rises when the
  robots commanded above cap speed actually exceed it by 0.25 m/s with few falls; the last
  step removes the override.
* **Flat ground, nominal physics** until the gait exists (the previous run's DR made the blind
  policy hedge to ~75% of every command). Robustness is a later stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

WHEEL_RADIUS = 0.086


@dataclass
class StrideRollCfg:
    # ---- wheel-cap ladder (rad/s); None = override removed (the unmodified task) ----
    wheel_caps: tuple = (16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0, None)
    # Command cap = cap speed + margin; the margin grows 0.8 -> 1.6 m/s up the ladder.
    margin_first: float = 0.8
    margin_last: float = 1.6
    final_command_cap: float = 5.5
    # Gate band with the override removed (plan: 2.8 / 3.3 m/s).
    final_v_lo: float = 2.8
    final_v_hi: float = 3.3
    band_lo_frac: float = 0.8  # with a cap: v_lo = 0.8 * cap speed, v_hi = cap speed

    # ---- promotion: robots commanded above cap speed + 0.3 must exceed it ----------
    decision_interval_steps: int = 350  # 7 s of control steps (~15 iterations)
    min_eval_steps: int = 3000  # settled env-steps above cap speed per decision
    # m/s above cap speed (plan: 0.3). Steady rolling cannot exceed the cap (the motor brakes
    # above its target), so 0.25 already proves leg propulsion with less risk of stalling.
    exceed_margin: float = 0.25
    max_fall_frac: float = 0.05  # plan: falls < 5%
    min_fall_episodes: int = 50
    passes_to_promote: int = 6  # consecutive passing decisions (~90 iterations)

    # ---- fixed lateral / yaw ranges (low-speed manoeuvring, judged) -------------------
    y_range: float = 0.5
    yaw_range: float = 1.0
    x_reverse_limit: float = 1.5
    # Base-pose command pinned to nominal above this forward command: the stride regime starts
    # at ~1.1 m/s on the first ladder step, and a random -0.30 m crouch command there makes the
    # first strides needlessly hard. Pose tracking is still trained below it.
    pin_pose_above_vx: float = 1.0

    # ---- reward weights: (w_roll, w_stride) --------------------------------------------
    # New stride terms (plan table).
    w_speed_linear: tuple = (0.0, 1.5)
    w_leg_contribution: tuple = (0.0, 1.0)
    w_stance_slip: tuple = (-0.1, -1.0)
    w_stance_sweep: tuple = (0.0, 0.5)
    w_diagonal_sync: tuple = (0.0, 0.5)
    w_diagonal_alternation: tuple = (0.0, 0.5)
    w_swing_time_band: tuple = (0.0, 0.3)
    w_touchdown_speed_match: tuple = (0.0, -0.2)
    swing_time_band_s: tuple = (0.06, 0.14)
    stance_slip_clip: float = 4.0
    # Existing xTerra terms re-weighted by the gate (plan table; base_height keeps a
    # stronger rolling weight because the README requires the INIT_STATE stance).
    blend: dict = field(default_factory=lambda: {
        "flat_orientation": (-2.5, -1.0),
        "base_height": (-10.0, -2.0),
        "wheel_air_dwell": (-1.0, 0.0),
        "wheel_contact_cycles": (-0.005, 0.0),
        "ground_reaction_force_moving": (-2e-5, -1e-5),
        "joint_pos_penalty": (-0.5, -0.15),
        "joint_deviation_hip": (-0.4, -0.12),
        "stand_still": (-0.5, -0.15),
        "action_rate": (-0.08, -0.024),
        "smoothness": (-0.04, -0.012),
        "cost_of_transport": (-0.4, -0.1),
    })

    # ---- environment -----------------------------------------------------------------
    episode_length_s: float = 14.0
    friction_range: tuple = (0.6, 1.0)  # nominal-ish; wide friction is the final stage


STRIDE_ROLL = StrideRollCfg()


def ladder_values(cfg: StrideRollCfg, k: int) -> dict:
    """Wheel cap, cap speed, command cap and gate band at ladder step ``k``."""
    caps = cfg.wheel_caps
    k = max(0, min(k, len(caps) - 1))
    cap = caps[k]
    if cap is None:
        return {"k": k, "wheel_cap": None, "cap_speed": None,
                "cmd_cap": cfg.final_command_cap, "v_lo": cfg.final_v_lo, "v_hi": cfg.final_v_hi}
    n_capped = sum(c is not None for c in caps)
    t = k / max(n_capped - 1, 1)
    cap_speed = cap * WHEEL_RADIUS
    margin = cfg.margin_first + (cfg.margin_last - cfg.margin_first) * t
    return {"k": k, "wheel_cap": float(cap), "cap_speed": cap_speed,
            "cmd_cap": min(cap_speed + margin, cfg.final_command_cap),
            "v_lo": cfg.band_lo_frac * cap_speed, "v_hi": cap_speed}
