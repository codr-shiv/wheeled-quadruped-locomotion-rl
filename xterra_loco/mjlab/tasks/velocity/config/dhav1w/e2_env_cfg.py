"""dhav1w Experiment 2 (E2) environment configuration for 5 m/s target.

Shared identical environment configuration for both Baseline E2 and ATRos E2:
- Isolated 480 m continuous flat terrain corridor (BoxFlatTerrainCfg, proportion=1.0)
- Decoupled tracking-gated forward speed curriculum (0.5 -> 5.0 m/s ladder)
- High-speed directional progress headroom (max_progress_rate: 5.5 m/s)
- Scaled exponential tracking kernel (std_max: 2.0 m/s = k * 5.0 m/s)
- Linear velocity tracking assistance (scale: 6.0 m/s)
- At-cap command lane (25% share) to ensure high-band certification exposure
- Identical 26 reward terms, payload domain randomization, and H-Inf adversary
"""

from __future__ import annotations

import copy
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.terrains import BoxFlatTerrainCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg,
    _HIGHSPEED_TERRAIN_CFG,
)
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    tracking_gated_speed_levels,
)


def dhav1w_e2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Shared environment configuration for Experiment 2 (Baseline & ATRos)."""
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    # 1. Isolated Flat Terrain Corridor
    # Uses 1-column flat generator (20 rows x 24 m = 480 m corridor + 50 m aprons)
    # Guaranteed 100% of envs spawn on flat terrain with zero lateral obstacle borders.
    flat_generator = copy.deepcopy(_HIGHSPEED_TERRAIN_CFG)
    flat_generator.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=1.0)
    }
    if play:
        flat_generator.num_rows = 5
        flat_generator.border_width = 10.0
    cfg.scene.terrain.terrain_generator = flat_generator
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.max_init_terrain_level = (
        flat_generator.num_rows - 1 if play else 0
    )

    # 2. Command Box & At-Cap Certification Lane
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.5, 0.5)  # Starting box
    twist.resampling_time_range = (7.0, 7.0)
    # 25% of moving envs sample in the high band [0.85*cap, cap] to feed the certification gate
    twist.rel_atcap_envs = 0.25
    twist.atcap_band_frac = 0.15

    # 3. Reward Adjustments for 5 m/s Target
    # Directional progress: raise cap to 5.5 m/s to maintain positive gradient above 3 m/s
    prog = cfg.rewards.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "max_progress_rate": 5.5}

    # Tracking reward std_max: scale to 2.0 (k * x_max = 0.4 * 5.0) to prevent
    # vanishing exponential gradient at high speeds while preserving 0.1 std_min at low speeds
    track_x = cfg.rewards.get("track_lin_vel_x")
    if track_x is not None:
        track_x.params = {**track_x.params, "k": 0.4, "std_min": 0.1, "std_max": 2.0}

    # Linear tracking reward: ensure scale spans full command envelope
    track_x_lin = cfg.rewards.get("track_lin_vel_x_lin")
    if track_x_lin is not None:
        track_x_lin.params = {**track_x_lin.params, "scale": 6.0}

    # 4. Observation Sanitization: protect against contact solver spikes
    cfg.observations["actor"].nan_policy = "sanitize"
    cfg.observations["critic"].nan_policy = "sanitize"

    if play:
        cfg.curriculum = {}
        return cfg

    # 5. Decoupled Tracking-Gated Speed Curriculum
    cfg.curriculum = {
        "speed_levels": CurriculumTermCfg(
            func=tracking_gated_speed_levels,
            params={
                "command_name": "twist",
                "speed_ladder": (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0),
                "rel_err_threshold": 0.25,
                "survival_rate_threshold": 0.90,
                "min_samples": 16,
                "ema_alpha": 0.1,
                "promote_consecutive": 2,
                "demote_consecutive": 4,
                "demote_rel_err": 0.40,
                "demote_survival_rate": 0.70,
                "cooldown_steps": 100,
            },
        )
    }

    return cfg

