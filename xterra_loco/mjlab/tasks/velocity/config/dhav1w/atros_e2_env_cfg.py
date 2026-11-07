"""dhav1w ATRos E2 environment configuration.

Retains the exact E1 ATRos architecture, 60-D observation / 16-D action contracts,
and 26-term reward set, while correcting the terrain promotion threshold in the
curriculum so that level promotion is achievable at the starting speed (0.5 m/s)
and the forward speed ceiling ramps progressively up to 2.0 m/s.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    atros_terrain_levels_vel,
)


def dhav1w_atros_e2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Env config for ATRos Experiment E2."""
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    if play:
        return cfg

    # 1. Replace hardcoded tile-half-width promotion (12 m) with adaptive promotion
    # that is achievable at 0.5 m/s starting velocity while preserving full 12 m bar at high speeds.
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
        func=atros_terrain_levels_vel,
        params={"command_name": "twist"},
    )

    # 2. Speed curriculum: ramp forward speed from 0.5 to 2.0 m/s with fleet mean terrain level
    cfg.curriculum["speed_levels"].params = {
        "command_name": "twist",
        "x_min": 0.5,
        "x_max": 2.0,
    }

    return cfg

