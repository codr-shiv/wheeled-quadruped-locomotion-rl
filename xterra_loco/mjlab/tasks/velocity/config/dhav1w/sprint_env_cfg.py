"""dhav1w ``sprint`` env -- two-fold curriculum toward an 8 m/s ceiling.

Registered as ``xTerra-Mjlab-Velocity-Sprint-Dhav1w``. Derives from
phase1-highspeed and keeps its obs/action/reward contract (so HighSpeed
checkpoints warm-start). Changes:

1. twist command -> ``RampedVelocityCommand`` (acceleration-limited, every
   episode launches from standing, delayed yaw, turns shrink with speed).
2. ``speed_levels`` (terrain-tied) -> ``sprint_two_fold`` (tracking + falls
   gated, x 1.0 -> 8.0 m/s, yaw 0.5 -> 1.5 rad/s, kernels/progress tied to cap).
3. Terrain: flat + uneven <= 0.10 m only (the challenge envelope); no slopes,
   no drops. The terrain-level curriculum still runs on the rough column.
4. Episode 16 s with 8 s resampling: a 0 -> 8 m/s ramp at 2 m/s^2 is 4 s,
   leaving steady-state time at the top of each segment.

Payload: phase1's full band (up to +10.8 kg, COM offsets) is inherited from
step 0, so the speed fold can never outrun payload robustness.
"""

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.sprint import (
    RampedVelocityCommandCfg,
    sprint_two_fold,
)

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

X_MAX = 8.0

_SPRINT_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(24.0, 24.0),
    border_width=50.0,
    num_rows=20,
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.4),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.6,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
    },
)


def dhav1w_sprint_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    cfg.episode_length_s = 16.0

    # ---- Fold 2: swap twist for the ramped command, keeping every field ----
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraVelocityCommandCfg)
    twist = RampedVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    )
    twist.init_velocity_prob = 0.0
    cfg.commands["twist"] = twist

    # ---- terrain ----
    gen = copy.deepcopy(_SPRINT_TERRAIN_CFG)
    if play:
        gen.num_rows, gen.num_cols, gen.border_width = 5, 5, 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0

    # divergence guard comfortably above the ceiling
    term = cfg.terminations.get("bad_root_state")
    if term is not None:
        term.params = {**term.params, "max_lin_vel": X_MAX + 4.0}

    # ---- NaN hardening (run sprint_20261111_235727 died at it 1040 on a NaN
    # in the CRITIC obs) ----
    # `bad_root_state` only checks root qvel + joint pos/vel, and runs BEFORE
    # the post-reset `sim.forward()`. A contact-solver blow-up can leave those
    # finite while qacc / qacc_warmstart / sensordata go NaN; forward() then
    # yields NaN contact forces / ray heights / base velocity -- critic-only
    # terms -- and rsl_rl's check_nan aborts the whole run.
    #  1. mjlab's `nan_detection` terminates on ANY non-finite physics state
    #     (qpos, qvel, qacc, qacc_warmstart, sensordata); the reset clears it.
    #  2. Observation groups sanitize residual NaN/Inf to 0 for the one step
    #     before (1) resets the env, and log the term + env ids ("warn") so the
    #     source shows up in the stdout log instead of killing the run.
    cfg.terminations["nan_state"] = TerminationTermCfg(func=mjlab_mdp.nan_detection)
    for name, group in cfg.observations.items():
        group.nan_policy = "warn"
        group.nan_check_per_term = name == "critic"  # name the term; actor is 7 cheap terms

    if play:
        twist.ranges.lin_vel_x = (X_MAX - 1.0, X_MAX - 1.0)  # 7 m/s dash
        twist.accel_range = (2.5, 2.5)
        return cfg

    twist.resampling_time_range = (8.0, 8.0)
    twist.ranges.lin_vel_x = (-1.0, 1.0)  # starting box; fold 1 owns it
    twist.ranges.ang_vel_z = (-0.5, 0.5)

    # ---- Fold 1: adaptive envelope (replaces terrain-tied speed_levels) ----
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mjlab_mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        ),
        "sprint": CurriculumTermCfg(
            func=sprint_two_fold,
            params={"command_name": "twist", "x_start": 1.0, "x_max": X_MAX},
        ),
    }
    return cfg
