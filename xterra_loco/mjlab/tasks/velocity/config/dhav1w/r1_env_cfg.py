"""dhav1w R1: the single best-guess run on top of the E2 baseline.

Registered as ``xTerra-Mjlab-Velocity-Baseline-Dhav1w-E2-R1``. Starts from
:func:`.e2_env_cfg.dhav1w_e2_env_cfg` (flat corridor, tracking-gated ladder,
stock 26 rewards, payload randomization) and changes six things (plan/single_run.md):

1. Ladder to 7.0 m/s; every forward tracking kernel / progress cap scaled to it.
2. Looser promotion/demotion error bars from the 4.0 m/s rung up.
3. ``wheel_air_dwell``, ``wheel_contact_cycles``, ``soft_landing`` speed-gated:
   full weight below 3.0 m/s commands, zero above 3.6 m/s.
4. ACS forward-command sampling around the current speed (+-1 m/s), with
   1-2 s resampling so a 14 s episode can ramp to the top of the ladder.
5. Left-right mirror augmentation (runner cfg, see ``dhav1w_r1_runner_cfg``).
6. Forward tracking reward scaled by ``1 + cmd_x / 7``.

Plus logging-only diagnostics (``Curriculum/r1_diag/*``). Observation and
action contracts are E2's (360-d actor, 16 actions), so E2 checkpoints
warm-start into this task.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2_env_cfg import dhav1w_e2_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    dhav1w_baseline_e2_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.r1 import (
    r1_diagnostics,
    speed_gated,
    speed_scaled,
    upgrade_twist_to_acs,
)

R1_TOP_SPEED = 7.0
R1_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0)
_GATE_LO, _GATE_HI = 3.0, 3.6
_GATED_TERMS = ("wheel_air_dwell", "wheel_contact_cycles", "soft_landing")


def dhav1w_e2_r1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_e2_env_cfg(play=play)

    # 1. Kernels and caps scaled to the 7 m/s ladder (k * x_max, as E2 does for 5).
    _set(cfg, "track_lin_vel_x", std_max=0.4 * R1_TOP_SPEED)
    _set(cfg, "track_avg_lin_vel_xy", std_max=0.27 * R1_TOP_SPEED)
    _set(cfg, "track_lin_vel_x_lin", scale=R1_TOP_SPEED + 0.5)
    _set(cfg, "directional_progress", max_progress_rate=R1_TOP_SPEED + 0.5)

    # 3. Speed-gated wheel-air penalties.
    for name in _GATED_TERMS:
        term = cfg.rewards.get(name)
        if term is None:
            raise KeyError(f"R1 expects reward term {name!r} in the E2 reward set")
        term.func = speed_gated(term.func)
        term.params = {**term.params, "gate_lo": _GATE_LO, "gate_hi": _GATE_HI}

    # 6. Forward tracking weight grows with the commanded speed.
    track_x = cfg.rewards["track_lin_vel_x"]
    track_x.func = speed_scaled(track_x.func)
    track_x.params = {**track_x.params, "v_ref": R1_TOP_SPEED}

    # 4. ACS + short resampling.
    upgrade_twist_to_acs(cfg, acs_delta=1.0)
    cfg.commands["twist"].resampling_time_range = (1.0, 2.0)

    if play:
        return cfg

    # 1-2. Ladder to 7.0 with looser bars from 4.0 m/s.
    speed = cfg.curriculum["speed_levels"]
    speed.params = {
        **speed.params,
        "speed_ladder": R1_LADDER,
        "rel_err_threshold_high": 0.35,
        "demote_rel_err_high": 0.50,
        "high_rung_from": 4.0,
    }
    cfg.curriculum["r1_diag"] = CurriculumTermCfg(
        func=r1_diagnostics,
        params={"lo_cmd": _GATE_LO, "hi_cmd": _GATE_HI},
    )
    return cfg


def _set(cfg: ManagerBasedRlEnvCfg, term: str, **params) -> None:
    r = cfg.rewards.get(term)
    if r is None:
        raise KeyError(f"R1 expects reward term {term!r} in the E2 reward set")
    r.params = {**r.params, **params}


def dhav1w_r1_runner_cfg(symmetry: bool = True):
    """E2 runner + left-right mirror data augmentation (Mittal et al. 2024).

    ``symmetry=False`` is R1b: the same task without augmentation. rsl_rl's
    augmentation reuses each sample's old log-prob for its mirrored copy, which
    assumes a near-symmetric policy; warm-started from the (asymmetric) E2 donor
    this drove one R1 seed to collapse (84% falls) within 800 iterations.
    """
    import dataclasses

    from mjlab.rl import RslRlPpoAlgorithmCfg

    @dataclasses.dataclass
    class _PpoWithSymmetryCfg(RslRlPpoAlgorithmCfg):
        symmetry_cfg: dict | None = None

    cfg = dhav1w_baseline_e2_runner_cfg()
    if not symmetry:
        cfg.experiment_name = "mjlab/dhav1w/r1b"
        cfg.max_iterations = 4000
        cfg.save_interval = 200
        return cfg
    alg = cfg.algorithm
    cfg.algorithm = _PpoWithSymmetryCfg(
        **{f.name: getattr(alg, f.name) for f in dataclasses.fields(alg)},
        symmetry_cfg={
            "data_augmentation_func": (
                "xterra_loco.mjlab.tasks.velocity.mdp.r1:lr_mirror_augmentation"
            ),
            "use_data_augmentation": True,
            "use_mirror_loss": False,
            "mirror_loss_coeff": 0.0,
        },
    )
    cfg.experiment_name = "mjlab/dhav1w/r1"
    cfg.max_iterations = 4000
    cfg.save_interval = 200
    return cfg
