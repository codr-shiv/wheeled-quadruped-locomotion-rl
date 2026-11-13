"""dhav1w ``sprint v2`` env -- the sprint task with the fixes from run
sprint_resume_20261112 (stopped at it 5600).

Registered as ``xTerra-Mjlab-Velocity-SprintV2-Dhav1w`` (PPO + symmetry +
velocity estimator, see ``rl_cfg.dhav1w_sprint_v2_ppo_runner_cfg``).

Changes vs ``sprint_env_cfg``:

1. directional_progress / off_direction: leg detection keyed on the ramp
   TARGET (code fix in go2_parity_rewards; active for any ramped command), and
   the payable progress rate capped at |cmd| * 1.1 (``command_rate_slack``) --
   the fleet-wide cap paid a 1 m/s command for driving at the curriculum cap.
2. Speed gate decoupled from terrain: falls are counted only on the flat column
   or rough levels <= 6 (<= ~3.5 cm). Bar 0.10. The cap starts at
   ``START_CAP_X`` (1.0 m/s, from scratch).
3. Heading: 80% heading-controlled envs (was 50%), 70% of those HOLD their
   current heading (the dash case) instead of turning to a random one.
4. ``est_target`` obs group: true body-frame linear velocity, noise-free, the
   supervised target of the velocity estimator (not an actor input).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.sprint import RampedVelocityCommandCfg

from .sprint_env_cfg import dhav1w_sprint_env_cfg

START_CAP_X = 1.0
"""Speed cap at iteration 0. 1.0 for a from-scratch run (the trained default).
Set it to the donor's cap (1.75 for sprint_resume_20261112/model_5600) only
when warm-starting: curriculum state is not saved in checkpoints."""


def dhav1w_sprint_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_env_cfg(play=play)

    # 4. estimator target (also present in play so checkpoints load and the
    #    estimate can be compared against truth)
    cfg.observations["est_target"] = ObservationGroupCfg(
        terms={"base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel)},
        enable_corruption=False,
        concatenate_terms=True,
        nan_policy="warn",
        nan_check_per_term=False,
    )

    # 1. progress capped at the command
    prog = cfg.rewards.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "command_rate_slack": 0.1}

    twist = cfg.commands["twist"]
    assert isinstance(twist, RampedVelocityCommandCfg)
    if play:
        return cfg

    # 3. heading hold
    twist.rel_heading_envs = 0.8
    twist.hold_heading_frac = 0.7

    # 2. terrain-decoupled speed gate
    cfg.curriculum["sprint"].params = {
        **cfg.curriculum["sprint"].params,
        "x_start": START_CAP_X,
        "fall_bar": 0.10,
        "gate_terrain_max_level": 6,
        "gate_flat_type": 0,  # sub_terrains order: flat, random_rough
    }
    twist.ranges.lin_vel_x = (-1.0, START_CAP_X)
    return cfg
