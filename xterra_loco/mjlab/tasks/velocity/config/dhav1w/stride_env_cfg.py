"""Stride-roll task: ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-StrideRoll``.

Built on the two-fold task (its command generator with ramp / ACS leash / standing-start dash
lane, the NaN guard, the 70 deg fall termination and the mini-task reward fixes), then:

1. **Flat ground, nominal physics.** The previous run trained on heavy DR (friction down to ~0.2,
   +11 kg payload, 255 N pushes, terrain level 13) and the blind policy hedged: it ran ~75% of
   every command, in training and in xTerra's evaluator alike. Plan: "flat ground with nominal
   physics until the gait is stable". Payload, pushes and wide friction come in a final stage.
2. **Wheel-cap ladder** (``WheelCapVelocityAction`` + ``stride_ladder``): speed above the cap
   needs leg strokes, learned first at low speed.
3. **Blended reward**: rolling weights below the gate band, stride-roll weights above it, plus
   the plan's stride terms (leg speed contribution, stance slip, backward sweep, diagonal
   sync / alternation, swing time, touchdown speed match).

The policy contract is unchanged: actor 360-d, critic 414-d, 16 actions, same gains, scales and
+-45 rad/s wheel clip, so ``deploy.yaml`` and ``export_final.py`` work as before. Values live in
``stride_roll_cfg.py``.
"""

from __future__ import annotations

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import stride_terms as st
from xterra_loco.mjlab.tasks.velocity.mdp.stride_curriculum import stride_ladder
from xterra_loco.mjlab.tasks.velocity.mdp.wheel_cap_action import WheelCapVelocityActionCfg

from .highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_env_cfg
from .stride_roll_cfg import STRIDE_ROLL, StrideRollCfg, ladder_values

# The two-fold task wrapped these four in speed gates; the blend replaces those gates.
_UNGATED = {
    "wheel_air_dwell": xr.wheel_air_dwell,
    "wheel_contact_cycles": xr.wheel_touchdown_rate,
    "ground_reaction_force_moving": xr.ground_reaction_force_when_moving,
    "joint_pos_penalty": xr.joint_pos_penalty,
}
_GATE_KEYS = ("gate_lo", "gate_hi", "relax")


def _apply_rewards(cfg: ManagerBasedRlEnvCfg, sc: StrideRollCfg) -> None:
    R = cfg.rewards
    for name, (w_roll, w_stride) in sc.blend.items():
        r = R.get(name)
        if r is None:
            continue
        base = _UNGATED.get(name, getattr(r.func, "__wrapped__", None) or r.func)
        params = {k: v for k, v in r.params.items() if k not in _GATE_KEYS}
        if name == "wheel_contact_cycles":
            params.pop("command_name", None)
        r.func = st.blended(base, w_roll, w_stride, name)
        r.params = params
        r.weight = 1.0

    def add(name, func, w, **params):
        R[name] = RewardTermCfg(func=st.blended(func, w[0], w[1], name), weight=1.0, params=params)

    add("speed_linear", st.speed_linear, sc.w_speed_linear, command_name="twist")
    add("leg_speed_contribution", st.leg_speed_contribution, sc.w_leg_contribution)
    add("stance_slip", st.stance_slip, sc.w_stance_slip, clip=sc.stance_slip_clip)
    add("stance_sweep", st.stance_sweep, sc.w_stance_sweep)
    add("diagonal_sync", st.diagonal_sync, sc.w_diagonal_sync)
    add("diagonal_alternation", st.diagonal_alternation, sc.w_diagonal_alternation)
    add("swing_time_band", st.swing_time_band, sc.w_swing_time_band,
        lo=sc.swing_time_band_s[0], hi=sc.swing_time_band_s[1])
    add("touchdown_speed_match", st.touchdown_speed_match, sc.w_touchdown_speed_match)


def _apply_wheel_cap(cfg: ManagerBasedRlEnvCfg, initial_cap: float | None) -> None:
    actions = {}
    for name, a in cfg.actions.items():
        if name.startswith("Vel_"):
            a = WheelCapVelocityActionCfg(
                **{f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.init},
                initial_cap=initial_cap,
            )
        actions[name] = a
    cfg.actions = actions


def dhav1w_stride_roll_env_cfg(play: bool = False, sc: StrideRollCfg | None = None) -> ManagerBasedRlEnvCfg:
    sc = copy.deepcopy(sc or STRIDE_ROLL)
    cfg = dhav1w_highspeed_twofold_env_cfg(play=play)
    _apply_rewards(cfg, sc)
    first = ladder_values(sc, 0)
    _apply_wheel_cap(cfg, None if play else first["wheel_cap"])
    if play:
        return cfg

    # ---- flat ground, nominal physics ----
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    for ev in ("push_impulse", "push_robot", "base_inertia"):
        cfg.events.pop(ev, None)
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = sc.friction_range
    cfg.episode_length_s = sc.episode_length_s

    # ---- commands: ranges start at ladder step 0 (the curriculum then owns them) ----
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-min(first["cmd_cap"], sc.x_reverse_limit), first["cmd_cap"])
    twist.ranges.lin_vel_y = (-sc.y_range, sc.y_range)
    twist.ranges.ang_vel_z = (-sc.yaw_range, sc.yaw_range)
    twist.twofold.pin_pose_above_vx = sc.pin_pose_above_vx

    cfg.curriculum = {
        "stride_ladder": CurriculumTermCfg(func=stride_ladder, params={"command_name": "twist"}),
    }
    return cfg
