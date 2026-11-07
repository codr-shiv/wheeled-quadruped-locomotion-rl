"""R1 additions on top of the E2 baseline: speed-gated wheel-air penalties,
speed-scaled tracking, ACS command sampling, left-right mirror augmentation
and leg-regime diagnostics.

Each piece is a separate, opt-in building block; only the R1 task config
(``config/dhav1w/r1_env_cfg.py``) switches them on, so the E2 baseline tasks
are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraVelocityCommand,
    XTerraVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# --------------------------------------------------------------- reward gates
def speed_gated(inner: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Scale a reward term by g(cmd_x): 1 below ``gate_lo``, linear to 0 at ``gate_hi``.

    Used on the wheel-air penalties: four-wheel contact stays enforced in the
    rolling regime, but above the wheels' rolling limit (3.44 m/s) the legs must
    be free to lift wheels, which those penalties otherwise charge every step.
    """

    def term(
        env: "ManagerBasedRlEnv",
        gate_command_name: str = "twist",
        gate_lo: float = 3.0,
        gate_hi: float = 3.6,
        **params,
    ) -> torch.Tensor:
        cmd_x = env.command_manager.get_command(gate_command_name)[:, 0]
        g = torch.clamp((gate_hi - cmd_x) / (gate_hi - gate_lo), min=0.0, max=1.0)
        return inner(env, **params) * g

    term.__name__ = f"speed_gated_{inner.__name__}"
    return term


def speed_scaled(inner: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Scale a reward term by ``1 + max(cmd_x, 0) / v_ref`` (Hound: tracking weight
    grows with commanded speed so speed-dependent penalties don't win at the top)."""

    def term(
        env: "ManagerBasedRlEnv",
        scale_command_name: str = "twist",
        v_ref: float = 7.0,
        **params,
    ) -> torch.Tensor:
        cmd_x = env.command_manager.get_command(scale_command_name)[:, 0]
        return inner(env, **params) * (1.0 + torch.clamp(cmd_x, min=0.0) / v_ref)

    term.__name__ = f"speed_scaled_{inner.__name__}"
    return term


# ------------------------------------------------------------ ACS commands
class XTerraAcsVelocityCommand(XTerraVelocityCommand):
    """Adaptive command scheduling (BlackPanther2, arXiv 2609.13289, Eq. 8).

    After the parent's lanes are drawn, the forward command of every moving
    env outside the at-cap and low-speed lanes is replaced by
    ``clip(v_x_now + U(-delta, +delta), x_min, cap_x)``: the next command stays
    within reach of the body's current speed, so the policy learns accelerations
    the hardware can deliver instead of chasing jumps it cannot.
    """

    cfg: "XTerraAcsVelocityCommandCfg"

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        sel = (
            ~self.is_standing_env[env_ids]
            & ~self.is_atcap_env[env_ids]
            & ~self.is_lowspeed_env[env_ids]
            & ~self.is_probe_env[env_ids]
        )
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        delta = float(self.cfg.acs_delta)
        x_lo, x_hi = (float(v) for v in self.cfg.ranges.lin_vel_x)
        v_now = self.robot.data.root_link_lin_vel_b[ids, 0]
        # At an episode reset the body state may still hold the previous
        # episode's velocity; every episode starts from standing, so use 0.
        just_reset = self._env.episode_length_buf[ids] <= 1
        v_now = torch.where(just_reset, torch.zeros_like(v_now), v_now)
        step = (torch.rand_like(v_now) * 2.0 - 1.0) * delta
        lo = torch.full_like(v_now, x_lo)
        # forward-only lane keeps its positive-x contract
        lo = torch.where(self.is_forward_env[ids], torch.clamp(lo, min=0.0), lo)
        self.vel_command_b[ids, 0] = torch.clamp(v_now + step, min=lo, max=torch.full_like(v_now, x_hi))
        self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class XTerraAcsVelocityCommandCfg(XTerraVelocityCommandCfg):
    """:class:`XTerraVelocityCommandCfg` + ACS."""

    acs_delta: float = 1.0
    """Half-width (m/s) of the window around the current forward speed."""

    def build(self, env: "ManagerBasedRlEnv") -> XTerraAcsVelocityCommand:
        return XTerraAcsVelocityCommand(self, env)


def upgrade_twist_to_acs(env_cfg, acs_delta: float = 1.0) -> None:
    """Swap the twist term for its ACS subclass IN PLACE, keeping every field."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    env_cfg.commands["twist"] = XTerraAcsVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)},
        acs_delta=acs_delta,
    )


# ------------------------------------------------------ mirror augmentation
# One actor frame (60) is TERM-MAJOR over the history: each term holds its own
# H frames contiguously, oldest first. Term widths in order (xTerra contract):
_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
# command, base_ang_vel, projected_gravity, joint_pos, joint_vel, actions, pose_cmd

# Per-leg interleaved joint order FL, FR, RL, RR x (hip, thigh, calf, wheel).
# Mirroring swaps left/right legs; hip abduction (axis x in the MJCF) flips
# sign, thigh/calf/wheel (axis y, identical on both sides, no rotated body
# frames) keep theirs.
_JOINT_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
_JOINT_SIGN = tuple(-1.0 if i % 4 == 0 else 1.0 for i in range(16))

_TERM_MAPS = (
    ((0, 1, 2), (1.0, -1.0, -1.0)),   # command: vx, -vy, -wz
    ((0, 1, 2), (-1.0, 1.0, -1.0)),   # angular velocity (pseudovector): -wx, wy, -wz
    ((0, 1, 2), (1.0, -1.0, 1.0)),    # projected gravity: gx, -gy, gz
    (_JOINT_PERM, _JOINT_SIGN),       # joint_pos
    (_JOINT_PERM, _JOINT_SIGN),       # joint_vel
    (_JOINT_PERM, _JOINT_SIGN),       # last action
    ((0, 1, 2), (1.0, 1.0, -1.0)),    # pose command: height, pitch, -roll
)

_MIRROR_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def actor_mirror_index(history: int, device: torch.device | str = "cpu"):
    """(index, sign) so that ``mirrored = obs[:, index] * sign`` for the term-major
    ``history``-frame actor observation."""
    key = (history, str(device))
    if key not in _MIRROR_CACHE:
        idx, sgn, off = [], [], 0
        for width, (perm, sign) in zip(_TERM_WIDTHS, _TERM_MAPS):
            for f in range(history):
                base = off + f * width
                idx.extend(base + p for p in perm)
                sgn.extend(sign)
            off += width * history
        _MIRROR_CACHE[key] = (
            torch.tensor(idx, dtype=torch.long, device=device),
            torch.tensor(sgn, dtype=torch.float32, device=device),
        )
    return _MIRROR_CACHE[key]


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    frame = sum(_TERM_WIDTHS)
    if obs.shape[-1] % frame:
        raise ValueError(f"actor obs width {obs.shape[-1]} is not a multiple of {frame}")
    idx, sgn = actor_mirror_index(obs.shape[-1] // frame, obs.device)
    return obs[..., idx] * sgn.to(obs.dtype)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(_JOINT_PERM, dtype=torch.long, device=actions.device)
    sign = torch.tensor(_JOINT_SIGN, dtype=actions.dtype, device=actions.device)
    return actions[..., perm] * sign


def lr_mirror_augmentation(env=None, obs=None, actions=None):
    """rsl_rl ``Symmetry`` data-augmentation function: [original; left-right mirror].

    Only the actor group is mirrored. The critic group is duplicated unchanged:
    under the task's left-right symmetry a mirrored state has the same value, and
    rsl_rl repeats returns/advantages for the mirrored half, so the critic only
    needs to keep predicting the original value.
    """
    del env
    obs_out = act_out = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor_obs(obs["actor"])
        obs_out = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        act_out = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_out, act_out


# ------------------------------------------------------------- diagnostics
_WHEEL_JOINT_IDX = (3, 7, 11, 15)


def r1_diagnostics(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    lo_cmd: float = 3.0,
    hi_cmd: float = 3.6,
    brake_wheel_speed: float = 45.0,
    air_min: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Logging-only "curriculum" term: is the leg regime engaging, and only fast?

    * ``air_frac_hi`` / ``air_frac_lo``: share of wheels airborne for longer than
      ``air_min`` s (sustained lift, past ``wheel_air_dwell``'s grace + ramp) for
      envs commanded above ``hi_cmd`` / below ``lo_cmd``. R1 expects the first to
      rise and the second to stay near zero (the gate must not leak).
      ``air_raw_lo`` counts any air time > 0, i.e. includes one-step contact
      flicker, for comparison.
    * ``vx_hi``: mean forward speed of the high-command envs.
    * ``brake_frac``: share of grounded wheels spinning faster than the motor's
      zero-torque speed (back-EMF braking).
    """
    del env_ids
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    air = env.scene[sensor_name].data.current_air_time
    airborne = (air > 0.0).float()
    air_frac = (air > air_min).float().mean(dim=1)
    robot = env.scene["robot"]
    w = robot.data.joint_vel[:, list(_WHEEL_JOINT_IDX)].abs()
    grounded = 1.0 - airborne
    braking = ((w > brake_wheel_speed).float() * grounded).sum(dim=1)
    brake_frac = braking / grounded.sum(dim=1).clamp(min=1.0)
    vx = robot.data.root_link_lin_vel_b[:, 0]

    def _mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return (x * m).sum() / m.sum().clamp(min=1.0)

    hi = (cmd_x > hi_cmd).float()
    lo = (cmd_x < lo_cmd).float()
    return {
        "air_frac_hi": _mean(air_frac, hi),
        "air_frac_lo": _mean(air_frac, lo),
        "air_raw_lo": _mean(airborne.mean(dim=1), lo),
        "vx_hi": _mean(vx, hi),
        "brake_frac": brake_frac.mean(),
        "hi_cmd_share": hi.mean(),
    }
