"""Heading error in the four wheel slots of ``joint_pos`` (CURRICULUM_PLAN 7.1, 12.4; IMPLEMENTATION_GUIDE WP4).

In every segment of every lane the policy sees, in the (otherwise always-zero) wheel slots of ``joint_pos``,
``+k e`` on the left wheels and ``-k e`` on the right (``k = 2``), where ``e`` is the heading error integrated
from the **noisy, biased** gyro and the **commanded** yaw rate the actor observes, clamped to +-0.5 rad, reset at
episode start. ``final.pt`` computes the same from its inputs (``deploy/wrapper.py``); both call the one
integrator :func:`xterra_loco.deploy.wrapper.heading_error_update`.

Why the noise is sampled here: mjlab adds observation noise AFTER the term function, so a term that integrated
the gyro could only see the clean value (``cg_implementation`` did that), while ``final.pt`` integrates the
noisy one. This module therefore draws the actor's gyro sample itself, once per control step:

    gyro_actor = gyro_true + bias + U(-level, +level)      (per axis, raw rad/s)

* ``level`` is the per-episode gyro noise level owned by the environment (CP 6.1: 0.05 rad/s in 90 % of
  episodes, 0.2 in 10 %): read from the blackboard key ``gyro_noise_level`` [B] whenever it is present and
  latched; until a value has been seen, ``curriculum_cfg.NOISE_GYRO`` (0.05).
* ``bias`` is the per-episode gyro bias (CP 6.1, +-0.01 rad/s per axis): blackboard key ``gyro_bias`` [B,3]
  when present (latched), else drawn here at every episode start.

:func:`actor_gyro` returns that same sample: wire it as the actor's ``base_ang_vel`` term **with no mjlab
noise** (``noise=None``, ``scale`` as before), so the gyro the actor sees and the gyro the heading error
integrates are one and the same, as inside ``final.pt``. ``heading_hold`` and the other rewards still read the
TRUE heading (RR 0.5, the command term publishes ``heading_err`` for them).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from xterra_loco.deploy.wrapper import WHEEL_SLOT_SIGN, WHEEL_SLOTS, heading_error_update

from . import xt_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STATE_ATTR = "_xt_heading"
DEFAULT_GYRO_SENSOR = "robot/imu_ang_vel"


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def _true_gyro(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    try:
        return env.scene[sensor_name].data
    except (KeyError, AttributeError):
        return env.scene["robot"].data.root_link_ang_vel_b


def _new_state(env: "ManagerBasedRlEnv") -> dict:
    C = _C()
    n, dev = env.num_envs, env.device
    z = torch.zeros(n, device=dev)
    return {"level": torch.full((n,), C.NOISE_GYRO, device=dev),
            "bias": (torch.rand(n, 3, device=dev) * 2.0 - 1.0) * C.GYRO_BIAS,
            "yaw": z.clone(), "ref": z.clone(), "e": z.clone(), "gyro": torch.zeros(n, 3, device=dev),
            "step": None}


def heading_state(env: "ManagerBasedRlEnv", command_name: str = "twist",
                  sensor_name: str = DEFAULT_GYRO_SENSOR) -> dict:
    """The per-env integrator, advanced once per control step (the first call in a step does it).

    Called from observation terms, i.e. after resets and after the command manager has produced this step's
    command, exactly when ``final.pt`` sees the frame."""
    C = _C()
    st = getattr(env, STATE_ATTR, None)
    if st is None or st["e"].shape[0] != env.num_envs:
        st = _new_state(env)
        setattr(env, STATE_ATTR, st)
    step = int(env.common_step_counter)
    if st["step"] == step:
        return st
    reset = env.episode_length_buf == 0
    lvl = xt_state.get(env, "gyro_noise_level", None)
    if lvl is not None:
        st["level"] = torch.as_tensor(lvl, device=env.device, dtype=torch.float32).expand(env.num_envs).clone()
    bias = xt_state.get(env, "gyro_bias", None)
    if bias is not None:
        st["bias"] = torch.as_tensor(bias, device=env.device, dtype=torch.float32).expand(env.num_envs, 3).clone()
    elif bool(reset.any()):
        k = int(reset.sum())
        st["bias"][reset] = (torch.rand(k, 3, device=env.device) * 2.0 - 1.0) * C.GYRO_BIAS
    noise = (torch.rand(env.num_envs, 3, device=env.device) * 2.0 - 1.0) * st["level"].unsqueeze(1)
    gyro = _true_gyro(env, sensor_name) + st["bias"] + noise
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    yaw, ref, e = heading_error_update(st["yaw"], st["ref"], gyro[:, 2], wz_cmd, float(env.step_dt),
                                       float(C.HEADING_SLOT_EMAX))
    zero = torch.zeros_like(e)
    st["yaw"] = torch.where(reset, zero, yaw)
    st["ref"] = torch.where(reset, zero, ref)
    st["e"] = torch.where(reset, zero, e)
    st["gyro"] = gyro
    st["step"] = step
    return st


def heading_error(env: "ManagerBasedRlEnv", command_name: str = "twist",
                  sensor_name: str = DEFAULT_GYRO_SENSOR) -> torch.Tensor:
    """[B] the heading error the policy sees (rad, |e| <= 0.5): ``final.pt``'s math on the actor's gyro."""
    return heading_state(env, command_name, sensor_name)["e"]


def actor_gyro(env: "ManagerBasedRlEnv", sensor_name: str = DEFAULT_GYRO_SENSOR,
               command_name: str = "twist") -> torch.Tensor:
    """[B,3] the actor's gyro (true + per-episode bias + per-episode-level noise, raw rad/s): the sample the
    heading error integrates. Use as the actor ``base_ang_vel`` term with ``noise=None``."""
    return heading_state(env, command_name, sensor_name)["gyro"]


def heading_slot_values(env: "ManagerBasedRlEnv", command_name: str = "twist",
                        sensor_name: str = DEFAULT_GYRO_SENSOR) -> torch.Tensor:
    """[B,4] what goes into the wheel slots (FL, FR, RL, RR): ``+k e`` left, ``-k e`` right."""
    C = _C()
    e = heading_error(env, command_name, sensor_name)
    sign = torch.tensor(WHEEL_SLOT_SIGN, device=e.device, dtype=e.dtype)
    return C.HEADING_SLOT_K * e.unsqueeze(1) * sign


def joint_pos_heading_slots(env: "ManagerBasedRlEnv", asset_cfg, command_name: str = "twist",
                            biased: bool = False, sensor_name: str = DEFAULT_GYRO_SENSOR) -> torch.Tensor:
    """``joint_pos_rel_without_wheel`` (16, interleaved order) with the heading slots written in."""
    from .observations import joint_pos_rel_without_wheel

    jp = joint_pos_rel_without_wheel(env, asset_cfg, biased=biased).clone()
    jp[:, list(WHEEL_SLOTS)] = heading_slot_values(env, command_name, sensor_name).to(jp.dtype)
    return jp
