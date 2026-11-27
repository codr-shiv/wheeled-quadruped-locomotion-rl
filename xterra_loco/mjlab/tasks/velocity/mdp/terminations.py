"""Terminations (REWARD_REFERENCE 12.1) and the step-start blackboard hook.

Falls (terminated, -250 via ``fall``): tilt > TILT_TERMINATE_RAD (mjlab ``bad_orientation``); a non-wheel
body on the ground (mjlab ``illegal_contact`` on ``body_ground_touch``); ``self_contact`` (D2, any contact
between two robot bodies; MuJoCo already drops parent-child pairs, so the wheel never "touches" its own
calf); ``cg_below_floor`` (CG under max(0.24, h0 - 0.08) for 3 steps, not within 0.3 s of a push);
``front_edge_low`` (trunk front-bottom edge under 0.192 m above the terrain).

Time-outs (``time_out=True``, no penalty, not in fall statistics): episode end, ``off_grid`` (CP 8.2),
``bad_root_state`` (blown-up but finite state) and ``nan_guard.nonfinite_obs_reset``.

``xt_publish`` is not a termination: it is the FIRST termination term (always False) because the
termination manager is the first thing that runs after physics in every control step, so it is the one
place where per-step keys written for the rewards are fresh (see ``domain_randomization`` docstring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


# --------------------------------------------------------------------------- blackboard hook
def xt_publish(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Publish the environment's per-step blackboard keys (mu_wheel, mu_min, push_active, push_recent,
    payload_kg); never terminates."""
    from . import domain_randomization as dr

    dr.publish(env)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


# --------------------------------------------------------------------------- falls
def self_contact(env: "ManagerBasedRlEnv", sensor_name: str = "self_contact") -> torch.Tensor:
    """Any contact between two robot bodies (D2: conaffinity 1 as in the evaluator's MJCF)."""
    d = env.scene[sensor_name].data
    found = d.found.reshape(env.num_envs, -1)
    return (found > 0).any(dim=1)


def front_edge_low(env: "ManagerBasedRlEnv", sensor_name: str = "front_edge_terrain",
                   min_height: float | None = None) -> torch.Tensor:
    """Trunk front-bottom edge below ``min_height`` (FRONT_EDGE_TERMINATE_H) above the terrain under it
    (lowest of the left corner, middle and right corner)."""
    h = front_edge_height(env, sensor_name)
    lim = _C().FRONT_EDGE_TERMINATE_H if min_height is None else min_height
    return h < lim


def front_edge_height(env: "ManagerBasedRlEnv", sensor_name: str = "front_edge_terrain") -> torch.Tensor:
    """[B] height of the trunk's front-bottom edge above the terrain under it (min over its 3 sites).
    Ray misses (no terrain within range) read as high."""
    s = env.scene[sensor_name].data
    h = s.heights.reshape(env.num_envs, -1)
    miss = (s.distances.reshape(env.num_envs, -1) < 0)
    h = torch.where(miss | ~torch.isfinite(h), torch.full_like(h, 10.0), h)
    return h.min(dim=1).values


class cg_below_floor:
    """CG height under the hard floor max(CG_HARD_FLOOR_ABS, h0 - CG_HARD_FLOOR_BELOW_H0) for
    CG_HARD_FLOOR_STEPS consecutive steps, not within CG_HARD_FLOOR_PUSH_GRACE_S of a push (RR 4.1, 12.1).

    h (true CG height above the ground under the wheels) and h0 (stance CG height with this robot's payload)
    come from the rewards agent's ``cg_state(env)`` (keys ``h``, ``h0``)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.count.zero_()
        else:
            self.count[env_ids] = 0

    def __call__(self, env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
        from . import domain_randomization as dr
        from .cg_state import cg_state

        C = _C()
        s = cg_state(env, sensor_name)
        h = s["h"]
        h0 = s.get("h0")
        if h0 is None:   # cg_state without h0 (older version): twice h_min = stance CG height
            h0 = 2.0 * s["h_min"]
        floor = torch.clamp(h0 - C.CG_HARD_FLOOR_BELOW_H0, min=C.CG_HARD_FLOOR_ABS)
        below = (h < floor) & torch.isfinite(h)
        grace = dr.push_grace(env, C.CG_HARD_FLOOR_PUSH_GRACE_S)
        self.count = torch.where(below & ~grace, self.count + 1, torch.zeros_like(self.count))
        return self.count >= C.CG_HARD_FLOOR_STEPS


# --------------------------------------------------------------------------- time-outs
def off_grid(env: "ManagerBasedRlEnv", margin: float = 0.0) -> torch.Tensor:
    """The base has left the terrain grid onto the flat border (CP 8.2; use with ``time_out=True``)."""
    from xterra_loco.mjlab.terrains.grid import off_grid as _off

    return _off(env, margin)


def bad_root_state(
    env: ManagerBasedRlEnv,
    max_ang_vel: float = 50.0,
    max_lin_vel: float = 15.0,
    max_joint_vel: float = 300.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Blown-up state: base velocity outside healthy dynamics, a joint spinning above ``max_joint_vel``, or
    any non-finite root/joint state. Used as a TIME-OUT (RR 12.1: no -250, not a fall).

    A contact-solver escape leaves qvel finite but absurd (|w_xy| 1e2..1e4 rad/s), which passes the NaN
    guard; a wedged wheel can spin to 1e3+ rad/s with a healthy root and then overflow to NaN. Reads the
    free-joint slice of RAW ``qvel``: the ``root_link_*_vel`` properties derive from ``cvel``, which is one
    substep stale at termination time.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v_adr = asset.data.indexing.free_joint_v_adr
    if v_adr.numel() == 0:
        ang = torch.linalg.norm(asset.data.root_link_ang_vel_b, dim=-1)
        lin = torch.linalg.norm(asset.data.root_link_lin_vel_b, dim=-1)
        root_finite = torch.isfinite(ang) & torch.isfinite(lin)
    else:
        qvel = asset.data.data.qvel[:, v_adr]
        lin = torch.linalg.norm(qvel[:, 0:3], dim=-1)
        ang = torch.linalg.norm(qvel[:, 3:6], dim=-1)
        root_finite = torch.isfinite(qvel).all(dim=-1)
    bad = (ang > max_ang_vel) | (lin > max_lin_vel)
    jv = asset.data.joint_vel
    jp = asset.data.joint_pos
    bad |= (jv.abs() > max_joint_vel).any(dim=-1)
    state_finite = root_finite & torch.isfinite(jv).all(dim=-1) & torch.isfinite(jp).all(dim=-1)
    bad |= ~state_finite
    return bad
