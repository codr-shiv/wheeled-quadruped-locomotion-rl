"""The problem statement's push test, as a training disturbance.

PS: "The lateral push will be of 250 N for 0.1 seconds." xTerra's task instead
sets the base velocity directly every 1-3 s (+-0.6 m/s in x/y, plus z and
angular kicks). This event applies a real horizontal force for ~0.1 s, mostly
lateral in the robot's heading frame, at a point above the trunk COM (where a
payload or a hand would push), so it also rolls the body.

250 N x 0.1 s = 25 N s, i.e. a 0.74-1.09 m/s lateral velocity change for the
22.9-33.7 kg robot (with payload).

Modelled on ``mjlab.envs.mdp.events.apply_body_impulse`` (same lifecycle:
cooldown -> trigger -> sustain -> expire, per-env timers, wrench cleared on
reset). Differences: horizontal only, a sampled magnitude + direction instead of
an independent range per world axis (which would also push vertically), and the
magnitude read from the call-time params so the curriculum can raise it.
Use with ``mode="step"``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class horizontal_push_impulse:
    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Entity = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        self._num_envs = env.num_envs
        self._device = env.device
        self._step_dt = env.step_dt
        self._num_bodies = (
            len(self._body_ids) if isinstance(self._body_ids, list) else self._asset.num_bodies
        )
        self._cooldown_s: tuple[float, float] = cfg.params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._interval_time_left = self._sample(self._cooldown_s, self._num_envs)

    def _sample(self, rng: tuple[float, float], n: int) -> torch.Tensor:
        lo, hi = rng
        return torch.rand(n, device=self._device) * (hi - lo) + lo

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_range: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        lateral_frac: float,
        offset_z: float,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        del env_ids, asset_cfg, cooldown_s  # step event; cooldown captured at init
        dt = self._step_dt
        self._time_remaining[self._active] -= dt

        expired = self._active & (self._time_remaining <= 0.0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample(self._cooldown_s, len(ids))

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0.0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)

        # Direction in the heading frame: lateral (+-90 deg, +-30 deg jitter) with
        # probability lateral_frac, otherwise uniform over the horizontal circle.
        side = torch.where(torch.rand(n, device=self._device) < 0.5, 1.0, -1.0)
        lateral = side * (0.5 * math.pi) + (torch.rand(n, device=self._device) - 0.5) * (math.pi / 3.0)
        anywhere = (torch.rand(n, device=self._device) * 2.0 - 1.0) * math.pi
        is_lat = torch.rand(n, device=self._device) < lateral_frac
        angle = torch.where(is_lat, lateral, anywhere) + self._asset.data.heading_w[ids]
        mag = self._sample(force_range, n)
        f = torch.zeros((n, 3), device=self._device)
        f[:, 0] = mag * torch.cos(angle)
        f[:, 1] = mag * torch.sin(angle)
        forces = f.unsqueeze(1).expand(n, self._num_bodies, 3).contiguous()

        torques = torch.zeros_like(forces)
        if offset_z != 0.0:
            quat = self._asset.data.body_com_quat_w[ids][:, self._body_ids]
            off = torch.tensor((0.0, 0.0, offset_z), device=self._device).expand(
                n * self._num_bodies, 3
            )
            off_w = quat_apply(quat.reshape(-1, 4), off).reshape(n, self._num_bodies, 3)
            torques = torch.cross(off_w, forces, dim=-1)

        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        self._time_remaining[ids] = self._sample(duration_s, n)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample(self._cooldown_s, n)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        if not self._active[env_ids].any():
            return
        if isinstance(env_ids, slice):
            ids = self._active.nonzero(as_tuple=False).squeeze(-1)
        else:
            ids = env_ids[self._active[env_ids]]
        if len(ids) > 0:
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0


@requires_model_fields("geom_solref")
def wheel_contact_softness(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    time_const_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> None:
    """Randomise how soft the ground feels to the wheels (run 20, football field).

    The time constant of MuJoCo's contact spring is set on the wheel geoms, which
    carry contact priority, as Singh et al. (arXiv 2504.13619) do for feet on soft
    ground. 0.02 s is the model's stiff default. Use with ``mode="reset"``.
    """
    _randomize_model_field(
        env, env_ids, "geom_solref", entity_type="geom", ranges=time_const_range,
        distribution="uniform", operation="abs", asset_cfg=asset_cfg, axes=[0],
        shared_random=True, default_axes=[0], valid_axes=[0, 1],
    )


def rolling_drag_force(normal_n: torch.Tensor, vel_xy: torch.Tensor, crr: torch.Tensor) -> torch.Tensor:
    """Horizontal drag on each wheel: ``-crr * N`` along its velocity, zero when nearly still. [B, W, 2]"""
    speed = torch.norm(vel_xy, dim=-1, keepdim=True)
    moving = (speed > 0.05).float()
    direction = vel_xy / speed.clamp(min=1e-6)
    return -crr.view(-1, 1, 1) * normal_n.unsqueeze(-1) * direction * moving


class ground_rolling_drag:
    """Rolling resistance of grass, applied to the wheels (run 20).

    A rigid floor has no rolling loss, while published values for grass are about
    0.05 (short) to 0.08 (long), and 0.13 for long wet grass (Stinton, via Pytka
    et al., Sensors 2019). Each episode draws one coefficient; a share of episodes
    keep hard ground so that top speed on a hard surface is still practised.
    Use with ``mode="step"``.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Entity = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        self._crr = torch.zeros(env.num_envs, device=env.device)
        self._last_len = torch.full_like(env.episode_length_buf, -1)

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        sensor_name: str,
        crr_range: tuple[float, float],
        hard_ground_frac: float,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        del env_ids, asset_cfg
        started = env.episode_length_buf <= self._last_len
        self._last_len = env.episode_length_buf.clone()
        n = int(started.sum())
        if n:
            lo, hi = crr_range
            crr = lo + (hi - lo) * torch.rand(n, device=env.device)
            crr[torch.rand(n, device=env.device) < hard_ground_frac] = 0.0
            self._crr[started] = crr
        force = env.scene[sensor_name].data.force
        assert force is not None
        normal = torch.norm(force, dim=-1).view(env.num_envs, -1)
        vel = self._asset.data.body_link_lin_vel_w[:, self._body_ids, :2]
        drag = rolling_drag_force(normal, vel, self._crr)
        f = torch.zeros((env.num_envs, drag.shape[1], 3), device=env.device)
        f[..., :2] = drag
        self._asset.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=self._body_ids)
