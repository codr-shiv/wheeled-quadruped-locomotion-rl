"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration: every band applies in full from step 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ZERO_RANGE = (0.0, 0.0)


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def pseudo_inertia_with_zero_frac(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    t1_range: tuple[float, float] = (0.0, 0.0),
    t2_range: tuple[float, float] = (0.0, 0.0),
    t3_range: tuple[float, float] = (0.0, 0.0),
    zero_frac: float = 0.0,
    fixed_zero: bool = False,
    distribution: Distribution | str = "uniform",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """``pseudo_inertia``, with ``zero_frac`` of ``env_ids`` pinned at nominal inertia.

    A "zero payload" env gets alpha=0 and t1=t2=t3=0 -- the unperturbed trunk,
    not a small draw from the low end of the range -- since a payload is what
    shifts the COM in the first place. The remaining envs are randomized over
    ``alpha_range``/``t*_range`` exactly as
    :func:`mjlab.envs.mdp.dr.pseudo_inertia` would do alone.

    ``fixed_zero=False``: the split is a fresh random permutation each call — one
    draw per run under ``mode="startup"``, but the zero set CHURNS every firing
    under ``mode="interval"``/``"reset"``. ``fixed_zero=True``: the FIRST
    ``round(n * zero_frac)`` of ``env_ids`` are the zero set — deterministic and
    stable across re-fires (the interval event always passes the full fleet in
    the same order), so those envs train nominal-only for the whole run.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    if fixed_zero:
        zero_ids = env_ids[:n_zero]
        payload_ids = env_ids[n_zero:]
    else:
        perm = torch.randperm(n, device=env_ids.device)
        zero_ids = env_ids[perm[:n_zero]]
        payload_ids = env_ids[perm[n_zero:]]
    if zero_ids.numel() > 0:
        pseudo_inertia(
            env,
            zero_ids,
            alpha_range=_ZERO_RANGE,
            t1_range=_ZERO_RANGE,
            t2_range=_ZERO_RANGE,
            t3_range=_ZERO_RANGE,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )
    if payload_ids.numel() > 0:
        pseudo_inertia(
            env,
            payload_ids,
            alpha_range=alpha_range,
            t1_range=t1_range,
            t2_range=t2_range,
            t3_range=t3_range,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )


# --------------------------------------------------------------------------- #
# One-shot task (ported from gallop_experiment cg_terms / gallop_terms)       #
# --------------------------------------------------------------------------- #
import math  # noqa: E402

from mjlab.utils.lab_api.math import quat_apply  # noqa: E402


@requires_model_fields("geom_friction")
def wheel_friction_mixed(env: "ManagerBasedRlEnv", env_ids, ranges, asset_cfg: SceneEntityCfg,
                         per_wheel_frac: float = 0.5, operation: str = "abs", shared_random: bool = True,
                         high_frac: float = 0.0, high_range: tuple[float, float] = (1.0, 1.5)) -> None:
    """Wheel friction DR: one shared value for the four wheels of every reset env, then a random
    ``per_wheel_frac`` of them is re-drawn PER WHEEL (uneven grip, as in xTerra's terrain test).
    ``ranges`` is widened by the robustness curriculum (rho). Finally a ``high_frac`` share gets a
    shared HIGH grip from ``high_range`` (xTerra review 2026-11-24: yaw tracking "would be tested at
    higher friction"; a turn that only works on slippery ground fails)."""
    from mjlab.envs.mdp.dr.geom import geom_friction

    del shared_random
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    geom_friction(env, env_ids, ranges=ranges, asset_cfg=asset_cfg, operation=operation, shared_random=True)
    if per_wheel_frac > 0.0 and env_ids.numel() > 0:
        pick = env_ids[torch.rand(env_ids.numel(), device=env.device) < per_wheel_frac]
        if pick.numel() > 0:
            geom_friction(env, pick, ranges=ranges, asset_cfg=asset_cfg, operation=operation, shared_random=False)
    if high_frac > 0.0 and env_ids.numel() > 0:
        hi = env_ids[torch.rand(env_ids.numel(), device=env.device) < high_frac]
        if hi.numel() > 0:
            geom_friction(env, hi, ranges=high_range, asset_cfg=asset_cfg, operation=operation, shared_random=True)


class omni_push_impulse:
    """Requirement 6: pushes from any direction at any point of the robot, at rest and moving.

    Per push, independently per env:

    * where: the base (prob. ``base_frac``) at a random point of ``base_box`` (base frame; the box
      spans the trunk AND the payload volume on top, so the push also rolls / pitches / yaws the
      body), else one random hip / thigh / calf link or WHEEL at a random point (within ``leg_point_r`` of the
      link COM; on the tyre for wheels; 2026-11-25), force x ``leg_scale``;
    * direction: with prob. ``sphere_frac`` uniform over the sphere, else horizontal: lateral +-30
      deg with prob. ``lateral_frac``, any heading otherwise;
    * how long: ``duration_s`` (the PS 250 N x 0.1 s) or, with prob. ``long_frac``, a longer shove
      ``long_duration_s`` at ``long_scale`` of the magnitude;
    * magnitude: ``force_range`` (N), written by the robustness curriculum (rho).

    The curriculum finds it by the event name ``push_impulse``. ``env._xt_push_quiet`` counts down
    the push plus 0.3 s, for monitors.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        ids = asset_cfg.body_ids
        # every body selected: mjlab resolves the list to slice(None)
        self._body_ids = list(range(len(self._asset.body_names)))[ids] if isinstance(ids, slice) else list(ids)
        names = [self._asset.body_names[i] for i in self._body_ids]
        self._base_k = names.index("base")
        self._leg_k = torch.tensor([k for k, n in enumerate(names) if n != "base"], device=env.device)
        self._is_wheel = torch.tensor([n.endswith("_wheel") for n in names], device=env.device)
        self._nb = len(self._body_ids)
        self._num_envs = env.num_envs
        self._device = env.device
        self._step_dt = env.step_dt
        self._cooldown_s = cfg.params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._interval_time_left = self._u(self._cooldown_s, self._num_envs)
        self._quiet = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        env._xt_push_quiet = self._quiet

    def _u(self, rng, n):
        lo, hi = rng
        return torch.rand(n, device=self._device) * (hi - lo) + lo

    def _clear(self, ids):
        z = torch.zeros((len(ids), self._nb, 3), device=self._device)
        self._asset.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self._body_ids)

    def __call__(self, env, env_ids, force_range, duration_s, cooldown_s, asset_cfg, base_frac: float = 0.6,
                 leg_scale: float = 0.5, sphere_frac: float = 0.4, lateral_frac: float = 0.4,
                 long_frac: float = 0.2, long_duration_s=(0.3, 1.0), long_scale: float = 0.35,
                 base_box=((-0.25, 0.25), (-0.12, 0.12), (-0.06, 0.25)), leg_point_r: float = 0.08,
                 wheel_r: float = 0.086) -> None:
        del env_ids, asset_cfg, cooldown_s
        dt = self._step_dt
        self._quiet = (self._quiet - 1).clamp(min=0)
        env._xt_push_quiet = self._quiet
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0.0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            self._clear(ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._u(self._cooldown_s, len(ids))
        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0.0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        dev = self._device
        heading = self._asset.data.heading_w[ids]
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        lat = side * (0.5 * math.pi) + (torch.rand(n, device=dev) - 0.5) * (math.pi / 3.0)
        anyh = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
        ang = torch.where(torch.rand(n, device=dev) < lateral_frac, lat, anyh) + heading
        d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        sph = torch.randn(n, 3, device=dev)
        sph = sph / sph.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d = torch.where((torch.rand(n, device=dev) < sphere_frac).unsqueeze(-1), sph, d)
        on_base = torch.rand(n, device=dev) < base_frac
        leg_pick = self._leg_k[torch.randint(len(self._leg_k), (n,), device=dev)]
        k = torch.where(on_base, torch.full_like(leg_pick, self._base_k), leg_pick)
        is_long = torch.rand(n, device=dev) < long_frac
        mag = self._u(force_range, n)
        mag = mag * torch.where(on_base, torch.ones_like(mag), torch.full_like(mag, leg_scale))
        mag = mag * torch.where(is_long, torch.full_like(mag, long_scale), torch.ones_like(mag))
        dur = torch.where(is_long, self._u(long_duration_s, n), self._u(duration_s, n))
        f = d * mag.unsqueeze(-1)
        forces = torch.zeros((n, self._nb, 3), device=dev)
        forces[torch.arange(n, device=dev), k] = f
        torques = torch.zeros_like(forces)
        box = torch.tensor(base_box, device=dev)
        off_b = box[:, 0] + torch.rand(n, 3, device=dev) * (box[:, 1] - box[:, 0])
        quat = self._asset.data.body_com_quat_w[ids][:, self._body_ids[self._base_k]]
        tb = torch.cross(quat_apply(quat, off_b), f, dim=-1) * on_base.float().unsqueeze(-1)
        # leg links and wheels (professor, 2026-11-25): any point, not only the link centre. Links: a random point
        # within leg_point_r of the COM; wheels: a random point on the tyre (radius wheel_r).
        rd = torch.randn(n, 3, device=dev)
        rd = rd / rd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        wheel = self._is_wheel[k]
        r = torch.where(wheel, torch.full((n,), wheel_r, device=dev), leg_point_r * torch.rand(n, device=dev) ** (1 / 3))
        tl = torch.cross(rd * r.unsqueeze(-1), f, dim=-1) * (~on_base).float().unsqueeze(-1)
        torques[torch.arange(n, device=dev), k] = tb + tl
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        self._time_remaining[ids] = dur
        self._quiet[ids] = (dur / dt).long() + int(round(0.3 / dt))
        self._active[ids] = True
        self._interval_time_left[ids] = self._u(self._cooldown_s, n) + dur

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        if not self._active[env_ids].any():
            return
        ids = self._active.nonzero(as_tuple=False).squeeze(-1) if isinstance(env_ids, slice) \
            else env_ids[self._active[env_ids]]
        if len(ids) > 0:
            self._clear(ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
