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
