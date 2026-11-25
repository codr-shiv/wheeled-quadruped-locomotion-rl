"""Guard against non-finite observations from a rare physics blow-up.

rsl_rl's ``check_nan`` raises on a single NaN anywhere in the observation
batch, so one corrupted env out of thousands ends the whole run. The existing
``bad_root_state`` termination only inspects root/joint state; a constraint
solver escape can still leave NaN/inf in derived data that only the CRITIC
reads (contact forces, IMU linear velocity, terrain rays at the site
positions), which is exactly the failure reported on a 4096-env run.

``wrap_obs_terms`` wraps every observation term so that:

1. non-finite entries are replaced (NaN -> 0, +-inf -> +-100, matching the
   +-100 obs clip), so the batch stays finite;
2. the affected envs are flagged, and ``nonfinite_obs_reset`` (a TIME-OUT
   style termination: truncation, no fall penalty, value bootstrapped) resets
   them on the next step so a corrupted simulation does not keep running;
3. the first occurrences are printed with the term, env, terrain and root
   state, and per-term counts accumulate in ``env._xt_nonfinite_counts``, so
   the root cause can be identified from the training log.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_MAX_PRINTS = 20


def _flag(env, bad: torch.Tensor, group: str, name: str) -> None:
    flags = getattr(env, "_xt_nonfinite_flag", None)
    if flags is None or flags.shape[0] != env.num_envs:
        flags = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_nonfinite_flag = flags
    flags |= bad
    counts = getattr(env, "_xt_nonfinite_counts", None)
    if counts is None:
        counts = env._xt_nonfinite_counts = {}
    key = f"{group}/{name}"
    counts[key] = counts.get(key, 0) + int(bad.sum())
    printed = getattr(env, "_xt_nonfinite_printed", 0)
    if printed < _MAX_PRINTS:
        env._xt_nonfinite_printed = printed + 1
        i = int(bad.nonzero()[0])
        msg = f"[NAN-GUARD] step {int(env.common_step_counter)} term {key}: {int(bad.sum())} env(s), first env {i}"
        try:
            terrain = env.scene.terrain
            if terrain is not None and terrain.terrain_levels is not None:
                names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
                msg += f" terrain={names[int(terrain.terrain_types[i])]} level={int(terrain.terrain_levels[i])}"
            d = env.scene["robot"].data
            msg += (
                f" ep_len={int(env.episode_length_buf[i])}"
                f" pos={[round(float(x), 2) for x in d.root_link_pos_w[i]]}"
                f" lin_vel={[round(float(x), 2) for x in d.root_link_lin_vel_b[i]]}"
                f" max|qvel|={float(d.joint_vel[i].abs().max()):.1f}"
            )
            cmd = env.command_manager.get_command("twist")[i]
            msg += f" cmd={[round(float(x), 2) for x in cmd]}"
        except Exception as e:  # noqa: BLE001
            msg += f" (context unavailable: {e})"
        print(msg, flush=True)


def _make_safe(func: Callable, group: str, name: str) -> Callable:
    def nan_safe_obs(env, **params):
        out = func(env, **params)
        finite = torch.isfinite(out)
        if not bool(finite.all()):
            bad = ~finite.reshape(out.shape[0], -1).all(dim=1)
            _flag(env, bad, group, name)
            out = torch.nan_to_num(out, nan=0.0, posinf=100.0, neginf=-100.0)
        return out

    # Keep the original name so deploy.yaml (mjlab_writer records term.func.__name__)
    # is identical with or without the guard.
    nan_safe_obs.__name__ = getattr(func, "__name__", name)
    nan_safe_obs.__wrapped__ = func
    return nan_safe_obs


def wrap_obs_terms(cfg, groups: tuple[str, ...] = ("actor", "critic")) -> None:
    """Wrap every function-based observation term of ``groups`` in place."""
    for group in groups:
        g = cfg.observations.get(group)
        if g is None:
            continue
        for name, term in g.terms.items():
            if inspect.isclass(term.func) or getattr(term.func, "__wrapped__", None) is not None:
                continue
            term.func = _make_safe(term.func, group, name)


def nonfinite_obs_reset(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Reset envs whose observations were non-finite last step (then clear)."""
    flags = getattr(env, "_xt_nonfinite_flag", None)
    if flags is None or flags.shape[0] != env.num_envs:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    out = flags.clone()
    flags.zero_()
    return out
