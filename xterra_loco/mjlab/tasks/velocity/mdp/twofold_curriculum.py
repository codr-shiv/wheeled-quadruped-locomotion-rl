"""Folds 1 and 3 of the two-fold curriculum, plus a tracking-based terrain curriculum.

``twofold_command_curriculum`` (register it BEFORE ``terrain_levels``, which
moves an env to its next row):

* Collects the gate statistics that :class:`.twofold_commands.TwoFoldVelocityCommand`
  accumulated for each finished episode (only on easier terrain).
* Every ``decision_interval_steps`` decides, per axis, expand / hold / retreat
  with :func:`decide_axis`. The forward cap additionally needs a low fall rate
  and no regression on slow commands or standing (the mini-task's cap rose
  while slow commands overspeed 3x and standing drifted backward at 2 m/s).
* Advances the robustness level ``rho`` (Fold 3) only on healthy decisions and
  applies it to the payload COM band, the push force and the friction range.

All state lives in ``env._xt_speed_twofold`` (a plain dict), so the runner's
``_xt_speed*`` persistence carries it through ``--resume``. (Do not name state
``_xt_speed_stdk_*``: ``rewards._percmd_err2`` reads that as a kernel width.)

``terrain_levels_tracking``: mjlab's ``terrain_levels_vel`` promotes on > 12 m of
net displacement and demotes on < 0.5 |cmd| T. With two 7 s command segments in
random directions a perfect tracker was promoted in 0.2% of episodes in the
mini-task's Monte Carlo, so the fleet stayed at level 0. This compares the real
displacement with the one the command asked for instead (the command term
integrates it: ``expected_net_dx/dy``).
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from .twofold_commands import GATE_KEYS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_STATE_ATTR = "_xt_speed_twofold"


# --------------------------------------------------------------------------- #
# Pure decision logic (unit-tested in tests/test_twofold_curriculum.py)       #
# --------------------------------------------------------------------------- #
def decide_axis(
    cap: float,
    start: float,
    limit: float,
    step: float,
    streak: int,
    passes_needed: int,
    err_sum: float,
    tgt_sum: float,
    cnt: float,
    min_cnt: float,
    up_rel: float,
    up_abs: float,
    down_rel: float | None = None,
    down_abs: float | None = None,
    extra_ok: bool = True,
    force_retreat: bool = False,
) -> tuple[float, int, str]:
    """One gate decision. Returns ``(new_cap, new_streak, status)``.

    status: ``wait`` (too little evidence), ``retreat``, ``expand``, ``pass``
    (passed, streak building) or ``hold``.
    """
    if cnt < min_cnt:
        if force_retreat:
            return max(cap - step, start), 0, "retreat"
        return cap, streak, "wait"
    mean_err = err_sum / cnt
    mean_tgt = tgt_sum / cnt
    too_bad = (
        down_rel is not None
        and down_abs is not None
        and mean_err > max(down_rel * mean_tgt, down_abs)
    )
    if force_retreat or too_bad:
        return max(cap - step, start), 0, "retreat"
    if extra_ok and mean_err <= max(up_rel * mean_tgt, up_abs):
        streak += 1
        if streak >= passes_needed:
            return min(cap + step, limit), 0, "expand"
        return cap, streak, "pass"
    return cap, 0, "hold"


def lerp(rng: tuple[float, float], t: float) -> float:
    return float(rng[0] + (rng[1] - rng[0]) * t)


def cap_ceiling(tf, path: str | None = None) -> float:
    """Highest forward cap allowed now: the measured-speed ceiling, never above ``x_limit``.

    ``path`` (default: env var ``XT_CAP_CEILING_FILE``) holds one number written by the checks,
    the MuJoCo top speed plus ``x_cap_lead`` rounded down to a cap step. Missing or unreadable:
    ``x_cap_ceiling`` from the config.
    """
    ceiling = float(getattr(tf, "x_cap_ceiling", tf.x_limit))
    path = path if path is not None else os.environ.get("XT_CAP_CEILING_FILE")
    if path:
        try:
            with open(path) as f:
                ceiling = float(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return min(max(ceiling, tf.x_start), tf.x_limit)


def ceiling_from_speed(tf, top_speed: float) -> float:
    """Cap ceiling for a measured top speed: speed + lead, rounded to the nearest cap step."""
    steps = math.floor((top_speed + tf.x_cap_lead - tf.x_start) / tf.x_step + 0.5 + 1e-6)
    return min(max(tf.x_start + steps * tf.x_step, tf.x_start), tf.x_limit)


def rho_ceiling(tf, cap_x: float) -> float:
    """Highest robustness level allowed at this forward cap.

    Default: rho grows with speed competence and reaches 1 only once cap_x
    reaches rho_full_cap_x. ``rho_first``: no ceiling, robustness comes first.
    """
    if tf.rho_first:
        return 1.0
    ceiling = (cap_x - tf.rho_min_cap_x) / max(tf.rho_full_cap_x - tf.rho_min_cap_x, 1e-6)
    return min(max(ceiling, 0.0), 1.0)


def speed_unlocked(
    tf, cap_x: float, rho: float, latched: bool = False, locked_decisions: int = 0
) -> bool:
    """With ``rho_first``, cap_x may not pass rho_full_before_cap_x until speed unlocks.

    Speed unlocks once rho >= rho_unlock_at, or after lock_max_decisions
    decisions spent at the lock (``locked_decisions``), and stays unlocked
    (``latched``). Judged on the cap AFTER one more step, with a tolerance:
    caps are sums of float steps (1.0 + 5 x 0.2 = 1.9999999), so
    ``cap_x < 2.0`` alone let one extra step through to 2.2.
    """
    if not tf.rho_first or latched or unlock_reached(tf, rho, locked_decisions):
        return True
    return cap_x + tf.x_step <= tf.rho_full_before_cap_x + 1e-6


def unlock_reached(tf, rho: float, locked_decisions: int) -> bool:
    """rho high enough, or the lock has held for lock_max_decisions decisions."""
    if rho >= tf.rho_unlock_at - 1e-6:
        return True
    return tf.lock_max_decisions > 0 and locked_decisions >= tf.lock_max_decisions


def at_lock(tf, cap_x: float) -> bool:
    """True when the next forward step would pass the robust-first lock."""
    return tf.rho_first and cap_x + tf.x_step > tf.rho_full_before_cap_x + 1e-6


# --------------------------------------------------------------------------- #
# Curriculum term                                                             #
# --------------------------------------------------------------------------- #
def _new_state(tf) -> dict:
    return {
        "cap_x": float(tf.x_start),
        "cap_y": float(tf.y_start),
        "cap_yaw": float(tf.yaw_start),
        "rho": 0.0,
        "speed_unlocked": not tf.rho_first,
        "locked_decisions": 0,
        "streak_x": 0,
        "streak_y": 0,
        "streak_yaw": 0,
        "last_decision": 0,
        "sums": {k: 0.0 for k in GATE_KEYS},
        "eps_hi": 0.0,
        "falls_hi": 0.0,
        "log": {},
    }


def _gate_terrain_mask(env, env_ids: torch.Tensor, tf) -> torch.Tensor:
    terrain = env.scene.terrain
    gen = None if terrain is None else terrain.cfg.terrain_generator
    ok = torch.ones(env_ids.numel(), dtype=torch.bool, device=env.device)
    if gen is None or terrain.terrain_levels is None:
        return ok
    ok &= terrain.terrain_levels[env_ids] <= tf.gate_max_terrain_row
    names = list(gen.sub_terrains.keys())
    for name in tf.gate_exclude_terrains:
        if name in names:
            ok &= terrain.terrain_types[env_ids] != names.index(name)
    return ok


def _apply(env, term, st: dict, tf, friction_phased: bool) -> None:
    r = term.cfg.ranges
    cap_x = st["cap_x"]
    r.lin_vel_x = (-min(cap_x, tf.x_reverse_limit), cap_x)
    r.lin_vel_y = (-st["cap_y"], st["cap_y"])
    r.ang_vel_z = (-st["cap_yaw"], st["cap_yaw"])

    rho = st["rho"]
    em = env.event_manager
    try:
        p = em.get_term_cfg("base_inertia").params
        c = lerp(tf.com_xy_range, rho)
        p["t1_range"] = (-c, c)
        p["t2_range"] = (-c, c)
        p["t3_range"] = (p["t3_range"][0], lerp(tf.com_z_max_range, rho))
    except ValueError:
        pass
    try:
        p = em.get_term_cfg("push_impulse").params
        p["force_range"] = (lerp(tf.push_force_lo_range, rho), lerp(tf.push_force_hi_range, rho))
    except ValueError:
        pass
    if friction_phased:
        try:
            p = em.get_term_cfg("foot_friction").params
            p["ranges"] = (lerp(tf.friction_lo_range, rho), lerp(tf.friction_hi_range, rho))
        except ValueError:
            pass


def _skate_vx(env, term) -> float:
    """Mean forward speed of the skate-practice envs right now (nan if none)."""
    m = getattr(term, "is_skate_env", None)
    if m is None or not bool(m.any()):
        return float("nan")
    return float(env.scene["robot"].data.root_link_lin_vel_b[m, 0].mean())


def twofold_command_curriculum(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    friction_phased: bool = True,
) -> dict[str, torch.Tensor]:
    term = env.command_manager.get_term(command_name)
    tf = term.cfg.twofold
    st = getattr(env, _STATE_ATTR, None)
    if st is None:
        st = _new_state(tf)
        setattr(env, _STATE_ATTR, st)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    # ---- collect finished episodes ----
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        mask = _gate_terrain_mask(env, env_ids, tf)
        ids = env_ids[mask]
        if ids.numel() > 0:
            g = term.gate
            sums = st["sums"]
            for k in GATE_KEYS:
                sums[k] += float(g[k][ids].sum())
            had_hi = g["hi_cnt"][ids] > 0
            fell = env.termination_manager.terminated[ids]
            st["eps_hi"] += float(had_hi.sum())
            st["falls_hi"] += float((had_hi & fell).sum())

    # ---- decide ----
    if env.common_step_counter - st["last_decision"] >= tf.decision_interval_steps:
        st["last_decision"] = int(env.common_step_counter)
        s = st["sums"]
        enough_eps = st["eps_hi"] >= tf.min_fall_episodes
        fall_frac = st["falls_hi"] / st["eps_hi"] if st["eps_hi"] > 0 else 0.0
        lo_mean = s["lo_err"] / s["lo_cnt"] if s["lo_cnt"] > 0 else 0.0
        stand_mean = s["st_speed"] / s["st_cnt"] if s["st_cnt"] > 0 else 0.0
        lo_ok = s["lo_cnt"] < tf.min_lo_steps or lo_mean <= tf.lo_err_max
        stand_ok = s["st_cnt"] < tf.min_stand_steps or stand_mean <= tf.stand_speed_max
        fall_limit = tf.max_fall_frac_fast if st["cap_x"] >= tf.fast_cap_x else tf.max_fall_frac
        falls_ok = fall_frac <= fall_limit
        # Robust first: no speed past rho_full_before_cap_x until speed unlocks
        # (rho >= rho_unlock_at, or the lock timed out). Latches once open.
        if not tf.rho_first:
            st["speed_unlocked"] = True  # no lock: skate lane and terrain rows open (also on --resume)
        if not st.get("speed_unlocked", False) and at_lock(tf, st["cap_x"]):
            st["locked_decisions"] = st.get("locked_decisions", 0) + 1
            if unlock_reached(tf, st["rho"], st["locked_decisions"]):
                st["speed_unlocked"] = True
        rho_ok = speed_unlocked(
            tf, st["cap_x"], st["rho"], st.get("speed_unlocked", False), st.get("locked_decisions", 0)
        )
        retreat = enough_eps and fall_frac > tf.retreat_fall_frac

        x_ceiling = cap_ceiling(tf)
        st["cap_x"], st["streak_x"], status_x = decide_axis(
            min(st["cap_x"], x_ceiling), tf.x_start, x_ceiling, tf.x_step, st["streak_x"],
            getattr(tf, "x_passes_to_expand", tf.passes_to_expand), s["hi_err"], s["hi_tgt"], s["hi_cnt"],
            tf.min_band_steps, tf.x_up_rel, tf.x_up_abs, tf.x_down_rel,
            tf.x_down_abs, extra_ok=falls_ok and lo_ok and stand_ok and rho_ok,
            force_retreat=retreat,
        )
        # rho follows the cap down as well as up: a cap that steps back takes its share of the
        # randomisation with it (no ceiling with rho_first, where robustness comes first).
        st["rho"] = min(st["rho"], rho_ceiling(tf, st["cap_x"]))
        st["cap_y"], st["streak_y"], _ = decide_axis(
            st["cap_y"], tf.y_start, tf.y_limit, tf.y_step, st["streak_y"],
            tf.passes_to_expand, s["y_err"], s["y_tgt"], s["y_cnt"],
            tf.min_band_steps // 4, tf.y_up_rel, tf.y_up_abs,
        )
        st["cap_yaw"], st["streak_yaw"], _ = decide_axis(
            st["cap_yaw"], tf.yaw_start, tf.yaw_limit, tf.yaw_step, st["streak_yaw"],
            tf.passes_to_expand, s["yaw_err"], s["yaw_tgt"], s["yaw_cnt"],
            tf.min_band_steps // 4, tf.yaw_up_rel, tf.yaw_up_abs,
        )

        # Fold 3: robustness only moves on decisions with real evidence.
        if s["hi_cnt"] >= tf.min_band_steps:
            hi_ok = status_x in ("pass", "expand") or (
                status_x == "hold"
                and s["hi_err"] / s["hi_cnt"]
                <= max(tf.x_up_rel * s["hi_tgt"] / s["hi_cnt"], tf.x_up_abs)
            )
            healthy = hi_ok and enough_eps and fall_frac <= tf.rho_healthy_fall_frac and lo_ok and stand_ok
            if enough_eps and fall_frac > tf.rho_retreat_fall_frac:
                st["rho"] = max(st["rho"] - tf.rho_step, 0.0)
            elif healthy and (tf.rho_first or st["cap_x"] >= tf.rho_min_cap_x):
                st["rho"] = min(st["rho"] + tf.rho_step, rho_ceiling(tf, st["cap_x"]))

        def _mean(a, b):
            return s[a] / s[b] if s[b] > 0 else float("nan")

        st["log"] = {
            "hi_err": _mean("hi_err", "hi_cnt"),
            "hi_tgt": _mean("hi_tgt", "hi_cnt"),
            "hi_steps": s["hi_cnt"],
            "hi_falls": fall_frac,
            "lo_err": _mean("lo_err", "lo_cnt"),
            "stand_speed": _mean("st_speed", "st_cnt"),
            "y_err": _mean("y_err", "y_cnt"),
            "yaw_err": _mean("yaw_err", "yaw_cnt"),
            "x_status": {"wait": 0.0, "hold": 1.0, "pass": 2.0, "expand": 3.0, "retreat": -1.0}[status_x],
        }
        st["sums"] = {k: 0.0 for k in GATE_KEYS}
        st["eps_hi"] = 0.0
        st["falls_hi"] = 0.0

    _apply(env, term, st, tf, friction_phased)

    out = {
        "cap_x": st["cap_x"],
        "cap_y": st["cap_y"],
        "cap_yaw": st["cap_yaw"],
        "rho": st["rho"],
        "speed_unlocked": float(st.get("speed_unlocked", False)),
        "skate_vx": _skate_vx(env, term),
        "locked_decisions": float(st.get("locked_decisions", 0)),
        **st["log"],
    }
    return {k: torch.tensor(float(v)) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Terrain curriculum (mini-task fix 1)                                        #
# --------------------------------------------------------------------------- #
def terrain_levels_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    promote_rel_err: float = 0.2,
    demote_rel_err: float = 0.5,
    min_expected_m: float = 2.0,
    spawn_tol_m: float = 0.71,
    max_row_until_unlock: int | None = None,
) -> dict[str, torch.Tensor]:
    """Promote if the robot covered ~80% of the commanded displacement without
    falling; demote on a fall or on > 50% error. ``spawn_tol_m``: reset_base
    spawns within +-0.5 m of the tile origin in x and y."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    terrain = env.scene.terrain
    term = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        expected = torch.stack(
            [term.metrics["expected_net_dx"][env_ids], term.metrics["expected_net_dy"][env_ids]],
            dim=1,
        )
        moved = (
            env.scene["robot"].data.root_link_pos_w[env_ids, :2]
            - env.scene.env_origins[env_ids, :2]
        )
        e_norm = torch.norm(expected, dim=1)
        rel = torch.clamp(torch.norm(moved - expected, dim=1) - spawn_tol_m, min=0.0) / e_norm.clamp(min=1e-6)
        judged = e_norm >= min_expected_m
        fell = env.termination_manager.terminated[env_ids]
        move_up = judged & ~fell & (rel < promote_rel_err)
        if max_row_until_unlock is not None:
            # One difficulty ramp at a time: while the robustness phase runs
            # (speed still locked), terrain may not climb past this row.
            st = getattr(env, _STATE_ATTR, None) or {}
            if not st.get("speed_unlocked", False):
                move_up &= terrain.terrain_levels[env_ids] < max_row_until_unlock
        move_down = (fell | (judged & (rel > demote_rel_err))) & ~move_up
        terrain.update_env_origins(env_ids, move_up, move_down)
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max()}
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    for i, name in enumerate(names):
        sel = terrain.terrain_types == i
        if sel.any():
            out[name] = levels[sel].mean()
    return out
