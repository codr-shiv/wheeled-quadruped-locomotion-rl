"""Terrain rows for the doomsday run (``terrain_levels_rowcap``, CP 8.1), plus the legacy v2 two-fold
curriculum (Folds 1 and 3) and its terrain term, kept only so older configs still import.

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

from typing import TYPE_CHECKING

import torch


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


def rho_ceiling(tf, cap_x: float) -> float:
    """Highest robustness level allowed at this forward cap.

    Default: rho grows with speed competence and reaches 1 only once cap_x
    reaches rho_full_cap_x. ``rho_first``: no ceiling, robustness comes first.
    """
    hold = float(getattr(tf, "rho_max", 1.0))  # user hold (2026-11-25: 0.85 until CG and falls recover)
    if tf.rho_first:
        return hold
    ceiling = (cap_x - tf.rho_min_cap_x) / max(tf.rho_full_cap_x - tf.rho_min_cap_x, 1e-6)
    return min(max(ceiling, 0.0), hold)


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
    from .twofold_commands import GATE_KEYS

    return {
        "cap_x": float(tf.x_start),
        "cap_y": float(tf.y_start),
        "cap_yaw": float(tf.yaw_start),
        "rho": 0.0,
        "speed_unlocked": False,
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


def _gate_track_mask(env, env_ids: torch.Tensor, tf, base: torch.Tensor) -> torch.Tensor:
    """``base`` narrowed to ``tf.gate_track_terrains`` (if set): envs whose tracking errors count."""
    keep_names = getattr(tf, "gate_track_terrains", None)
    terrain = env.scene.terrain
    gen = None if terrain is None else terrain.cfg.terrain_generator
    if not keep_names or gen is None or terrain.terrain_types is None:
        return base
    names = list(gen.sub_terrains.keys())
    keep = torch.zeros_like(base)
    for name in keep_names:
        if name in names:
            keep |= terrain.terrain_types[env_ids] == names.index(name)
    return base & keep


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
    from .twofold_commands import GATE_KEYS  # legacy v2 command term (lazy: it may be gone)

    term = env.command_manager.get_term(command_name)
    tf = term.cfg.twofold
    st = getattr(env, _STATE_ATTR, None)
    if st is None:
        st = _new_state(tf)
        setattr(env, _STATE_ATTR, st)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    # a resumed run keeps its saved caps; never below the configured start (2026-11-25: y_start 0.2 -> 0.3)
    if st["cap_y"] < tf.y_start or st["cap_yaw"] < tf.yaw_start:
        st["cap_y"], st["cap_yaw"] = max(st["cap_y"], tf.y_start), max(st["cap_yaw"], tf.yaw_start)
        _apply(env, term, st, tf, friction_phased)

    # ---- collect finished episodes ----
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        mask = _gate_terrain_mask(env, env_ids, tf)
        ids = env_ids[mask]
        tids = env_ids[_gate_track_mask(env, env_ids, tf, mask)]
        g = term.gate
        if tids.numel() > 0:
            sums = st["sums"]
            for k in GATE_KEYS:
                sums[k] = sums.get(k, 0.0) + float(g[k][tids].sum())
        if ids.numel() > 0:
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
        if not st.get("speed_unlocked", False) and at_lock(tf, st["cap_x"]):
            st["locked_decisions"] = st.get("locked_decisions", 0) + 1
            if unlock_reached(tf, st["rho"], st["locked_decisions"]):
                st["speed_unlocked"] = True
        rho_ok = speed_unlocked(
            tf, st["cap_x"], st["rho"], st.get("speed_unlocked", False), st.get("locked_decisions", 0)
        )
        retreat = enough_eps and fall_frac > tf.retreat_fall_frac

        st["cap_x"], st["streak_x"], status_x = decide_axis(
            st["cap_x"], tf.x_start, tf.x_limit, tf.x_step, st["streak_x"],
            tf.passes_to_expand, s["hi_err"], s["hi_tgt"], s["hi_cnt"],
            tf.min_band_steps, tf.x_up_rel, tf.x_up_abs, tf.x_down_rel,
            tf.x_down_abs, extra_ok=falls_ok and lo_ok and stand_ok and rho_ok,
            force_retreat=retreat,
        )
        st["cap_y"], st["streak_y"], _ = decide_axis(
            st["cap_y"], tf.y_start, tf.y_limit, tf.y_step, st["streak_y"],
            tf.passes_to_expand, s["y_err"], s["y_tgt"], s["y_cnt"],
            tf.min_band_steps // 4, tf.y_up_rel, tf.y_up_abs,
        )
        # Small turns must be tracked too (2026-11-25): expand only if their error is <= 40 % of the command,
        # and back the cap off while it is above 60 %. Big turns at the cap retreat above 45 % / 0.3 rad/s.
        ylo_n = s.get("ylo_cnt", 0.0)
        ylo_rel = s.get("ylo_err", 0.0) / max(s.get("ylo_tgt", 0.0), 1e-6) if ylo_n > 0 else float("nan")
        ylo_seen = ylo_n >= tf.min_band_steps // 4
        ylo_abs = s.get("ylo_err", 0.0) / max(ylo_n, 1.0)
        ylo_tm = s.get("ylo_tgt", 0.0) / max(ylo_n, 1.0)
        st["cap_yaw"], st["streak_yaw"], _ = decide_axis(
            st["cap_yaw"], tf.yaw_start, tf.yaw_limit, tf.yaw_step, st["streak_yaw"],
            tf.passes_to_expand, s["yaw_err"], s["yaw_tgt"], s["yaw_cnt"],
            tf.min_band_steps // 4, tf.yaw_up_rel, tf.yaw_up_abs, 0.45, 0.30,
            # absolute floors (7,500): at 0.15-0.3 rad/s commands stride wobble alone reads as 40-50 % error
            # (cap stuck at 0.3 for 900 its while MuJoCo spot 0.5 rad/s tracked 0.985)
            # tightened at 8,500 (was 0.40 / 0.15 pass, 0.60 / 0.20 retreat): the cap ran 0.3 -> 2.0 in 500 its
            # 9,000: retreat 0.45 -> 0.30 -- the cap held at 2.0 with ylo_rel 0.33-0.36 and MuJoCo spot turns at 0.65
            extra_ok=(not ylo_seen) or ylo_abs <= max(0.20 * ylo_tm, 0.08),
            force_retreat=ylo_seen and ylo_abs > max(0.30 * ylo_tm, 0.10),
        )
        # User 2026-11-26 (10,2xx): the small-turn retreat held cap_yaw at its 0.3 rad/s floor for most of the run
        # (6,500-7,900 and 9,500-10,200), so turns were rarely practised. yaw_cap_fixed keeps the full range.
        if getattr(tf, "yaw_cap_fixed", False):
            st["cap_yaw"] = float(tf.yaw_limit)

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
            "yaw_tgt": _mean("yaw_tgt", "yaw_cnt"),
            "ylo_rel": ylo_rel if s.get("ylo_cnt", 0.0) > 0 else float("nan"),
            "fyaw_rel": (s.get("fyaw_err", 0.0) / max(s.get("fyaw_tgt", 0.0), 1e-6)
                         if s.get("fyaw_cnt", 0.0) > 0 else float("nan")),
            "fyaw_n": s.get("fyaw_cnt", 0.0),
            "y_tgt": _mean("y_tgt", "y_cnt"),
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
    max_row: int | None = None,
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
        if max_row is not None:
            # Hard ceiling on terrain difficulty (CgCfg.terrain_max_row): above it the policy traded
            # flat-ground top speed for rough-terrain caution (scratch run 4,200 -> 5,000).
            move_up &= terrain.terrain_levels[env_ids] < max_row
        stage_row = (getattr(env, "_xt_speed_stage", None) or {}).get("terrain_max_row")
        if stage_row is not None:
            # One-shot stage machine: S1 keeps terrain easy while the stance is learned.
            move_up &= terrain.terrain_levels[env_ids] < int(stage_row)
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


# --------------------------------------------------------------------------- #
# Doomsday terrain curriculum (CP 8.1)                                        #
# --------------------------------------------------------------------------- #
def terrain_levels_rowcap(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-robot terrain rows (CP 8.1), never above the row cap the curriculum machine keeps in
    ``xt_state.curr(env)["row_cap"]``.

    At reset: expected travel = the displacement the shaped commands asked for, integrated with the
    robot's actual heading (``curriculum_machine.expected_travel``); rel = max(|moved - expected| - 0.71 m,
    0) / |expected|, judged only if |expected| >= 2 m. Up a row if judged, no fall and rel < 0.2; down a
    row on a fall or rel > 0.5. A robot above the row cap (the cap dropped) is put back on the cap's row.
    Levels are saved in every checkpoint and restored on resume (rl/runner.py).
    """
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    from . import xt_state as xt
    from .curriculum_machine import expected_travel

    terrain = env.scene.terrain
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return {}
    if isinstance(env_ids, slice) or env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    cap = int(xt.curr(env)["row_cap"])
    lv = terrain.terrain_levels
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        exp = expected_travel(env)
        if exp is not None:
            expected = exp[env_ids]
            moved = env.scene["robot"].data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
            e_norm = torch.norm(expected, dim=1)
            rel = torch.clamp(torch.norm(moved - expected, dim=1) - C.TERRAIN_SLACK_M, min=0.0) / e_norm.clamp(min=1e-6)
            judged = e_norm >= C.TERRAIN_MIN_EXPECTED_M
            fell = env.termination_manager.terminated[env_ids]
            move_up = judged & ~fell & (rel < C.TERRAIN_UP_REL) & (lv[env_ids] < cap)
            move_down = (fell | (judged & (rel > C.TERRAIN_DOWN_REL))) & ~move_up
            terrain.update_env_origins(env_ids, move_up, move_down)
    over = env_ids[lv[env_ids] > cap]
    if over.numel() > 0:
        lv[over] = cap
        terrain.env_origins[over] = terrain.terrain_origins[lv[over], terrain.terrain_types[over]]
    levels = lv.float()
    out = {"mean": levels.mean(), "max": levels.max(), "row_cap": torch.tensor(float(cap))}
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    for i, name in enumerate(names):
        sel = terrain.terrain_types == i
        if sel.any():
            out[name] = levels[sel].mean()
    return out


# --------------------------------------------------------------------------- #
# Configuration schema (defaults = the original TwoFold task; the one-shot     #
# values are set in config/dhav1w/env_cfg.py)                                 #
# --------------------------------------------------------------------------- #
from dataclasses import dataclass  # noqa: E402

@dataclass
class TwoFoldCurriculumCfg:
    # ---- hard limits (the range never passes these) --------------------------
    # 6.0 m/s: above xTerra's 5.54 m/s reference policy. Rolling alone stops at
    # 3.44 m/s (40 rad/s x 0.086 m); the rest must come from the legs.
    x_limit: float = 7.5  # run 9: 6.0 -> 7.5 (goal: past 7 m/s)
    x_reverse_limit: float = 2.0  # reverse grows with cap_x up to this (eval sweeps -2)
    y_limit: float = 1.0
    yaw_limit: float = 2.0  # eval sweeps +-2 rad/s; the yaw gate decides if we get there

    # ---- starting caps ------------------------------------------------------
    x_start: float = 1.0
    y_start: float = 0.5
    yaw_start: float = 0.5

    # ---- steps --------------------------------------------------------------
    x_step: float = 0.2
    y_step: float = 0.1
    yaw_step: float = 0.1

    # ---- decision cadence (Fold 1) -------------------------------------------
    # 350 control steps = 7 s = one command segment (the mini-task value).
    decision_interval_steps: int = 350
    min_band_steps: int = 2000  # env-steps of top-band evidence per decision
    min_lo_steps: int = 500
    min_stand_steps: int = 500
    passes_to_expand: int = 2  # consecutive passing decisions before a step

    # ---- forward gate (top band) ----------------------------------------------
    # Pass if mean|err| <= max(rel * mean_target, abs). The mini-task's at-cap
    # error floor was 16-21% measured over whole episodes (transients included);
    # here only settled steps count, so 20% is the same bar with margin.
    # The absolute floor keeps low caps from being judged unfairly strictly
    # (mini-task 8.4: a relative-only bar stalled at 0.26-0.30 vs 0.25).
    x_up_rel: float = 0.14  # run 10b: 0.20 -> 0.12 (the cap raced ahead of the robot); run 12: 0.14 so it cannot stall at 5.8
    x_up_abs: float = 0.15
    x_down_rel: float = 0.35
    x_down_abs: float = 0.30
    max_fall_frac: float = 0.15  # top-band episodes ending in a fall (MT + grid)
    # Stricter fall limit once cap_x reaches fast_cap_x (any fall on hardware
    # scores zero). Equal to max_fall_frac here, so TwoFold is unchanged.
    max_fall_frac_fast: float = 0.15
    fast_cap_x: float = 3.4
    retreat_fall_frac: float = 0.30
    min_fall_episodes: int = 50  # top-band episodes needed before a fall rate counts
    # Regression guards (mini-task 8.1 / 8.2): the cap must not rise while slow
    # commands overspeed or standing drifts.
    lo_err_max: float = 0.25  # m/s, mean |err| on 0.15-0.5 m/s commands
    stand_speed_max: float = 0.25  # m/s, mean |v_xy| while commanded zero
    # Gate evidence only from easier ground (as the grid branch does).
    gate_max_terrain_row: int = 9
    gate_exclude_terrains: tuple[str, ...] = ("drop", "obstacles")
    # Optional: judge the speed-tracking evidence (hi/lo/y/yaw errors, standing) only on these
    # sub-terrains, while the fall rate still uses every env the mask above admits. None = same mask.
    gate_track_terrains: tuple[str, ...] | None = None

    # ---- lateral / yaw gates ---------------------------------------------------
    y_up_rel: float = 0.30
    y_up_abs: float = 0.10
    yaw_up_rel: float = 0.30
    yaw_up_abs: float = 0.15

    # ---- Fold 2: command generator --------------------------------------------
    accel_x_range: tuple[float, float] = (1.0, 4.0)  # m/s^2, sampled per segment
    accel_y: float = 2.0  # m/s^2
    accel_yaw_range: tuple[float, float] = (1.0, 4.0)  # rad/s^2
    leash_frac: float = 0.75  # envs whose forward command is leashed (ACS)
    leash_dv: float = 1.0  # m/s; Paper 1 uses 1.0
    dash_frac: float = 0.20  # episode-start envs given a standing-start step
    dash_target_frac: tuple[float, float] = (0.7, 1.0)  # of cap_x
    delayed_yaw_frac: float = 0.5
    # Skate-practice lane (0 here; the skate task turns it on): this share of
    # moving envs gets a straight-line target above the rolling limit from
    # iteration 0, leashed to the robot's speed. Excluded from every gate (like
    # the probe lane), so its falls never hold back rho or the cap.
    skate_frac: float = 0.0
    skate_vx_range: tuple[float, float] = (3.6, 4.5)
    kerb_vx_max: float | None = None  # forward target cap on kerb tiles (None = off)
    # Turn lane (0 here; the skate task sets it): pure lateral or pure yaw
    # targets for this share of moving envs, counted in the y / yaw gates.
    turn_frac: float = 0.0
    # Full-stick lane (0 here; Skate10 sets it): at episode start, this share of
    # moving envs gets an instant straight step to fullstick_vx (None = x_limit)
    # whatever the current cap is, unleashed, excluded from every gate.
    fullstick_frac: float = 0.0
    fullstick_vx: float | None = None
    # If set, the full-stick target is min(x_limit, cap_x + fullstick_margin)
    # instead of a fixed value (from-scratch runs: beyond reach, but not absurdly).
    fullstick_margin: float | None = None
    yaw_delay_s: tuple[float, float] = (1.0, 3.0)
    # Speed-dependent yaw cap: |w| <= max(floor, a_lat / |vx|). Quasi-static
    # rollover with the +14 cm payload: g * 0.198 m half-track / ~0.55 m COM
    # height ~= 3.5 m/s^2, below the friction limit (0.6 g = 5.9). 3.0 = margin.
    yaw_lat_accel: float = 3.0
    yaw_cap_floor: float = 0.3
    # Keep the yaw command range at +-yaw_limit whatever the yaw gate says (the gate still logs its errors).
    yaw_cap_fixed: bool = False
    # Turn-at-speed lane: this share of moving resamples drives straight at 3 m/s..cap_x with a yaw target of
    # speed_turn_wz (rad/s, either sign; the speed-dependent yaw cap a_lat / vx still applies). Leashed, not gated.
    speed_turn_frac: float = 0.0
    speed_turn_wz: tuple[float, float] = (0.3, 0.8)
    # Lateral is judged at low speed only; at speed it needs stepping.
    vy_full_below: float = 1.5  # m/s of |vx|
    vy_fade_width: float = 2.0
    vy_min_scale: float = 0.2
    # Pin the base-pose command to nominal at speed: the dash runs at nominal
    # stance, and a -0.30 m crouch command at 5 m/s is not a useful target.
    pin_pose_above_vx: float = 2.5
    # Scoring: count a step only after the ramp could have finished.
    settle_accel: float = 1.5  # m/s^2 assumed for the settle time
    settle_margin_s: float = 1.5
    lo_band: tuple[float, float] = (0.15, 0.5)

    # ---- Fold 3: robustness level rho ------------------------------------------
    rho_min_cap_x: float = 2.0  # rho starts once the policy is competent
    rho_full_cap_x: float = 3.4  # rho may reach 1 only once cap_x reaches rolling top speed
    rho_step: float = 0.05
    rho_max: float = 1.0  # hard hold on rho (robustness); 1.0 = no hold
    rho_healthy_fall_frac: float = 0.10
    rho_retreat_fall_frac: float = 0.25
    # Robust first (off here, on in the skate task): rho rises to 1 on healthy
    # decisions regardless of speed, and cap_x may not expand past
    # rho_full_before_cap_x until rho == 1. Speed is then earned under the full
    # problem-statement randomisation.
    rho_first: bool = False
    rho_full_before_cap_x: float = 2.0
    # Anti-stall (skate task): speed unlocks once rho >= rho_unlock_at, or after
    # lock_max_decisions decisions held at the lock, whichever comes first. The
    # unlock latches, so a later rho retreat does not lock speed again. rho
    # itself keeps rising to 1 afterwards. 0 disables the timeout.
    rho_unlock_at: float = 1.0
    lock_max_decisions: int = 0
    # rho = 0 reproduces xTerra's payload COM band; rho = 1 is the PS band.
    com_xy_range: tuple[float, float] = (0.025, 0.07)
    com_z_max_range: tuple[float, float] = (0.10, 0.14)
    push_force_lo_range: tuple[float, float] = (50.0, 150.0)  # N, at rho 0 -> 1
    push_force_hi_range: tuple[float, float] = (120.0, 300.0)  # PS: 250 N
    friction_lo_range: tuple[float, float] = (0.3, 0.15)
    friction_hi_range: tuple[float, float] = (1.2, 1.5)

    # ---- environment -------------------------------------------------------------
    episode_length_s: float = 14.0
    resampling_s: float = 7.0
    # 7.5 m/s x 14 s = 105 m; an edge-row spawn has 12 m + border to the world edge.
    terrain_border_m: float = 110.0  # run 9: 7.5 m/s x 14 s = 105 m

    # ---- tracking-reward values tied to the HARD limit --------------------------
    # std = clip(k |cmd|, std_min, std_max) never reaches std_max while
    # |cmd| <= x_limit, so a static value tied to the limit keeps the kernel
    # alive everywhere (cfg warning in phase1_highspeed_env_cfg.py).
    track_std_k: float = 0.25  # run 11: 0.4 -> 0.25, sharper reward near the commanded speed
    track_avg_std_ratio: float = 0.675

    @property
    def track_std_max_x(self) -> float:
        return self.track_std_k * self.x_limit

    @property
    def track_avg_std_max(self) -> float:
        return self.track_std_max_x * self.track_avg_std_ratio

