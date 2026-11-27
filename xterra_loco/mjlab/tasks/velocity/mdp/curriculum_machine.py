"""The curriculum machine: statistics, dials, interlock, stages (CURRICULUM_PLAN.md v2.6, WP7).

One module owns every curriculum decision of the doomsday run. It is the only writer of the persistent
state ``xt_state.curr(env)`` (except the ``p2_*`` keys the predictor's PPO class writes). Everything else
(commands, events, rewards, terrain) reads the dials from there every time it needs them.

Layout
------
* **Pure logic** (no simulator; unit-tested in ``tests/test_curr_*.py``): band thresholds, dial rules
  (CP 4.2, 5, 6.3, 8.1), the interlock (CP 3.1 + D7), the noise watch (CP 11) and lane monitors (CP 12.1),
  the stage machine (CP 2, 10), the MuJoCo ceiling (CP 4.3). Entry point: :func:`decide`.
* **Simulator adapter**: :func:`step_event` (an ``EventTermCfg(mode="step")``: runs every control step
  after the commands have written the blackboard) collects the CP 4.1 statistics on the GPU without a
  host sync; :func:`machine_term` (a curriculum term, called at resets) scores finished episodes and
  open obstacle strikes. Every ``DECISION_STEPS`` (350) steps the window is closed and :func:`decide`
  runs on plain floats.
* **Terms for the env**: :func:`build_curriculum_terms` and :func:`build_event_terms`.

Resume
------
``curr`` lives in ``env._xt_speed_curr`` and the runner saves every ``_xt_speed*`` attribute into each
checkpoint. The window being collected when a checkpoint is written is copied into ``curr["acc"]`` by
:func:`flush` (the runner calls it before saving), so a resume continues the very same window. Per-step
buffers (EMA, expected travel, strike windows) are rebuilt; they only span the episodes in flight.

Files read (per run, never shared; CP 4.3, 14)
----------------------------------------------
* ``$XT_CAP_CEILING_FILE`` (default ``<run>/cap_ceiling.txt``): ``"<ceiling m/s> [<checkpoint iteration>]"``.
  A value measured on a checkpoint newer than the current iteration (an abandoned future after a resume
  from an older checkpoint) is ignored.
* ``<run>/_goal/<N>.json`` (one per checked checkpoint N) and ``<run>/_goal/latest.json``: MuJoCo check
  results, see :data:`GOAL_KEYS`. For every key the newest result with ``stage start <= N <= current
  iteration`` is used; a result whose ``ckpt_mtime`` no longer matches ``<run>/model_N.pt`` (overwritten
  after a resume) is ignored. Missing results hold the stage (logged), they never pass it.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt

STAGES = C.STAGES
DIALS = C.PROMOTION_PRIORITY                       # cap_x, cap_obs, row_cap, cap_y, rho (CP 3.1)
DIAL_FIRST_STAGE = {"cap_x": "S2", "cap_obs": "S3", "row_cap": "S2", "cap_y": "S2", "rho": "S1"}
FROZEN_DIALS = ("cap_x", "cap_obs")              # frozen at the end of S4 (CP 10)
EPS = 1e-6

# Numbers the design implies but curriculum_cfg.py does not name (reported as missing):
DEPLOY_CIRCLE_M = 0.07         # CP 10 deployability gate: "CG within the 7 cm circle"
EXIT_MIN_SAMPLES = C.CAP_Y_MIN_SAMPLES   # minimum turn samples behind a stage-exit turn check (not in CP)
DEPLOY_EVERY_STEPS = 10        # deployability snapshot cadence (sampling only)
HISTORY_KEEP = 300             # decision records kept in curr["history"]
FLAGS_KEEP = 200

# Lanes whose robots never count in the tracking gates (CP 4.1 filter 3, CP 7.1): the obstacle lane only
# feeds c_obs. Flight / diagonal shares DO include probe, skate and transition robots: they are the ones
# above the rolling limit when c_x sits at it, and gait quality does not depend on the target.
TRACK_EXCLUDED_LANES = tuple(C.LANE_NO_GATE) + ("obstacle", "full_stick")
GAIT_EXCLUDED_LANES = ("obstacle", "slippery", "stop")
MON_LANES = ("at_cap", "skate", "transition", "dash", "full_stick")   # CP 12.1 collapse alarm

# MuJoCo results the stage machine reads (<run>/_goal/*.json, top-level keys)
GOAL_KEYS = {
    "kerb_2ms_pass": "S3 exit: 10 cm kerbs at 2 m/s, no fall (bool)",
    "full_stick_pass": "S3/S4 exit: full-stick test through the exported wrapper, no fall (bool)",
    "speed_sweep_no_give_up": "S4 exit: more command never gives less speed (bool)",
    "drift_battery_pass": "S4 exit: drift battery passed (bool)",
    "speed_sweep_confirmed": "S4 freeze: highest speed the MuJoCo sweep confirmed (m/s)",
    "clean_top_speed": "S5 guards: slow-ramp clean flat top speed (m/s)",
}
_GOAL_ALIASES = {  # v2 cg_goal_probe.py names -> the keys above
    "kerbs_2ms_10kg_fell": ("kerb_2ms_pass", lambda v: not bool(v)),
    "top_speed_flat_0kg": ("clean_top_speed", float),
}

# --------------------------------------------------------------------------- #
# Accumulator layout (one float64 vector on the GPU, one entry per sum)        #
# --------------------------------------------------------------------------- #
ACC_KEYS: tuple[str, ...] = (
    "steps", "bb_missing",
    "x_err", "x_tgt", "x_n",                 # top band, forward (c_x)
    "slow_err", "slow_n",                    # 0.15-0.5 m/s targets
    "stand_v", "stand_n",                    # standing drift
    "y_err", "y_tgt", "y_n",                 # top band, sideways (c_y)
    "lt_err", "lt_tgt", "lt_n",              # large turns
    "st_err", "st_tgt", "st_n",              # small turns
    "ft_err", "ft_tgt", "ft_n",              # turns at speed (monitor)
    "fast_n", "flight_n", "two_n", "diag_n",  # gait shares above 3 m/s
    "pose_err", "pose_n",                    # standing pose error (S1 exit)
    "eps", "falls",                          # gated lanes, flat / rough / slope tiles
    "stand_eps", "stand_falls", "stop_eps", "stop_falls", "nf_eps", "nf_falls", "all_eps", "all_falls",
    "strikes", "s_succ", "s_stall", "s_fall", "s_kept",
    "dep_cg_n", "dep_low", "dep_in7", "dep_out", "dep_gap_n", "dep_near", "dep_front_n", "dep_front",
    "dep_hip_n", "dep_hip_p99", "dep_knee_n", "dep_knee_p01",
) + tuple(f"lv_{ln}_{k}" for ln in MON_LANES for k in ("v", "t", "n"))
ACC_INDEX = {k: i for i, k in enumerate(ACC_KEYS)}


class CurriculumStop(Exception):
    """Raised from the env when the curriculum must stop the run (the runner saves and exits with ``code``).

    code 0: the run is complete (S5c done); 3: S1 predictor gates failed (CP 3.3, stop and diagnose);
    4: an S5 guard failed, go back to the previous step's model (CP 10; the launcher reloads).
    """

    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = int(code)
        self.reason = reason


# =========================================================================== #
# Pure logic                                                                  #
# =========================================================================== #
def band_threshold(cap: float, floor: float) -> float:
    """Top-band entry, min(max(0.75 c, floor), 0.9 c) (CP 4.1): always below the cap, so never empty."""
    return min(max(C.BAND_FRAC * cap, floor), C.BAND_CEIL_FRAC * cap)


def cap_x_step_up(cap: float) -> float:
    return C.CAP_X_STEP_FINE if cap >= C.CAP_X_FINE_ABOVE - EPS else C.CAP_X_STEP


def cap_x_step_down(cap: float) -> float:
    return C.CAP_X_STEP_FINE if cap > C.CAP_X_FINE_ABOVE + EPS else C.CAP_X_STEP


def _r(x: float, nd: int = 4) -> float:
    return float(round(x, nd))


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def stage_index(stage: str) -> int:
    return STAGES.index(stage)


def stage_limits(stage: str) -> C.StageLimits:
    return C.STAGE_LIMITS[stage]


def stage_cap_x_max(stage: str) -> float:
    lim = stage_limits(stage).cap_x_max
    if math.isnan(lim):          # S2: the measured rolling limit
        lim = C.V_ROLL
    return min(lim, C.CAP_X_ABS_MAX)


def x_limit(curr: dict) -> float:
    """Highest c_x allowed now: the stage limit, and from S2 the MuJoCo ceiling, which never lowers an
    existing cap: x_limit = min(stage limit, max(ceiling, c_x)) (CP 4.3)."""
    lim = stage_cap_x_max(curr["stage"])
    ceil = float(curr.get("ceiling", float("inf")))
    if curr["stage"] != "S1" and math.isfinite(ceil):
        lim = min(lim, max(ceil, float(curr["cap_x"])))
    return lim


def cap_x_floor(curr: dict) -> float:
    """1.0; the rolling limit from S3 (CP 4.2). A cap already below it is not raised, only not lowered."""
    if stage_index(curr["stage"]) >= stage_index("S3"):
        return max(C.CAP_X_START, min(C.V_ROLL, float(curr["cap_x"])))
    return C.CAP_X_START


def row_cap_limit(curr: dict) -> int:
    lim = min(int(C.ROW_CAP_LIMIT[curr["stage"]]), int(C.ROW_CAP_ABS_MAX))
    if not curr.get("robust_lock_released", False):
        lim = min(lim, int(C.ROBUST_LOCK_ROW_CAP))
    return lim


def can_promote(dial: str, stage: str) -> bool:
    return dial in stage_limits(stage).dials


def can_demote(dial: str, curr: dict) -> bool:
    st = curr["stage"]
    if curr.get("frozen", False) and dial in FROZEN_DIALS:
        return False
    return stage_index(st) >= stage_index(DIAL_FIRST_STAGE[dial])


def window_valid(win: dict, dial: str) -> bool:
    if dial in ("cap_x", "rho"):
        return win.get("x_n", 0.0) >= C.CAP_X_MIN_SAMPLES
    if dial == "cap_y":
        return win.get("y_n", 0.0) >= C.CAP_Y_MIN_SAMPLES
    if dial == "cap_obs":
        return win.get("strikes", 0.0) >= C.CAP_OBS_MIN_STRIKES
    if dial == "row_cap":
        return win.get("nf_eps", 0.0) > 0
    return True  # "all"


def add_window(curr: dict, win: dict) -> None:
    w = curr.setdefault("windows", {})
    for d in DIALS + ("all",):
        lst = w.setdefault(d, [])
        if window_valid(win, d):
            lst.append(dict(win))
            del lst[:-C.POOL_WINDOWS]


def clear_windows(curr: dict) -> None:
    curr["windows"] = {d: [] for d in DIALS + ("all",)}


def pooled(curr: dict, dial: str) -> dict:
    out: dict[str, float] = {}
    for win in curr.get("windows", {}).get(dial, []):
        for k, v in win.items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0.0) + float(v)
    out["_n_windows"] = float(len(curr.get("windows", {}).get(dial, [])))
    return out


def deploy_gate(p: dict) -> tuple[bool, dict]:
    """CP 10 deployability gate from pooled snapshot sums. Checks without data are listed as missing and
    left out; with no CG data at all the gate fails."""
    d: dict[str, Any] = {}
    n = p.get("dep_cg_n", 0.0)
    if n > 0:
        d["low_frac"] = p["dep_low"] / n
        d["in7_frac"] = p["dep_in7"] / n
        d["out_frac"] = p["dep_out"] / n
    if p.get("dep_gap_n", 0.0) > 0:
        d["near_frac"] = p["dep_near"] / p["dep_gap_n"]
    if p.get("dep_front_n", 0.0) > 0:
        d["front_ok_frac"] = p["dep_front"] / p["dep_front_n"]
    if p.get("dep_hip_n", 0.0) > 0:
        d["hip_p99_deg"] = math.degrees(p["dep_hip_p99"] / p["dep_hip_n"])
    if p.get("dep_knee_n", 0.0) > 0:
        d["knee_p01_m"] = p["dep_knee_p01"] / p["dep_knee_n"]
    ok = {
        "low_frac": lambda v: v <= C.DEPLOY_CG_LOW_FRAC,
        "in7_frac": lambda v: v >= C.DEPLOY_ZONE1_MIN,
        "out_frac": lambda v: v < C.DEPLOY_ZONE4_MAX,
        "near_frac": lambda v: v <= C.DEPLOY_SELF_GAP_FRAC,
        "front_ok_frac": lambda v: v >= C.DEPLOY_FRONT_WHEEL_OK_MIN,
        "hip_p99_deg": lambda v: v < C.DEPLOY_HIP_P99_DEG,
        "knee_p01_m": lambda v: v >= C.DEPLOY_FRONT_KNEE_P01_M,
    }
    passed = {k: bool(ok[k](v)) for k, v in d.items()}
    d["missing"] = [k for k in ok if k not in d]
    d["passed"] = passed
    return (n > 0 and all(passed.values())), d


# --------------------------------------------------------------------------- dial rules
def _falls(p: dict) -> float:
    return _ratio(p.get("falls", 0.0), p.get("eps", 0.0))


def rule_cap_x(curr: dict, ctx: dict) -> dict:
    p, pa = pooled(curr, "cap_x"), pooled(curr, "all")
    cap = float(curr["cap_x"])
    e, t = _ratio(p.get("x_err", 0.0), p.get("x_n", 0.0)), _ratio(p.get("x_tgt", 0.0), p.get("x_n", 0.0))
    bar_up = max(C.CAP_X_PROMOTE_REL * t, C.CAP_X_PROMOTE_ABS) if t == t else float("nan")
    bar_dn = max(C.CAP_X_DEMOTE_REL * t, C.CAP_X_DEMOTE_ABS) if t == t else float("nan")
    falls = _falls(pa)
    slow = _ratio(pa.get("slow_err", 0.0), pa.get("slow_n", 0.0))
    stand = _ratio(pa.get("stand_v", 0.0), pa.get("stand_n", 0.0))
    lim = x_limit(curr)
    up = _r(min(cap + cap_x_step_up(cap), lim))
    dn = _r(max(cap - cap_x_step_down(cap), cap_x_floor(curr)))
    why = []
    full = p["_n_windows"] >= C.POOL_WINDOWS
    if not full:
        why.append(f"windows {int(p['_n_windows'])}/{C.POOL_WINDOWS}")
    if not (e == e and e <= bar_up):
        why.append("error")
    if not (falls == falls and falls <= C.CAP_X_MAX_FALLS):
        why.append("falls")
    if slow == slow and slow > C.CAP_X_MAX_SLOW_ERR:
        why.append("slow band")
    if stand == stand and stand > C.CAP_X_MAX_STAND_DRIFT:
        why.append("standing drift")
    if stage_index(curr["stage"]) >= stage_index("S3"):
        fl = _ratio(pa.get("flight_n", 0.0), pa.get("fast_n", 0.0))
        dg = _ratio(pa.get("diag_n", 0.0), pa.get("two_n", 0.0))
        if pa.get("fast_n", 0.0) < C.CAP_X_MIN_GAIT_SAMPLES or not fl < C.CAP_X_MAX_FLIGHT:
            why.append("flight")
        if pa.get("two_n", 0.0) < C.CAP_X_MIN_GAIT_SAMPLES or not dg >= C.CAP_X_MIN_DIAGONAL:
            why.append("diagonal")
    if ctx.get("p2_band_ok") is False or curr.get("p2_hold"):
        why.append("predictor band")
    if not curr.get("robust_lock_released", False) and cap + cap_x_step_up(cap) > C.ROBUST_LOCK_CAP_X + EPS:
        why.append("robust lock")
        up = min(up, cap)
    if up <= cap + EPS:
        why.append("at limit")
    if curr.get("frozen", False):
        why.append("frozen")
    promote = not why and can_promote("cap_x", curr["stage"])
    valid = p["_n_windows"] >= 1
    demote = ((valid and e == e and e > bar_dn) or (falls == falls and falls > C.DEMOTE_FALLS)) \
        and dn < cap - EPS and can_demote("cap_x", curr)
    return {"promote": promote, "demote": demote, "up": up, "down": dn, "err": e, "tgt": t, "bar_up": bar_up,
            "bar_down": bar_dn, "why": why, "n": p.get("x_n", 0.0), "status_demote_cond":
            bool((valid and e == e and e > bar_dn) or (falls == falls and falls > C.DEMOTE_FALLS))}


def rule_cap_y(curr: dict, ctx: dict) -> dict:
    p, pa = pooled(curr, "cap_y"), pooled(curr, "all")
    cap = float(curr["cap_y"])
    e, t = _ratio(p.get("y_err", 0.0), p.get("y_n", 0.0)), _ratio(p.get("y_tgt", 0.0), p.get("y_n", 0.0))
    bar_up = max(C.CAP_Y_PROMOTE_REL * t, C.CAP_Y_PROMOTE_ABS) if t == t else float("nan")
    bar_dn = max(C.CAP_Y_DEMOTE_REL * t, C.CAP_Y_DEMOTE_ABS) if t == t else float("nan")
    falls = _falls(pa)
    up, dn = _r(min(cap + C.CAP_Y_STEP, C.CAP_Y_MAX)), _r(max(cap - C.CAP_Y_STEP, C.CAP_Y_START))
    why = []
    if p["_n_windows"] < C.POOL_WINDOWS:
        why.append(f"windows {int(p['_n_windows'])}/{C.POOL_WINDOWS}")
    if not (e == e and e <= bar_up):
        why.append("error")
    if not (falls == falls and falls <= C.CAP_Y_MAX_FALLS):
        why.append("falls")
    if up <= cap + EPS:
        why.append("at limit")
    promote = not why and can_promote("cap_y", curr["stage"])
    valid = p["_n_windows"] >= 1
    demote = ((valid and e == e and e > bar_dn) or (falls == falls and falls > C.DEMOTE_FALLS)) \
        and dn < cap - EPS and can_demote("cap_y", curr)
    return {"promote": promote, "demote": demote, "up": up, "down": dn, "err": e, "tgt": t, "bar_up": bar_up,
            "bar_down": bar_dn, "why": why, "n": p.get("y_n", 0.0)}


def rule_cap_obs(curr: dict, ctx: dict) -> dict:
    p = pooled(curr, "cap_obs")
    cap, cx = float(curr["cap_obs"]), float(curr["cap_x"])
    n = p.get("strikes", 0.0)
    succ, fall, stall = _ratio(p.get("s_succ", 0.0), n), _ratio(p.get("s_fall", 0.0), n), _ratio(p.get("s_stall", 0.0), n)
    up = _r(min(cap + C.CAP_OBS_STEP, cx))
    dn = _r(min(max(cap - C.CAP_OBS_STEP, C.CAP_OBS_FLOOR), cx))
    why = []
    if p["_n_windows"] < C.POOL_WINDOWS:
        why.append(f"windows {int(p['_n_windows'])}/{C.POOL_WINDOWS}")
    pr = C.CAP_OBS_PROMOTE
    if not (succ == succ and succ >= pr["success"] and fall <= pr["falls"] and stall <= pr["stalls"]):
        why.append("strikes")
    if up <= cap + EPS:
        why.append("at c_x")
    if curr.get("frozen", False):
        why.append("frozen")
    promote = not why and can_promote("cap_obs", curr["stage"])
    dm = C.CAP_OBS_DEMOTE
    demote = p["_n_windows"] >= 1 and succ == succ and (succ < dm["success"] or fall > dm["falls"]) \
        and dn < cap - EPS and can_demote("cap_obs", curr)
    return {"promote": promote, "demote": demote, "up": up, "down": dn, "success": succ, "fall": fall,
            "stall": stall, "why": why, "n": n}


def rule_row_cap(curr: dict, ctx: dict) -> dict:
    p = pooled(curr, "row_cap")
    row = int(curr["row_cap"])
    falls = _ratio(p.get("nf_falls", 0.0), p.get("nf_eps", 0.0))
    wins = curr.get("windows", {}).get("row_cap", [])
    mean_lv = float(wins[-1].get("terrain_nf_mean", float("nan"))) if wins else float("nan")
    lim = row_cap_limit(curr)
    why = []
    if p["_n_windows"] < C.POOL_WINDOWS:
        why.append(f"windows {int(p['_n_windows'])}/{C.POOL_WINDOWS}")
    if not (mean_lv == mean_lv and mean_lv >= row - C.ROW_CAP_PROMOTE_WITHIN - EPS):
        why.append("terrain level")
    if not (falls == falls and falls <= C.ROW_CAP_MAX_FALLS_UP):
        why.append("falls")
    if row + 1 > lim:
        why.append("at limit")
    promote = not why and can_promote("row_cap", curr["stage"])
    demote = falls == falls and falls > C.ROW_CAP_DEMOTE_FALLS and row > 0 and can_demote("row_cap", curr)
    return {"promote": promote, "demote": demote, "up": row + 1, "down": max(row - 1, 0), "falls": falls,
            "mean_level": mean_lv, "limit": lim, "why": why, "n": p.get("nf_eps", 0.0)}


def rho_healthy(curr: dict, rx: dict) -> bool:
    """CP 6.3 healthy decision: the forward cap promoted or held (its demote condition does not hold),
    falls <= 8 %, slow band and standing drift within limits, CG outside the wheels < 1 %."""
    pa = pooled(curr, "all")
    falls = _falls(pa)
    slow = _ratio(pa.get("slow_err", 0.0), pa.get("slow_n", 0.0))
    stand = _ratio(pa.get("stand_v", 0.0), pa.get("stand_n", 0.0))
    z4 = _ratio(pa.get("dep_out", 0.0), pa.get("dep_cg_n", 0.0))
    return (not rx["status_demote_cond"]) and falls == falls and falls <= C.RHO_MAX_FALLS_UP \
        and not (slow == slow and slow > C.CAP_X_MAX_SLOW_ERR) \
        and not (stand == stand and stand > C.CAP_X_MAX_STAND_DRIFT) \
        and not (z4 == z4 and z4 >= C.RHO_MAX_ZONE4)


def rule_rho(curr: dict, ctx: dict) -> dict:
    pa = pooled(curr, "all")
    rho = float(curr["rho"])
    falls = _falls(pa)
    lim = stage_limits(curr["stage"]).rho_max
    up, dn = _r(min(rho + C.RHO_STEP, lim), 6), _r(max(rho - C.RHO_STEP, 0.0), 6)
    why = []
    if not ctx.get("rho_window_valid", True):
        why.append(f"top band < {C.CAP_X_MIN_SAMPLES} steps")
    if int(curr.get("rho_streak", 0)) < C.RHO_HEALTHY_STREAK:
        why.append(f"healthy {int(curr.get('rho_streak', 0))}/{C.RHO_HEALTHY_STREAK}")
    if up <= rho + 1e-9:
        why.append("at limit")
    promote = not why and can_promote("rho", curr["stage"])
    demote = falls == falls and falls > C.RHO_DEMOTE_FALLS and dn < rho - 1e-9 and can_demote("rho", curr)
    return {"promote": promote, "demote": demote, "up": up, "down": dn, "falls": falls, "limit": lim, "why": why}


RULES = {"cap_x": rule_cap_x, "cap_obs": rule_cap_obs, "row_cap": rule_row_cap, "cap_y": rule_cap_y,
         "rho": rule_rho}


# --------------------------------------------------------------------------- monitors
def noise_watch(curr: dict, it: int, legs: float | None, wheels: float | None) -> None:
    """CP 11: either action-noise group up > 15 % over 300 it -> promotions pause, flagged; still rising
    300 it later -> halve the entropy coefficient at the next resume (``entropy_halve_pending``)."""
    if legs is None or wheels is None or not (legs == legs and wheels == wheels):
        return
    h = curr.setdefault("noise_hist", [])
    if not h or h[-1][0] != it:
        h.append([int(it), float(legs), float(wheels)])
    keep = it - 2 * C.NOISE_WATCH_ITERS - 100
    while len(h) > 2 and h[1][0] <= keep:
        h.pop(0)
    ref = None
    for e in h:
        if e[0] <= it - C.NOISE_WATCH_ITERS:
            ref = e
    rising = ref is not None and (legs > ref[1] * (1.0 + C.NOISE_WATCH_RISE)
                                  or wheels > ref[2] * (1.0 + C.NOISE_WATCH_RISE))
    if rising:
        if curr.get("noise_rise_it") is None:
            curr["noise_rise_it"] = int(it)
            flag(curr, it, f"noise rising: legs {legs:.3f} (ref {ref[1]:.3f}), wheels {wheels:.3f} "
                           f"(ref {ref[2]:.3f}) over {C.NOISE_WATCH_ITERS} it; promotions pause")
        elif it - int(curr["noise_rise_it"]) >= C.NOISE_WATCH_ITERS and not curr.get("entropy_halve_pending"):
            curr["entropy_halve_pending"] = True
            flag(curr, it, "noise still rising after another 300 it: entropy coefficient halves at the next resume")
    else:
        curr["noise_rise_it"] = None
    curr["noise_rising"] = bool(rising)
    curr["noise_ref"] = ref


def lane_watch(curr: dict, it: int, lane_v: dict[str, float]) -> None:
    """CP 12.1 collapse alarm: a lane's achieved speed down > 30 % over 300 it flags the run and pauses
    promotions like a noise rise."""
    hist = curr.setdefault("lane_speed_hist", {})
    alarms = []
    for ln, v in lane_v.items():
        if v != v:
            continue
        h = hist.setdefault(ln, [])
        if not h or h[-1][0] != it:
            h.append([int(it), float(v)])
        while len(h) > 2 and h[1][0] <= it - 2 * C.LANE_SPEED_ALARM_ITERS - 100:
            h.pop(0)
        ref = None
        for e in h:
            if e[0] <= it - C.LANE_SPEED_ALARM_ITERS:
                ref = e
        if ref is not None and ref[1] > 0 and (ref[1] - v) / ref[1] > C.LANE_SPEED_ALARM_DROP:
            alarms.append(ln)
    new = [a for a in alarms if a not in curr.get("lane_alarm", [])]
    for a in new:
        flag(curr, it, f"lane alarm: {a} achieved speed down > {int(C.LANE_SPEED_ALARM_DROP * 100)} % over "
                       f"{C.LANE_SPEED_ALARM_ITERS} it; promotions pause")
    curr["lane_alarm"] = alarms


def flag(curr: dict, it: int, msg: str) -> None:
    line = f"[curriculum flag] it {it}: {msg}"
    print(line, flush=True)
    fl = curr.setdefault("flags", [])
    fl.append(line)
    del fl[:-FLAGS_KEEP]


def update_ramps(curr: dict, it: int) -> None:
    """Continuous ramps (CP 3.1 rule 4): the predictor blend (written by the PPO class) and the
    ``wheel_placement`` weight ramp -0.3 -> -0.5 over 1,000 it at the start of S3 (written here)."""
    if curr.get("ramp") == "wheel_placement":
        frac = (it - int(curr.get("ramp_iter0", it))) / float(C.WHEEL_PLACEMENT_RAMP_ITERS)
        frac = min(max(frac, 0.0), 1.0)
        curr["wheel_placement_w"] = _r(C.lerp(C.WHEEL_PLACEMENT_W[0], C.WHEEL_PLACEMENT_W[1], frac), 6)
        if frac >= 1.0:
            curr["ramp"] = None
            curr["wp_ramp_done"] = True
    elif stage_index(curr["stage"]) >= stage_index("S3") and curr.get("wp_ramp_done"):
        curr["wheel_placement_w"] = C.WHEEL_PLACEMENT_W[1]
    blend = float(curr.get("p2_blend", 0.0))
    if curr.get("ramp") in (None, "p2_blend"):
        curr["ramp"] = "p2_blend" if 0.0 < blend < 1.0 - EPS else None


def update_lock(curr: dict) -> None:
    """Robust-first lock (CP 6.3): c_x <= 2.0 until rho reaches 0.5 or 60 decisions spent at the lock;
    latches open."""
    if curr.get("robust_lock_released", False):
        return
    if float(curr["rho"]) >= C.ROBUST_LOCK_RHO - EPS:
        curr["robust_lock_released"] = True
        return
    cap = float(curr["cap_x"])
    if cap + cap_x_step_up(cap) > C.ROBUST_LOCK_CAP_X + EPS:
        curr["lock_decisions"] = int(curr.get("lock_decisions", 0)) + 1
        if curr["lock_decisions"] >= C.ROBUST_LOCK_MAX_DECISIONS:
            curr["robust_lock_released"] = True


def interlock(curr: dict, rules: dict, ctx: dict) -> tuple[list, list]:
    """CP 3.1 + D7. Returns (changes, promotion block reasons). Changes are applied to ``curr``."""
    pa = pooled(curr, "all")
    falls = _falls(pa)
    changes: list[tuple[str, float, float, str]] = []
    dem = [d for d in DIALS if rules[d]["demote"]]
    if dem:
        emergency = falls == falls and falls > C.EMERGENCY_FALLS
        for d in (dem if emergency else dem[:C.MAX_DEMOTIONS_PER_DECISION]):
            old = curr[d]
            curr[d] = rules[d]["down"]
            changes.append((d, old, curr[d], "demote" + (" (emergency)" if emergency else "")))
    blocked = []
    if int(curr.get("pause", 0)) > 0:
        blocked.append(f"pause {int(curr['pause'])}")
    if curr.get("ramp"):
        blocked.append(f"ramp {curr['ramp']}")
    if curr.get("noise_rising"):
        blocked.append("noise rising")
    if curr.get("lane_alarm"):
        blocked.append("lane alarm " + ",".join(curr["lane_alarm"]))
    if changes:
        blocked.append("demotion")
    cands = [d for d in DIALS if rules[d]["promote"]]
    if cands and not blocked:
        pick = cands[0]
        if len(cands) > 1 and curr.get("last_promoted") == cands[0]:
            pick = cands[1]          # rotation: the top dial moved last time, give the next one its turn
        old = curr[pick]
        curr[pick] = rules[pick]["up"]
        changes.append((pick, old, curr[pick], "promote"))
        curr["last_promoted"] = pick
        curr["rotation"] = DIALS.index(pick)
        if pick == "rho":
            curr["rho_streak"] = 0
        if pick == "cap_obs":
            curr["cap_obs_raised"] = True
    if changes:
        curr["pause"] = C.PAUSE_DECISIONS_AFTER_CHANGE
        clear_windows(curr)
    elif int(curr.get("pause", 0)) > 0:
        curr["pause"] = int(curr["pause"]) - 1
    return changes, blocked


def enforce(curr: dict) -> None:
    """Invariants after every change: c_obs <= c_x (S1-S2: min(2.5, c_x)), row cap within its limit,
    rho within the stage limit, the yaw range of the stage."""
    st = curr["stage"]
    if stage_index(st) < stage_index("S3"):
        curr["cap_obs"] = _r(min(C.CAP_OBS_START, float(curr["cap_x"])))
    else:
        curr["cap_obs"] = _r(min(float(curr["cap_obs"]), float(curr["cap_x"])))
    curr["cap_x"] = _r(min(float(curr["cap_x"]), C.CAP_X_ABS_MAX))
    if st == "S1":
        curr["cap_x"] = _r(min(float(curr["cap_x"]), stage_cap_x_max("S1")))
    curr["row_cap"] = int(min(int(curr["row_cap"]), row_cap_limit(curr)))
    curr["rho"] = _r(min(float(curr["rho"]), stage_limits(st).rho_max), 6)
    curr["yaw_range"] = C.YAW_RANGE_S1 if st == "S1" else C.YAW_RANGE


# --------------------------------------------------------------------------- stages
def _goal_bool(ctx: dict, key: str) -> bool | None:
    v = (ctx.get("goal") or {}).get(key)
    return None if v is None else bool(v[0] if isinstance(v, (tuple, list)) else v)


def _goal_val(ctx: dict, key: str) -> float | None:
    v = (ctx.get("goal") or {}).get(key)
    if v is None:
        return None
    v = v[0] if isinstance(v, (tuple, list)) else v
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _turn_rel(p: dict, key: str) -> float:
    if p.get(f"{key}_n", 0.0) < EXIT_MIN_SAMPLES:
        return float("nan")
    return _ratio(p.get(f"{key}_err", 0.0), p.get(f"{key}_tgt", 0.0))


def exit_conditions(curr: dict, ctx: dict) -> tuple[bool, dict]:
    """CP 10: every condition of the current stage, evaluated on the pooled windows."""
    st = curr["stage"]
    pa = pooled(curr, "all")
    py = pooled(curr, "cap_y")
    po = pooled(curr, "cap_obs")
    falls = _falls(pa)
    c: dict[str, Any] = {}
    gate_ok, gate = deploy_gate(pa)
    cap_x = float(curr["cap_x"])
    if st == "S1":
        st_falls = _ratio(pa.get("stand_falls", 0.0), pa.get("stand_eps", 0.0))
        c["falls"] = falls == falls and falls <= C.S1_MAX_FALLS
        c["standing_falls"] = st_falls == st_falls and st_falls <= C.S1_MAX_FALLS
        pose = _ratio(pa.get("pose_err", 0.0), pa.get("pose_n", 0.0))
        c["pose"] = pose == pose and pose <= C.S1_MAX_POSE_ERR
        drift = _ratio(pa.get("stand_v", 0.0), pa.get("stand_n", 0.0))
        c["drift"] = drift == drift and drift <= C.S1_MAX_DRIFT
        lt = _turn_rel(pa, "lt")
        c["spot_turns"] = lt == lt and lt <= C.S1_SPOT_TURN_REL_ERR
        c["rho"] = float(curr["rho"]) >= stage_limits("S1").rho_max - EPS
        c["blend"] = float(curr.get("p2_blend", 0.0)) >= 1.0 - EPS
    elif st == "S2":
        c["cap_x"] = cap_x >= C.V_ROLL - C.S2_CAP_X_BELOW_VROLL - EPS
        c["rho"] = float(curr["rho"]) >= C.S2_RHO - EPS
        c["row_cap"] = int(curr["row_cap"]) >= C.S2_ROW_CAP
        c["deploy_gate"] = gate_ok
        lt = _turn_rel(pa, "lt")
        c["large_turns"] = lt == lt and lt <= C.S2_LARGE_TURN_REL_ERR
        sf = _ratio(pa.get("stop_falls", 0.0), pa.get("stop_eps", 0.0))
        c["stop_falls"] = sf == sf and sf <= C.S2_STOP_FALLS
    elif st == "S3":
        c["wp_ramp"] = bool(curr.get("wp_ramp_done", False))
        c["cap_x"] = cap_x >= C.V_ROLL + C.S3_CAP_X_ABOVE_VROLL - EPS
        fl = _ratio(pa.get("flight_n", 0.0), pa.get("fast_n", 0.0))
        dg = _ratio(pa.get("diag_n", 0.0), pa.get("two_n", 0.0))
        c["flight"] = pa.get("fast_n", 0.0) >= C.CAP_X_MIN_GAIT_SAMPLES and fl < C.CAP_X_MAX_FLIGHT
        c["diagonal"] = pa.get("two_n", 0.0) >= C.CAP_X_MIN_GAIT_SAMPLES and dg >= C.CAP_X_MIN_DIAGONAL
        ye = _ratio(py.get("y_err", 0.0), py.get("y_tgt", 0.0))
        c["cap_y"] = float(curr["cap_y"]) >= C.S3_CAP_Y - EPS and ye == ye and ye <= C.S3_CAP_Y_REL_ERR
        ks = _ratio(po.get("s_succ", 0.0), po.get("strikes", 0.0))
        c["kerb_success"] = ks == ks and ks >= C.S3_KERB_SUCCESS
        c["cap_obs_raised"] = bool(curr.get("cap_obs_raised", False))
        c["deploy_gate"] = gate_ok
        c["mj_kerb_2ms"] = _goal_bool(ctx, "kerb_2ms_pass") is True
        c["mj_full_stick"] = _goal_bool(ctx, "full_stick_pass") is True
    elif st == "S4":
        stb = curr.get("stable", {})
        cx_done = int(stb.get("cap_x", 0)) >= C.S4_CAP_X_STABLE_DECISIONS or \
            int(stb.get("at_ceiling", 0)) >= C.S4_CAP_X_AT_CEILING_DECISIONS
        co_done = int(stb.get("cap_obs", 0)) >= C.S4_CAP_OBS_STABLE_DECISIONS or \
            float(curr["cap_obs"]) >= cap_x - EPS
        c["cap_x_plateau"] = cx_done
        c["cap_obs_plateau"] = co_done
        lt = _turn_rel(pa, "lt")
        c["large_turns"] = lt == lt and lt <= C.S4_LARGE_TURN_REL_ERR
        c["deploy_gate"] = gate_ok
        c["mj_sweep_no_give_up"] = _goal_bool(ctx, "speed_sweep_no_give_up") is True
        c["mj_full_stick"] = _goal_bool(ctx, "full_stick_pass") is True
        c["mj_drift"] = _goal_bool(ctx, "drift_battery_pass") is True
    else:
        c["fixed_length"] = False          # S5 steps end on their time limit
    return all(c.values()), {"conditions": c, "deploy": gate}


def s5_guard(curr: dict, ctx: dict) -> tuple[bool, list]:
    """CP 10 S5 guards: falls <= 8 %, flight < 2 %, MuJoCo clean top speed within 0.15 m/s of S4's."""
    pa = pooled(curr, "all")
    bad = []
    if pa.get("_n_windows", 0.0) >= C.POOL_WINDOWS:
        falls = _falls(pa)
        if falls == falls and falls > C.S5_MAX_FALLS:
            bad.append(f"falls {falls:.3f}")
        if pa.get("fast_n", 0.0) >= C.CAP_X_MIN_GAIT_SAMPLES:
            fl = _ratio(pa["flight_n"], pa["fast_n"])
            if fl >= C.S5_MAX_FLIGHT:
                bad.append(f"flight {fl:.3f}")
    ref = curr.get("s4_top_speed")
    top = _goal_val(ctx, "clean_top_speed")
    if ref is not None and top is not None and top < float(ref) - C.S5_MAX_SPEED_DROP:
        bad.append(f"MuJoCo top speed {top:.2f} < S4's {float(ref):.2f} - {C.S5_MAX_SPEED_DROP}")
    return not bad, bad


def _enter_stage(curr: dict, new: str, it: int, ctx: dict, why: str) -> None:
    old = curr["stage"]
    curr["stage"] = new
    curr["stage_iter0"] = int(it)
    curr["exit_streak"] = 0
    curr["guard_streak"] = 0
    curr["stable"] = {"cap_x": 0, "cap_obs": 0, "at_ceiling": 0}
    curr["pause"] = C.PAUSE_DECISIONS_AFTER_CHANGE
    clear_windows(curr)
    if new == "S3":
        curr["ramp"] = "wheel_placement"
        curr["ramp_iter0"] = int(it)
        curr["wheel_placement_w"] = C.WHEEL_PLACEMENT_W[0]
    if new == "S5a" and not curr.get("frozen", False):
        freeze(curr, it, ctx)
    print(f"[stage] {old} -> {new} at iteration {it} ({why}); caps x {curr['cap_x']:.2f} y {curr['cap_y']:.2f} "
          f"obs {curr['cap_obs']:.2f}, rho {curr['rho']:.3f}, row cap {curr['row_cap']}", flush=True)
    hist = curr.setdefault("stage_log", [])
    hist.append({"from": old, "to": new, "iteration": int(it), "why": why})


def freeze(curr: dict, it: int, ctx: dict) -> None:
    """End of S4 (CP 10): c_x frozen at the highest speed the MuJoCo sweep confirmed (never above the
    trained cap), c_obs at the same moment; S4's clean top speed recorded for the S5 guards."""
    conf = _goal_val(ctx, "speed_sweep_confirmed")
    cap = float(curr["cap_x"])
    if conf is not None:
        curr["cap_x"] = _r(max(C.CAP_X_START, min(cap, conf)))
    else:
        flag(curr, it, f"no MuJoCo speed-sweep result: c_x frozen at the trained cap {cap:.2f}")
    curr["cap_obs"] = _r(min(float(curr["cap_obs"]), float(curr["cap_x"])))
    curr["frozen"] = True
    curr["frozen_cap_x"] = float(curr["cap_x"])
    curr["frozen_cap_obs"] = float(curr["cap_obs"])
    curr["s4_top_speed"] = _goal_val(ctx, "clean_top_speed")
    gap = float(curr["cap_x"]) - float(curr["cap_obs"])
    flag(curr, it, f"frozen: c_x {curr['cap_x']:.2f}, c_obs {curr['cap_obs']:.2f} (obstacle gap {gap:.2f} m/s), "
                   f"S4 MuJoCo top speed {curr['s4_top_speed']}")


def stage_machine(curr: dict, ctx: dict) -> None:
    it = int(ctx["iteration"])
    st = curr["stage"]
    lim = stage_limits(st)
    age = it - int(curr.get("stage_iter0", 0))
    skip = set(ctx.get("skip_stages") or ())

    def next_stage(s: str) -> str | None:
        i = stage_index(s) + 1
        while i < len(STAGES) and STAGES[i] in skip:
            flag(curr, it, f"{STAGES[i]} skipped (S5 guard revert)")
            i += 1
        return STAGES[i] if i < len(STAGES) else None

    if st in skip:  # resumed inside a step that was reverted
        nxt = next_stage(st)
        if nxt is None:
            curr["stop"] = {"code": 0, "reason": f"{st} skipped and no stage left: run complete"}
            return
        _enter_stage(curr, nxt, it, ctx, f"{st} skipped")
        return

    if st.startswith("S5"):
        ok, bad = s5_guard(curr, ctx)
        curr["guard_streak"] = 0 if ok else int(curr.get("guard_streak", 0)) + 1
        curr["last_guard"] = bad
        if curr["guard_streak"] >= C.STAGE_EXIT_CONSECUTIVE:
            curr["s5_revert"] = {"failed_stage": st, "back_to_iteration": int(curr.get("stage_iter0", 0)),
                                 "reason": "; ".join(bad), "iteration": it}
            flag(curr, it, f"S5 guard failed in {st} ({'; '.join(bad)}): back to the previous step's model")
            curr["stop"] = {"code": 4, "reason": f"S5 guard failed in {st}: {'; '.join(bad)}"}
            return
        if lim.max_iters is not None and age >= lim.max_iters:
            nxt = next_stage(st)
            if nxt is None:
                curr["done"] = True
                curr["stop"] = {"code": 0, "reason": f"{st} complete: run complete"}
                flag(curr, it, "S5c complete: the run is done")
                return
            _enter_stage(curr, nxt, it, ctx, f"{st} complete ({lim.max_iters} it)")
        return

    ok, detail = exit_conditions(curr, ctx)
    curr["exit_detail"] = detail["conditions"]
    curr["exit_streak"] = int(curr.get("exit_streak", 0)) + 1 if ok else 0
    if st == "S1" and age >= C.P2_GIVE_UP_ITER and not curr.get("p2_passed", False):
        msg = (f"S1: the CG predictor gates have not passed after {age} iterations (CP 3.3). The run stops for "
               f"diagnosis; check Loss/cg_* per speed band. Do not force the blend on.")
        flag(curr, it, msg)
        curr["stop"] = {"code": 3, "reason": msg}
        return
    if curr["exit_streak"] >= C.STAGE_EXIT_CONSECUTIVE:
        nxt = next_stage(st)
        if nxt is not None:
            _enter_stage(curr, nxt, it, ctx, "exit conditions held on 2 decisions")
        return
    if lim.max_iters is not None and age >= lim.max_iters:
        failing = [k for k, v in detail["conditions"].items() if not v]
        flag(curr, it, f"{st} time limit ({lim.max_iters} it) hit; moving on with {failing} not met")
        nxt = next_stage(st)
        if nxt is not None:
            _enter_stage(curr, nxt, it, ctx, "time limit")


def update_stable(curr: dict, changes: list) -> None:
    stb = curr.setdefault("stable", {"cap_x": 0, "cap_obs": 0, "at_ceiling": 0})
    changed = {c[0] for c in changes}
    stb["cap_x"] = 0 if "cap_x" in changed else int(stb.get("cap_x", 0)) + 1
    stb["cap_obs"] = 0 if "cap_obs" in changed else int(stb.get("cap_obs", 0)) + 1
    ceil = float(curr.get("ceiling", float("inf")))
    at = math.isfinite(ceil) and float(curr["cap_x"]) >= x_limit(curr) - EPS
    stb["at_ceiling"] = int(stb.get("at_ceiling", 0)) + 1 if at else 0


def apply_ceiling(curr: dict, ceiling: float | None, it: int) -> None:
    """Store the per-run MuJoCo ceiling (from S2; CP 4.3). It never lowers a cap: x_limit() uses
    max(ceiling, c_x)."""
    if ceiling is None or curr["stage"] == "S1":
        return
    if not (math.isfinite(ceiling) and ceiling > 0):
        return
    old = float(curr.get("ceiling", float("inf")))
    if abs(old - ceiling) > 1e-6:
        curr["ceiling"] = float(ceiling)
        curr["ceiling_it"] = int(it)
        print(f"[curriculum] MuJoCo ceiling {old:.2f} -> {ceiling:.2f} m/s (c_x {float(curr['cap_x']):.2f} is "
              "never lowered by it)", flush=True)


def decide(curr: dict, win: dict, ctx: dict) -> dict:
    """One decision (CP 4.2): add the closed window, update monitors, evaluate every dial, apply the
    interlock, step the stage machine. Pure: ``ctx`` carries everything read from outside."""
    it = int(ctx["iteration"])
    curr["decision"] = int(curr.get("decision", 0)) + 1
    curr["iteration"] = it
    add_window(curr, win)
    apply_ceiling(curr, ctx.get("ceiling"), it)
    noise = ctx.get("noise") or {}
    noise_watch(curr, it, noise.get("std_legs"), noise.get("std_wheels"))
    pa = pooled(curr, "all")
    lane_v = {ln: _ratio(pa.get(f"lv_{ln}_v", 0.0), pa.get(f"lv_{ln}_n", 0.0)) for ln in MON_LANES}
    lane_watch(curr, it, lane_v)
    update_lock(curr)
    update_ramps(curr, it)

    ctx = dict(ctx, rho_window_valid=window_valid(win, "rho"))
    rules = {"cap_x": rule_cap_x(curr, ctx)}
    if ctx["rho_window_valid"]:
        curr["rho_streak"] = int(curr.get("rho_streak", 0)) + 1 if rho_healthy(curr, rules["cap_x"]) else 0
    for d in DIALS:
        if d not in rules:
            rules[d] = RULES[d](curr, ctx)
    changes, blocked = interlock(curr, rules, ctx)
    enforce(curr)
    update_stable(curr, changes)
    stage_before = curr["stage"]
    stage_machine(curr, ctx)
    enforce(curr)
    rec = {"decision": curr["decision"], "iteration": it, "stage": curr["stage"], "cap_x": curr["cap_x"],
           "cap_y": curr["cap_y"], "cap_obs": curr["cap_obs"], "rho": curr["rho"], "row_cap": curr["row_cap"],
           "changes": [list(c) for c in changes], "blocked": blocked}
    h = curr.setdefault("history", [])
    h.append(rec)
    del h[:-HISTORY_KEEP]
    return {"rules": rules, "changes": changes, "blocked": blocked, "stage_before": stage_before,
            "pooled_all": pa, "lane_v": lane_v}


def decision_line(curr: dict, out: dict) -> str:
    r = out["rules"]
    ch = ", ".join(f"{d} {o:g}->{n:g} ({k})" for d, o, n, k in out["changes"]) or "none"
    fx = r["cap_x"]
    falls = _falls(out["pooled_all"])
    return (f"[decision] #{curr['decision']} it {curr['iteration']} {curr['stage']} | c_x {curr['cap_x']:.2f} "
            f"(err {fx['err']:.3f} up<={fx['bar_up']:.3f} dn>{fx['bar_down']:.3f} n {int(fx['n'])}) "
            f"c_y {curr['cap_y']:.2f} c_obs {curr['cap_obs']:.2f} rho {curr['rho']:.3f} row {curr['row_cap']} "
            f"| falls {falls:.3f} | changes: {ch} | blocked: {', '.join(out['blocked']) or '-'} "
            f"| exit {curr.get('exit_streak', 0)}")


def log_values(curr: dict, out: dict | None) -> tuple[dict, dict]:
    """(dials, monitor) dicts for TensorBoard (``Curriculum/xt/...`` and ``Curriculum/xt_mon/...``)."""
    nan = float("nan")
    d = {
        "dial/cap_x": float(curr["cap_x"]), "dial/cap_y": float(curr["cap_y"]),
        "dial/cap_obs": float(curr["cap_obs"]), "dial/rho": float(curr["rho"]),
        "dial/row_cap": float(curr["row_cap"]), "dial/yaw_range": float(curr["yaw_range"]),
        "dial/p2_blend": float(curr.get("p2_blend", 0.0)),
        "dial/wheel_placement_w": float(curr.get("wheel_placement_w", nan)),
        "dial/ceiling": float(curr.get("ceiling", nan)) if math.isfinite(float(curr.get("ceiling", nan))) else nan,
        "dial/x_limit": x_limit(curr), "dial/frozen": float(bool(curr.get("frozen"))),
        "stage/index": float(stage_index(curr["stage"]) + 1),
        "stage/iters_in_stage": float(int(curr.get("iteration", 0)) - int(curr.get("stage_iter0", 0))),
        "stage/exit_streak": float(curr.get("exit_streak", 0)),
        "stage/decision": float(curr.get("decision", 0)),
        "interlock/pause": float(curr.get("pause", 0)),
        "interlock/ramp_active": float(bool(curr.get("ramp"))),
        "interlock/noise_rising": float(bool(curr.get("noise_rising"))),
        "interlock/lane_alarm": float(len(curr.get("lane_alarm", []))),
        "interlock/last_promoted": float(curr.get("rotation", -1) if curr.get("last_promoted") else -1),
        "interlock/rho_streak": float(curr.get("rho_streak", 0)),
        "interlock/robust_lock_released": float(bool(curr.get("robust_lock_released"))),
        "interlock/lock_decisions": float(curr.get("lock_decisions", 0)),
        "interlock/entropy_halve_pending": float(bool(curr.get("entropy_halve_pending"))),
        "stable/cap_x": float(curr.get("stable", {}).get("cap_x", 0)),
        "stable/cap_obs": float(curr.get("stable", {}).get("cap_obs", 0)),
        "stable/at_ceiling": float(curr.get("stable", {}).get("at_ceiling", 0)),
    }
    m: dict[str, float] = {}
    if out is not None:
        r = out["rules"]
        pa = out["pooled_all"]
        rx, ry, ro, rr, rh = r["cap_x"], r["cap_y"], r["cap_obs"], r["row_cap"], r["rho"]
        m.update({
            "x/err": rx["err"], "x/tgt": rx["tgt"], "x/bar_up": rx["bar_up"], "x/bar_down": rx["bar_down"],
            "x/n": rx["n"], "x/band_from": band_threshold(float(curr["cap_x"]), C.BAND_FLOOR_X),
            "y/err": ry["err"], "y/tgt": ry["tgt"], "y/bar_up": ry["bar_up"], "y/bar_down": ry["bar_down"],
            "y/n": ry["n"], "y/band_from": band_threshold(float(curr["cap_y"]), C.BAND_FLOOR_Y),
            "obs/success": ro["success"], "obs/falls": ro["fall"], "obs/stalls": ro["stall"], "obs/strikes": ro["n"],
            "obs/speed_kept": _ratio(pa.get("s_kept", 0.0), pa.get("strikes", 0.0)),
            "row/nonflat_falls": rr["falls"], "row/mean_level_nonflat": rr["mean_level"],
            "row/limit": float(rr["limit"]), "rho/falls": rh["falls"],
            "falls/gated": _falls(pa), "falls/standing": _ratio(pa.get("stand_falls", 0.0), pa.get("stand_eps", 0.0)),
            "falls/stop_lane": _ratio(pa.get("stop_falls", 0.0), pa.get("stop_eps", 0.0)),
            "falls/all": _ratio(pa.get("all_falls", 0.0), pa.get("all_eps", 0.0)),
            "falls/episodes": pa.get("eps", 0.0),
            "slow/err": _ratio(pa.get("slow_err", 0.0), pa.get("slow_n", 0.0)), "slow/n": pa.get("slow_n", 0.0),
            "standing/drift": _ratio(pa.get("stand_v", 0.0), pa.get("stand_n", 0.0)),
            "standing/n": pa.get("stand_n", 0.0),
            "standing/pose_err": _ratio(pa.get("pose_err", 0.0), pa.get("pose_n", 0.0)),
            "turn/large_rel": _ratio(pa.get("lt_err", 0.0), pa.get("lt_tgt", 0.0)), "turn/large_n": pa.get("lt_n", 0.0),
            "turn/small_rel": _ratio(pa.get("st_err", 0.0), pa.get("st_tgt", 0.0)), "turn/small_n": pa.get("st_n", 0.0),
            "turn/speed_rel": _ratio(pa.get("ft_err", 0.0), pa.get("ft_tgt", 0.0)), "turn/speed_n": pa.get("ft_n", 0.0),
            "gait/flight": _ratio(pa.get("flight_n", 0.0), pa.get("fast_n", 0.0)), "gait/fast_n": pa.get("fast_n", 0.0),
            "gait/diagonal": _ratio(pa.get("diag_n", 0.0), pa.get("two_n", 0.0)), "gait/two_n": pa.get("two_n", 0.0),
            "bb_missing_frac": _ratio(pa.get("bb_missing", 0.0), pa.get("steps", 0.0)),
        })
        ok, gate = deploy_gate(pa)
        m["deploy/ok"] = float(ok)
        m["deploy/missing_checks"] = float(len(gate["missing"]))
        for k in ("low_frac", "in7_frac", "out_frac", "near_frac", "front_ok_frac", "hip_p99_deg", "knee_p01_m"):
            m[f"deploy/{k}"] = float(gate.get(k, nan))
        for ln, v in out["lane_v"].items():
            m[f"lane_v/{ln}"] = v
            m[f"lane_ratio/{ln}"] = _ratio(pa.get(f"lv_{ln}_v", 0.0), pa.get(f"lv_{ln}_t", 0.0))
        for k, v in (curr.get("exit_detail") or {}).items():
            m[f"exit/{k}"] = float(bool(v))
        noise = curr.get("noise_hist") or []
        if noise:
            m["noise/std_legs"], m["noise/std_wheels"] = float(noise[-1][1]), float(noise[-1][2])
        for dl in DIALS:
            m[f"windows/{dl}"] = float(len(curr.get("windows", {}).get(dl, [])))
        last = (curr.get("windows", {}).get("all") or [{}])[-1]
        for k in ("x_n", "y_n", "strikes", "eps", "nf_eps", "fast_n", "two_n", "lt_n", "stand_n", "slow_n"):
            m[f"last_window/{k}"] = float(last.get(k, 0.0))
    return d, m


# --------------------------------------------------------------------------- outside files
def run_dir() -> Path | None:
    p = os.environ.get("XT_RUN_DIR")
    return Path(p) if p else None


def read_ceiling(path: str | Path | None, it: int) -> float | None:
    """``"<value> [<iteration>]"``; None when missing, unreadable, non-positive, or measured on a checkpoint
    newer than ``it`` (an abandoned future after a resume from an older checkpoint)."""
    if not path:
        return None
    try:
        toks = Path(path).read_text().split()
        v = float(toks[0])
        if len(toks) > 1 and int(float(toks[1])) > it:
            return None
        return v if math.isfinite(v) and v > 0 else None
    except (OSError, ValueError, IndexError):
        return None


_GOAL_CACHE: dict[str, tuple[float, dict]] = {}


def _load_json(p: Path) -> dict | None:
    try:
        mt = p.stat().st_mtime
        hit = _GOAL_CACHE.get(str(p))
        if hit and hit[0] == mt:
            return hit[1]
        d = json.loads(p.read_text())
        if not isinstance(d, dict):
            return None
        _GOAL_CACHE[str(p)] = (mt, d)
        return d
    except (OSError, ValueError):
        return None


def read_goal(rd: Path | None, it_lo: int, it_hi: int) -> dict:
    """Newest value of every :data:`GOAL_KEYS` key from results of checkpoints in [it_lo, it_hi]:
    {key: (value, iteration)}. See the module docstring for the files and the staleness rules."""
    if rd is None:
        return {}
    gdir = rd / C.PATHS.checks_dir
    if not gdir.is_dir():
        return {}
    results = []
    for f in gdir.glob("*.json"):
        d = _load_json(f)
        if d is None:
            continue
        n = d.get("iteration", f.stem if f.stem.isdigit() else None)
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if not (it_lo <= n <= it_hi):
            continue
        mt = d.get("ckpt_mtime")
        ck = rd / f"model_{n}.pt"
        if mt is not None and ck.exists() and abs(ck.stat().st_mtime - float(mt)) > 2.0:
            continue   # the checkpoint was overwritten after a resume: this result is about other weights
        results.append((n, d))
    out: dict[str, tuple[Any, int]] = {}
    for n, d in sorted(results, key=lambda x: x[0]):
        flat = dict(d)
        if isinstance(d.get("checks"), dict):
            flat.update(d["checks"])
        for k, v in flat.items():
            if k in GOAL_KEYS and v is not None:
                out[k] = (v, n)
            elif k in _GOAL_ALIASES and v is not None:
                kk, fn = _GOAL_ALIASES[k]
                if kk not in flat:
                    try:
                        out[kk] = (fn(v), n)
                    except (TypeError, ValueError):
                        pass
    return out


def ceiling_path() -> str | None:
    p = os.environ.get("XT_CAP_CEILING_FILE")
    if p:
        return p
    rd = run_dir()
    return str(rd / C.PATHS.ceiling) if rd else None


def skip_stages() -> tuple[str, ...]:
    return tuple(s for s in os.environ.get("XT_S5_SKIP", "").replace(",", " ").split() if s in STAGES)


# =========================================================================== #
# Simulator adapter                                                           #
# =========================================================================== #
STATE_ATTR = "_xt_cm"          # transient buffers (NOT _xt_speed*: never saved)
NOISE_ATTR = "_xt_noise"       # published by the runner after every update


def _lane_ids(names) -> list[int]:
    return [C.LANE_ID[n] for n in names if n in C.LANE_ID]


def _state(env) -> dict:
    s = getattr(env, STATE_ATTR, None)
    curr = xt.curr(env)
    if s is None or s["num_envs"] != env.num_envs:
        B, dev = env.num_envs, env.device
        with torch.inference_mode(False):
            s = {
                "num_envs": B, "last_step": -1, "event_seen": False, "curr_id": None, "log": ({}, {}),
                "acc": torch.zeros(len(ACC_KEYS), dtype=torch.float64, device=dev),
                "ema_vy": torch.zeros(B, device=dev), "ema_wz": torch.zeros(B, device=dev),
                "exp_xy": torch.zeros(B, 2, device=dev),
                "lane": torch.full((B,), -2, dtype=torch.long, device=dev),
                "s_left": torch.zeros(B, 4, device=dev), "s_tgt": torch.zeros(B, 4, device=dev),
                "s_past": torch.zeros(B, 4, dtype=torch.bool, device=dev),
                "s_stall": torch.zeros(B, 4, device=dev), "s_vsum": torch.zeros(B, 4, device=dev),
                "s_dur": torch.zeros(B, 4, device=dev),
                "track_excl": torch.tensor(_lane_ids(TRACK_EXCLUDED_LANES), dtype=torch.long, device=dev),
                "gait_excl": torch.tensor(_lane_ids(GAIT_EXCLUDED_LANES), dtype=torch.long, device=dev),
                "warned": set(),
            }
        setattr(env, STATE_ATTR, s)
    if s["curr_id"] != id(curr):     # first use, or the runner restored curr from a checkpoint
        s["curr_id"] = id(curr)
        acc = curr.get("acc") or {}
        with torch.inference_mode(False):
            s["acc"].zero_()
            for k, v in acc.items():
                if k in ACC_INDEX:
                    s["acc"][ACC_INDEX[k]] = float(v)
        s["log"] = ({}, {})
        curr.pop("stop", None)        # stop requests are one-shot; a resumed run starts clean
        if curr.get("s5_revert"):
            curr.setdefault("s5_revert_log", []).append(curr.pop("s5_revert"))
        curr.setdefault("last_decision_step", int(env.common_step_counter))
        enforce(curr)
    return s


class _BB:
    """Blackboard view: this step's value, else the previous step's (xt_state.get)."""

    def __init__(self, env):
        self.env = env

    def get(self, key, default=None):
        return xt.get(self.env, key, default)


def _warn_once(s: dict, key: str, msg: str) -> None:
    if key not in s["warned"]:
        s["warned"].add(key)
        print(f"[curriculum] {msg}", flush=True)


def flush(env) -> None:
    """Copy the window being collected into ``curr["acc"]`` (the runner calls this before every save)."""
    s = getattr(env, STATE_ATTR, None)
    if s is None:
        return
    curr = xt.curr(env)
    curr["acc"] = {k: float(v) for k, v in zip(ACC_KEYS, s["acc"].tolist())}


def expected_travel(env) -> torch.Tensor | None:
    """[B,2] world-frame displacement the shaped commands asked for this episode (CP 8.1), or None."""
    s = getattr(env, STATE_ATTR, None)
    return None if s is None else s["exp_xy"]


def _command_view(env, bb: dict, s: dict):
    """lane, target, cmd, settled, standing from the blackboard; falls back to the command term."""
    B, dev = env.num_envs, env.device
    lane, target, cmd = bb.get("lane"), bb.get("target"), bb.get("cmd_clean")
    settled, standing = bb.get("settled"), bb.get("standing")
    missing = lane is None or target is None or cmd is None or settled is None
    if cmd is None:
        try:
            cmd = env.command_manager.get_command("twist")[:, :3]
        except Exception:  # noqa: BLE001
            cmd = torch.zeros(B, 3, device=dev)
        _warn_once(s, "cmd", "blackboard has no cmd_clean: reading the 'twist' command term")
    if target is None:
        target = cmd
    if standing is None:
        standing = cmd.abs().amax(-1) < 1e-3
    if lane is None:
        lane = torch.where(standing, torch.full((B,), -1, device=dev, dtype=torch.long),
                           torch.full((B,), C.LANE_ID["uniform"], device=dev, dtype=torch.long))
        _warn_once(s, "lane", "blackboard has no lane: every moving robot counts as the uniform lane")
    if settled is None:
        need = (target[:, 0].abs() / C.SETTLE_ACC + C.SETTLE_EXTRA_S) / env.step_dt
        settled = env.episode_length_buf.float() > need
        _warn_once(s, "settled", "blackboard has no settled flag: settle time measured from the episode start")
    return lane.long(), target.float(), cmd.float(), settled.bool(), standing.bool(), missing


def _air_set(env, bb: dict) -> torch.Tensor | None:
    a = bb.get("air_set")
    if a is not None:
        return a.long()
    try:
        air = env.scene["wheels_ground_contact"].data.current_air_time > 0.0
        return (air.long() * torch.tensor([1, 2, 4, 8], device=env.device)).sum(-1)
    except Exception:  # noqa: BLE001
        return None


def _tiles(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(flat, obstacle, fall-tile) masks. Without a terrain generator everything is flat."""
    B, dev = env.num_envs, env.device
    names = xt.tile_names(env)
    if not names:
        one = torch.ones(B, dtype=torch.bool, device=dev)
        return one, ~one, one
    return xt.tile_mask(env, C.TRACKING_TILES), xt.tile_mask(env, C.OBSTACLE_TILES), xt.tile_mask(env, C.FALL_TILES)


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _deploy_snapshot(env, s: dict, moving: torch.Tensor, sideways: torch.Tensor, vals: dict) -> None:
    """CP 10 deployability checks on one snapshot of the moving robots (true state)."""
    if not bool(moving.any()):
        return
    try:
        from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs

        st = cgs.cg_state(env)
    except Exception as e:  # noqa: BLE001
        _warn_once(s, "cg_state", f"deployability gate: cg_state unavailable ({e})")
        st = {}
    bb = _BB(env)
    one = torch.ones((), dtype=torch.float64, device=env.device)
    mv = moving
    h = st.get("h")
    h0 = bb.get("h0", st.get("h0"))
    if h0 is None and st.get("h_min") is not None:
        h0 = 2.0 * st["h_min"]
    proj, sup = st.get("cg_proj"), st.get("support")
    if h is not None and h0 is not None and proj is not None and sup is not None:
        vals["dep_cg_n"] = one
        vals["dep_low"] = (h[mv] < h0[mv] - C.DEPLOY_CG_LOW_M).double().mean()
        vals["dep_in7"] = (proj[mv].norm(dim=-1) <= DEPLOY_CIRCLE_M).double().mean()
        vals["dep_out"] = (sup[mv] < 0.0).double().mean()
    else:
        _warn_once(s, "dep_cg", "deployability gate: cg_state has no h/h0/cg_proj/support")
    gap = st.get("self_gap")
    if gap is not None:
        vals["dep_gap_n"] = one
        vals["dep_near"] = (gap[mv].reshape(int(mv.sum()), -1).min(-1).values < C.DEPLOY_SELF_GAP_M).double().mean()
    cb = st.get("c_b")
    if cb is not None:
        fx = cb[mv][:, :2, 0]
        vals["dep_front_n"] = one
        vals["dep_front"] = (fx >= C.FRONT_HIP_X - C.DEPLOY_FRONT_WHEEL_BEHIND_HIP_M).all(-1).double().mean()
    robot = env.scene["robot"]
    hip = (robot.data.joint_pos - robot.data.default_joint_pos)[:, [0, 4, 8, 12]].abs()
    sel = mv & ~sideways
    if bool(sel.any()):
        vals["dep_hip_n"] = one
        vals["dep_hip_p99"] = torch.quantile(hip[sel].flatten().double(), 0.99)
    kh = bb.get("knee_h", st.get("knee_h"))
    if kh is None:
        try:
            sens = env.scene["knee_terrain"]
            kh = torch.where((sens.data.distances < 0).view_as(sens.data.heights),
                             torch.ones_like(sens.data.heights), sens.data.heights).min(-1).values
        except Exception:  # noqa: BLE001
            kh = None
    if kh is not None:
        vals["dep_knee_n"] = one
        vals["dep_knee_p01"] = torch.quantile(kh[mv][:, :2].flatten().double(), 0.01)


def collect_step(env) -> None:
    """Per-step statistics (CP 4.1, 5, 10, 12.1), accumulated on the GPU; decides every 350 steps."""
    s = _state(env)
    step = int(env.common_step_counter)
    if s["last_step"] == step:
        return
    s["last_step"] = step
    curr = xt.curr(env)
    it = step // C.STEPS_PER_ITER
    curr["iteration"] = it
    update_ramps(curr, it)
    dev, B, dt = env.device, env.num_envs, env.step_dt
    robot = env.scene["robot"]
    v, w = robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b
    bb = _BB(env)
    lane, target, cmd, settled, standing, missing = _command_view(env, bb, s)
    new_ep = env.episode_length_buf <= 0
    a = dt / C.EMA_S
    s["ema_vy"].copy_(torch.where(new_ep, v[:, 1], s["ema_vy"] + a * (v[:, 1] - s["ema_vy"])))
    s["ema_wz"].copy_(torch.where(new_ep, w[:, 2], s["ema_wz"] + a * (w[:, 2] - s["ema_wz"])))
    yaw = _yaw(robot.data.root_link_quat_w)
    c, sn = torch.cos(yaw), torch.sin(yaw)
    step_xy = torch.stack([c * cmd[:, 0] - sn * cmd[:, 1], sn * cmd[:, 0] + c * cmd[:, 1]], -1) * dt
    s["exp_xy"].copy_(torch.where(new_ep[:, None], torch.zeros_like(step_xy), s["exp_xy"] + step_xy))
    s["lane"].copy_(lane)
    flat, obst, _ = _tiles(env)
    live = ~new_ep
    moving = ~standing & live
    track = live & settled & flat & ~torch.isin(lane, s["track_excl"])
    fs = bb.get("full_stick")
    if fs is not None:
        track &= ~fs.bool()

    vals: dict[str, torch.Tensor] = {}
    f64 = lambda x: x.double().sum()  # noqa: E731
    vals["steps"] = torch.ones((), dtype=torch.float64, device=dev)
    vals["bb_missing"] = vals["steps"] * float(missing)
    cap_x, cap_y, cap_obs = float(curr["cap_x"]), float(curr["cap_y"]), float(curr["cap_obs"])
    # forward top band (error vs the TARGET)
    m = track & moving & (target[:, 0] > band_threshold(cap_x, C.BAND_FLOOR_X))
    vals["x_err"] = f64(((target[:, 0] - v[:, 0]).abs()) * m)
    vals["x_tgt"] = f64(target[:, 0] * m)
    vals["x_n"] = f64(m)
    tn = target[:, :2].norm(dim=-1)
    m = track & moving & (tn >= C.SLOW_BAND[0]) & (tn <= C.SLOW_BAND[1])
    vals["slow_err"] = f64((target[:, :2] - v[:, :2]).norm(dim=-1) * m)
    vals["slow_n"] = f64(m)
    m = track & standing & (cmd.abs().amax(-1) < 1e-3)
    vals["stand_v"] = f64(v[:, :2].norm(dim=-1) * m)
    vals["stand_n"] = f64(m)
    if bool(m.any()):
        legs = [j for j in range(16) if j % 4 in (1, 2)]
        pe = (robot.data.joint_pos[:, legs] - robot.data.default_joint_pos[:, legs]).abs().mean(-1)
        vals["pose_err"] = f64(pe * m)
        vals["pose_n"] = vals["stand_n"]
    # sideways top band (command, EMA 0.5 s)
    m = track & moving & (cmd[:, 1].abs() > band_threshold(cap_y, C.BAND_FLOOR_Y))
    vals["y_err"] = f64((cmd[:, 1] - s["ema_vy"]).abs() * m)
    vals["y_tgt"] = f64(cmd[:, 1].abs() * m)
    vals["y_n"] = f64(m)
    wz = cmd[:, 2].abs()
    ewz = (cmd[:, 2] - s["ema_wz"]).abs()
    for key, m in (("lt", track & moving & (wz >= C.LARGE_TURN_MIN)),
                   ("st", track & moving & (wz >= C.SMALL_TURN[0]) & (wz < C.SMALL_TURN[1])
                    & (cmd[:, 0].abs() <= C.SMALL_TURN_MAX_VX)),
                   ("ft", live & settled & flat & moving & (v[:, 0] > C.SPEED_TURN_MIN_VX) & (wz >= C.SPEED_TURN_MIN_WZ))):
        vals[f"{key}_err"] = f64(ewz * m)
        vals[f"{key}_tgt"] = f64(wz * m)
        vals[f"{key}_n"] = f64(m)
    # gait shares above 3 m/s
    air = _air_set(env, bb)
    if air is not None:
        n_air = sum(((air >> b) & 1) for b in range(4))
        m = live & flat & moving & (v[:, 0] > C.FLIGHT_SPEED) & ~torch.isin(lane, s["gait_excl"])
        vals["fast_n"] = f64(m)
        vals["flight_n"] = f64(m & (n_air >= 3))
        two = m & (n_air == 2)
        vals["two_n"] = f64(two)
        vals["diag_n"] = f64(two & ((air == 9) | (air == 6)))
    # per-lane achieved speed (collapse alarm)
    for ln in MON_LANES:
        if ln in C.LANE_ID:
            m = (lane == C.LANE_ID[ln])
        else:
            mm = bb.get(ln)
            if mm is None:
                continue
            m = mm.bool()
        m = m & live & settled & flat
        vals[f"lv_{ln}_v"] = f64(v[:, 0] * m)
        vals[f"lv_{ln}_t"] = f64(target[:, 0] * m)
        vals[f"lv_{ln}_n"] = f64(m)
    # obstacle strikes: open windows, score finished ones (CP 5)
    _strikes(env, s, bb, v, target, cmd, obst, live, cap_obs, vals)
    if step % DEPLOY_EVERY_STEPS == 0:
        _deploy_snapshot(env, s, moving, cmd[:, 1].abs() > 1e-3, vals)
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    s["acc"] += torch.stack([vals.get(k, zero).to(torch.float64) for k in ACC_KEYS])
    if step - int(curr.get("last_decision_step", step)) >= C.DECISION_STEPS:
        _decision(env, s, curr, step)


def _strikes(env, s, bb, v, target, cmd, obst, live, cap_obs, vals) -> None:
    dt = env.step_dt
    act = s["s_left"] > 0
    if bool(act.any()):
        past = bb.get("strike_past")
        if past is not None:
            s["s_past"] |= past.bool() & act
        vx = v[:, 0:1].expand(-1, 4)
        s["s_stall"] += ((vx < C.STALL_FRAC_OF_TARGET * s["s_tgt"]) & act).float() * dt
        s["s_vsum"] += vx * act.float() * dt
        s["s_dur"] += act.float() * dt
        s["s_left"] -= act.float() * dt
        done = act & (s["s_left"] <= 1e-6)
        if bool(done.any()):
            _score(s, done, False, vals)
    new = bb.get("strike_new")
    if new is None:
        _warn_once(s, "strike", "blackboard has no strike_new: c_obs has no evidence (it cannot move)")
        return
    sel = new.bool() & (s["s_left"] <= 0) & (obst & live & (cmd[:, 0] > C.STRIKE_CMD_FRAC * cap_obs))[:, None]
    if bool(sel.any()):
        s["s_left"][sel] = C.STRIKE_WINDOW_S
        s["s_tgt"][sel] = target[:, 0:1].expand(-1, 4)[sel]
        s["s_past"][sel] = False
        s["s_stall"][sel] = 0.0
        s["s_vsum"][sel] = 0.0
        s["s_dur"][sel] = 0.0


def _score(s: dict, done: torch.Tensor, fell, vals: dict) -> None:
    """Score finished strike windows: fall / stall (< 0.5 x target for >= 1 s) / success (past the edge)."""
    f = torch.zeros_like(done) if fell is False else (fell & done)
    stall = done & ~f & (s["s_stall"] >= C.STALL_MIN_S)
    succ = done & ~f & ~stall & s["s_past"]
    kept = (s["s_vsum"] / s["s_dur"].clamp(min=1e-6)) / s["s_tgt"].clamp(min=1e-3)
    add = lambda k, x: vals.__setitem__(k, vals.get(k, 0.0) + x)  # noqa: E731
    add("strikes", done.double().sum())
    add("s_fall", f.double().sum())
    add("s_stall", stall.double().sum())
    add("s_succ", succ.double().sum())
    add("s_kept", (kept * done).double().sum())
    s["s_left"][done] = 0.0


def collect_episode_end(env, ids: torch.Tensor) -> None:
    """Episodes ending now (before the reset): falls per tile group and lane (CP 4.1, 8.1, 10), and any
    open strike window of those robots (a termination is a strike fall)."""
    s = _state(env)
    term = env.termination_manager.terminated[ids]
    lane = s["lane"][ids]
    flat, _, falltile = _tiles(env)
    flat, falltile = flat[ids], falltile[ids]
    gated = ~torch.isin(lane, s["track_excl"])
    vals: dict[str, torch.Tensor] = {}
    f64 = lambda x: x.double().sum()  # noqa: E731
    vals["eps"] = f64(gated & falltile)
    vals["falls"] = f64(gated & falltile & term)
    st = lane == -1
    vals["stand_eps"], vals["stand_falls"] = f64(st), f64(st & term)
    sp = lane == C.LANE_ID["stop"]
    vals["stop_eps"], vals["stop_falls"] = f64(sp), f64(sp & term)
    vals["nf_eps"], vals["nf_falls"] = f64(~flat), f64(~flat & term)
    vals["all_eps"], vals["all_falls"] = f64(torch.ones_like(term)), f64(term)
    done = torch.zeros_like(s["s_left"], dtype=torch.bool)
    done[ids] = s["s_left"][ids] > 0
    if bool(done.any()):
        fell = torch.zeros_like(done)
        fell[ids] = term[:, None].expand(-1, 4)
        _score(s, done, fell, vals)
    zero = torch.zeros((), dtype=torch.float64, device=env.device)
    s["acc"] += torch.stack([torch.as_tensor(vals.get(k, zero), dtype=torch.float64, device=env.device)
                             for k in ACC_KEYS])


def _terrain_nf_mean(env) -> float:
    t = env.scene.terrain
    if t is None or getattr(t, "terrain_levels", None) is None:
        return float("nan")
    flat, _, _ = _tiles(env)
    lv = t.terrain_levels.float()
    return float(lv[~flat].mean()) if bool((~flat).any()) else float("nan")


def build_context(env, curr: dict, it: int) -> dict:
    rd = run_dir()
    lo = int(curr.get("stage_iter0", 0))
    ctx = {"iteration": it, "ceiling": read_ceiling(ceiling_path(), it), "goal": read_goal(rd, lo, it),
           "noise": getattr(env, NOISE_ATTR, None), "skip_stages": skip_stages()}
    band = curr.get("p2_band_ok")
    if isinstance(band, dict):
        cx = float(curr["cap_x"])
        for lo_v, hi_v in C.P2_SPEED_BANDS:
            if lo_v <= cx < hi_v or (hi_v == C.P2_SPEED_BANDS[-1][1] and cx >= lo_v):
                v = band.get(f"{lo_v:g}-{hi_v:g}")
                ctx["p2_band_ok"] = None if v is None else bool(v)
                break
    return ctx


def _decision(env, s: dict, curr: dict, step: int) -> None:
    it = step // C.STEPS_PER_ITER
    win = {k: float(x) for k, x in zip(ACC_KEYS, s["acc"].tolist())}
    s["acc"].zero_()
    curr["acc"] = {}
    win["iteration"] = float(it)
    win["terrain_nf_mean"] = _terrain_nf_mean(env)
    curr["last_decision_step"] = step
    out = decide(curr, win, build_context(env, curr, it))
    print(decision_line(curr, out), flush=True)
    s["log"] = log_values(curr, out)
    stop = curr.get("stop")
    if stop:
        _write_stop_files(curr)
        raise CurriculumStop(int(stop["code"]), str(stop["reason"]))


def _write_stop_files(curr: dict) -> None:
    rd = run_dir()
    if rd is None:
        return
    try:
        rd.mkdir(parents=True, exist_ok=True)
        if curr.get("s5_revert"):
            (rd / "_s5_revert.json").write_text(json.dumps(curr["s5_revert"], indent=1))
        (rd / "_curriculum_stop.json").write_text(json.dumps(
            {"stop": curr.get("stop"), "iteration": curr.get("iteration"), "stage": curr.get("stage")}, indent=1))
    except OSError as e:
        print(f"[curriculum] stop files not written: {e}", flush=True)


# --------------------------------------------------------------------------- terms
def step_event(env, env_ids=None) -> None:
    """EventTermCfg(mode="step"): runs every control step after the command manager wrote the blackboard."""
    del env_ids
    s = _state(env)
    s["event_seen"] = True
    try:
        from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import cg_band_step

        cg_band_step(env)
    except (ImportError, KeyError, AttributeError) as e:
        _warn_once(s, "band_step", f"CG band evidence not collected this step ({e})")
    collect_step(env)


def machine_term(env, env_ids) -> dict:
    """Curriculum term (called at resets): scores finished episodes; returns the dials for TensorBoard."""
    s = _state(env)
    if isinstance(env_ids, slice) or env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        collect_episode_end(env, env_ids)
        if not s["event_seen"]:
            _warn_once(s, "event", "step event not wired (build_event_terms): statistics only at reset steps")
            collect_step(env)
    if not s["log"][0]:
        s["log"] = log_values(xt.curr(env), None)
    return dict(s["log"][0])


def monitor_term(env, env_ids) -> dict:
    """Curriculum term: the pooled statistics, bars, deployability gate, noise and lane monitors of the
    last decision (Curriculum/xt_mon/...)."""
    del env_ids
    s = getattr(env, STATE_ATTR, None)
    return dict(s["log"][1]) if s is not None else {}


def build_curriculum_terms() -> dict:
    """Curriculum terms for env_cfg (order matters: the machine scores episodes before terrain moves)."""
    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import BandCalibCfg, cg_band_calibration
    from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import terrain_levels_rowcap

    return {
        "xt": CurriculumTermCfg(func=machine_term, params={}),
        "terrain_levels": CurriculumTermCfg(func=terrain_levels_rowcap, params={}),
        "cg_band": CurriculumTermCfg(func=cg_band_calibration, params={"cfg": BandCalibCfg()}),
        "xt_mon": CurriculumTermCfg(func=monitor_term, params={}),
    }


def build_event_terms() -> dict:
    """Event terms for env_cfg: the per-step statistics collector (mode "step")."""
    from mjlab.managers.event_manager import EventTermCfg

    return {"xt_curriculum_step": EventTermCfg(func=step_event, mode="step")}
