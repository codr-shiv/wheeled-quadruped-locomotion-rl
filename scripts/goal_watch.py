"""MuJoCo goal watcher: the checks outside training that pick the model and feed the curriculum.

CURRICULUM_PLAN 12.1 (checks), 12.2 (best folders, stop rule), 4.3 (MuJoCo ceiling), 10 (stage exits);
IMPLEMENTATION_GUIDE WP10. Port of ``cg_goal_probe.py`` (v2), extended. CPU only.

For every new checkpoint ``model_<N>.pt`` with N a multiple of ``--every``:

1. **Export** with ``scripts/export_final.py`` into ``_goal/<N>/export`` (the run's own limits: the
   deploy wrapper inside ``final.pt`` clamps at the reached c_x) and ``_goal/<N>/export_wide``
   (``--vx-max 10``, for the slow-ramp top speed only). A failed export is logged and recorded; the
   check is skipped (or, for the wide export, the ramp uses the normal export and a ramp that reaches
   its clamp is not used for the ceiling: the measurement is censored).
2. **Goal scenarios**, run twice: clean, and with 2x the CP 6.1 sensor noise plus 2x gyro bias
   (environment side only; noise is added to the raw sensor values before clip and scale):

   ramp_0kg / ramp_10kg     slow ramp, command rising at 0.5 m/s^2, best 1 s average before any fall
   fullstick_0kg            full stick from rest through the exported wrapper (clamped at c_x)
   spot_05 / spot_2         spot turns 0.5 and 2 rad/s;  sideways_05: 0.5 m/s sideways
   turn_2ms_1rad, turn_5ms_05rad   turns at speed; the second also gives the bank angle (D12)
   kerbs_2ms_0kg / _10kg    10 cm kerbs every 2.5 m at 2 m/s;  kerbs_cobs: at the current c_obs
   course_capx              obstacle course (step-downs, kerbs, blocks, fast obstacles at row-cap
                            heights) at full stick = c_x; measures the obstacle gap
   push_moving / push_stand 250 N x 0.1 s lateral pushes (both sides), 10 kg
   raw_step_4 / raw_side_1 / raw_spot_2   WITHOUT the wrapper (diagnostic, never in falls or ceiling)
   spot_mu10 / spot_mu16    1 rad/s spot turns with ground friction 1.0 / 1.6 (D4): hips, torque, clearance
3. **Ceiling** (CP 4.3, D5): best clean ``ramp_0kg`` top speed of the last 3 checks, never below the
   ``best_speed`` folder's, + 0.3 m/s -> ``<run>/cap_ceiling.txt`` as ``"<m/s> <newest source iteration>"``.
   No valid test yet -> no file.
4. **Periodic suites** (``--suites auto``): drift battery every 400 it; leaderboard battery and
   self-collision sweep (2.5-3.5 m/s) every 400 it from S3; speed sweep every 400 it from S4;
   time-step check (0.5 ms and 10 ms) and deployability audit at every stage change and every 1,000 it
   (audit from S4); stress test (4 seeds) every 1,000 it from S4. Unknown stage = all of them.
5. **Best folders** (``best_models.py``) and the stop rule; ``results.json`` and ``latest.json``.

Files: ``<run>/_goal/<N>/results.json`` (full), ``<run>/_goal/<N>.json`` (the same without the
per-scenario bulk: the stage machine globs ``_goal/*.json``), ``<run>/_goal/latest.json`` (the newest
check by iteration), ``<run>/_goal/<N>/{clean,noisy,...}/*.csv.gz`` (one gzipped
trace per rollout; no plots, no PDFs), ``<run>/cap_ceiling.txt``.

latest.json / results.json schema (``schema: "goal_watch/v1"``)::

    iteration, checkpoint, ckpt_mtime, run, time, stage, cap_x, cap_obs, cap_obs_source ("checkpoint"|"default")
    export:   {ok, wide_ok, error, final, wide, cap_x_source}
    checks:   the keys curriculum_machine.GOAL_KEYS reads, measured on THIS checkpoint (null = not run here):
              kerb_2ms_pass, full_stick_pass, speed_sweep_no_give_up, drift_battery_pass,
              speed_sweep_confirmed, clean_top_speed
    summary:  # clean run unless the key ends in _noisy; every key below is always present (null = not run)
      top_speed_0kg, top_speed_10kg, top_speed_0kg_noisy, top_speed_10kg_noisy   (slow ramp, m/s)
      ramp_censored                       bool: the ramp hit its export clamp (not used for the ceiling)
      fullstick_no_fall, fullstick_speed, fullstick_no_fall_noisy
      kerb_2ms_pass, kerb_2ms_pass_noisy, kerb_cobs_pass, kerb_cobs_speed_cmd, kerb_cobs_speed_kept
      course_no_fall, course_speed_kept, course_stall_s, obstacle_gap (c_x - c_obs)
      push_pass, push_pass_noisy
      spot_turn_ratio_05, spot_turn_ratio_2, sideways_ratio, turn_2ms_ratio, turn_5ms_ratio,
      spot_turn_rel_err_2, turn_5ms_vx
      bank_deg, bank_target_deg, banks (bool: leans into the 5 m/s turn, D12)
      mu10_hip_max_deg, mu16_hip_max_deg, mu10_torque_share_p95, mu16_torque_share_p95,
      mu10_knee_min_m, mu16_knee_min_m, mu10_min_clearance_m, mu16_min_clearance_m,
      mu10_yaw_ratio, mu16_yaw_ratio
      raw_step4_speed, raw_step4_fell, raw_side_ratio, raw_side_fell, raw_spot_ratio, raw_spot_fell
      falls: {scenario: bool}, falls_noisy: {scenario: bool}, falls_count, falls_count_noisy
      strict_no_fall, no_kerbs_no_fall (clean; ramps and raw probes excluded)
      self_contact_any, self_contact_any_noisy, self_contact_strict, self_contact_no_kerbs,
      self_contact_scenarios: [names], min_self_clearance_m
      drift_pass (latest drift battery at or before this iteration), drift_iteration,
      drift_pass_this_checkpoint
      speed_sweep_gives_up, speed_sweep_confirmed_cap, speed_sweep_iteration
      battery_no_fall, battery_no_self_contact, battery_iteration
      selfcol_pass, selfcol_min_clearance_m, selfcol_iteration
      timestep_no_fall, timestep_iteration, audit_pass, audit_iteration, stress_falls, stress_iteration
      scenario_errors: [names]
    ceiling:  {value, source_iterations, best_speed_floor} | null
    best:     {improved: [...], scores: {...}, stop_rule: {flag, checks_without_improvement, n}, root}
    variants: {clean: {scenario: metrics}, noisy: {...}}      (results.json only)
    periodic: {drift|battery|selfcol|timestep|sweep|audit|stress: {...}}   (this iteration's, results.json)

    python scripts/goal_watch.py watch <run_dir> [--every 200] [--workers 12] [--once]
    python scripts/goal_watch.py check <run_dir>/model_N.pt [--suites goal,drift,...] [--dt-check]
    python scripts/goal_watch.py check-final <final.pt> --out DIR [--wide final.pt] [--cap-obs 2.5] [--stage S4]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _check_sim as cs  # noqa: E402
import best_models  # noqa: E402

CFG = cs.CFG
REPO = cs.REPO
PY = os.environ.get("XT_CHECK_PYTHON", sys.executable)
SCHEMA = "goal_watch/v1"

RAMP_ACC = CFG.CEILING_RAMP_ACC            # CP 4.3: 0.5 m/s^2
CEILING_MARGIN = CFG.CEILING_MARGIN        # D5: +0.3 m/s
CEILING_LAST = 3                           # task brief / v2: best of the last 3 checks
VX_WIDE = CFG.CAP_X_ABS_MAX                # 10 m/s: the slow-ramp export's clamp
FULL_STICK = CFG.CAP_X_ABS_MAX             # full stick = the largest command; the wrapper clamps it
KERB_CHECK_H = 0.10                        # CP 6.4 / PS: 10 cm kerb
KERB_SPACING = CFG.KERB_SPACING            # CP 8.2: a kerb every 2.5 m
KERB_START_X = 3.0
COBS_DEFAULT = CFG.CAP_OBS_START           # 2.5 m/s when the checkpoint carries no c_obs
P10 = (10.0, 0.0, 0.0, 0.14)               # PS: 10 kg, COM +14 cm
NOISY = {"noise": 2.0, "gyro_bias": 2.0}   # CP 12.1: sensor noise and gyro bias at 2x
DT_CHECK = (0.0005, 0.010)                 # CP 12.1 physics time-step check
SELFCOL_SPEEDS = (2.5, 2.75, 3.0, 3.25, 3.5)   # CP 12.1: commands 2.5-3.5 m/s
EVERY_DRIFT, EVERY_400, EVERY_1000 = 400, 400, 1000
KERB_SCENARIOS = ("kerbs_2ms_0kg", "kerbs_2ms_10kg", "kerbs_cobs", "course_capx")
STAGE_ORDER = {s: i for i, s in enumerate(CFG.STAGES)}


# --------------------------------------------------------------------------- scenario lists
def goal_scenarios(cap_x: float, cap_obs: float, noise: float = 0.0, gyro_bias: float = 0.0,
                   wide: str = "wide", timestep=None) -> list[cs.Scenario]:
    S = cs.Scenario
    kw = dict(noise=noise, gyro_bias=gyro_bias, timestep=timestep)
    rx = cs.row_height
    cap_x = max(float(cap_x), 0.5)
    cap_obs = max(float(cap_obs), 0.5)
    ramp_dur = VX_WIDE / RAMP_ACC + 1.0
    kerb_2_dur = 2.0 / CFG.DEPLOY_ACC + (KERB_START_X + 8 * KERB_SPACING) / 2.0 + 1.0
    kerb_c_dur = cap_obs / CFG.DEPLOY_ACC + (KERB_START_X + 10 * KERB_SPACING) / cap_obs + 1.5
    course_tok = (f"course:{rx(CFG.KERB_RANGE):.4f}:{rx(CFG.BLOCKS_RANGE):.4f}:{rx(CFG.STEP_DOWN_RANGE):.4f}"
                  f":{rx(CFG.FAST_OBSTACLE_RANGE):.4f}:0")
    import _scene_builder as sb
    course_dur = cap_x / CFG.DEPLOY_ACC + (sb.OBSTACLE_COURSE_END_X + 2.0) / cap_x + 2.0
    kerbs = f"kerbs:{KERB_CHECK_H}:{KERB_SPACING}"
    lat = [0.0, 1.0, 0.0]
    return [
        S("ramp_0kg", ramp_dur, {"kind": "ramp", "acc": RAMP_ACC, "vmax": VX_WIDE, "t0": 0.5},
          policy=wide, tags=("ramp",), **kw),
        S("ramp_10kg", ramp_dur, {"kind": "ramp", "acc": RAMP_ACC, "vmax": VX_WIDE, "t0": 0.5},
          payload=P10, policy=wide, tags=("ramp",), **kw),
        S("fullstick_0kg", 12.0, {"kind": "const", "v": [FULL_STICK, 0.0, 0.0]}, **kw),
        S("spot_05", 8.0, {"kind": "const", "v": [0.0, 0.0, 0.5]}, **kw),
        S("spot_2", 8.0, {"kind": "const", "v": [0.0, 0.0, 2.0]}, **kw),
        S("sideways_05", 8.0, {"kind": "const", "v": [0.0, 0.5, 0.0]}, **kw),
        S("turn_2ms_1rad", 10.0, {"kind": "const", "v": [2.0, 0.0, 1.0]}, **kw),
        S("turn_5ms_05rad", 12.0, {"kind": "const", "v": [5.0, 0.0, 0.5]}, **kw),
        S("kerbs_2ms_0kg", kerb_2_dur, {"kind": "const", "v": [2.0, 0.0, 0.0]}, scene=kerbs, tags=("kerb",), **kw),
        S("kerbs_2ms_10kg", kerb_2_dur, {"kind": "const", "v": [2.0, 0.0, 0.0]}, scene=kerbs, payload=P10,
          tags=("kerb",), **kw),
        S("kerbs_cobs", kerb_c_dur, {"kind": "const", "v": [cap_obs, 0.0, 0.0]}, scene=kerbs, tags=("kerb",), **kw),
        S("course_capx", course_dur, {"kind": "const", "v": [FULL_STICK, 0.0, 0.0]}, scene=course_tok,
          tags=("kerb",), **kw),
        S("push_moving", 10.0, {"kind": "const", "v": [3.0, 0.0, 0.0]}, payload=P10,
          pushes=((4.0, cs.PUSH_N, lat, cs.PUSH_S), (7.0, cs.PUSH_N, [0.0, -1.0, 0.0], cs.PUSH_S)), **kw),
        S("push_stand", 9.0, {"kind": "const", "v": [0.0, 0.0, 0.0]}, payload=P10,
          pushes=((3.0, cs.PUSH_N, lat, cs.PUSH_S), (6.0, cs.PUSH_N, [0.0, -1.0, 0.0], cs.PUSH_S)), **kw),
        S("raw_step_4", 8.0, {"kind": "const", "v": [4.0, 0.0, 0.0]}, policy="main:raw", tags=("raw",), **kw),
        S("raw_side_1", 8.0, {"kind": "const", "v": [0.0, 1.0, 0.0]}, policy="main:raw", tags=("raw",), **kw),
        S("raw_spot_2", 8.0, {"kind": "const", "v": [0.0, 0.0, 2.0]}, policy="main:raw", tags=("raw",), **kw),
        S("spot_mu10", 8.0, {"kind": "const", "v": [0.0, 0.0, 1.0]}, scene="flat@mu1.0", tags=("mu",), **kw),
        S("spot_mu16", 8.0, {"kind": "const", "v": [0.0, 0.0, 1.0]}, scene="flat@mu1.6", tags=("mu",), **kw),
    ]


def _variant(scs: list[cs.Scenario], prefix: str) -> list[cs.Scenario]:
    for s in scs:
        s.name = f"{prefix}/{s.name}"
    return scs


def battery_scenarios(cap_x: float) -> list[cs.Scenario]:
    """Leaderboard-style battery (CP 12.1): every training terrain at the row cap (CP 8.1, row 10), at
    2 m/s (0 kg) and at full stick (= c_x through the wrapper, 10 kg)."""
    rx = cs.row_height
    row_frac = CFG.ROW_CAP_ABS_MAX / (CFG.TERRAIN_ROWS - 1)
    terr = {
        "flat": "flat",
        "rough": f"uneven:{rx(CFG.ROUGH_RANGE):.4f}:3",
        "slopes": f"slope:{CFG.SLOPE_DEG * row_frac:.2f}",
        "blocks": f"blocks:{rx(CFG.BLOCKS_RANGE):.4f}:7",
        "kerbs": f"kerbs:{rx(CFG.KERB_RANGE):.4f}:{CFG.KERB_SPACING}",
        "step_downs": f"stepdowns:{rx(CFG.STEP_DOWN_RANGE):.4f}",
        "fast_obstacles": f"fastobs:{rx(CFG.FAST_OBSTACLE_RANGE):.4f}:11",
    }
    out = []
    for name, tok in terr.items():
        out.append(cs.Scenario(f"bat_{name}_2ms", 14.0, {"kind": "const", "v": [2.0, 0.0, 0.0]}, scene=tok,
                               tags=("battery",)))
        out.append(cs.Scenario(f"bat_{name}_capx_10kg", max(10.0, cap_x / CFG.DEPLOY_ACC + 8.0),
                               {"kind": "const", "v": [FULL_STICK, 0.0, 0.0]}, scene=tok, payload=P10,
                               tags=("battery",)))
    return out


def selfcol_scenarios() -> list[cs.Scenario]:
    """Self-collision sweep (CP 12.1): 2.5-3.5 m/s, 0 and 10 kg, through the wide export so the cap
    does not clamp the command (run 14 touched its base at exactly 3.0 m/s)."""
    out = []
    for v in SELFCOL_SPEEDS:
        for tag, pl in (("0kg", (0.0, 0.0, 0.0, 0.10)), ("10kg", P10)):
            out.append(cs.Scenario(f"selfcol_{v:.2f}_{tag}", v / CFG.DEPLOY_ACC + 6.0,
                                   {"kind": "const", "v": [v, 0.0, 0.0]}, payload=pl, policy="wide",
                                   tags=("selfcol",)))
    return out


def timestep_scenarios(cap_x: float, cap_obs: float) -> list[cs.Scenario]:
    """The goal watcher's main runs at 0.5 ms and 10 ms physics steps (CP 12.1), plus a 4 m/s straight
    run for drift (drift once grew from 1 m to 12 m between steps)."""
    keep = ("ramp_0kg", "fullstick_0kg", "spot_2", "turn_5ms_05rad", "push_moving", "kerbs_2ms_0kg")
    out = []
    for dt in DT_CHECK:
        tag = f"dt_{dt * 1000:g}ms"
        for s in goal_scenarios(cap_x, cap_obs, timestep=dt):
            if s.name in keep:
                s.name = f"{tag}/{s.name}"
                out.append(s)
        out.append(cs.Scenario(f"{tag}/straight_4ms", 4.0 / CFG.DEPLOY_ACC + 50.0 / 4.0 + 2.0,
                               {"kind": "const", "v": [4.0, 0.0, 0.0]}, timestep=dt, extra={"drift_m": 50.0}))
    return out


# --------------------------------------------------------------------------- summary
def _r(res: dict, name: str) -> dict:
    r = res.get(name)
    return r if isinstance(r, dict) and "error" not in r else {}


def _fell(res: dict, name: str) -> bool:
    r = res.get(name)
    return True if not isinstance(r, dict) or "error" in r else bool(r.get("fell"))


def summarize_goal(clean: dict, noisy: dict, cap_x: float, cap_obs: float, wide_clamp: float | None) -> dict:
    names = list(clean.keys())
    gate = [n for n in names if not n.startswith(("ramp_", "raw_"))]
    no_kerbs = [n for n in gate if n not in KERB_SCENARIOS]
    g = lambda res, n, k: _r(res, n).get(k)  # noqa: E731
    s: dict = {}
    s["top_speed_0kg"] = g(clean, "ramp_0kg", "speed_best_1s")
    s["top_speed_10kg"] = g(clean, "ramp_10kg", "speed_best_1s")
    s["top_speed_0kg_noisy"] = g(noisy, "ramp_0kg", "speed_best_1s")
    s["top_speed_10kg_noisy"] = g(noisy, "ramp_10kg", "speed_best_1s")
    t0 = s["top_speed_0kg"]
    s["ramp_censored"] = bool(wide_clamp is not None and t0 is not None and t0 >= wide_clamp - 0.1)
    s["fullstick_no_fall"] = not _fell(clean, "fullstick_0kg")
    s["fullstick_no_fall_noisy"] = not _fell(noisy, "fullstick_0kg") if noisy else None
    s["fullstick_speed"] = g(clean, "fullstick_0kg", "speed_last3")
    s["kerb_2ms_pass"] = not (_fell(clean, "kerbs_2ms_0kg") or _fell(clean, "kerbs_2ms_10kg"))
    s["kerb_2ms_pass_noisy"] = (not (_fell(noisy, "kerbs_2ms_0kg") or _fell(noisy, "kerbs_2ms_10kg"))) if noisy else None
    s["kerb_cobs_pass"] = not _fell(clean, "kerbs_cobs")
    s["kerb_cobs_speed_cmd"] = cap_obs
    kc = _r(clean, "kerbs_cobs")
    s["kerb_cobs_speed_kept"] = round(kc["mean_speed"] / cap_obs, 3) if kc.get("mean_speed") is not None else None
    co = _r(clean, "course_capx")
    s["course_no_fall"] = not _fell(clean, "course_capx")
    s["course_speed_kept"] = round(co["speed_last3"] / cap_x, 3) if co.get("speed_last3") is not None else None
    s["course_stall_s"] = co.get("stall_s")
    s["obstacle_gap"] = round(cap_x - cap_obs, 3)
    s["push_pass"] = not (_fell(clean, "push_moving") or _fell(clean, "push_stand"))
    s["push_pass_noisy"] = (not (_fell(noisy, "push_moving") or _fell(noisy, "push_stand"))) if noisy else None
    s["spot_turn_ratio_05"] = g(clean, "spot_05", "yaw_ratio")
    s["spot_turn_ratio_2"] = g(clean, "spot_2", "yaw_ratio")
    s["spot_turn_rel_err_2"] = (round(abs(1.0 - s["spot_turn_ratio_2"]), 3)
                                if s["spot_turn_ratio_2"] is not None else None)
    s["sideways_ratio"] = g(clean, "sideways_05", "vy_ratio")
    s["turn_2ms_ratio"] = g(clean, "turn_2ms_1rad", "yaw_ratio")
    s["turn_5ms_ratio"] = g(clean, "turn_5ms_05rad", "yaw_ratio")
    s["turn_5ms_vx"] = g(clean, "turn_5ms_05rad", "speed_last3")
    s["bank_deg"] = g(clean, "turn_5ms_05rad", "bank_deg")
    s["bank_target_deg"] = g(clean, "turn_5ms_05rad", "bank_target_deg")
    s["banks"] = (s["bank_deg"] > 0.0) if s["bank_deg"] is not None else None
    for tag, n in (("mu10", "spot_mu10"), ("mu16", "spot_mu16")):
        s[f"{tag}_hip_max_deg"] = g(clean, n, "hip_abs_max_deg")
        s[f"{tag}_torque_share_p95"] = g(clean, n, "leg_torque_share_p95")
        s[f"{tag}_knee_min_m"] = g(clean, n, "knee_min_m")
        s[f"{tag}_min_clearance_m"] = g(clean, n, "min_self_clearance_m")
        s[f"{tag}_yaw_ratio"] = g(clean, n, "yaw_ratio")
    s["raw_step4_speed"] = g(clean, "raw_step_4", "speed_last3")
    s["raw_step4_fell"] = _fell(clean, "raw_step_4")
    s["raw_side_ratio"] = g(clean, "raw_side_1", "vy_ratio")
    s["raw_side_fell"] = _fell(clean, "raw_side_1")
    s["raw_spot_ratio"] = g(clean, "raw_spot_2", "yaw_ratio")
    s["raw_spot_fell"] = _fell(clean, "raw_spot_2")
    s["falls"] = {n: _fell(clean, n) for n in names}
    s["falls_noisy"] = {n: _fell(noisy, n) for n in noisy} if noisy else {}
    s["falls_count"] = sum(1 for n in gate if _fell(clean, n))
    s["falls_count_noisy"] = sum(1 for n in gate if n in noisy and _fell(noisy, n)) if noisy else None
    s["strict_no_fall"] = not any(_fell(clean, n) for n in gate)
    s["no_kerbs_no_fall"] = not any(_fell(clean, n) for n in no_kerbs)
    sc = lambda res, ns: [n for n in ns if _r(res, n).get("self_contact")]  # noqa: E731
    s["self_contact_scenarios"] = sc(clean, gate) + [f"noisy/{n}" for n in sc(noisy, [k for k in noisy if not k.startswith("raw_")])]
    s["self_contact_any"] = bool(sc(clean, [n for n in names if not n.startswith("raw_")]))
    s["self_contact_any_noisy"] = bool(sc(noisy, [n for n in noisy if not n.startswith("raw_")])) if noisy else None
    s["self_contact_strict"] = bool(sc(clean, gate))
    s["self_contact_no_kerbs"] = bool(sc(clean, no_kerbs))
    cl = [_r(clean, n).get("min_self_clearance_m") for n in gate]
    s["min_self_clearance_m"] = min([c for c in cl if c is not None], default=None)
    s["scenario_errors"] = sorted([n for n, r in clean.items() if "error" in r]
                                  + [f"noisy/{n}" for n, r in noisy.items() if "error" in r])
    return s


PERIODIC_KEYS = {
    "drift_pass": None, "drift_iteration": None, "drift_pass_this_checkpoint": None,
    "speed_sweep_gives_up": None, "speed_sweep_confirmed_cap": None, "speed_sweep_iteration": None,
    "battery_no_fall": None, "battery_no_self_contact": None, "battery_iteration": None,
    "selfcol_pass": None, "selfcol_min_clearance_m": None, "selfcol_iteration": None,
    "timestep_no_fall": None, "timestep_iteration": None, "audit_pass": None, "audit_iteration": None,
    "stress_falls": None, "stress_iteration": None,
}


def periodic_summary(periodic: dict, it: int) -> dict:
    """Flatten one iteration's periodic results into summary keys."""
    s = {}
    if "drift" in periodic:
        s.update(drift_pass=periodic["drift"].get("pass"), drift_iteration=it,
                 drift_pass_this_checkpoint=periodic["drift"].get("pass"))
    if "sweep" in periodic:
        s.update(speed_sweep_gives_up=periodic["sweep"].get("gives_up"),
                 speed_sweep_confirmed_cap=periodic["sweep"].get("confirmed_cap"), speed_sweep_iteration=it)
    if "battery" in periodic:
        s.update(battery_no_fall=periodic["battery"].get("no_fall"),
                 battery_no_self_contact=periodic["battery"].get("no_self_contact"), battery_iteration=it)
    if "selfcol" in periodic:
        s.update(selfcol_pass=periodic["selfcol"].get("pass"),
                 selfcol_min_clearance_m=periodic["selfcol"].get("min_clearance_m"), selfcol_iteration=it)
    if "timestep" in periodic:
        s.update(timestep_no_fall=periodic["timestep"].get("no_fall"), timestep_iteration=it)
    if "audit" in periodic:
        s.update(audit_pass=periodic["audit"].get("gate"), audit_iteration=it)
    if "stress" in periodic:
        s.update(stress_falls=periodic["stress"].get("falls"), stress_iteration=it)
    return s


def carry_periodic(goal_dir: Path, it: int) -> dict:
    """The newest periodic results at or before ``it`` (from earlier results.json files)."""
    out = dict(PERIODIC_KEYS)
    out["drift_pass_this_checkpoint"] = None
    for d in sorted((p for p in goal_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)):
        n = int(d.name)
        if n > it:
            break
        try:
            r = json.loads((d / "results.json").read_text())
        except (OSError, ValueError):
            continue
        ps = periodic_summary(r.get("periodic") or {}, n)
        ps.pop("drift_pass_this_checkpoint", None)
        out.update(ps)
    return out


# --------------------------------------------------------------------------- ceiling
def ceiling_value(goal_dir: Path, best_speed: float | None, last: int = CEILING_LAST) -> dict | None:
    """CP 4.3: best valid clean slow-ramp top speed (0 kg) of the newest ``last`` checks, never below
    the saved best, + CEILING_MARGIN. Censored ramps (export clamp reached) are not valid."""
    items = []
    for f in goal_dir.glob("*/results.json"):
        try:
            r = json.loads(f.read_text())
            s = r["summary"]
            v = s.get("top_speed_0kg")
            if v is not None and not s.get("ramp_censored"):
                items.append((int(r["iteration"]), float(v)))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not items:
        return None
    recent = sorted(items)[-last:]
    best = max(v for _, v in recent)
    floor = best_speed if best_speed is not None else None
    if floor is not None:
        best = max(best, floor)
    return {"value": round(best + CEILING_MARGIN, 3), "source_iterations": [i for i, _ in recent],
            "best_recent": round(max(v for _, v in recent), 3), "best_speed_floor": floor}


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- export + curriculum state
def export(ckpt: Path, out: Path, log=print, cap_x: float | None = None) -> dict:
    """Export the checkpoint twice (run limits; wide clamp). Never raises; returns paths and errors.

    The run-limit export takes the checkpoint's own c_x (``--allow-unfrozen``: during training the cap is not
    frozen yet). If export_final finds no curriculum c_x in the checkpoint, it is exported at ``cap_x`` (read
    elsewhere in the checkpoint) or else at the rolling limit V_ROLL, and ``cap_x_source`` says so."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
    info = {"ok": False, "wide_ok": False, "error": None, "final": None, "wide": None}
    info["cap_x_source"] = "checkpoint"
    fallback = ["--vx-max", f"{cap_x if cap_x is not None else CFG.V_ROLL:g}"]
    for key, sub, extra in (("final", "export", ["--allow-unfrozen"]),
                            ("wide", "export_wide", ["--vx-max", f"{VX_WIDE:g}"])):
        d = out / sub
        ok, err = False, None
        for args in ([extra, fallback] if key == "final" else [extra]):
            shutil.rmtree(d, ignore_errors=True)
            cmd = [PY, str(REPO / "scripts/export_final.py"), str(ckpt), "--out", str(d), *args]
            try:
                r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
                ok = r.returncode == 0 and (d / "final.pt").exists()
                err = None if ok else (r.stderr or r.stdout)[-1500:]
            except (OSError, subprocess.TimeoutExpired) as e:
                ok, err = False, str(e)
            if ok:
                if args is fallback:
                    info["cap_x_source"] = "state" if cap_x is not None else "fallback_v_roll"
                break
            if "no curriculum cap_x" not in (err or ""):
                break
        if ok:
            (d / "final_weights.pt").unlink(missing_ok=True)   # the checkpoint itself is next to the run
            info[key] = str(d / "final.pt")
        else:
            log(f"[goal] export ({sub}) of {ckpt.name} FAILED: {(err or '').strip().splitlines()[-1:]}")
            info.setdefault("errors", {})[sub] = err
    info["ok"] = info["final"] is not None
    info["wide_ok"] = info["wide"] is not None
    if info["ok"] and not info["wide_ok"]:
        info["wide"] = info["final"]
    info["error"] = None if info["ok"] else (info.get("errors") or {}).get("export")
    return info


_STATE_ALIASES = {"stage": ("stage", "stage_name", "current_stage"),
                  "cap_x": ("cap_x", "c_x", "lin_vel_x_max"), "cap_obs": ("cap_obs", "c_obs"),
                  "cap_y": ("cap_y", "c_y"), "rho": ("rho",), "row_cap": ("row_cap",)}


def read_curriculum_state(ckpt: Path | None, run_dir: Path | None = None) -> dict:
    """Stage and dials from the checkpoint (searched for the CP names), else ``<run>/curriculum_state.json``.
    Tolerant: missing values are None."""
    found: dict = {}
    sources = []
    if run_dir is not None:
        for f in (run_dir / "curriculum_state.json", run_dir / "curriculum" / "state.json"):
            try:
                sources.append(json.loads(f.read_text()))
            except (OSError, ValueError):
                pass
    if ckpt is not None:
        try:
            import torch

            ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            if isinstance(ck, dict):
                sources.insert(0, {k: v for k, v in ck.items()
                                   if not str(k).endswith(("state_dict", "optimizer")) and k not in ("infos",)})
                # the stage machine's own state first (xt_state.CURR_ATTR inside ckpt["xt_curriculum"])
                own = (ck.get("xt_curriculum") or {}).get("_xt_speed_curr") if isinstance(ck.get("xt_curriculum"), dict) else None
                if isinstance(own, dict):
                    sources.insert(0, own)
        except Exception:  # noqa: BLE001
            pass

    def scalar(v):
        try:
            import torch

            if isinstance(v, torch.Tensor) and v.numel() == 1:
                return v.item()
        except ImportError:
            pass
        return v if isinstance(v, (int, float, str)) and not isinstance(v, bool) else None

    def walk(o, depth):
        if depth > 6 or len(found) == len(_STATE_ALIASES):
            return
        if isinstance(o, dict):
            for key, aliases in _STATE_ALIASES.items():
                if key in found:
                    continue
                for a in aliases:
                    if a in o and scalar(o[a]) is not None:
                        found[key] = scalar(o[a])
                        break
            for v in o.values():
                if isinstance(v, (dict, list, tuple)):
                    walk(v, depth + 1)
        elif isinstance(o, (list, tuple)) and len(o) < 64:
            for v in o:
                walk(v, depth + 1)

    for src in sources:
        walk(src, 0)
    st = found.get("stage")
    if isinstance(st, (int, float)) and 0 <= int(st) < len(CFG.STAGES):
        found["stage"] = CFG.STAGES[int(st)]
    elif isinstance(st, str) and st not in STAGE_ORDER:
        m = re.match(r"(S\d[abc]?)", st)
        found["stage"] = m.group(1) if m and m.group(1) in STAGE_ORDER else None
    for k in ("cap_x", "cap_obs", "cap_y", "rho"):
        if k in found:
            try:
                found[k] = float(found[k])
            except (TypeError, ValueError):
                found[k] = None
    return {k: found.get(k) for k in _STATE_ALIASES}


def stage_at_least(stage: str | None, ref: str) -> bool:
    return stage is None or STAGE_ORDER.get(stage, 99) >= STAGE_ORDER[ref]


def plan_suites(it: int, stage: str | None, prev_stage: str | None, dt_check: bool = False) -> list[str]:
    """Which suites run at this check (CP 12.1 'When' column)."""
    changed = prev_stage is not None and stage is not None and stage != prev_stage
    out = ["goal"]
    if it % EVERY_DRIFT == 0:
        out.append("drift")
    if it % EVERY_400 == 0 and stage_at_least(stage, "S3"):
        out += ["battery", "selfcol"]
    if it % EVERY_400 == 0 and stage_at_least(stage, "S4"):
        out.append("sweep")
    if dt_check or changed or it % EVERY_1000 == 0:
        out.append("timestep")
    if changed or (it % EVERY_1000 == 0 and stage_at_least(stage, "S4")):
        out.append("audit")
    if it % EVERY_1000 == 0 and stage_at_least(stage, "S4"):
        out.append("stress")
    return out


# --------------------------------------------------------------------------- one check
def run_checks(final: str, wide: str | None, out: Path, *, iteration: int, cap_x: float | None,
               cap_obs: float | None, stage: str | None, suites: list[str], workers: int = 12,
               cap_obs_source: str = "checkpoint", log=print) -> dict:
    """Run the requested suites on an exported final.pt; returns the results.json dict (without best/ceiling)."""
    out.mkdir(parents=True, exist_ok=True)
    clamp = cs.export_vx_clamp(final)
    cap_x = float(cap_x if cap_x is not None else (clamp if clamp is not None else CFG.V_ROLL))
    if cap_obs is None:
        cap_obs, cap_obs_source = min(COBS_DEFAULT, cap_x), "default"
    wide = wide or final
    wide_clamp = cs.export_vx_clamp(wide)
    pols = {"main": final, "wide": wide}
    t0 = time.time()
    res: dict = {"schema": SCHEMA, "iteration": int(iteration), "stage": stage, "cap_x": cap_x,
                 "cap_obs": cap_obs, "cap_obs_source": cap_obs_source, "final": final, "wide": wide,
                 "suites": suites, "periodic": {}}
    if "goal" in suites:
        scs = (_variant(goal_scenarios(cap_x, cap_obs), "clean")
               + _variant(goal_scenarios(cap_x, cap_obs, **NOISY), "noisy"))
        r = cs.run_many(scs, pols, workers, trace_dir=out, log=log)
        clean = {k.split("/", 1)[1]: v for k, v in r.items() if k.startswith("clean/")}
        noisy = {k.split("/", 1)[1]: v for k, v in r.items() if k.startswith("noisy/")}
        res["variants"] = {"clean": clean, "noisy": noisy}
        res["summary"] = summarize_goal(clean, noisy, cap_x, cap_obs, wide_clamp)
        raw_src = next((v.get("raw_source") for v in clean.values() if v.get("raw_source")), None)
        res["raw_source"] = raw_src
    if "drift" in suites:
        import drift_battery as db

        r = cs.run_many(db.scenarios(cap=clamp), pols, workers, trace_dir=out / "drift", log=log)
        res["periodic"]["drift"] = db.evaluate(r)
    if "battery" in suites:
        r = cs.run_many(battery_scenarios(cap_x), pols, workers, trace_dir=out / "battery", log=log)
        bad = [k for k, v in r.items() if _fell(r, k)]
        sc = [k for k, v in r.items() if _r(r, k).get("self_contact")]
        res["periodic"]["battery"] = {"no_fall": not bad, "no_self_contact": not sc, "falls": bad,
                                      "self_contact": sc, "runs": r}
    if "selfcol" in suites:
        r = cs.run_many(selfcol_scenarios(), pols, workers, trace_dir=out / "selfcol", log=log)
        sc = [k for k in r if _r(r, k).get("self_contact")]
        cl = [_r(r, k).get("min_self_clearance_m") for k in r]
        res["periodic"]["selfcol"] = {"pass": not sc and not any(_fell(r, k) for k in r), "self_contact": sc,
                                      "falls": [k for k in r if _fell(r, k)],
                                      "min_clearance_m": min([c for c in cl if c is not None], default=None),
                                      "runs": r}
    if "timestep" in suites:
        r = cs.run_many(timestep_scenarios(cap_x, cap_obs), pols, workers, trace_dir=out / "timestep", log=log)
        gate = [k for k in r if "/ramp_" not in k]
        res["periodic"]["timestep"] = {"no_fall": not any(_fell(r, k) for k in gate),
                                       "falls": [k for k in gate if _fell(r, k)], "runs": r}
    if "sweep" in suites:
        import speed_sweep as ss

        r = cs.run_many(ss.scenarios(cap_x), pols, workers, trace_dir=out / "sweep", log=log)
        res["periodic"]["sweep"] = ss.evaluate(r, cap_x)
    if "audit" in suites:
        try:
            from audit import deploy_audit as da

            res["periodic"]["audit"] = da.run(final, out / "audit", workers=workers, log=log, summary_only=True)
        except Exception as e:  # noqa: BLE001
            res["periodic"]["audit"] = {"gate": None, "error": repr(e)}
    if "stress" in suites:
        try:
            import stress_terrain as st

            res["periodic"]["stress"] = st.run(final, out / "stress", seeds=st.SEEDS_CHECK, cap_x=cap_x,
                                               workers=workers, log=log, summary_only=True)
        except Exception as e:  # noqa: BLE001
            res["periodic"]["stress"] = {"falls": None, "error": repr(e)}
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def finish(res: dict, run_dir: Path | None, goal_dir: Path, ckpt: Path | None, export_dir: Path | None,
           best_root: Path | None, log=print, write_ceiling: bool = True) -> dict:
    """Merge periodic carry-over, update best folders and ceiling, write results.json and latest.json."""
    it = int(res["iteration"])
    out = goal_dir / str(it)
    s = res.setdefault("summary", {})
    s.update(carry_periodic(goal_dir, it - 1) if goal_dir.exists() else dict(PERIODIC_KEYS))
    s["drift_pass_this_checkpoint"] = None
    s.update(periodic_summary(res.get("periodic") or {}, it))
    for k, v in PERIODIC_KEYS.items():
        s.setdefault(k, v)
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["checks"] = stage_checks(s, res.get("periodic") or {})
    cs.dump_json(out / "results.json", res)
    res["best"] = None
    if run_dir is not None and "top_speed_0kg" in s:
        try:
            res["best"] = best_models.update(run_dir, it, s, ckpt=ckpt, export_dir=export_dir,
                                             results_path=out / "results.json", root=best_root, log=log)
        except Exception as e:  # noqa: BLE001
            log(f"[goal] best folders failed: {e!r}")
    res["ceiling"] = None
    if run_dir is not None and write_ceiling:
        bs = best_models.read_best(best_models.best_root(run_dir, best_root) / "best_speed")
        cval = ceiling_value(goal_dir, float(bs["score"]) if bs and bs.get("score") is not None else None)
        res["ceiling"] = cval
        if cval is not None:
            # "<value> <iteration>" (curriculum_machine.read_ceiling ignores a value from a newer checkpoint)
            write_atomic(run_dir / CFG.PATHS.ceiling, f"{cval['value']:.3f} {max(cval['source_iterations'])}\n")
            log(f"[goal] cap ceiling -> {cval['value']:.2f} m/s ({run_dir / CFG.PATHS.ceiling})")
    cs.dump_json(out / "results.json", res)
    write_latest(goal_dir)
    return res


def lite(r: dict) -> dict:
    """results.json without the per-scenario and periodic bulk."""
    out = {k: v for k, v in r.items() if k not in ("variants", "periodic")}
    out["periodic_ran"] = sorted((r.get("periodic") or {}).keys())
    return out


def write_latest(goal_dir: Path) -> None:
    """``_goal/<N>.json`` (lite copy of every results.json; the stage machine globs ``_goal/*.json``) and
    ``latest.json`` = the newest one by iteration."""
    its = sorted(int(p.name) for p in goal_dir.iterdir() if p.is_dir() and p.name.isdigit()
                 and (p / "results.json").exists())
    if not its:
        return
    for n in its:
        flat = goal_dir / f"{n}.json"
        src = goal_dir / str(n) / "results.json"
        if not flat.exists() or flat.stat().st_mtime < src.stat().st_mtime:
            cs.dump_json(flat, lite(json.loads(src.read_text())))
    cs.dump_json(goal_dir / "latest.json", lite(json.loads((goal_dir / str(its[-1]) / "results.json").read_text())))


def stage_checks(s: dict, periodic: dict) -> dict:
    """The keys ``curriculum_machine.GOAL_KEYS`` reads (CP 10 stage exits, S4 freeze, S5 guards), measured on
    THIS checkpoint only (None = not measured here; the machine keeps the newest measured value)."""
    sweep = periodic.get("sweep") or {}
    drift = periodic.get("drift") or {}
    return {
        "kerb_2ms_pass": s.get("kerb_2ms_pass"),
        "full_stick_pass": s.get("fullstick_no_fall"),
        "speed_sweep_no_give_up": (not sweep["gives_up"]) if "gives_up" in sweep else None,
        "drift_battery_pass": drift.get("pass"),
        "speed_sweep_confirmed": sweep.get("confirmed_cap"),
        "clean_top_speed": s.get("top_speed_0kg"),
    }


def check_checkpoint(ckpt: Path, *, workers: int, suites: list[str] | None, best_root: Path | None,
                     dt_check: bool = False, log=print) -> dict:
    run_dir = ckpt.parent
    it = int(re.search(r"model_(\d+)\.pt$", ckpt.name).group(1))
    goal_dir = run_dir / CFG.PATHS.checks_dir
    out = goal_dir / str(it)
    out.mkdir(parents=True, exist_ok=True)
    state = read_curriculum_state(ckpt, run_dir)
    prev_stage = None
    try:
        prev_stage = json.loads((goal_dir / "latest.json").read_text()).get("stage")
    except (OSError, ValueError):
        pass
    suites = suites or plan_suites(it, state["stage"], prev_stage, dt_check)
    ex = export(ckpt, out, log, cap_x=state["cap_x"])
    if not ex["ok"]:
        res = {"schema": SCHEMA, "iteration": it, "checkpoint": str(ckpt), "stage": state["stage"],
               "export": ex, "error": "export failed", "summary": {}, "ckpt_mtime": ckpt.stat().st_mtime}
        cs.dump_json(out / "results.json", res)
        return res
    res = run_checks(ex["final"], ex["wide"], out, iteration=it, cap_x=state["cap_x"], cap_obs=state["cap_obs"],
                     stage=state["stage"], suites=suites, workers=workers,
                     cap_obs_source="checkpoint" if state["cap_obs"] is not None else "default", log=log)
    res.update(checkpoint=str(ckpt), run=str(run_dir), export=ex, curriculum_state=state,
               ckpt_mtime=ckpt.stat().st_mtime)
    if not ex["wide_ok"]:
        res["summary"]["ramp_censored"] = bool(res["summary"].get("ramp_censored"))
    res = finish(res, run_dir, goal_dir, ckpt, out / "export", best_root, log)
    to_tb(run_dir)
    return res


def to_tb(run_dir: Path) -> None:
    """Rewrite Goal/* TensorBoard curves from every results.json, in iteration order (v2 lesson: out-of-order
    appends wipe history). Optional: silently skipped without tensorboard."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:  # noqa: BLE001
        return
    goal_dir = run_dir / CFG.PATHS.checks_dir
    rows = []
    for f in goal_dir.glob("*/results.json"):
        try:
            r = json.loads(f.read_text())
            rows.append((int(r["iteration"]), r.get("summary") or {}))
        except (OSError, ValueError, KeyError):
            continue
    tb = run_dir / "goal_tb"
    tb.mkdir(exist_ok=True)
    old = list(tb.glob("events.out.tfevents.*"))
    w = SummaryWriter(str(tb))
    for it, s in sorted(rows):
        for k, v in s.items():
            if isinstance(v, bool):
                w.add_scalar(f"Goal/{k}", float(v), it)
            elif isinstance(v, (int, float)):
                w.add_scalar(f"Goal/{k}", float(v), it)
    w.close()
    for f in old:
        f.unlink(missing_ok=True)


# --------------------------------------------------------------------------- CLI
def _suites(arg: str | None) -> list[str] | None:
    return None if arg in (None, "auto") else [s.strip() for s in arg.split(",") if s.strip()]


def watch(run_dir: Path, every: int, workers: int, best_root: Path | None, suites: list[str] | None,
          once: bool = False, dt_check: bool = False, settle_s: float = 20.0) -> int:
    goal_dir = run_dir / CFG.PATHS.checks_dir
    while True:
        cks = []
        for p in run_dir.glob("model_*.pt"):
            m = re.search(r"model_(\d+)\.pt$", p.name)
            if m and int(m.group(1)) % every == 0 and not (goal_dir / m.group(1) / "results.json").exists():
                cks.append((int(m.group(1)), p))
        # newest first: the current policy sets the ceiling before the backlog is worked off
        for it, p in sorted(cks, reverse=True):
            if time.time() - p.stat().st_mtime < settle_s:
                time.sleep(settle_s)       # let the trainer finish writing the checkpoint
            try:
                r = check_checkpoint(p, workers=workers, suites=suites, best_root=best_root, dt_check=dt_check)
                s = r.get("summary") or {}
                print(f"[goal] {it}: top {s.get('top_speed_0kg')} / {s.get('top_speed_10kg')} m/s, fullstick "
                      f"{'ok' if s.get('fullstick_no_fall') else 'FALL'}, kerb2 {s.get('kerb_2ms_pass')}, falls "
                      f"{s.get('falls_count')}, self-contact {s.get('self_contact_any')}, "
                      f"best {((r.get('best') or {}).get('improved'))}", flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"[goal] {p}: failed: {e!r}\n{traceback.format_exc()}", flush=True)
                cs.dump_json(goal_dir / str(it) / "results.json",
                             {"schema": SCHEMA, "iteration": it, "error": repr(e), "summary": {}})
            break   # re-scan after every check: a newer checkpoint may have appeared
        if once and not cks:
            return 0
        if not cks:
            time.sleep(60)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch", help="watch one run folder")
    w.add_argument("run_dir", type=Path)
    w.add_argument("--every", type=int, default=200)
    w.add_argument("--once", action="store_true", help="check every pending checkpoint, then exit")
    c = sub.add_parser("check", help="one checkpoint: export, checks, best folders, ceiling")
    c.add_argument("ckpt", type=Path)
    f = sub.add_parser("check-final", help="checks on an already exported final.pt (no run folder)")
    f.add_argument("final", type=Path)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--wide", type=Path, default=None, help="export with the 10 m/s clamp for the slow ramp")
    f.add_argument("--iteration", type=int, default=0)
    f.add_argument("--cap-x", type=float, default=None)
    f.add_argument("--cap-obs", type=float, default=None)
    f.add_argument("--stage", default=None)
    for p in (w, c, f):
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--suites", default="auto",
                       help="auto, or a comma list of goal,drift,battery,selfcol,timestep,sweep,audit,stress")
        p.add_argument("--dt-check", action="store_true", help="add the physics time-step check")
    for p in (w, c):
        p.add_argument("--best-root", type=Path, default=None,
                       help="root for the best folders (default <run>/../best); CP 12.2 wants it outside logs/")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    suites = _suites(a.suites)
    if suites is not None and a.dt_check and "timestep" not in suites:
        suites.append("timestep")
    if a.cmd == "watch":
        return watch(a.run_dir, a.every, a.workers, a.best_root, suites, a.once, a.dt_check)
    if a.cmd == "check":
        r = check_checkpoint(a.ckpt, workers=a.workers, suites=suites, best_root=a.best_root, dt_check=a.dt_check)
        print(json.dumps({k: v for k, v in (r.get("summary") or {}).items()
                          if not isinstance(v, dict)}, default=str))
        return 0
    suites = suites or ["goal"] + (["timestep"] if a.dt_check else [])
    res = run_checks(str(a.final), str(a.wide) if a.wide else None, a.out, iteration=a.iteration, cap_x=a.cap_x,
                     cap_obs=a.cap_obs, stage=a.stage, suites=suites, workers=a.workers,
                     cap_obs_source="cli" if a.cap_obs is not None else "default")
    res = _finish_flat(res, a.out)
    print(json.dumps({k: v for k, v in (res.get("summary") or {}).items() if not isinstance(v, dict)}, default=str))
    return 0


def _finish_flat(res: dict, out: Path) -> dict:
    """check-final into a plain folder: results.json + latest.json side by side, no best/ceiling."""
    s = res.setdefault("summary", {})
    s.update(periodic_summary(res.get("periodic") or {}, int(res["iteration"])))
    for k, v in PERIODIC_KEYS.items():
        s.setdefault(k, v)
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["checks"] = stage_checks(s, res.get("periodic") or {})
    res["best"], res["ceiling"] = None, None
    cs.dump_json(out / "results.json", res)
    cs.dump_json(out / "latest.json", {k: v for k, v in res.items() if k not in ("variants", "periodic")})
    return res


if __name__ == "__main__":
    raise SystemExit(main())
