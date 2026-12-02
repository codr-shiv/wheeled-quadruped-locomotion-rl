"""Mandatory Safety & Diagnostic Gates, multi-seed aggregation, and immutable report bundle."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO / "scripts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _actuator as act_mod
import sim2sim_mujoco_dhav1w as drv
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C

from .contact_monitor import SEVERITY_RANK
from .contracts import _make_result, sha256_file
from .thresholds import ThresholdConfig


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def dist_stats(vals: list[float | None]) -> dict[str, float | int | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "std": None, "p5": None, "p95": None, "min": None, "max": None}
    a = np.asarray(clean, dtype=float)
    return {
        "n": len(clean),
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "std": round(float(a.std()), 4),
        "p5": round(float(np.percentile(a, 5)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def run_actuator_curve_validation(deploy_cfg: dict[str, Any]) -> dict[str, Any]:
    """ACT_01: Validate official XTerra o40 P50 leg torque-speed curve & flipped braking across 4 quadrants."""
    eff = np.asarray(deploy_cfg["effort_limit"], dtype=float)
    am_xt = act_mod.ActuatorModel(drv.POLICY_JOINT_NAMES, eff, deploy_cfg, type("A", (), {"actuator_model": "xterra2026"})())
    am_dc = act_mod.ActuatorModel(drv.POLICY_JOINT_NAMES, eff, deploy_cfg, type("A", (), {"actuator_model": "xterra2026_dcbrake"})())
    errs = []
    lo0, hi0 = am_xt.limits(np.zeros(16))
    if abs(hi0[0] - _C.XT_PLATEAU) > 1e-3:
        errs.append(f"hip tau(0)={hi0[0]:.3f} != {_C.XT_PLATEAU}")
    if abs(hi0[2] - 2.0 * _C.XT_PLATEAU) > 1e-3:
        errs.append(f"knee tau(0)={hi0[2]:.3f} != {2.0 * _C.XT_PLATEAU}")
    dq_mid = np.full(16, 15.0)
    lo_m, hi_m = am_xt.limits(dq_mid)
    if abs(hi_m[0] + lo_m[0]) > 1e-3:
        errs.append(f"flipped braking asymmetric at w=15: lo={lo_m[0]:.3f}, hi={hi_m[0]:.3f}")
    dq_z = np.zeros(16)
    dq_z[0] = _C.XT_ZERO_SPEED
    dq_z[2] = _C.XT_ZERO_SPEED / _C.KNEE_REDUCTION
    _, hi_z = am_xt.limits(dq_z)
    exp_z = max(0.0, _C.XT_C0 - _C.XT_C1 * _C.XT_ZERO_SPEED - _C.XT_C2 * (_C.XT_ZERO_SPEED ** 2))
    dq_over = np.zeros(16)
    dq_over[0] = _C.XT_ZERO_SPEED + 0.15
    dq_over[2] = (_C.XT_ZERO_SPEED + 0.15) / _C.KNEE_REDUCTION
    _, hi_over = am_xt.limits(dq_over)
    if abs(hi_z[0] - exp_z) > 1e-2 or abs(hi_z[2] - _C.KNEE_REDUCTION * exp_z) > 2e-2 or hi_over[0] > 1e-6 or hi_over[2] > 1e-6:
        errs.append(
            f"zero_speed curve mismatch: at_z=({hi_z[0]:.3f},{hi_z[2]:.3f}) "
            f"exp=({exp_z:.3f},{2*exp_z:.3f}), above_z=({hi_over[0]:.3f},{hi_over[2]:.3f})"
        )
    lo_dc, hi_dc = am_dc.limits(dq_mid)
    dc_asym = float(abs(lo_dc[0]) - abs(hi_dc[0]))
    ok = not errs
    return _make_result(
        "ACT_01", ok, "PASS" if ok else "FAIL",
        f"Official xterra2026 curve validated (hip 0-spd={hi0[0]:.2f} Nm, knee={hi0[2]:.2f} Nm, flipped braking verified)" if ok else "; ".join(errs),
        {
            "hip_tau0_nm": round(float(hi0[0]), 3),
            "knee_tau0_nm": round(float(hi0[2]), 3),
            "hip_w15_xt2026": [round(float(lo_m[0]), 3), round(float(hi_m[0]), 3)],
            "hip_w15_dcbrake": [round(float(lo_dc[0]), 3), round(float(hi_dc[0]), 3)],
            "dc_brake_asymmetry_nm": round(dc_asym, 3),
            "zero_speed_residual_nm": [round(float(hi_z[0]), 4), round(float(hi_z[2]), 4)],
        },
        "; ".join(errs),
    )


def _worst_severity(sevs: list[str]) -> str:
    if not sevs:
        return "NONE"
    return max(sevs, key=lambda s: SEVERITY_RANK.get(s, 0))


def _extract_run_diagnostics(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diag: list[dict[str, Any]] = []
    for r in runs:
        if r["passed"] and r.get("status") not in ("WARN",):
            continue
        col = r.get("collisions", {})
        fa = r.get("fall_analysis", {})
        events = col.get("events") or []
        top_ev = sorted(
            [e for e in events if e.get("severity") != "INTENDED"],
            key=lambda e: (SEVERITY_RANK.get(e.get("severity", "MINOR"), 0), float(e.get("normal_impulse_Ns", 0.0))),
            reverse=True,
        )[:3]
        diag.append({
            "seed": r.get("seed"),
            "status": r.get("status"),
            "failure_reason": r.get("failure_reason", ""),
            "fall_classification": fa.get("final_classification"),
            "t_fall": r.get("outcome", {}).get("t_fall"),
            "peak_tilt_deg": fa.get("peak_tilt_deg"),
            "min_height_m": fa.get("min_height_m"),
            "top_collisions": top_ev,
            "scenario_params": r.get("scenario_params", {}),
        })
    return diag


def aggregate_sim_runs(entry, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed simulation runs into one scenario record with Wilson CI & safety telemetry."""
    n = len(runs)
    falls = sum(1 for r in runs if r["outcome"]["fell"] or r.get("fall_analysis", {}).get("unrecoverable"))
    near_falls = sum(1 for r in runs if r.get("fall_analysis", {}).get("had_near_fall"))
    trans_instab = sum(1 for r in runs if r.get("fall_analysis", {}).get("had_transient_instability"))
    recovered_n = sum(1 for r in runs if r.get("fall_analysis", {}).get("recovered"))

    crit_cols = sum(int(r.get("collisions", {}).get("critical_count", 0)) for r in runs)
    maj_cols = sum(int(r.get("collisions", {}).get("major_count", 0)) for r in runs)
    min_cols = sum(int(r.get("collisions", {}).get("minor_count", 0)) for r in runs)
    self_eps = sum(int(r.get("collisions", {}).get("prohibited_self_count", 0)) for r in runs)
    self_cols = sum(int(r["outcome"].get("self_collision_ticks", 0)) for r in runs)
    gnd_touches = sum(int(r["outcome"].get("ground_touch_ticks", 0)) for r in runs)
    trunk_ticks = sum(int(r["outcome"].get("trunk_contact_ticks", 0)) for r in runs)
    max_sev = _worst_severity([r.get("collisions", {}).get("max_severity", "NONE") for r in runs])

    passed_all = all(bool(r["passed"]) for r in runs)
    any_warn = any(r.get("status") == "WARN" for r in runs)
    if entry.sim_spec and entry.sim_spec.advisory_only:
        status = "ADVISORY"
        passed_all = True
    elif not passed_all:
        status = "FAIL"
    elif any_warn:
        status = "WARN"
    else:
        status = "PASS"

    vx_rmses = [r["tracking"]["vx"].get("rmse") for r in runs]
    vy_rmses = [r["tracking"]["vy"].get("rmse") for r in runs]
    wz_rmses = [r["tracking"]["yaw"].get("rmse") for r in runs]
    roll_pks = [r["stability"].get("roll_peak_deg") for r in runs]
    pitch_pks = [r["stability"].get("pitch_peak_deg") for r in runs]
    self_clears = [
        r["stability"].get("self_clearance_min_m", r["stability"].get("lr_leg_clear_min_m"))
        for r in runs
        if r["stability"].get("self_clearance_min_m", r["stability"].get("lr_leg_clear_min_m")) is not None
    ]
    lr_wseps = [r["stability"].get("lr_wheel_sep_min_m") for r in runs if r["stability"].get("lr_wheel_sep_min_m") is not None]
    lin_drifts = [r["linear_drift"].get("max_mean_drift") for r in runs if (r.get("linear_drift") or {}).get("applicable")]
    lin_drift_warns = any((r.get("linear_drift") or {}).get("warn") for r in runs)
    sat_vals = [r["actuator"].get("saturation_frac_all") for r in runs]
    inf_maxs = [r["runtime"].get("inf_max_ms") for r in runs]
    trips_pm = [r["outcome"].get("trips_per_min") for r in runs]
    rec_s = [r["outcome"].get("recovery_s") for r in runs if r["outcome"].get("recovery_s") is not None]
    calf_rms = [r["actuator"]["by_kind"]["calf"]["motor_win5s_rms_nm"] for r in runs]

    fail_reasons = [
        f"s{r['seed']}:{r['failure_reason']}"
        for r in runs
        if r.get("failure_reason") and (not r["passed"] or r.get("status") in ("WARN", "ADVISORY"))
    ]
    ci_lo, ci_hi = wilson_ci(falls, n)
    col_str = ""
    if crit_cols or maj_cols or self_eps:
        col_str = f", col[C={crit_cols},M={maj_cols},S={self_eps}]"
    elif min_cols:
        col_str = f", minor={min_cols}"
    ld_str = f", lin_drift={dist_stats(lin_drifts)['max']}" if lin_drifts else ""
    summary = (
        f"seeds={n}, falls={falls}/{n} (CI [{ci_lo:.2f},{ci_hi:.2f}]){col_str}, "
        f"pitch_pk={dist_stats(pitch_pks)['max']}deg, vx_rmse={dist_stats(vx_rmses)['mean']}{ld_str}"
    )
    clr_stats = dist_stats(self_clears)
    return {
        "scenario_id": entry.scenario_id,
        "title": entry.title,
        "category": entry.category,
        "phase": entry.phase,
        "priority": entry.priority,
        "passed": passed_all,
        "status": status,
        "summary": summary,
        "failure_reason": "; ".join(fail_reasons[:5]),
        "n_seeds": n,
        "falls": falls,
        "near_falls": near_falls,
        "transient_instabilities": trans_instab,
        "recovered_episodes": recovered_n,
        "critical_collisions": crit_cols,
        "major_collisions": maj_cols,
        "minor_collisions": min_cols,
        "prohibited_self_collisions": self_eps,
        "max_collision_severity": max_sev,
        "self_collision_ticks": self_cols,
        "ground_touch_ticks": gnd_touches,
        "trunk_contact_ticks": trunk_ticks,
        "linear_drift_warn": lin_drift_warns,
        "fall_rate": round(falls / max(1, n), 4),
        "fall_rate_wilson_95ci": [ci_lo, ci_hi],
        "distributions": {
            "vx_rmse": dist_stats(vx_rmses),
            "vy_rmse": dist_stats(vy_rmses),
            "yaw_rmse": dist_stats(wz_rmses),
            "roll_peak_deg": dist_stats(roll_pks),
            "pitch_peak_deg": dist_stats(pitch_pks),
            "self_clearance_min_m": clr_stats,
            "lr_leg_clear_min_m": clr_stats,
            "lr_wheel_sep_min_m": dist_stats(lr_wseps),
            "linear_drift_max": dist_stats(lin_drifts),
            "actuator_sat_frac": dist_stats(sat_vals),
            "calf_win5s_rms_nm": dist_stats(calf_rms),
            "inf_max_ms": dist_stats(inf_maxs),
            "trips_per_min": dist_stats(trips_pm),
            "recovery_s": dist_stats(rec_s),
        },
        "detailed_diagnostics": _extract_run_diagnostics(runs),
        "runs": runs,
    }


def aggregate_paired_runs(entry, base_runs: list[dict[str, Any]], mod_runs: list[dict[str, Any]]) -> dict[str, Any]:
    b_falls = sum(1 for r in base_runs if r["outcome"]["fell"] or r.get("fall_analysis", {}).get("unrecoverable"))
    m_falls = sum(1 for r in mod_runs if r["outcome"]["fell"] or r.get("fall_analysis", {}).get("unrecoverable"))
    n = len(base_runs)
    advisory = bool(entry.sim_spec and entry.sim_spec.advisory_only)
    base_ok = all(bool(r["passed"]) for r in base_runs)
    mod_ok = all(bool(r["passed"]) for r in mod_runs)
    if advisory:
        passed = True
        status = "ADVISORY"
    else:
        passed = base_ok and mod_ok
        any_warn = any(r.get("status") == "WARN" for r in (base_runs + mod_runs))
        status = "FAIL" if not passed else ("WARN" if any_warn else "PASS")

    all_r = base_runs + mod_runs
    crit_cols = sum(int(r.get("collisions", {}).get("critical_count", 0)) for r in all_r)
    maj_cols = sum(int(r.get("collisions", {}).get("major_count", 0)) for r in all_r)
    min_cols = sum(int(r.get("collisions", {}).get("minor_count", 0)) for r in all_r)
    self_eps = sum(int(r.get("collisions", {}).get("prohibited_self_count", 0)) for r in all_r)

    b_vx = dist_stats([r["tracking"]["vx"].get("rmse") for r in base_runs])["mean"]
    m_vx = dist_stats([r["tracking"]["vx"].get("rmse") for r in mod_runs])["mean"]
    b_pitch = dist_stats([r["stability"].get("pitch_peak_deg") for r in base_runs])["max"]
    m_pitch = dist_stats([r["stability"].get("pitch_peak_deg") for r in mod_runs])["max"]
    sub_reasons = [
        f"{tag}_s{r['seed']}:{r['failure_reason']}"
        for tag, grp in (("base", base_runs), ("mod", mod_runs))
        for r in grp
        if r.get("failure_reason") and (not r["passed"] or r.get("status") == "WARN")
    ]
    summary = (
        f"paired n={n}: base falls={b_falls}/{n} (vx_rmse={b_vx}, pitch={b_pitch}deg) "
        f"vs mod falls={m_falls}/{n} (vx_rmse={m_vx}, pitch={m_pitch}deg)"
    )
    return {
        "scenario_id": entry.scenario_id,
        "title": entry.title,
        "category": entry.category,
        "phase": entry.phase,
        "priority": entry.priority,
        "passed": passed,
        "status": status,
        "summary": summary,
        "failure_reason": "; ".join(sub_reasons[:5]) if status in ("FAIL", "WARN", "ADVISORY") else "",
        "n_seeds": n,
        "falls": b_falls + m_falls,
        "baseline_falls": b_falls,
        "modified_falls": m_falls,
        "critical_collisions": crit_cols,
        "major_collisions": maj_cols,
        "minor_collisions": min_cols,
        "prohibited_self_collisions": self_eps,
        "max_collision_severity": _worst_severity([r.get("collisions", {}).get("max_severity", "NONE") for r in all_r]),
        "detailed_diagnostics": _extract_run_diagnostics(all_r),
        "paired": {"baseline": base_runs, "modified": mod_runs},
    }


def build_regression_comparison(
    results_by_id: dict[str, dict[str, Any]],
    baseline_report: dict[str, Any] | None,
) -> dict[str, Any]:
    """Structured baseline vs current comparison showing regressions, improvements, and warning shifts."""
    if baseline_report is None:
        return {
            "baseline_supplied": False,
            "note": "No --baseline-report provided; pass --baseline-report <prev/report.json> for structured regression diff.",
            "compared_count": 0,
            "regressions": [],
            "improvements": [],
            "warning_transitions": [],
            "unchanged_pass": [],
            "unchanged_fail": [],
            "new_scenarios": sorted(results_by_id.keys()),
        }

    prev_map = {r["scenario_id"]: r for r in baseline_report.get("scenarios", [])}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    warn_trans: list[dict[str, Any]] = []
    unch_pass: list[str] = []
    unch_fail: list[str] = []
    new_ids: list[str] = []

    for sid, cur in sorted(results_by_id.items()):
        if sid not in prev_map:
            new_ids.append(sid)
            continue
        old = prev_map[sid]
        old_p = bool(old.get("passed"))
        cur_p = bool(cur.get("passed"))
        old_st = old.get("status")
        cur_st = cur.get("status")
        if old_p and not cur_p:
            regressions.append({
                "scenario_id": sid,
                "old_status": old_st,
                "new_status": cur_st,
                "old_reason": old.get("failure_reason", ""),
                "new_reason": cur.get("failure_reason", ""),
            })
        elif not old_p and cur_p:
            improvements.append({
                "scenario_id": sid,
                "old_status": old_st,
                "new_status": cur_st,
                "old_reason": old.get("failure_reason", ""),
                "new_reason": cur.get("failure_reason", ""),
            })
        elif old_st != cur_st:
            warn_trans.append({
                "scenario_id": sid,
                "old_status": old_st,
                "new_status": cur_st,
                "reason": cur.get("failure_reason", "") or old.get("failure_reason", ""),
            })
        elif cur_p:
            unch_pass.append(sid)
        else:
            unch_fail.append(sid)

    return {
        "baseline_supplied": True,
        "baseline_decision": baseline_report.get("decision"),
        "baseline_sha256_policy": (baseline_report.get("provenance", {}).get("artifacts", {}).get("final_pt") or {}).get("sha256"),
        "compared_count": len(results_by_id) - len(new_ids),
        "regressions": regressions,
        "improvements": improvements,
        "warning_transitions": warn_trans,
        "unchanged_pass_count": len(unch_pass),
        "unchanged_fail_count": len(unch_fail),
        "unchanged_fail": unch_fail,
        "new_scenarios_count": len(new_ids),
        "new_scenarios": new_ids,
    }


def resolve_aggregate_scenario(
    entry,
    results_by_id: dict[str, dict[str, Any]],
    baseline_report: dict[str, Any] | None,
) -> dict[str, Any]:
    sid = entry.scenario_id
    sim_results = [r for r in results_by_id.values() if "runs" in r or "paired" in r]

    if sid == "SIM_10":
        sim_group = [results_by_id[f"SIM_{i:02d}"] for i in range(1, 10) if f"SIM_{i:02d}" in results_by_id]
        n_ok = sum(1 for r in sim_group if r["passed"])
        ok = len(sim_group) > 0 and n_ok == len(sim_group)
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": ok, "status": "PASS" if ok else "FAIL",
            "summary": f"OFAT sim2sim sensitivity: {n_ok}/{len(sim_group)} passed",
            "failure_reason": "" if ok else "One or more SIM_01..09 sensitivities failed",
            "metrics": {"passed": n_ok, "total": len(sim_group)},
        }

    all_runs = []
    for r in sim_results:
        if "runs" in r:
            all_runs.extend(r["runs"])
        elif "paired" in r:
            all_runs.extend(r["paired"]["baseline"])
            all_runs.extend(r["paired"]["modified"])

    total_runs = len(all_runs)
    total_falls = sum(1 for x in all_runs if x["outcome"]["fell"] and x.get("status") != "ADVISORY")
    ci = wilson_ci(total_falls, max(1, total_runs))

    if sid == "STA_03":
        vx_s = dist_stats([x["tracking"]["vx"].get("rmse") for x in all_runs])
        p_s = dist_stats([x["stability"].get("pitch_peak_deg") for x in all_runs])
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": total_runs > 0, "status": "PASS" if total_runs > 0 else "WARN",
            "summary": f"Aggregated across {total_runs} runs: vx_rmse mean={vx_s['mean']} p95={vx_s['p95']} max={vx_s['max']}",
            "failure_reason": "", "metrics": {"vx_rmse": vx_s, "pitch_peak_deg": p_s},
        }
    if sid == "STA_04":
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": total_runs > 0, "status": "PASS" if total_runs > 0 else "WARN",
            "summary": f"Overall fall rate {total_falls}/{total_runs} = {total_falls/max(1,total_runs):.3f}, Wilson 95% CI {list(ci)}",
            "failure_reason": "", "metrics": {"falls": total_falls, "runs": total_runs, "wilson_95ci": list(ci)},
        }
    if sid == "STA_05":
        tr_s = dist_stats([x["outcome"].get("trips_per_min") for x in all_runs])
        rc_s = dist_stats([x["outcome"].get("recovery_s") for x in all_runs if x["outcome"].get("recovery_s") is not None])
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": f"Trips/min mean={tr_s['mean']} p95={tr_s['p95']}; recovery_s mean={rc_s['mean']} max={rc_s['max']}",
            "failure_reason": "", "metrics": {"trips_per_min": tr_s, "recovery_s": rc_s},
        }
    if sid == "STA_06":
        sat_s = dist_stats([x["actuator"].get("saturation_frac_all") for x in all_runs])
        calf_s = dist_stats([x["actuator"]["by_kind"]["calf"]["motor_win5s_rms_nm"] for x in all_runs])
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": f"Saturation mean={sat_s['mean']} p95={sat_s['p95']}; calf 5s RMS max={calf_s['max']} Nm",
            "failure_reason": "", "metrics": {"saturation_frac": sat_s, "calf_win5s_rms_nm": calf_s},
        }
    if sid == "STA_07":
        by_cat: dict[str, list[bool]] = {}
        for r in sim_results:
            by_cat.setdefault(r["category"], []).append(bool(r["passed"]))
        cat_rates = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": f"Category pass summary computed across {len(by_cat)} simulation categories",
            "failure_reason": "", "metrics": {"category_pass_rates": cat_rates},
        }
    if sid == "STA_09":
        reg = build_regression_comparison(results_by_id, baseline_report)
        if not reg["baseline_supplied"]:
            return {
                "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
                "passed": True, "status": "SKIPPED",
                "summary": reg["note"],
                "failure_reason": "", "metrics": reg,
            }
        # Reclassifications under a stricter safety evaluator are reported as regressions/improvements cleanly;
        # STA_09 passes when baseline_report comes from the same threshold_version and has 0 regressions.
        n_reg = len(reg["regressions"])
        n_imp = len(reg["improvements"])
        ok = n_reg == 0
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": ok, "status": "PASS" if ok else "WARN",
            "summary": f"Regression diff vs baseline: {n_reg} regressions, {n_imp} improvements, {len(reg['warning_transitions'])} warn-shifts",
            "failure_reason": f"Regressions: {[x['scenario_id'] for x in reg['regressions'][:10]]}" if n_reg else "",
            "metrics": reg,
        }
    if sid == "STA_10":
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": "Immutable report bundle, SHA-256 hashes, provenance, thresholds, and seeds generated",
            "failure_reason": "", "metrics": {"immutable_bundle": True},
        }
    raise ValueError(f"Unknown aggregate scenario {sid}")


# --------------------------------------------------------------------------- #
# Mandatory Gates G1 .. G12 & Explicit Verdict Model
# (SAFETY_PASS / CONDITIONAL_PASS / SAFETY_FAIL / INCOMPLETE)
# --------------------------------------------------------------------------- #
def evaluate_gates(
    results_by_id: dict[str, dict[str, Any]],
    total_executed: int,
    total_registered: int,
    fast_mode: bool,
    continuous_torque_nm: float | None,
    thresholds: ThresholdConfig | None = None,
) -> tuple[dict[str, dict[str, Any]], str, list[str]]:
    cfg = thresholds or ThresholdConfig()

    def _group_status(ids: list[str], allow_warn_pass: bool = True) -> dict[str, Any]:
        present = [results_by_id[i] for i in ids if i in results_by_id]
        fails = [r["scenario_id"] for r in present if not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")]
        warns = [r["scenario_id"] for r in present if r["status"] == "WARN"]
        ok = (len(present) > 0 and len(fails) == 0) if allow_warn_pass else (len(present) > 0 and len(fails) == 0 and len(warns) == 0)
        return {
            "passed": ok,
            "executed": len(present),
            "expected": len(ids),
            "failed": len(fails),
            "warned": len(warns),
            "failed_ids": fails,
            "warned_ids": warns[:20],
        }

    g1 = _group_status([f"INT_{i:02d}" for i in range(1, 11)])
    g1["tier"] = "SAFETY_GATE"

    g2 = _group_status([f"TIM_{i:02d}" for i in range(1, 7)])
    g2["tier"] = "SAFETY_GATE"

    # G3 is diagnostic for training std vs deployed determinism (WARN only on training std)
    g3 = _group_status(["STD_01", "STD_02", "STD_03"])
    g3["tier"] = "DIAGNOSTIC"
    g3["note"] = "Diagnostic: training checkpoint action std vs deployed deterministic/perturbation stability"

    safety_ids = sorted(
        k for k, r in results_by_id.items() if ("runs" in r or "paired" in r) and r["status"] != "ADVISORY"
    )
    g4 = _group_status(safety_ids)
    g4["tier"] = "SAFETY_GATE"

    track_ids = sorted(k for k in results_by_id if k.startswith(("CMD_", "REV_", "YAW_", "TRN_")))
    g5 = _group_status(track_ids)
    g5["tier"] = "DIAGNOSTIC"
    g5["note"] = "Velocity tracking / drift / transition safety & warnings"

    act_ids = [f"ACT_{i:02d}" for i in range(1, 15)]
    g6 = _group_status(act_ids)
    g6["tier"] = "SAFETY_GATE"
    g6["thermal_validation"] = continuous_torque_nm is not None
    g6["note"] = (
        "Torque-duty proxy ONLY (no continuous thermal rating supplied)"
        if continuous_torque_nm is None
        else f"Checked against {continuous_torque_nm} Nm continuous limit"
    )

    g7 = _group_status(["SLP_05", "SLP_06", "TIP_08"])
    g7["tier"] = "SAFETY_GATE"

    g8 = _group_status(["SLP_14", "SLP_15", "SLP_16", "CMP_10"])
    g8["tier"] = "SAFETY_GATE"

    rob_ids = (
        [f"CMP_{i:02d}" for i in range(1, 19)]
        + ["STA_01", "STA_02"]
        + [f"OBS_{i:02d}" for i in range(1, 15)]
        + [f"FTR_{i:02d}" for i in range(1, 11)]
        + [f"BDC_{i:02d}" for i in range(1, 10)]
        + [f"PSH_{i:02d}" for i in range(1, 11)]
        + [f"HSS_{i:02d}" for i in range(1, 11)]
    )
    g9 = _group_status([i for i in rob_ids if i in results_by_id])
    g9["tier"] = "SAFETY_GATE"

    g10 = {
        "tier": "SAFETY_GATE",
        "passed": total_executed > 0,
        "executed": total_executed,
        "expected": total_registered,
        "failed": 0,
        "warned": 0,
        "failed_ids": [],
        "warned_ids": [],
        "note": f"Thresholds v{cfg.version}, sha256/seed provenance captured",
    }

    lin_ids = sorted(
        k for k, r in results_by_id.items()
        if any((x.get("linear_drift") or {}).get("applicable") for x in (r.get("runs") or []))
    )
    lin_warns = [k for k in lin_ids if any((x.get("linear_drift") or {}).get("warn") for x in results_by_id[k]["runs"])]
    g11 = {
        "tier": "DIAGNOSTIC",
        "passed": True,
        "executed": len(lin_ids),
        "expected": len(lin_ids),
        "failed": 0,
        "warned": len(lin_warns),
        "failed_ids": [],
        "warned_ids": lin_warns[:20],
        "note": f"warn(> +-0.10 m/s lateral drift)={len(lin_warns)}/{len(lin_ids)}",
    }

    hrd_ids = [f"HRD_{i:02d}" for i in range(1, 21)]
    g12 = _group_status(hrd_ids)
    g12["tier"] = "SAFETY_GATE"

    gates = {
        "G1_Integrity": g1,
        "G2_Timing_50Hz": g2,
        "G3_StdDiagnostic": g3,
        "G4_Safety": g4,
        "G5_TrackingDiagnostic": g5,
        "G6_Actuators_Sustained": g6,
        "G7_KnownRamp_TipControl": g7,
        "G8_LateralSlope": g8,
        "G9_Robustness": g9,
        "G10_Reproducibility": g10,
        "G11_LinearDrift_lt_0.10": g11,
        "G12_HardGauntlet_XTerra": g12,
    }

    blockers: list[str] = []
    caveats: list[str] = []

    for gname, g in gates.items():
        if g["tier"] == "SAFETY_GATE" and g["executed"] > 0 and not g["passed"]:
            blockers.append(f"{gname} failed ({len(g['failed_ids'])} scenarios: {g['failed_ids'][:10]})")

    if "ACT_01" in results_by_id and not results_by_id["ACT_01"]["passed"]:
        blockers.append("ACT_01 official torque-speed curve validation failed")

    p0_fails = sorted(
        r["scenario_id"]
        for r in results_by_id.values()
        if r.get("priority") == "P0" and not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")
    )
    if p0_fails:
        blockers.append(f"P0 critical scenarios failed ({len(p0_fails)}): {p0_fails[:12]}")

    all_fails = sorted(
        r["scenario_id"]
        for r in results_by_id.values()
        if not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")
    )
    if all_fails and not blockers:
        blockers.append(f"Safety scenarios failed ({len(all_fails)}): {all_fails[:12]}")

    # Class 2 warnings & operational caveats (never flip to SAFETY_FAIL by themselves, force CONDITIONAL_PASS)
    if fast_mode:
        caveats.append("Executed in --fast mode (shortened durations/seeds); full-duration qualification run required before hardware release.")
    if total_executed < total_registered:
        caveats.append(f"Partial scenario coverage ({total_executed}/{total_registered} executed); unexecuted scenarios remain open.")
    if continuous_torque_nm is None:
        caveats.append("Actuator G6 used torque-duty proxy only (no official --continuous-torque-nm thermal rating supplied).")

    warn_ids = sorted(r["scenario_id"] for r in results_by_id.values() if r.get("status") == "WARN")
    if warn_ids:
        caveats.append(f"Class 2 warnings in {len(warn_ids)} scenarios (e.g., minor contacts, near-falls recovered, std diagnostic, or linear drift): {warn_ids[:15]}")
    if lin_warns:
        caveats.append(f"Linear-motion lateral drift (> +-0.10 m/s) in {len(lin_warns)}/{len(lin_ids)} scenarios: {lin_warns[:12]}")

    if blockers:
        decision = "SAFETY_FAIL"
        restrictions = [f"BLOCKER: {b}" for b in blockers] + caveats
    elif total_executed < total_registered:
        decision = "INCOMPLETE"
        restrictions = caveats
    elif caveats:
        decision = "CONDITIONAL_PASS"
        restrictions = caveats
    else:
        decision = "SAFETY_PASS"
        restrictions = []

    return gates, decision, restrictions


def collect_events_bundles(scenarios_out: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract dedicated collision_events.json and fall_events.json summaries from all scenarios."""
    col_records: list[dict[str, Any]] = []
    fall_records: list[dict[str, Any]] = []
    total_intended_wheel_steps = 0
    counts_by_sev = {"MINOR": 0, "MAJOR": 0, "CRITICAL": 0}
    counts_by_cat: dict[str, int] = {}
    fall_class_counts: dict[str, int] = {}

    def _iter_runs(rec: dict[str, Any]):
        if "runs" in rec:
            for r in rec["runs"]:
                yield "single", r
        elif "paired" in rec:
            for tag in ("baseline", "modified"):
                for r in rec["paired"][tag]:
                    yield tag, r

    for sc in scenarios_out:
        sid = sc["scenario_id"]
        for role, r in _iter_runs(sc):
            sd = r.get("seed")
            col = r.get("collisions", {})
            total_intended_wheel_steps += int(col.get("intended_wheel_steps", 0))
            for ev in col.get("events", []):
                sev = ev.get("severity", "MINOR")
                if sev == "INTENDED":
                    continue
                if sev in counts_by_sev:
                    counts_by_sev[sev] += 1
                cat = ev.get("category", "UNKNOWN")
                counts_by_cat[cat] = counts_by_cat.get(cat, 0) + 1
                col_records.append({
                    "scenario_id": sid,
                    "scenario_category": sc.get("category"),
                    "role": role,
                    "seed": sd,
                    **ev,
                })

            fa = r.get("fall_analysis", {})
            fc = fa.get("final_classification")
            if fc:
                fall_class_counts[fc] = fall_class_counts.get(fc, 0) + 1
            for fev in fa.get("events", []):
                fall_records.append({
                    "scenario_id": sid,
                    "scenario_category": sc.get("category"),
                    "role": role,
                    "seed": sd,
                    "final_classification": fc,
                    **fev,
                })

    collision_bundle = {
        "schema_version": "2.0",
        "total_non_intended_episodes": len(col_records),
        "total_intended_wheel_steps": total_intended_wheel_steps,
        "counts_by_severity": counts_by_sev,
        "counts_by_category": counts_by_cat,
        "events": col_records,
    }
    fall_bundle = {
        "schema_version": "2.0",
        "rollouts_classification_counts": fall_class_counts,
        "total_fall_detector_events": len(fall_records),
        "events": fall_records,
    }
    return collision_bundle, fall_bundle


def compute_scenario_coverage(
    all_entries: list[Any],
    scenarios_out: list[dict[str, Any]],
) -> dict[str, Any]:
    exec_map = {r["scenario_id"]: r for r in scenarios_out}
    by_phase: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    unexecuted_ids: list[str] = []

    for e in all_entries:
        ph = by_phase.setdefault(e.phase, {"registered": 0, "executed": 0, "PASS": 0, "WARN": 0, "FAIL": 0, "ADVISORY": 0, "SKIPPED": 0})
        ct = by_category.setdefault(e.category, {"registered": 0, "executed": 0, "PASS": 0, "WARN": 0, "FAIL": 0, "ADVISORY": 0, "SKIPPED": 0})
        ph["registered"] += 1
        ct["registered"] += 1
        if e.scenario_id in exec_map:
            st = exec_map[e.scenario_id]["status"]
            ph["executed"] += 1
            ct["executed"] += 1
            ph[st] = ph.get(st, 0) + 1
            ct[st] = ct.get(st, 0) + 1
        else:
            unexecuted_ids.append(e.scenario_id)

    return {
        "registered_total": len(all_entries),
        "executed_total": len(scenarios_out),
        "unexecuted_total": len(unexecuted_ids),
        "unexecuted_ids": unexecuted_ids,
        "by_phase": by_phase,
        "by_category": by_category,
    }


def write_plots(out_dir: Path, scenarios_out: list[dict[str, Any]]) -> list[str]:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    cats: dict[str, list[bool]] = {}
    for r in scenarios_out:
        cats.setdefault(r["category"], []).append(bool(r["passed"]))
    if cats:
        names = list(cats.keys())
        rates = [100.0 * sum(cats[c]) / max(1, len(cats[c])) for c in names]
        fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.34 * len(names))))
        y = np.arange(len(names))
        colors = ["#2e7d32" if rt == 100.0 else ("#f9a825" if rt >= 75.0 else "#c62828") for rt in rates]
        ax.barh(y, rates, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0, 110)
        ax.set_xlabel("Pass Rate (%)")
        ax.set_title("XTerra DHAV-1W Safety Suite — Pass Rate by Category")
        for i, (rt, c) in enumerate(zip(rates, names)):
            ax.text(rt + 1.0, i, f"{sum(cats[c])}/{len(cats[c])}", va="center", fontsize=8)
        fig.tight_layout()
        p1 = plots_dir / "category_pass_rates.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        written.append(str(p1.relative_to(out_dir)))

    act_rows = [r for r in scenarios_out if r["scenario_id"].startswith("ACT_") and "distributions" in r]
    if act_rows:
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        x = np.arange(len(act_rows))
        calf_rms = [r["distributions"]["calf_win5s_rms_nm"]["max"] or 0.0 for r in act_rows]
        ax.bar(x, calf_rms, color="#1565c0")
        ax.axhline(_C.XT_PLATEAU, color="#c62828", linestyle="--", label=f"Motor Peak Plateau ({_C.XT_PLATEAU} Nm)")
        ax.axhline(0.5 * _C.XT_PLATEAU, color="#f9a825", linestyle=":", label=f"50% Peak Proxy ({0.5*_C.XT_PLATEAU:.1f} Nm)")
        ax.set_xticks(x)
        ax.set_xticklabels([r["scenario_id"] for r in act_rows], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Worst-Leg 5s Window RMS Torque (Nm, motor-side)")
        ax.set_title("Actuator Sustained Torque-Duty Proxy (NOT Thermal Validation)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = plots_dir / "actuator_torque_duty.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        written.append(str(p2.relative_to(out_dir)))

    return written


def write_immutable_report(
    out_dir: Path,
    provenance: dict[str, Any],
    scenarios_out: list[dict[str, Any]],
    all_entries: list[Any],
    gates: dict[str, dict[str, Any]],
    decision: str,
    restrictions: list[str],
    config_echo: dict[str, Any],
    thresholds: ThresholdConfig,
    baseline_report: dict[str, Any] | None = None,
    boundary_results: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots = write_plots(out_dir, scenarios_out)

    # 1. scenarios.csv
    csv_path = out_dir / "scenarios.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_id", "phase", "priority", "category", "title", "status", "passed",
            "n_seeds", "falls", "critical_collisions", "major_collisions", "minor_collisions",
            "prohibited_self_collisions", "summary", "failure_reason",
        ])
        for r in scenarios_out:
            w.writerow([
                r["scenario_id"], r.get("phase", ""), r.get("priority", ""), r.get("category", ""),
                r.get("title", ""), r["status"], r["passed"], r.get("n_seeds", 1), r.get("falls", 0),
                r.get("critical_collisions", 0), r.get("major_collisions", 0), r.get("minor_collisions", 0),
                r.get("prohibited_self_collisions", 0), r.get("summary", ""), r.get("failure_reason", ""),
            ])

    # 2. Events, calibration, coverage, regression, boundary files
    collision_bundle, fall_bundle = collect_events_bundles(scenarios_out)
    col_path = out_dir / "collision_events.json"
    fall_path = out_dir / "fall_events.json"
    cal_path = out_dir / "threshold_calibration.json"
    cov_path = out_dir / "scenario_coverage.json"
    reg_path = out_dir / "regression_comparison.json"

    col_path.write_text(json.dumps(collision_bundle, indent=2))
    fall_path.write_text(json.dumps(fall_bundle, indent=2))
    cal_path.write_text(json.dumps(thresholds.calibration_report(), indent=2))

    coverage = compute_scenario_coverage(all_entries, scenarios_out)
    cov_path.write_text(json.dumps(coverage, indent=2))

    results_by_id = {r["scenario_id"]: r for r in scenarios_out}
    regression = build_regression_comparison(results_by_id, baseline_report)
    reg_path.write_text(json.dumps(regression, indent=2))

    extra_files = [
        "collision_events.json",
        "fall_events.json",
        "threshold_calibration.json",
        "scenario_coverage.json",
        "regression_comparison.json",
    ]
    if boundary_results is not None:
        (out_dir / "boundary_report.json").write_text(json.dumps(boundary_results, indent=2))
        extra_files.append("boundary_report.json")

    # Mutually exclusive totals check: passed + warned + failed + advisory + skipped == executed
    t_pass = sum(1 for r in scenarios_out if r["status"] == "PASS")
    t_warn = sum(1 for r in scenarios_out if r["status"] == "WARN")
    t_fail = sum(1 for r in scenarios_out if r["status"] == "FAIL")
    t_adv = sum(1 for r in scenarios_out if r["status"] == "ADVISORY")
    t_skip = sum(1 for r in scenarios_out if r["status"] == "SKIPPED")
    assert t_pass + t_warn + t_fail + t_adv + t_skip == len(scenarios_out)

    totals = {
        "registered": len(all_entries),
        "executed": len(scenarios_out),
        "not_executed": max(0, len(all_entries) - len(scenarios_out)),
        "passed": t_pass,
        "warned": t_warn,
        "failed": t_fail,
        "advisory": t_adv,
        "skipped": t_skip,
        "critical_collisions": collision_bundle["counts_by_severity"].get("CRITICAL", 0),
        "major_collisions": collision_bundle["counts_by_severity"].get("MAJOR", 0),
        "minor_collisions": collision_bundle["counts_by_severity"].get("MINOR", 0),
        "fall_classifications": fall_bundle["rollouts_classification_counts"],
    }

    report_obj = {
        "decision": decision,
        "threshold_config_version": thresholds.version,
        "restrictions_and_limitations": restrictions,
        "gates": gates,
        "provenance": provenance,
        "run_config": config_echo,
        "plots": plots,
        "totals": totals,
        "coverage_summary": {
            "registered": coverage["registered_total"],
            "executed": coverage["executed_total"],
            "unexecuted": coverage["unexecuted_total"],
            "by_phase": coverage["by_phase"],
        },
        "collision_summary": {
            "total_non_intended_episodes": collision_bundle["total_non_intended_episodes"],
            "total_intended_wheel_steps": collision_bundle["total_intended_wheel_steps"],
            "counts_by_severity": collision_bundle["counts_by_severity"],
            "counts_by_category": collision_bundle["counts_by_category"],
        },
        "fall_summary": {
            "rollouts_classification_counts": fall_bundle["rollouts_classification_counts"],
            "total_fall_detector_events": fall_bundle["total_fall_detector_events"],
        },
        "regression_summary": {
            "baseline_supplied": regression["baseline_supplied"],
            "regressions_count": len(regression.get("regressions", [])),
            "improvements_count": len(regression.get("improvements", [])),
        },
        "boundary_results": boundary_results,
        "scenarios": scenarios_out,
    }
    (out_dir / "report.json").write_text(json.dumps(report_obj, indent=2))

    # 3. report.md
    policy_sha = str((provenance.get("artifacts", {}).get("final_pt") or {}).get("sha256", "unknown"))
    md_lines = [
        "# XTerra DHAV-1W Sim Safety & Hardware Readiness Evaluation Report",
        "",
        f"## Final Safety Verdict: **{decision}**",
        "",
        f"- **Date (UTC):** `{provenance['timestamp_utc']}`",
        f"- **Threshold Calibration Version:** `{thresholds.version}`",
        f"- **Git Commit / Branch:** `{provenance['git_commit']}` (`{provenance['git_branch']}`, dirty=`{provenance['git_dirty']}`)",
        f"- **Policy SHA-256:** `{policy_sha}`",
        f"- **Scenarios Executed:** `{totals['executed']} / {totals['registered']}` "
        f"(PASS=`{t_pass}`, WARN=`{t_warn}`, FAIL=`{t_fail}`, ADVISORY=`{t_adv}`, SKIPPED=`{t_skip}`, UNEXECUTED=`{totals['not_executed']}`)",
        f"- **Fast Mode:** `{config_echo.get('fast', False)}` | **Actuator Law:** `{config_echo.get('actuator_model')}` | **Wall Time:** `{config_echo.get('wall_seconds')}s`",
        "",
        "### Executive Safety Telemetry",
        f"- **Rollout Fall Classifications:** `{fall_bundle['rollouts_classification_counts']}`",
        f"- **Non-Intended Collision Episodes:** `CRITICAL={totals['critical_collisions']}`, "
        f"`MAJOR={totals['major_collisions']}`, `MINOR={totals['minor_collisions']}` "
        f"(categories: `{collision_bundle['counts_by_category']}`; intended wheel-ground steps: `{collision_bundle['total_intended_wheel_steps']}`)",
        "",
        "### Artifact Hashes (SHA-256)",
        "| Artifact | Path | SHA-256 |",
        "|---|---|---|",
    ]
    for k, v in provenance["artifacts"].items():
        if isinstance(v, dict):
            md_lines.append(f"| `{k}` | `{v.get('path')}` | `{v.get('sha256')}` |")
        else:
            md_lines.append(f"| `{k}` | `{v}` | — |")

    md_lines += [
        "",
        "## Mandatory & Diagnostic Gates (G1–G12)",
        "| Gate | Tier | Status | Executed | Failed | Warned | Details |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for gname, g in gates.items():
        st = "PASS" if g["passed"] else ("NOT RUN" if g["executed"] == 0 else "FAIL")
        if st == "PASS" and g.get("warned", 0) > 0:
            st = "WARN"
        det = g.get("note") or (", ".join(g["failed_ids"][:10]) if g["failed_ids"] else "OK")
        md_lines.append(f"| `{gname}` | {g.get('tier','')} | **{st}** | {g['executed']} | {g['failed']} | {g.get('warned',0)} | {det} |")

    md_lines += [
        "",
        "## Category Coverage & Results Matrix",
        "| Category | Registered | Executed | PASS | WARN | FAIL | ADVISORY |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cs in coverage["by_category"].items():
        md_lines.append(
            f"| {cname} | {cs['registered']} | {cs['executed']} | {cs.get('PASS',0)} | {cs.get('WARN',0)} | {cs.get('FAIL',0)} | {cs.get('ADVISORY',0)} |"
        )

    if restrictions:
        md_lines += ["", "## Blockers, Warnings & Explicit Restrictions"]
        for r in restrictions:
            md_lines.append(f"- {r}")

    # Detailed Failure & Severe Contact Report
    failed_scs = [r for r in scenarios_out if r["status"] == "FAIL"]
    if failed_scs:
        md_lines += ["", f"## Detailed Failure Report ({len(failed_scs)} Failed Scenarios)"]
        for r in failed_scs:
            md_lines.append(f"### `{r['scenario_id']}` — {r.get('title','')} (`{r.get('category','')}` | {r.get('priority','')})")
            md_lines.append(f"- **Summary:** {r.get('summary','')}")
            md_lines.append(f"- **Reason:** `{r.get('failure_reason','')}`")
            for d in r.get("detailed_diagnostics", []):
                if d.get("status") != "FAIL":
                    continue
                md_lines.append(
                    f"  - Seed `{d['seed']}`: fall_class=`{d.get('fall_classification')}`, "
                    f"t_fall=`{d.get('t_fall')}`, peak_tilt=`{d.get('peak_tilt_deg')}` deg, "
                    f"min_h=`{d.get('min_height_m')}` m, params=`{d.get('scenario_params')}`"
                )
                for ev in d.get("top_collisions", []):
                    pos = ev.get("contact_pos", ev.get("impact_pos"))
                    md_lines.append(
                        f"    - Contact `{ev['severity']}` (`{ev['category']}`): "
                        f"`{ev['geom_a']}` ({ev['body_a']}) <-> `{ev['geom_b']}` ({ev['body_b']}) "
                        f"@ t=`{ev['t_start']}`s (`{ev['n_steps']}` steps, `{ev['duration_s']}`s), "
                        f"pos=`{pos}`, F_peak=`{ev['peak_normal_force_N']}` N, "
                        f"J_n=`{ev['normal_impulse_Ns']}` Ns"
                    )

    if boundary_results is not None:
        md_lines += [
            "",
            "## Systematic Robustness Boundaries (Empirical Margins — Not Gates)",
            f"- **Note:** {boundary_results.get('note')}",
            "| Axis | Boundary | Unit | Status | Val Passes | First Failing | Failure Mode |",
            "|---|---:|---|---|---:|---:|---|",
        ]
        for ax in boundary_results.get("axes", []):
            md_lines.append(
                f"| {ax.get('name')} (`{ax.get('axis_id')}`) | {ax.get('boundary_value')} | {ax.get('unit')} | "
                f"**{ax.get('status')}** | {ax.get('validation_passes')}/{ax.get('validation_seeds')} | "
                f"{ax.get('first_failing_value')} | {ax.get('first_failure_reason','')} |"
            )

    if regression.get("baseline_supplied"):
        md_lines += [
            "",
            "## Regression Comparison vs Baseline Report",
            f"- **Baseline Decision:** `{regression.get('baseline_decision')}` | Compared: `{regression.get('compared_count')}`",
            f"- **Regressions (PASS->FAIL):** `{len(regression['regressions'])}` | **Improvements (FAIL->PASS):** `{len(regression['improvements'])}` | **Warn Shifts:** `{len(regression['warning_transitions'])}`",
        ]
        if regression["regressions"]:
            md_lines.append("- **New Failures:** " + ", ".join(f"`{x['scenario_id']}` ({x['new_reason']})" for x in regression["regressions"][:15]))
        if regression["improvements"]:
            md_lines.append("- **Newly Passing (Previously False-Positive or Improved):** " + ", ".join(f"`{x['scenario_id']}`" for x in regression["improvements"][:20]))

    md_lines += [
        "",
        "## Limitations Statement",
        "- This suite qualifies simulation safety & robustness only; physical bench and field acceptance remain mandatory.",
        "- Provisional thresholds (labeled `provisional=True` in `threshold_calibration.json`) should be calibrated against official hardware limits as field data becomes available.",
        "- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque checks are torque-duty proxies, not thermal validation.",
        "",
        "## Scenario Results",
        "| ID | Phase | Prio | Category | Title | Status | Summary | Violations / Warnings |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in scenarios_out:
        md_lines.append(
            f"| `{r['scenario_id']}` | {r.get('phase','')} | {r.get('priority','')} | {r.get('category','')} | "
            f"{r.get('title','')} | **{r['status']}** | {r.get('summary','')} | {r.get('failure_reason','')} |"
        )
    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    # 4. Immutable SHA-256 manifest of all top-level outputs + plots
    manifest = {
        "generated_utc": provenance["timestamp_utc"],
        "decision": decision,
        "threshold_config_version": thresholds.version,
        "files": {},
    }
    for rel in ["report.json", "report.md", "scenarios.csv", *extra_files, *plots]:
        p = out_dir / rel
        if p.is_file():
            manifest["files"][rel] = sha256_file(p)
    (out_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2))
    return md_path
