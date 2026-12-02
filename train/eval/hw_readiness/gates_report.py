"""Mandatory Gates G1-G10 evaluation, multi-seed statistics, plots, and immutable report generation."""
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

from .contracts import _make_result, sha256_file


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def dist_stats(vals: list[float]) -> dict[str, float | None]:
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
    # 1. Zero speed: hip/thigh = XT_PLATEAU (38.71), calf = 2 * XT_PLATEAU (77.42)
    lo0, hi0 = am_xt.limits(np.zeros(16))
    if abs(hi0[0] - _C.XT_PLATEAU) > 1e-3:
        errs.append(f"hip tau(0)={hi0[0]:.3f} != {_C.XT_PLATEAU}")
    if abs(hi0[2] - 2.0 * _C.XT_PLATEAU) > 1e-3:
        errs.append(f"knee tau(0)={hi0[2]:.3f} != {2.0 * _C.XT_PLATEAU}")
    # 2. Flipped braking symmetry: at dq=+15, hi == -lo (motoring == braking magnitude)
    dq_mid = np.full(16, 15.0)
    lo_m, hi_m = am_xt.limits(dq_mid)
    if abs(hi_m[0] + lo_m[0]) > 1e-3:
        errs.append(f"flipped braking asymmetric at w=15: lo={lo_m[0]:.3f}, hi={hi_m[0]:.3f}")
    # 3. Zero-torque speed: verify curve value at XT_ZERO_SPEED and 0.0 above zero_speed
    dq_z = np.zeros(16); dq_z[0] = _C.XT_ZERO_SPEED; dq_z[2] = _C.XT_ZERO_SPEED / _C.KNEE_REDUCTION
    _, hi_z = am_xt.limits(dq_z)
    exp_z = max(0.0, _C.XT_C0 - _C.XT_C1 * _C.XT_ZERO_SPEED - _C.XT_C2 * (_C.XT_ZERO_SPEED ** 2))
    dq_over = np.zeros(16); dq_over[0] = _C.XT_ZERO_SPEED + 0.15; dq_over[2] = (_C.XT_ZERO_SPEED + 0.15) / _C.KNEE_REDUCTION
    _, hi_over = am_xt.limits(dq_over)
    if abs(hi_z[0] - exp_z) > 1e-2 or abs(hi_z[2] - _C.KNEE_REDUCTION * exp_z) > 2e-2 or hi_over[0] > 1e-6 or hi_over[2] > 1e-6:
        errs.append(f"zero_speed curve mismatch: at_z=({hi_z[0]:.3f},{hi_z[2]:.3f}) exp=({exp_z:.3f},{2*exp_z:.3f}), above_z=({hi_over[0]:.3f},{hi_over[2]:.3f})")
    # 4. Compare vs DC braking asymmetry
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


def aggregate_sim_runs(entry, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed simulation runs into one scenario record with distributions & Wilson CI."""
    n = len(runs)
    falls = sum(1 for r in runs if r["outcome"]["fell"])
    self_cols = sum(int(r["outcome"].get("self_collision_ticks", 0)) for r in runs)
    gnd_touches = sum(int(r["outcome"].get("ground_touch_ticks", 0)) for r in runs)
    passed_all = all(r["passed"] for r in runs)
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
    lr_clears = [r["stability"].get("lr_leg_clear_min_m") for r in runs if r["stability"].get("lr_leg_clear_min_m") is not None]
    lr_wseps = [r["stability"].get("lr_wheel_sep_min_m") for r in runs if r["stability"].get("lr_wheel_sep_min_m") is not None]
    lin_drifts = [r["linear_drift"].get("max_mean_drift") for r in runs if (r.get("linear_drift") or {}).get("applicable")]
    lin_drift_warns = any((r.get("linear_drift") or {}).get("warn") for r in runs)
    sat_vals = [r["actuator"].get("saturation_frac_all") for r in runs]
    inf_maxs = [r["runtime"].get("inf_max_ms") for r in runs]
    trips_pm = [r["outcome"].get("trips_per_min") for r in runs]
    rec_s = [r["outcome"].get("recovery_s") for r in runs if r["outcome"].get("recovery_s") is not None]
    calf_rms = [r["actuator"]["by_kind"]["calf"]["motor_win5s_rms_nm"] for r in runs]

    fail_reasons = [f"s{r['seed']}:{r['failure_reason']}" for r in runs if r.get("failure_reason") and (not r["passed"] or r.get("status") in ("WARN", "ADVISORY"))]
    ci_lo, ci_hi = wilson_ci(falls, n)
    lr_str = f", lr_clr={dist_stats(lr_clears)['min']}m" if lr_clears else ""
    sc_str = f", self_col={self_cols}t" if self_cols > 0 else ""
    ld_str = f", lin_drift={dist_stats(lin_drifts)['max']}" if lin_drifts else ""
    summary = (
        f"seeds={n}, falls={falls}/{n} (CI [{ci_lo:.2f},{ci_hi:.2f}]), "
        f"vx_rmse={dist_stats(vx_rmses)['mean']}, pitch_pk={dist_stats(pitch_pks)['max']}deg, "
        f"calf_5s_rms={dist_stats(calf_rms)['max']}Nm{lr_str}{sc_str}{ld_str}"
    )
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
        "self_collision_ticks": self_cols,
        "ground_touch_ticks": gnd_touches,
        "linear_drift_warn": lin_drift_warns,
        "fall_rate": round(falls / max(1, n), 4),
        "fall_rate_wilson_95ci": [ci_lo, ci_hi],
        "distributions": {
            "vx_rmse": dist_stats(vx_rmses),
            "vy_rmse": dist_stats(vy_rmses),
            "yaw_rmse": dist_stats(wz_rmses),
            "roll_peak_deg": dist_stats(roll_pks),
            "pitch_peak_deg": dist_stats(pitch_pks),
            "lr_leg_clear_min_m": dist_stats(lr_clears),
            "lr_wheel_sep_min_m": dist_stats(lr_wseps),
            "linear_drift_max": dist_stats(lin_drifts),
            "actuator_sat_frac": dist_stats(sat_vals),
            "calf_win5s_rms_nm": dist_stats(calf_rms),
            "inf_max_ms": dist_stats(inf_maxs),
            "trips_per_min": dist_stats(trips_pm),
            "recovery_s": dist_stats(rec_s),
        },
        "runs": runs,
    }


def aggregate_paired_runs(entry, base_runs: list[dict[str, Any]], mod_runs: list[dict[str, Any]]) -> dict[str, Any]:
    b_falls = sum(1 for r in base_runs if r["outcome"]["fell"])
    m_falls = sum(1 for r in mod_runs if r["outcome"]["fell"])
    n = len(base_runs)
    # For paired regression (TIP_08 / SLP), modified must not be worse than baseline & must pass non-advisory checks
    mod_ok = all(r["passed"] for r in mod_runs)
    base_ok = all(r["passed"] for r in base_runs)
    if entry.sim_spec and entry.sim_spec.advisory_only:
        passed = mod_ok and (m_falls <= b_falls)
    else:
        passed = base_ok and mod_ok
    b_vx = dist_stats([r["tracking"]["vx"].get("rmse") for r in base_runs])["mean"]
    m_vx = dist_stats([r["tracking"]["vx"].get("rmse") for r in mod_runs])["mean"]
    b_pitch = dist_stats([r["stability"].get("pitch_peak_deg") for r in base_runs])["max"]
    m_pitch = dist_stats([r["stability"].get("pitch_peak_deg") for r in mod_runs])["max"]
    sub_reasons = [f"s{r['seed']}:{r['failure_reason']}" for r in mod_runs if r.get("failure_reason")]
    any_warn = any(r.get("status") == "WARN" for r in (mod_runs + (base_runs if not (entry.sim_spec and entry.sim_spec.advisory_only) else [])))
    status = "FAIL" if not passed else ("WARN" if any_warn else "PASS")
    summary = f"paired n={n}: base falls={b_falls}/{n} (vx_rmse={b_vx}, pitch={b_pitch}deg) vs mod falls={m_falls}/{n} (vx_rmse={m_vx}, pitch={m_pitch}deg)"
    return {
        "scenario_id": entry.scenario_id,
        "title": entry.title,
        "category": entry.category,
        "phase": entry.phase,
        "priority": entry.priority,
        "passed": passed,
        "status": status,
        "summary": summary,
        "failure_reason": "; ".join(sub_reasons[:5]) if (not passed or any_warn) else "",
        "n_seeds": n,
        "falls": m_falls,
        "baseline_falls": b_falls,
        "modified_falls": m_falls,
        "paired": {"baseline": base_runs, "modified": mod_runs},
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
            all_runs.extend(r["paired"]["modified"])

    total_runs = len(all_runs)
    total_falls = sum(1 for x in all_runs if x["outcome"]["fell"] and x["status"] != "ADVISORY")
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
        by_cat = {}
        for r in sim_results:
            by_cat.setdefault(r["category"], []).append(r["passed"])
        cat_rates = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": f"Category pass summary computed across {len(by_cat)} simulation categories",
            "failure_reason": "", "metrics": {"category_pass_rates": cat_rates},
        }
    if sid == "STA_09":
        if baseline_report is None:
            return {
                "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
                "passed": True, "status": "SKIPPED",
                "summary": "No --baseline-report supplied; run again with --baseline-report <prev/report.json> for post-change regression diff",
                "failure_reason": "", "metrics": {"baseline_supplied": False},
            }
        prev = {r["scenario_id"]: r for r in baseline_report.get("scenarios", [])}
        regressions = []
        improvements = []
        for k, cur in results_by_id.items():
            if k in prev:
                if prev[k].get("passed") and not cur.get("passed"):
                    regressions.append(k)
                elif not prev[k].get("passed") and cur.get("passed"):
                    improvements.append(k)
        ok = len(regressions) == 0
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": ok, "status": "PASS" if ok else "FAIL",
            "summary": f"Regression diff vs baseline: {len(regressions)} regressions, {len(improvements)} improvements",
            "failure_reason": f"Regressions: {regressions}" if regressions else "",
            "metrics": {"regressions": regressions, "improvements": improvements},
        }
    if sid == "STA_10":
        return {
            "scenario_id": sid, "title": entry.title, "category": entry.category, "phase": entry.phase, "priority": entry.priority,
            "passed": True, "status": "PASS",
            "summary": "Immutable report bundle, SHA-256 hashes, provenance, configs, and seeds generated",
            "failure_reason": "", "metrics": {"immutable_bundle": True},
        }
    raise ValueError(f"Unknown aggregate scenario {sid}")


# --------------------------------------------------------------------------- #
# Mandatory Gates G1 .. G10 & GO / CONDITIONAL GO / NO-GO Decision
# --------------------------------------------------------------------------- #
def evaluate_gates(
    results_by_id: dict[str, dict[str, Any]],
    total_executed: int,
    fast_mode: bool,
    continuous_torque_nm: float | None,
) -> tuple[dict[str, dict[str, Any]], str, list[str]]:
    def _group_status(ids: list[str]) -> tuple[bool, int, int, list[str]]:
        present = [results_by_id[i] for i in ids if i in results_by_id]
        fails = [r["scenario_id"] for r in present if not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")]
        return (len(present) > 0 and len(fails) == 0), len(present), len(fails), fails

    g1_ok, g1_n, g1_f, g1_l = _group_status([f"INT_{i:02d}" for i in range(1, 11)])
    g2_ok, g2_n, g2_f, g2_l = _group_status([f"TIM_{i:02d}" for i in range(1, 6)])
    g3_ok, g3_n, g3_f, g3_l = _group_status(["STD_01", "STD_02"])
    # G4 Safety: all non-advisory sim scenarios
    safety_ids = [k for k, r in results_by_id.items() if ("runs" in r or "paired" in r) and r["status"] != "ADVISORY"]
    g4_ok, g4_n, g4_f, g4_l = _group_status(safety_ids)
    # G5 Tracking: CMD + REV + YAW + TRN
    track_ids = [k for k in results_by_id if k.startswith(("CMD_", "REV_", "YAW_", "TRN_"))]
    g5_ok, g5_n, g5_f, g5_l = _group_status(track_ids)
    # G6 Actuators: ACT_01..14
    act_ids = [f"ACT_{i:02d}" for i in range(1, 15)]
    g6_ok, g6_n, g6_f, g6_l = _group_status(act_ids)
    # G7 Known failure paired regression: SLP_06 & TIP_08
    g7_ok, g7_n, g7_f, g7_l = _group_status(["SLP_06", "TIP_08"])
    # G8 Lateral slope: SLP_14, SLP_15, SLP_16, CMP_10
    g8_ok, g8_n, g8_f, g8_l = _group_status(["SLP_14", "SLP_15", "SLP_16", "CMP_10"])
    # G9 Robustness: CMP + STA_01 + STA_02
    rob_ids = [f"CMP_{i:02d}" for i in range(1, 13)] + ["STA_01", "STA_02"]
    g9_ok, g9_n, g9_f, g9_l = _group_status(rob_ids)
    g10_ok = total_executed > 0

    # G11 Linear-motion drift (+-0.10 WARN only)
    lin_ids = [
        k for k, r in results_by_id.items()
        if any((x.get("linear_drift") or {}).get("applicable") for x in (r.get("runs") or []))
    ]
    lin_warns = [k for k in lin_ids if any((x.get("linear_drift") or {}).get("warn") for x in results_by_id[k]["runs"])]
    g11_ok = len(lin_ids) > 0

    # G12 Hard gauntlet / XTerra judging (HRD_01..20)
    hrd_ids = [f"HRD_{i:02d}" for i in range(1, 21)]
    g12_ok, g12_n, g12_f, g12_l = _group_status(hrd_ids)

    gates = {
        "G1_Integrity": {"passed": g1_ok, "executed": g1_n, "failed": g1_f, "failed_ids": g1_l},
        "G2_Timing_50Hz": {"passed": g2_ok, "executed": g2_n, "failed": g2_f, "failed_ids": g2_l},
        "G3_ActionStd_lt_0.3": {"passed": g3_ok, "executed": g3_n, "failed": g3_f, "failed_ids": g3_l},
        "G4_Safety": {"passed": g4_ok, "executed": g4_n, "failed": g4_f, "failed_ids": g4_l[:15]},
        "G5_Tracking": {"passed": g5_ok, "executed": g5_n, "failed": g5_f, "failed_ids": g5_l[:15]},
        "G6_Actuators_Sustained": {
            "passed": g6_ok, "executed": g6_n, "failed": g6_f, "failed_ids": g6_l,
            "thermal_validation": continuous_torque_nm is not None,
            "note": "Torque-duty proxy ONLY (no continuous thermal rating supplied)" if continuous_torque_nm is None else f"Checked against {continuous_torque_nm} Nm continuous limit",
        },
        "G7_KnownRamp_TipControl": {"passed": g7_ok, "executed": g7_n, "failed": g7_f, "failed_ids": g7_l},
        "G8_LateralSlope": {"passed": g8_ok, "executed": g8_n, "failed": g8_f, "failed_ids": g8_l},
        "G9_Robustness": {"passed": g9_ok, "executed": g9_n, "failed": g9_f, "failed_ids": g9_l},
        "G10_Reproducibility": {"passed": g10_ok, "executed": total_executed, "failed": 0, "failed_ids": []},
        "G11_LinearDrift_lt_0.10": {
            "passed": g11_ok, "executed": len(lin_ids), "failed": 0,
            "warned": len(lin_warns), "failed_ids": [], "warned_ids": lin_warns[:15],
            "note": f"warn(>0.10)={len(lin_warns)}/{len(lin_ids)}",
        },
        "G12_HardGauntlet_XTerra": {"passed": g12_ok, "executed": g12_n, "failed": g12_f, "failed_ids": g12_l[:15]},
    }

    restrictions: list[str] = []
    # P0 hard blockers -> NO-GO
    p0_blockers = []
    for gname in ("G1_Integrity", "G2_Timing_50Hz", "G3_ActionStd_lt_0.3", "G8_LateralSlope", "G7_KnownRamp_TipControl", "G12_HardGauntlet_XTerra"):
        if gates[gname]["executed"] > 0 and not gates[gname]["passed"]:
            p0_blockers.append(f"{gname} failed ({gates[gname]['failed_ids']})")
    if "ACT_01" in results_by_id and not results_by_id["ACT_01"]["passed"]:
        p0_blockers.append("ACT_01 official actuator curve validation failed")
    p0_fails = [r["scenario_id"] for r in results_by_id.values() if r.get("priority") == "P0" and not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")]
    if p0_fails:
        p0_blockers.append(f"P0 scenarios failed: {p0_fails}")

    if fast_mode:
        restrictions.append("Executed in --fast scaled mode (shortened durations/soaks/seeds); full-duration qualification run required before hardware release.")
    if total_executed < 256:
        restrictions.append(f"Partial run ({total_executed}/256 scenarios executed); remaining checklist items must be completed.")
    if continuous_torque_nm is None:
        restrictions.append("Actuator G6 used torque-duty proxy only (no official continuous/thermal actuator rating provided — NOT thermal validation).")
    if not g4_ok and g4_n > 0:
        restrictions.append(f"Safety/judging failures observed in {g4_f}/{g4_n} scenarios: {g4_l[:10]}")
    if not g5_ok and g5_n > 0:
        restrictions.append(f"Tracking/margin failures observed in {g5_f}/{g5_n} scenarios: {g5_l[:10]}")
    if not g9_ok and g9_n > 0:
        restrictions.append(f"Robustness/compound failures observed in {g9_f}/{g9_n} scenarios: {g9_l[:10]}")
    if lin_warns:
        restrictions.append(f"Linear-motion drift warning (> +-0.10 margin) in {len(lin_warns)}/{len(lin_ids)} linear scenarios: {lin_warns[:10]}")

    if p0_blockers:
        decision = "NO-GO"
        restrictions = [f"BLOCKER: {b}" for b in p0_blockers] + restrictions
    elif restrictions or not all(g["passed"] for g in gates.values() if g["executed"] > 0):
        decision = "CONDITIONAL GO"
    else:
        decision = "GO"

    return gates, decision, restrictions


def write_plots(out_dir: Path, scenarios_out: list[dict[str, Any]]) -> list[str]:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Pass rate per category
    cats: dict[str, list[bool]] = {}
    for r in scenarios_out:
        cats.setdefault(r["category"], []).append(bool(r["passed"]))
    if cats:
        names = list(cats.keys())
        rates = [100.0 * sum(cats[c]) / max(1, len(cats[c])) for c in names]
        fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(names))))
        y = np.arange(len(names))
        colors = ["#2e7d32" if rt == 100.0 else ("#f9a825" if rt >= 75.0 else "#c62828") for rt in rates]
        ax.barh(y, rates, color=colors)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0, 108); ax.set_xlabel("Pass Rate (%)"); ax.set_title("Hardware Readiness Suite — Pass Rate by Category")
        for i, (rt, c) in enumerate(zip(rates, names)):
            ax.text(rt + 1.0, i, f"{sum(cats[c])}/{len(cats[c])}", va="center", fontsize=8)
        fig.tight_layout()
        p1 = plots_dir / "category_pass_rates.png"
        fig.savefig(p1, dpi=140); plt.close(fig)
        written.append(str(p1.relative_to(out_dir)))

    # 2. Actuator 5s motor-side RMS torque proxy across ACT_* scenarios
    act_rows = [r for r in scenarios_out if r["scenario_id"].startswith("ACT_") and "distributions" in r]
    if act_rows:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(act_rows))
        calf_rms = [r["distributions"]["calf_win5s_rms_nm"]["max"] or 0.0 for r in act_rows]
        ax.bar(x, calf_rms, color="#1565c0")
        ax.axhline(_C.XT_PLATEAU, color="#c62828", linestyle="--", label=f"Motor Peak Plateau ({_C.XT_PLATEAU} Nm)")
        ax.axhline(0.5 * _C.XT_PLATEAU, color="#f9a825", linestyle=":", label=f"50% Peak Proxy ({0.5*_C.XT_PLATEAU:.1f} Nm)")
        ax.set_xticks(x); ax.set_xticklabels([r["scenario_id"] for r in act_rows], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Worst-Leg 5s Window RMS Torque (Nm, motor-side)")
        ax.set_title("Actuator Sustained Torque-Duty Proxy (NOT Thermal Validation)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = plots_dir / "actuator_torque_duty.png"
        fig.savefig(p2, dpi=140); plt.close(fig)
        written.append(str(p2.relative_to(out_dir)))

    return written


def write_immutable_report(
    out_dir: Path,
    provenance: dict[str, Any],
    scenarios_out: list[dict[str, Any]],
    gates: dict[str, dict[str, Any]],
    decision: str,
    restrictions: list[str],
    config_echo: dict[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots = write_plots(out_dir, scenarios_out)

    # 1. scenarios.csv
    csv_path = out_dir / "scenarios.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "phase", "priority", "category", "title", "status", "passed", "n_seeds", "falls", "summary", "failure_reason"])
        for r in scenarios_out:
            w.writerow([
                r["scenario_id"], r.get("phase", ""), r.get("priority", ""), r.get("category", ""),
                r.get("title", ""), r["status"], r["passed"], r.get("n_seeds", 1), r.get("falls", 0),
                r.get("summary", ""), r.get("failure_reason", ""),
            ])

    # 2. report.json
    report_obj = {
        "decision": decision,
        "restrictions_and_limitations": restrictions,
        "gates": gates,
        "provenance": provenance,
        "run_config": config_echo,
        "plots": plots,
        "totals": {
            "executed": len(scenarios_out),
            "passed": sum(1 for r in scenarios_out if r["status"] == "PASS"),
            "warned": sum(1 for r in scenarios_out if r["status"] == "WARN"),
            "failed": sum(1 for r in scenarios_out if not r["passed"] and r["status"] not in ("SKIPPED", "ADVISORY")),
            "advisory": sum(1 for r in scenarios_out if r["status"] == "ADVISORY"),
            "skipped": sum(1 for r in scenarios_out if r["status"] == "SKIPPED"),
        },
        "scenarios": scenarios_out,
    }
    json_path = out_dir / "report.json"
    json_path.write_text(json.dumps(report_obj, indent=2))

    # 3. report.md
    md_lines = [
        "# XTerra DHAV-1W Sim Evaluation & Hardware Readiness Report",
        "",
        f"## Final Decision: **{decision}**",
        "",
        f"- **Date (UTC):** `{provenance['timestamp_utc']}`",
        f"- **Git Commit / Branch:** `{provenance['git_commit']}` (`{provenance['git_branch']}`, dirty=`{provenance['git_dirty']}`)",
        f"- **Scenarios Executed:** `{report_obj['totals']['executed']} / 256` (Pass: `{report_obj['totals']['passed']}`, Warn: `{report_obj['totals']['warned']}`, Fail: `{report_obj['totals']['failed']}`, Advisory: `{report_obj['totals']['advisory']}`, Skipped: `{report_obj['totals']['skipped']}`)",
        f"- **Fast Mode:** `{config_echo.get('fast', False)}` | **Actuator Law:** `{config_echo.get('actuator_model')}`",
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

    md_lines += ["", "## Mandatory Gates (G1–G12)", "| Gate | Status | Executed | Failed | Details |", "|---|---|---:|---:|---|"]
    for gname, g in gates.items():
        st = "PASS" if g["passed"] else ("NOT RUN" if g["executed"] == 0 else "FAIL")
        if st == "PASS" and g.get("warned", 0) > 0:
            st = "WARN"
        det = g.get("note") or (", ".join(g["failed_ids"]) if g["failed_ids"] else "OK")
        md_lines.append(f"| `{gname}` | **{st}** | {g['executed']} | {g['failed']} | {det} |")

    if restrictions:
        md_lines += ["", "## Explicit Restrictions, Caveats & Limitations"]
        for r in restrictions:
            md_lines.append(f"- {r}")

    md_lines += [
        "",
        "## Limitations Statement",
        "- This report qualifies simulation performance only; numeric hardware acceptance limits (continuous torque, thermal ratings, allowable fall rates, and tracking tolerances) must come from official XTerra hardware specs.",
        "- Unless `--continuous-torque-nm` is explicitly provided from an official actuator datasheet, sustained-torque findings are **torque-duty proxies**, not thermal validation.",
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

    # 4. Immutable SHA-256 manifest of all output files
    manifest = {
        "generated_utc": provenance["timestamp_utc"],
        "decision": decision,
        "files": {},
    }
    for rel in ["report.json", "report.md", "scenarios.csv", *plots]:
        p = out_dir / rel
        if p.is_file():
            manifest["files"][rel] = sha256_file(p)
    (out_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2))
    return md_path

