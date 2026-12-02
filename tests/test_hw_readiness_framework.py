"""Unit and integration tests for the calibrated DHAV-1W hw_readiness evaluation suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from train.eval.hw_readiness.contact_monitor import (
    classify_contact_pair,
    score_contact_severity,
)
from train.eval.hw_readiness.contracts import load_yaml_permissive
from train.eval.hw_readiness.fall_detector import (
    FALL_CONFIRMED,
    NEAR_FALL,
    NOMINAL,
    RECOVERED,
    TRANSIENT_INSTABILITY,
    UNRECOVERABLE,
    FallDetector,
)
from train.eval.hw_readiness.gates_report import (
    aggregate_sim_runs,
    evaluate_gates,
    write_immutable_report,
)
from train.eval.hw_readiness.scenarios import EXPECTED_CATEGORY_COUNTS, build_all_scenarios
from train.eval.hw_readiness.sim_engine import run_single_rollout
from train.eval.hw_readiness.thresholds import ThresholdConfig, default_contact_pair_rules


REPO = Path(__file__).resolve().parents[1]
POLICY_PT = REPO / "submission" / "final.pt"
DEPLOY_YAML = REPO / "submission" / "deploy.yaml"


def _dummy_state(z: float = 0.42) -> dict:
    return {"pos": [0.0, 0.0, z], "vel": [1.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]}


# --------------------------------------------------------------------------- #
# 1. Thresholds & Provenance
# --------------------------------------------------------------------------- #
def test_threshold_config_provenance_and_overrides():
    cfg = ThresholdConfig()
    rep = cfg.calibration_report()
    assert rep["threshold_config_version"] == cfg.version
    assert len(rep["thresholds"]) >= 20
    assert len(rep["contact_pair_rules"]) >= 5
    # Test non-destructive JSON override
    cfg2 = ThresholdConfig.from_overrides({"obstacle_minor_max_fn_n": 180.0, "major_collision_is_hard_fail": False})
    assert cfg2.val("obstacle_minor_max_fn_n") == 180.0
    assert cfg2.val("major_collision_is_hard_fail") is False
    # Invalid key rejected loudly
    with pytest.raises(KeyError):
        ThresholdConfig.from_overrides({"nonexistent_threshold_key": 1.0})


# --------------------------------------------------------------------------- #
# 2. Multi-signal FallDetector
# --------------------------------------------------------------------------- #
def test_fall_detector_transient_instability_and_recovery():
    cfg = ThresholdConfig()
    fd = FallDetector("T_TRANSIENT", 0, cfg)
    dt = 0.02
    # Nominal settle + brief 0.10s excursion to 24 deg (above instability_tilt_deg=20, below near_fall=32)
    t = 0.0
    for _ in range(30):
        assert not fd.update(t, dt, 2.0, 3.0, 3.0, 0.43, 0.2, 4, 0.10, False, _dummy_state())
        t += dt
    for _ in range(5):
        assert not fd.update(t, dt, 24.0, 5.0, 24.0, 0.40, 2.0, 3, 0.05, False, _dummy_state(0.40))
        t += dt
    # Hold calm recovery for 0.70s (> recover_hold_s=0.50s)
    for _ in range(35):
        assert not fd.update(t, dt, 3.0, 2.0, 3.0, 0.42, 0.3, 4, 0.10, False, _dummy_state())
        t += dt
    summary = fd.finalize(t, _dummy_state())
    assert not summary["fall_confirmed"]
    assert not summary["unrecoverable"]
    assert summary["final_classification"] == RECOVERED
    assert summary["recovered"] is True
    assert not summary["had_near_fall"]
    assert summary["had_transient_instability"] is True
    classes = [e["classification"] for e in summary["events"]]
    assert TRANSIENT_INSTABILITY in classes and RECOVERED in classes


def test_fall_detector_near_fall_recovered():
    cfg = ThresholdConfig()
    fd = FallDetector("T_NEAR", 0, cfg)
    dt = 0.02
    t = 0.0
    for _ in range(25):
        fd.update(t, dt, 1.0, 1.0, 1.0, 0.43, 0.1, 4, 0.10, False, _dummy_state())
        t += dt
    # Brief severe excursion: 40 deg for 0.10s (< fall_severe_tilt_persist_s=0.25s)
    for _ in range(5):
        fd.update(t, dt, 40.0, 10.0, 40.0, 0.34, 3.2, 2, 0.01, False, _dummy_state(0.34))
        t += dt
    for _ in range(40):
        fd.update(t, dt, 2.0, 2.0, 2.0, 0.42, 0.2, 4, 0.10, False, _dummy_state())
        t += dt
    summary = fd.finalize(t, _dummy_state())
    assert summary["final_classification"] == RECOVERED
    assert summary["had_near_fall"] is True
    assert not summary["fall_confirmed"]
    classes = [e["classification"] for e in summary["events"]]
    assert NEAR_FALL in classes and RECOVERED in classes


def test_fall_detector_confirmed_fall_irreversible():
    cfg = ThresholdConfig()
    fd = FallDetector("T_CONFIRM", 0, cfg)
    dt = 0.02
    t = 0.0
    for _ in range(25):
        fd.update(t, dt, 1.0, 1.0, 1.0, 0.43, 0.1, 4, 0.10, False, _dummy_state())
        t += dt
    # Persistent hard tilt >= 70 deg for >= 0.04s -> FALL_CONFIRMED
    latched = False
    for _ in range(5):
        latched = fd.update(t, dt, 72.0, 5.0, 72.0, 0.25, 4.0, 1, -0.05, False, _dummy_state(0.25))
        t += dt
    assert latched is True
    # Even if robot bounces upright for 2 seconds later, FALL_CONFIRMED MUST NOT clear
    for _ in range(100):
        assert fd.update(t, dt, 1.0, 1.0, 1.0, 0.43, 0.1, 4, 0.10, False, _dummy_state()) is True
        t += dt
    summary = fd.finalize(t, _dummy_state())
    assert summary["fall_confirmed"] is True
    assert summary["final_classification"] == FALL_CONFIRMED
    assert summary["recovered"] is False


def test_fall_detector_unrecoverable_at_end():
    cfg = ThresholdConfig()
    fd = FallDetector("T_UNREC", 0, cfg)
    dt = 0.02
    t = 0.0
    for _ in range(25):
        fd.update(t, dt, 1.0, 1.0, 1.0, 0.43, 0.1, 4, 0.10, False, _dummy_state())
        t += dt
    # Ends still tilted at 36 deg (< 0.25s persistence, never returned to calm)
    for _ in range(8):
        fd.update(t, dt, 36.0, 0.0, 36.0, 0.36, 2.5, 2, 0.02, False, _dummy_state(0.36))
        t += dt
    summary = fd.finalize(t, _dummy_state(0.36))
    assert not summary["fall_confirmed"]
    assert summary["unrecoverable"] is True
    assert summary["final_classification"] == UNRECOVERABLE


# --------------------------------------------------------------------------- #
# 3. ContactMonitor Pair Classification & Severity Scoring
# --------------------------------------------------------------------------- #
def test_contact_pair_classification_rules():
    rules = default_contact_pair_rules()
    # Intended wheel-ground and wheel-obstacle
    c1 = classify_contact_pair("FL_wheel_collision", "floor", 5, 0, rules)
    assert c1.category == "INTENDED" and c1.base_severity == "INTENDED" and not c1.is_self_contact
    c2 = classify_contact_pair("obs_1", "RR_wheel_collision", 0, 17, rules)
    assert c2.category == "INTENDED" and c2.base_severity == "INTENDED"

    # Prohibited self-collision: same-leg hip <-> calf (SLP_06 bug) and trunk <-> thigh
    c3 = classify_contact_pair("FL_hip_collision", "FL_calf_collision3", 2, 4, rules)
    assert c3.is_self_contact and c3.category == "PROHIBITED_SELF"
    c4 = classify_contact_pair("trunk_front_left_collision", "FL_thigh_collision", 1, 3, rules)
    assert c4.is_self_contact and c4.is_chassis

    # Chassis/trunk vs world
    c5 = classify_contact_pair("trunk_collision", "floor", 1, 0, rules)
    assert c5.is_chassis and c5.category == "CHASSIS_IMPACT" and not c5.is_self_contact
    c6 = classify_contact_pair("trunk_front_right_collision", "bar_obs", 1, 0, rules)
    assert c6.is_chassis and c6.category == "CHASSIS_IMPACT"

    # Leg bracket vs obstacle vs ground
    c7 = classify_contact_pair("FR_calf_collision3", "d10_blk_5", 6, 0, rules)
    assert c7.category == "OBSTACLE_LEG_IMPACT" and c7.is_obstacle
    c8 = classify_contact_pair("RL_thigh_collision", "floor", 10, 0, rules)
    assert c8.category == "LEG_GROUND_IMPACT" and not c8.is_obstacle


def test_contact_severity_discriminates_harmless_vs_impact():
    cfg = ThresholdConfig()
    rules = default_contact_pair_rules()
    leg_obs = classify_contact_pair("FR_calf_collision3", "d10_blk_3", 6, 0, rules)

    # Brief gentle foot graze (45 N, 0.25 Ns, 0.008 s, 1 deg tilt) -> MINOR
    sev1, dest1, _ = score_contact_severity(leg_obs, peak_fn=45.0, normal_impulse=0.25, duration_s=0.008, delta_tilt_deg=1.0, repeat_count=1, cfg=cfg)
    assert sev1 == "MINOR" and not dest1

    # Moderate obstacle strike (160 N, 1.8 Ns, 0.02 s) -> MAJOR
    sev2, _, _ = score_contact_severity(leg_obs, peak_fn=160.0, normal_impulse=1.8, duration_s=0.02, delta_tilt_deg=3.0, repeat_count=1, cfg=cfg)
    assert sev2 == "MAJOR"

    # High-energy 1-step severe impact (429 N like HRD_04) -> CRITICAL
    sev3, dest3, _ = score_contact_severity(leg_obs, peak_fn=429.2, normal_impulse=6.0, duration_s=0.015, delta_tilt_deg=12.0, repeat_count=1, cfg=cfg)
    assert sev3 == "CRITICAL" and dest3

    # Self-collision hip<->calf 479 N slam -> CRITICAL
    self_cls = classify_contact_pair("FL_hip_collision", "FL_calf_collision3", 2, 4, rules)
    sev4, _, _ = score_contact_severity(self_cls, peak_fn=479.1, normal_impulse=4.5, duration_s=0.01, delta_tilt_deg=4.0, repeat_count=1, cfg=cfg)
    assert sev4 == "CRITICAL"


# --------------------------------------------------------------------------- #
# 4. Registry & No Unjustified Advisory Masking
# --------------------------------------------------------------------------- #
def test_scenario_registry_315_no_masking():
    deploy_cfg = load_yaml_permissive(DEPLOY_YAML) if DEPLOY_YAML.is_file() else {"commands": {"ranges": {"lin_vel_x": [-1.5, 5.5]}}}
    entries = build_all_scenarios(deploy_cfg, actuator_model="xterra2026")
    assert len(entries) == 315
    assert sum(EXPECTED_CATEGORY_COUNTS.values()) == 315
    assert len(EXPECTED_CATEGORY_COUNTS) == 27
    by_id = {e.scenario_id: e for e in entries}
    assert len(by_id) == 315
    for critical_id in ("SLP_05", "SLP_06", "TIP_08", "CMP_09"):
        assert by_id[critical_id].sim_spec is not None
        assert by_id[critical_id].sim_spec.advisory_only is False


# --------------------------------------------------------------------------- #
# 5. Gates & Report Totals Consistency + Verdict Semantics
# --------------------------------------------------------------------------- #
def _mock_rec(sid: str, status: str, priority: str = "P1", fell: bool = False) -> dict:
    passed = status in ("PASS", "WARN", "ADVISORY", "SKIPPED")
    return {
        "scenario_id": sid,
        "title": sid,
        "category": "TestCat",
        "phase": "A" if sid.startswith(("INT_", "TIM_", "STD_")) else "G",
        "priority": priority,
        "passed": passed,
        "status": status,
        "summary": "mock",
        "failure_reason": "" if status == "PASS" else "mock_reason",
        "n_seeds": 1,
        "falls": 1 if fell else 0,
    }


def test_gates_verdicts_and_mutually_exclusive_totals(tmp_path: Path):
    cfg = ThresholdConfig()
    # WARN must NEVER fail or inflate failed count
    r_map = {
        "INT_01": _mock_rec("INT_01", "PASS", "P0"),
        "TIM_01": _mock_rec("TIM_01", "PASS", "P0"),
        "STD_01": _mock_rec("STD_01", "WARN", "P1"),
        "HRD_01": _mock_rec("HRD_01", "WARN", "P0"),
    }
    gates, dec_partial, _ = evaluate_gates(r_map, len(r_map), 315, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
    assert dec_partial == "INCOMPLETE"
    assert gates["G3_StdDiagnostic"]["failed"] == 0 and gates["G3_StdDiagnostic"]["warned"] == 1

    # Full pass with caveat -> CONDITIONAL_PASS
    gates2, dec_cond, _ = evaluate_gates(r_map, 315, 315, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
    assert dec_cond == "CONDITIONAL_PASS"

    # Full pass without warnings/fast/no-thermal -> SAFETY_PASS
    clean_map = {"INT_01": _mock_rec("INT_01", "PASS", "P0"), "TIM_01": _mock_rec("TIM_01", "PASS", "P0")}
    _, dec_clean, _ = evaluate_gates(clean_map, 2, 2, fast_mode=False, continuous_torque_nm=18.0, thresholds=cfg)
    assert dec_clean == "SAFETY_PASS"

    # Failure -> SAFETY_FAIL
    r_fail = dict(r_map)
    fail_rec = _mock_rec("HRD_01", "FAIL", "P0", fell=True)
    fail_rec["detailed_diagnostics"] = [
        {
            "seed": 0,
            "status": "FAIL",
            "fall_classification": "FALL_CONFIRMED",
            "t_fall": 2.4,
            "peak_tilt_deg": 72.1,
            "min_height_m": 0.13,
            "scenario_params": {"terrain": "dense_10cm:24"},
            "top_collisions": [
                {
                    "severity": "CRITICAL",
                    "category": "OBSTACLE_LEG_IMPACT",
                    "geom_a": "FR_calf_collision3",
                    "body_a": "FR_calf_link",
                    "geom_b": "d10_blk_5",
                    "body_b": "world",
                    "t_start": 2.1,
                    "n_steps": 4,
                    "duration_s": 0.008,
                    "contact_pos": [1.0, -0.2, 0.09],
                    "peak_normal_force_N": 420.0,
                    "normal_impulse_Ns": 3.1,
                }
            ],
        }
    ]
    r_fail["HRD_01"] = fail_rec
    _, dec_fail, _ = evaluate_gates(r_fail, 4, 315, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
    assert dec_fail == "SAFETY_FAIL"

    # Verify all 10 output files & mutually exclusive totals
    prov = {"timestamp_utc": "2026-01-01T00:00:00Z", "git_commit": "abc", "git_branch": "test", "git_dirty": False, "artifacts": {}}
    dummy_entries = [type("E", (), {"phase": "A", "category": "TestCat", "scenario_id": k})() for k in r_fail]
    bnd = {"note": "test boundary", "axes": [{"axis_id": "BND_OBS_HEIGHT", "name": "obs", "unit": "m", "boundary_value": 0.15, "status": "VALIDATED", "validation_passes": 3, "validation_seeds": 3, "first_failing_value": 0.16, "first_failure_reason": "CRITICAL"}]}
    write_immutable_report(
        tmp_path, prov, list(r_fail.values()), dummy_entries, gates, dec_fail, ["blocker"], {"fast": False}, cfg,
        baseline_report={"decision": "NO-GO", "scenarios": [{"scenario_id": "INT_01", "passed": True, "status": "PASS"}]},
        boundary_results=bnd,
    )
    rep = json.loads((tmp_path / "report.json").read_text())
    t = rep["totals"]
    assert t["passed"] + t["warned"] + t["failed"] + t["advisory"] + t["skipped"] == t["executed"]
    assert t["warned"] == 1 and t["failed"] == 1 and t["passed"] == 2
    for fname in (
        "report.md", "report.json", "scenarios.csv", "collision_events.json", "fall_events.json",
        "threshold_calibration.json", "scenario_coverage.json", "regression_comparison.json", "manifest_sha256.json",
    ):
        assert (tmp_path / fname).is_file(), f"Missing output file {fname}"


# --------------------------------------------------------------------------- #
# 6. Live MuJoCo Integration (Determinism + REC_09 NaN Failsafe)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (POLICY_PT.is_file() and DEPLOY_YAML.is_file()), reason="submission artifacts not present")
def test_live_mujoco_determinism_and_nan_failsafe():
    deploy_cfg = load_yaml_permissive(DEPLOY_YAML)
    entries = {e.scenario_id: e for e in build_all_scenarios(deploy_cfg)}
    cfg = ThresholdConfig()

    spec_rec9 = entries["REC_09"].sim_spec
    assert spec_rec9 is not None
    r_nan = run_single_rollout(spec_rec9, 0, POLICY_PT, DEPLOY_YAML, fast=True, thresholds=cfg)
    assert r_nan["runtime"]["nan_inf_faults"] == 1
    assert r_nan["passed"] is True

    spec_cmd = entries["CMD_01"].sim_spec
    assert spec_cmd is not None
    r1 = run_single_rollout(spec_cmd, 7, POLICY_PT, DEPLOY_YAML, fast=True, thresholds=cfg)
    r2 = run_single_rollout(spec_cmd, 7, POLICY_PT, DEPLOY_YAML, fast=True, thresholds=cfg)
    assert r1["status"] == r2["status"]
    assert r1["fall_analysis"]["final_classification"] == r2["fall_analysis"]["final_classification"]
    assert r1["tracking"]["vx"]["rmse"] == r2["tracking"]["vx"]["rmse"]

