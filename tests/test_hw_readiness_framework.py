"""Unit and integration tests for the calibrated DHAV-1W hw_readiness evaluation suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from train.eval.hw_readiness.contact_monitor import (
    ContactMonitor,
    _is_permitted_mechanical_pair,
    audit_robot_collision_geometry,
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
def test_scenario_registry_expanded_no_masking():
    deploy_cfg = load_yaml_permissive(DEPLOY_YAML) if DEPLOY_YAML.is_file() else {"commands": {"ranges": {"lin_vel_x": [-1.5, 5.5]}}}
    entries = build_all_scenarios(deploy_cfg, actuator_model="xterra2026")
    assert len(entries) == 475
    assert sum(EXPECTED_CATEGORY_COUNTS.values()) == 475
    assert len(EXPECTED_CATEGORY_COUNTS) == 34
    by_id = {e.scenario_id: e for e in entries}
    assert len(by_id) == 475
    for critical_id in (
        "SLP_05", "SLP_06", "TIP_08", "CMP_09", "RPO_17", "RPO_20", "RPO_23",
        "RMP_16", "RMP_23", "RMP_26", "LAT_13", "TRQ_04", "CMB_01", "ADV_01", "ADV_21", "ADV_23",
    ):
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
    gates, dec_partial, _ = evaluate_gates(r_map, len(r_map), 475, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
    assert dec_partial == "INCOMPLETE"
    assert gates["G3_StdDiagnostic"]["failed"] == 0 and gates["G3_StdDiagnostic"]["warned"] == 1

    # Full pass with caveat -> CONDITIONAL_PASS
    gates2, dec_cond, _ = evaluate_gates(r_map, 475, 475, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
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
    _, dec_fail, _ = evaluate_gates(r_fail, 4, 475, fast_mode=False, continuous_torque_nm=None, thresholds=cfg)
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
        "report.md", "report.json", "scenarios.csv", "collision_events.json",
        "self_collision_events.csv", "collision_events.csv", "external_contacts_diagnostic.json",
        "self_collision_report.md", "failures_compilation.md",
        "fall_events.json", "threshold_calibration.json", "scenario_coverage.json",
        "regression_comparison.json", "manifest_sha256.json",
    ):
        assert (tmp_path / fname).is_file(), f"Missing output file {fname}"


# --------------------------------------------------------------------------- #
# 7. Section 8 Strict Self-Collision Unit Tests (1..14)
# --------------------------------------------------------------------------- #
def test_self_collision_ignores_external_and_permitted_contacts():
    rules = default_contact_pair_rules()
    # 1. Foot-ground contact ignored by self-collision
    c_foot = classify_contact_pair("FR_calf_collision3", "floor", 8, 0, rules)
    assert not c_foot.is_self_contact and c_foot.category == "LEG_GROUND_IMPACT"
    # 2. Wheel-ground contact ignored
    c_wheel = classify_contact_pair("FL_wheel_collision", "floor", 5, 0, rules)
    assert not c_wheel.is_self_contact and c_wheel.category == "INTENDED"
    # 3. Calf-obstacle contact ignored by self-collision
    c_obs = classify_contact_pair("FL_calf_collision3", "d10_blk_1", 4, 0, rules)
    assert not c_obs.is_self_contact and c_obs.category == "OBSTACLE_LEG_IMPACT"
    # 4. Trunk-ground contact ignored by self-collision
    c_trunk_gnd = classify_contact_pair("trunk_front_left_collision", "floor", 1, 0, rules)
    assert not c_trunk_gnd.is_self_contact and c_trunk_gnd.category == "CHASSIS_IMPACT"
    # 8. Explicitly permitted adjacent mechanical contacts ignored
    for ga, gb, ba, bb in [
        ("trunk_collision", "FL_hip_collision", 1, 2),
        ("FL_hip_collision", "FL_thigh_collision1", 2, 3),
        ("FL_thigh_collision2", "FL_calf_collision1", 3, 4),
        ("FL_calf_collision3", "FL_wheel_collision", 4, 5),
        ("trunk_collision", "trunk_front_left_collision", 1, 1),
    ]:
        c_perm = classify_contact_pair(ga, gb, ba, bb, rules)
        assert not c_perm.is_self_contact
        assert c_perm.category == "PERMITTED_MECHANICAL"
        assert c_perm.base_severity == "INTENDED"


def test_self_collision_detects_prohibited_robot_pairs():
    rules = default_contact_pair_rules()
    # 5. Trunk-to-leg and trunk-to-wheel detected
    c_tl = classify_contact_pair("trunk_front_left_collision", "FL_thigh_collision1", 1, 3, rules)
    assert c_tl.is_self_contact and c_tl.category == "PROHIBITED_SELF" and c_tl.sub_category == "SELF_TRUNK_LEG"
    c_tw = classify_contact_pair("trunk_collision", "RR_wheel_collision", 1, 17, rules)
    assert c_tw.is_self_contact and c_tw.category == "PROHIBITED_SELF" and c_tw.sub_category == "SELF_TRUNK_WHEEL"

    # 6. Cross-leg contact (LR, FR, wheel-wheel) detected
    c_lr = classify_contact_pair("FL_calf_collision2", "FR_calf_collision2", 4, 8, rules)
    assert c_lr.is_self_contact and c_lr.sub_category == "SELF_CROSS_LEG_LR"
    c_fr = classify_contact_pair("FL_calf_collision3", "RL_thigh_collision1", 4, 11, rules)
    assert c_fr.is_self_contact and c_fr.sub_category == "SELF_CROSS_LEG_FR"
    c_ww = classify_contact_pair("FL_wheel_collision", "FR_wheel_collision", 5, 9, rules)
    assert c_ww.is_self_contact and c_ww.sub_category == "SELF_WHEEL_WHEEL"

    # 7. Prohibited same-leg contacts detected (hip<->calf, hip<->wheel, thigh<->wheel)
    c_hc = classify_contact_pair("FL_hip_collision", "FL_calf_collision3", 2, 4, rules)
    assert c_hc.is_self_contact and c_hc.sub_category == "SELF_SAME_LEG_HIP_CALF"
    c_hw = classify_contact_pair("FR_hip_collision", "FR_wheel_collision", 6, 9, rules)
    assert c_hw.is_self_contact and c_hw.sub_category == "SELF_SAME_LEG_HIP_WHEEL"
    c_tw2 = classify_contact_pair("RL_thigh_collision1", "RL_wheel_collision", 11, 13, rules)
    assert c_tw2.is_self_contact and c_tw2.sub_category == "SELF_SAME_LEG_THIGH_WHEEL"


def test_self_collision_severity_minor_high_impulse_sustained_and_fall():
    cfg = ThresholdConfig()
    rules = default_contact_pair_rules()
    cls_self = classify_contact_pair("FL_hip_collision", "FL_calf_collision3", 2, 4, rules)

    # 9. One-tick minor self-contact (<10 N, <0.10 Ns, <0.02 s) -> MINOR (warning, not FAIL)
    sev_min, _, _ = score_contact_severity(cls_self, peak_fn=6.0, normal_impulse=0.003, duration_s=0.0005, delta_tilt_deg=0.5, repeat_count=1, cfg=cfg)
    assert sev_min == "MINOR"

    # Major (10-50 N or 0.10-0.5 Ns) -> MAJOR
    sev_maj, _, _ = score_contact_severity(cls_self, peak_fn=25.0, normal_impulse=0.20, duration_s=0.008, delta_tilt_deg=1.0, repeat_count=1, cfg=cfg)
    assert sev_maj == "MAJOR"

    # 10. High-impulse self-collision (>= 0.5 Ns) -> CRITICAL fail even briefly
    sev_imp, _, _ = score_contact_severity(cls_self, peak_fn=40.0, normal_impulse=0.65, duration_s=0.005, delta_tilt_deg=2.0, repeat_count=1, cfg=cfg)
    assert sev_imp == "CRITICAL"

    # 11. Sustained self-collision (>= 0.02 s even at low force 15 N) -> CRITICAL
    sev_sus, _, _ = score_contact_severity(cls_self, peak_fn=15.0, normal_impulse=0.30, duration_s=0.025, delta_tilt_deg=1.0, repeat_count=1, cfg=cfg)
    assert sev_sus == "CRITICAL"

    # 12. Self-collision-induced fall -> hard CRITICAL failure even at tiny force
    sev_fall, dest_fall, _ = score_contact_severity(cls_self, peak_fn=5.0, normal_impulse=0.01, duration_s=0.002, delta_tilt_deg=0.0, repeat_count=1, cfg=cfg, caused_fall=True)
    assert sev_fall == "CRITICAL" and dest_fall is True


def test_external_contacts_excluded_and_unique_episode_aggregation(tmp_path: Path):
    from train.eval.hw_readiness.gates_report import collect_events_bundles

    cfg = ThresholdConfig()
    assert cfg.val("collision_eval_mode") == "self_only"

    # 13 & 14. External obstacle/ground/trunk collisions do not fail G_SELF_COLLISION or inflate self totals
    ext_ev = {
        "geom_a": "FR_calf_collision3", "geom_b": "d10_blk_1",
        "body_a": "FR_calf_link", "body_b": "world",
        "category": "OBSTACLE_LEG_IMPACT", "sub_category": "EXT_LEG_OBSTACLE",
        "severity": "CRITICAL", "t_start": 2.0, "t_end": 2.05, "duration_s": 0.05,
        "n_steps": 100, "peak_normal_force_N": 900.0, "normal_impulse_Ns": 18.0,
        "repeat_count": 1, "caused_fall": False,
    }
    self_ev = {
        "geom_a": "FL_hip_collision", "geom_b": "FL_calf_collision3",
        "body_a": "FL_hip_link", "body_b": "FL_calf_link",
        "category": "PROHIBITED_SELF", "sub_category": "SELF_SAME_LEG_HIP_CALF",
        "severity": "CRITICAL", "t_start": 3.5, "t_end": 3.52, "duration_s": 0.02,
        "n_steps": 40, "peak_normal_force_N": 120.0, "normal_impulse_Ns": 1.2,
        "repeat_count": 1, "caused_fall": False,
    }
    sc_ext_only = {
        "scenario_id": "HRD_01", "title": "obs", "category": "Hard gauntlet", "phase": "G", "priority": "P0",
        "expect_fall": False, "passed": True, "status": "PASS", "failure_reason": "", "n_seeds": 1,
        "self_critical_collisions": 0, "self_major_collisions": 0, "self_minor_collisions": 0, "self_collision_induced_falls": 0,
        "runs": [{
            "seed": 0, "passed": True, "status": "PASS", "failure_reason": "",
            "collisions": {"critical_count": 0, "major_count": 0, "minor_count": 0, "intended_wheel_steps": 500, "events": []},
            "external_collisions_diagnostic": {"total_episodes": 1, "events": [ext_ev]},
            "fall_analysis": {"final_classification": "NOMINAL", "events": []},
            "outcome": {"expect_fall": False, "fell": False},
        }],
    }
    sc_self_fail = {
        "scenario_id": "SLP_06", "title": "self", "category": "Slopes", "phase": "D", "priority": "P0",
        "expect_fall": False, "passed": False, "status": "FAIL", "failure_reason": "CRITICAL_SELF_COLLISION", "n_seeds": 1,
        "self_critical_collisions": 1, "self_major_collisions": 0, "self_minor_collisions": 0, "self_collision_induced_falls": 0,
        "runs": [{
            "seed": 0, "passed": False, "status": "FAIL", "failure_reason": "CRITICAL_SELF_COLLISION",
            # Duplicate same episode inside events list to confirm deduplication (once per physical episode)
            "collisions": {"critical_count": 1, "major_count": 0, "minor_count": 0, "intended_wheel_steps": 500, "events": [self_ev, dict(self_ev)]},
            "external_collisions_diagnostic": {"total_episodes": 1, "events": [ext_ev]},
            "fall_analysis": {"final_classification": "NOMINAL", "events": []},
            "outcome": {"expect_fall": False, "fell": False},
        }],
    }

    # Check gate isolation when ONLY external obstacle scenario has hits -> G_SELF_COLLISION PASS
    gates_ext, dec_ext, _ = evaluate_gates({"HRD_01": sc_ext_only}, 1, 1, False, 20.0, cfg)
    assert gates_ext["G_SELF_COLLISION"]["passed"] is True
    assert gates_ext["G4_Safety"]["passed"] is True
    assert dec_ext == "SAFETY_PASS"

    # Check self-collision fails G_SELF_COLLISION & counts each episode exactly once
    gates_self, _, _ = evaluate_gates({"HRD_01": sc_ext_only, "SLP_06": sc_self_fail}, 2, 2, False, 20.0, cfg)
    assert gates_self["G_SELF_COLLISION"]["passed"] is False
    assert gates_self["G_SELF_COLLISION"]["failed_ids"] == ["SLP_06"]

    sc_sum, ext_sum, _ = collect_events_bundles([sc_ext_only, sc_self_fail], cfg)
    assert sc_sum["total_self_collision_episodes"] == 1
    assert sc_sum["critical_count"] == 1
    assert sc_sum["collision_free_rollout_pct"] == 50.0
    assert list(sc_sum["scenarios_with_self_collisions"].keys()) == ["SLP_06"]
    assert ext_sum["total_external_episodes"] == 2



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


# --------------------------------------------------------------------------- #
# 8. SCG_01..05, SLP_17, ACT_13 Braking Separation & Component Verdicts
# --------------------------------------------------------------------------- #
def test_scg_01_02_geometry_coverage_and_unmasked_pairs():
    import mujoco

    xml_path = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    audit = audit_robot_collision_geometry(model)
    assert audit["passed"] is True
    assert audit["total_bodies"] == 18
    assert audit["robot_bodies_count"] == 17
    assert audit["robot_bodies_without_collision_geom"] == []
    assert audit["robot_collision_geoms_count"] == 33
    assert audit["missing_trunk_geoms"] == []
    assert audit["total_robot_geom_pairs"] == 528
    assert audit["permitted_adjacent_pairs_count"] == 90
    assert audit["prohibited_self_pairs_count"] == 438
    assert audit["masked_prohibited_pairs"] == []
    assert audit["whitelisted_non_adjacent_pairs"] == []
    assert audit["excluded_parent_child_pairs"] == []

    parent_ids = [int(model.body_parentid[b]) for b in range(model.nbody)]
    rules = default_contact_pair_rules()
    dangerous_pairs = [
        ("trunk_collision", "FL_thigh_collision1", "base", "FL_thigh_link"),
        ("trunk_front_left_collision", "FL_calf_collision2", "base", "FL_calf_link"),
        ("trunk_collision", "RR_wheel_collision", "base", "RR_wheel"),
        ("FL_hip_collision", "FR_hip_collision", "FL_hip_link", "FR_hip_link"),
        ("FL_hip_collision", "FL_calf_collision3", "FL_hip_link", "FL_calf_link"),
        ("RL_thigh_collision1", "RL_wheel_collision", "RL_thigh_link", "RL_wheel"),
    ]
    for ga, gb, ba, bb in dangerous_pairs:
        ba_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ba)
        bb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bb)
        assert not _is_permitted_mechanical_pair(ga, gb, ba_id, bb_id, parent_ids=parent_ids)
        cls = classify_contact_pair(ga, gb, ba_id, bb_id, rules, parent_ids=parent_ids)
        assert cls.category == "PROHIBITED_SELF" and cls.is_self_contact


def test_scg_03_joint_limit_sweep_self_collision_detection():
    import mujoco
    import numpy as np

    xml_path = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    cfg = ThresholdConfig()

    fl_abd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FL_hip_joint")
    fl_hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FL_thigh_joint")
    fl_knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FL_calf_joint")

    # Sweep FL leg joints across MJCF limits and verify ContactMonitor classifies every hit as PROHIBITED_SELF
    seen_subcats: set[str] = set()
    test_poses = [
        (float(model.jnt_range[fl_abd, 0]), 0.86, float(model.jnt_range[fl_knee, 0])),   # trunk <-> thigh + cross-leg
        (float(model.jnt_range[fl_abd, 0]), 0.43, float(model.jnt_range[fl_knee, 1])),   # cross-leg calf + wheel-wheel
    ]
    for a, h, k in test_poses:
        cm = ContactMonitor(model, "SCG_03", 0, cfg)
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.80  # lift above ground so zero world contacts exist
        data.qpos[model.jnt_qposadr[fl_abd]] = float(a)
        data.qpos[model.jnt_qposadr[fl_hip]] = float(h)
        data.qpos[model.jnt_qposadr[fl_knee]] = float(k)
        mujoco.mj_forward(model, data)
        data.qvel[:] = 0.0
        mujoco.mj_step(model, data)
        cm.step(data, 0.002, _dummy_state(0.80), 0.0)
        eps = cm.finalize(fell=False, t_fall=None)
        for e in eps:
            assert e.category == "PROHIBITED_SELF"
            seen_subcats.add(e.sub_category)

    assert "SELF_TRUNK_LEG" in seen_subcats
    assert "SELF_CROSS_LEG_LR" in seen_subcats
    assert "SELF_WHEEL_WHEEL" in seen_subcats


def test_scg_04_05_severity_boundaries_and_deduplication():
    """Verify deterministic transitions at provisional self-collision severity boundaries."""
    cfg = ThresholdConfig()
    rules = default_contact_pair_rules()
    cls = classify_contact_pair("FL_hip_collision", "FL_calf_collision3", 2, 4, rules)

    # Force boundaries: 9.9 vs 10.0 N, 49.9 vs 50.0 N
    assert score_contact_severity(cls, 9.9, 0.05, 0.005, 0.0, 1, cfg)[0] == "MINOR"
    assert score_contact_severity(cls, 10.0, 0.05, 0.005, 0.0, 1, cfg)[0] == "MAJOR"
    assert score_contact_severity(cls, 49.9, 0.20, 0.005, 0.0, 1, cfg)[0] == "MAJOR"
    assert score_contact_severity(cls, 50.0, 0.05, 0.005, 0.0, 1, cfg)[0] == "CRITICAL"

    # Impulse boundaries: 0.099 vs 0.10 Ns, 0.499 vs 0.50 Ns
    assert score_contact_severity(cls, 5.0, 0.099, 0.005, 0.0, 1, cfg)[0] == "MINOR"
    assert score_contact_severity(cls, 5.0, 0.100, 0.005, 0.0, 1, cfg)[0] == "MAJOR"
    assert score_contact_severity(cls, 20.0, 0.499, 0.005, 0.0, 1, cfg)[0] == "MAJOR"
    assert score_contact_severity(cls, 5.0, 0.500, 0.005, 0.0, 1, cfg)[0] == "CRITICAL"

    # Duration boundaries: 19.5 ms vs 20.0 ms
    assert score_contact_severity(cls, 5.0, 0.05, 0.0195, 0.0, 1, cfg)[0] == "MINOR"
    assert score_contact_severity(cls, 5.0, 0.05, 0.0200, 0.0, 1, cfg)[0] == "CRITICAL"

    # Repeated contact: repeat=1 (MINOR) vs repeat=2 (MAJOR)
    assert score_contact_severity(cls, 5.0, 0.05, 0.005, 0.0, 1, cfg)[0] == "MINOR"
    assert score_contact_severity(cls, 5.0, 0.05, 0.005, 0.0, 2, cfg)[0] == "MAJOR"

    # Simultaneous exceedances + determinism
    res_sim1 = score_contact_severity(cls, 50.0, 0.50, 0.025, 15.0, 3, cfg, caused_fall=False)
    res_sim2 = score_contact_severity(cls, 50.0, 0.50, 0.025, 15.0, 3, cfg, caused_fall=False)
    assert res_sim1 == res_sim2 and res_sim1[0] == "CRITICAL"

    # Knockover REC_08 excluded from operational collision-free %; component verdicts distinct
    from train.eval.hw_readiness.gates_report import collect_events_bundles

    ko_ev = {
        "geom_a": "trunk_collision", "geom_b": "FL_calf_collision2",
        "body_a": "base", "body_b": "FL_calf_link",
        "category": "PROHIBITED_SELF", "sub_category": "SELF_TRUNK_LEG",
        "severity": "CRITICAL", "t_start": 2.4, "t_end": 2.6, "duration_s": 0.2,
        "n_steps": 100, "peak_normal_force_N": 400.0, "normal_impulse_Ns": 12.0,
        "repeat_count": 1, "caused_fall": True,
    }
    rec08_mock = {
        "scenario_id": "REC_08", "title": "knockover", "category": "Recovery/safety", "phase": "G", "priority": "P1",
        "expect_fall": True, "passed": True, "status": "PASS", "failure_reason": "", "n_seeds": 1, "falls": 1,
        "self_critical_collisions": 1, "self_major_collisions": 0, "self_minor_collisions": 0, "self_collision_induced_falls": 1,
        "verdicts": {"self_collision": "PASS", "fall_stability": "PASS", "braking_performance": "N/A", "overall": "PASS"},
        "runs": [{
            "seed": 0, "passed": True, "status": "PASS", "failure_reason": "",
            "collisions": {"critical_count": 1, "major_count": 0, "minor_count": 0, "intended_wheel_steps": 100, "events": [ko_ev, dict(ko_ev)]},
            "external_collisions_diagnostic": {"total_episodes": 0, "events": []},
            "fall_analysis": {"final_classification": "FALL_CONFIRMED", "events": []},
            "outcome": {"expect_fall": True, "fell": True},
        }],
    }
    op_clean = {
        "scenario_id": "ACT_13", "title": "brake", "category": "Actuator", "phase": "E", "priority": "P1",
        "expect_fall": False, "passed": False, "status": "FAIL", "failure_reason": "BRAKING_RESIDUAL_VELOCITY", "n_seeds": 1, "falls": 0,
        "self_critical_collisions": 0, "self_major_collisions": 0, "self_minor_collisions": 0, "self_collision_induced_falls": 0,
        "braking_applicable": True, "braking_status": "FAIL",
        "verdicts": {"self_collision": "PASS", "fall_stability": "PASS", "braking_performance": "FAIL", "overall": "FAIL"},
        "runs": [{
            "seed": 0, "passed": False, "status": "FAIL", "failure_reason": "BRAKING_RESIDUAL_VELOCITY",
            "collisions": {"critical_count": 0, "major_count": 0, "minor_count": 0, "intended_wheel_steps": 400, "events": []},
            "external_collisions_diagnostic": {"total_episodes": 0, "events": []},
            "fall_analysis": {"final_classification": "NOMINAL", "events": []},
            "braking_performance": {"applicable": True, "status": "FAIL"},
            "outcome": {"expect_fall": False, "fell": False},
        }],
    }
    sc_sum, _, _ = collect_events_bundles([rec08_mock, op_clean], cfg)
    assert sc_sum["total_operational_rollouts"] == 1
    assert sc_sum["collision_free_rollout_pct"] == 100.0
    assert len(sc_sum["deliberate_knockover_self_events"]) == 1  # deduplicated single episode

    g_map, dec_sep, _ = evaluate_gates({"REC_08": rec08_mock, "ACT_13": op_clean}, 2, 2, False, 20.0, cfg)
    assert g_map["G_SELF_COLLISION"]["passed"] is True
    assert g_map["G_FALL_STABILITY"]["passed"] is True
    assert g_map["G_BRAKING"]["passed"] is False and g_map["G_BRAKING"]["failed_ids"] == ["ACT_13"]
    assert dec_sep == "SAFETY_FAIL"  # self_collision PASS does not imply overall PASS


def test_slope_fall_detector_terrain_relative_vs_true_tip():
    cfg = ThresholdConfig()
    dt = 0.02

    # 1. Calm alignment on 25 deg ramp: terrain_tilt=2 deg, tilt_grav=23.2 deg -> NOMINAL
    fd_calm = FallDetector("SLP_17_CALM", 0, cfg)
    t = 0.0
    for _ in range(100):
        assert not fd_calm.update(
            t, dt, roll_deg=-0.6, pitch_deg=-1.8, tilt_grav_deg=23.2,
            base_z_m=0.425, ang_rate_xy_rad_s=0.05, n_wheels_grounded=4, cg_margin_m=0.05,
            trunk_critical_contact=False, robot_state=_dummy_state(),
            terrain_tilt_deg=1.9, support_slope_deg=25.0,
        )
        t += dt
    s_calm = fd_calm.finalize(t, _dummy_state())
    assert s_calm["final_classification"] == NOMINAL and not s_calm["unrecoverable"] and not s_calm["fall_confirmed"]

    # 1b. Leaning partially into gravity on 25 deg lateral slope (HRD_14 envelope) -> NOMINAL
    fd_lean = FallDetector("HRD_14_LEAN", 0, cfg)
    t = 0.0
    for _ in range(50):
        assert not fd_lean.update(
            t, dt, roll_deg=-26.0, pitch_deg=-5.0, tilt_grav_deg=12.0,
            base_z_m=0.34, ang_rate_xy_rad_s=0.6, n_wheels_grounded=4, cg_margin_m=0.02,
            trunk_critical_contact=False, robot_state=_dummy_state(0.34),
            terrain_tilt_deg=26.5, support_slope_deg=25.0,
        )
        t += dt
    assert fd_lean.finalize(t, _dummy_state(0.34))["final_classification"] == NOMINAL

    # 2. Genuine tip-over on 25 deg ramp: tilt_grav >= 52 deg sustained >= 0.25s -> FALL_CONFIRMED
    fd_tip = FallDetector("SLP_17_TIP", 0, cfg)
    t = 0.0
    for _ in range(25):
        fd_tip.update(t, dt, 0.0, 2.0, 23.0, 0.42, 0.1, 4, 0.06, False, _dummy_state(), terrain_tilt_deg=2.0, support_slope_deg=25.0)
        t += dt
    latched = False
    for _ in range(20):
        latched = fd_tip.update(t, dt, 0.0, 35.0, 58.0, 0.24, 3.5, 1, -0.02, False, _dummy_state(0.24), terrain_tilt_deg=35.0, support_slope_deg=25.0)
        t += dt
    assert latched is True
    assert fd_tip.finalize(t, _dummy_state(0.24))["final_classification"] == FALL_CONFIRMED


@pytest.mark.skipif(not (POLICY_PT.is_file() and DEPLOY_YAML.is_file()), reason="submission artifacts not present")
def test_act13_and_slp17_independent_outcomes_live_mujoco():
    from train.eval.hw_readiness.sim_engine import SimScenarioSpec

    deploy_cfg = load_yaml_permissive(DEPLOY_YAML)
    entries = {e.scenario_id: e for e in build_all_scenarios(deploy_cfg)}
    cfg = ThresholdConfig()

    # ACT_13: 25 deg downhill braking with 10 kg corner payload -> NOT a fall, 0 self-collisions, braking FAIL
    r_act13 = run_single_rollout(entries["ACT_13"].sim_spec, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    assert r_act13["outcome"]["fell"] is False
    assert r_act13["fall_analysis"]["final_classification"] != UNRECOVERABLE
    assert r_act13["verdicts"]["self_collision"] == "PASS"
    assert r_act13["verdicts"]["fall_stability"] in ("PASS", "WARN")
    assert r_act13["verdicts"]["braking_performance"] == "FAIL"
    assert "UNRECOVERABLE_INSTABILITY" not in r_act13["failure_reason"]

    # SLP_17: 25 deg downhill controlled crawl (1.5 m/s, 10 kg corner payload) -> passes stability & self-collision
    slp17_spec = SimScenarioSpec(
        scenario_id="SLP_17",
        title="25 deg downhill calm alignment",
        category="Slopes/ramp/lateral traverse",
        phase="D",
        priority="P1",
        duration=8.0,
        window=(3.0, 8.0),
        cmd_kind="ramp",
        cmd_params={"vx": 1.5},
        slope=(25.0, 180.0),
        payload=(10.0, 0.07, 0.07, 0.14),
    )
    r_slp17 = run_single_rollout(slp17_spec, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    assert r_slp17["outcome"]["fell"] is False
    assert r_slp17["verdicts"]["self_collision"] == "PASS"
    assert r_slp17["verdicts"]["fall_stability"] == "PASS"


# --------------------------------------------------------------------------- #
# 9. Phase 9 Unit Tests: Torque Curve, Knee Transform, Delay, Derating, Terrain
# --------------------------------------------------------------------------- #
def test_company_actuator_curve_knee_transform_and_monotonicity():
    import numpy as np
    from xterra_loco import actuator_curves as xtc
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C

    ws_ht = np.linspace(0.0, C.XT_ZERO_SPEED + 2.0, 200)
    tau_ht = xtc.motoring_np(ws_ht, 1.0)
    # Zero speed hits torque plateau
    assert math.isclose(float(tau_ht[0]), C.XT_PLATEAU, rel_tol=1e-6)
    # Boundary at zero-torque intercept & strictly 0 above XT_ZERO_SPEED
    tau_at_zero = float(xtc.motoring_np(np.array([C.XT_ZERO_SPEED]), 1.0)[0])
    exp_at_zero = max(0.0, C.XT_C0 - C.XT_C1 * C.XT_ZERO_SPEED - C.XT_C2 * (C.XT_ZERO_SPEED ** 2))
    assert abs(tau_at_zero - exp_at_zero) < 1e-6
    assert float(xtc.motoring_np(np.array([C.XT_ZERO_SPEED + 0.5]), 1.0)[0]) == 0.0
    # Non-increasing monotonicity across 0..zero_speed
    assert np.all(np.diff(tau_ht) <= 1e-9)

    # Knee transform: tau_knee(w) = 2 * tau_HT(2 * w)
    ws_k = np.linspace(0.0, C.KNEE_NO_LOAD_SPEED + 1.0, 100)
    tau_k = xtc.motoring_np(ws_k, C.KNEE_REDUCTION)
    tau_k_expected = C.KNEE_REDUCTION * xtc.motoring_np(C.KNEE_REDUCTION * ws_k, 1.0)
    assert np.allclose(tau_k, tau_k_expected, atol=1e-9)
    assert math.isclose(float(tau_k[0]), C.KNEE_REDUCTION * C.XT_PLATEAU, rel_tol=1e-6)
    assert float(xtc.motoring_np(np.array([C.KNEE_NO_LOAD_SPEED + 0.2]), C.KNEE_REDUCTION)[0]) == 0.0


def test_torque_envelope_derating_and_time_varying_profiles():
    import numpy as np
    import sim2sim_mujoco_dhav1w as drv
    from _actuator import ActuatorModel
    from train.eval.hw_readiness.sim_engine import TorqueEnvelopeModulator

    deploy_cfg = load_yaml_permissive(DEPLOY_YAML)
    eff = np.asarray(deploy_cfg["effort_limit"], dtype=float)
    act = ActuatorModel(drv.POLICY_JOINT_NAMES, eff, deploy_cfg, type("A", (), {"actuator_model": "xterra2026"})())
    dq = np.zeros(16)
    dq[0] = 5.0   # hip
    dq[2] = 4.0   # calf (knee)
    dq[3] = 10.0  # wheel
    lo_nom, hi_nom = act.limits(dq)

    # Constant sensitivity multipliers scale actual available torque envelope (legs only)
    for mult in (1.0, 0.95, 0.90, 0.85, 0.80, 0.70):
        mod = TorqueEnvelopeModulator({"kind": "constant", "scale": mult}, mask_name="legs")
        tau_app, lo_m, hi_m = mod.clip(act, np.full(16, 200.0), dq, sim_t=2.0)
        assert np.allclose(hi_m[0], hi_nom[0] * mult, atol=1e-6)
        assert np.allclose(hi_m[2], hi_nom[2] * mult, atol=1e-6)
        assert np.allclose(hi_m[3], hi_nom[3], atol=1e-6)  # wheel untouched
        assert np.all(hi_m <= hi_nom + 1e-9)
        assert np.all(lo_m >= lo_nom - 1e-9)
        assert math.isclose(float(tau_app[2]), float(hi_m[2]), rel_tol=1e-6)

    # One-leg FL derating leaves FR untouched
    mod_fl = TorqueEnvelopeModulator({"kind": "constant", "scale": 0.65}, mask_name="FL")
    _, _, hi_fl = mod_fl.clip(act, np.zeros(16), dq, sim_t=1.0)
    assert math.isclose(float(hi_fl[0]), float(hi_nom[0]) * 0.65, rel_tol=1e-6)
    assert math.isclose(float(hi_fl[4]), float(hi_nom[4]), rel_tol=1e-6)

    # Time-varying seeded random_bounded deterministic + step/ramp/pulse
    r1 = TorqueEnvelopeModulator({"kind": "random_bounded", "t_start": 1.0, "period": 0.2, "scale_min": 0.7, "scale_max": 0.9}, seed=42)
    r2 = TorqueEnvelopeModulator({"kind": "random_bounded", "t_start": 1.0, "period": 0.2, "scale_min": 0.7, "scale_max": 0.9}, seed=42)
    for t_s in (0.5, 1.1, 2.3, 5.7):
        assert r1.scalar_at(t_s) == r2.scalar_at(t_s)
        assert 0.7 <= r1.scalar_at(t_s) <= 1.0

    # Provisional braking scale shrinks ONLY quadrant opposing velocity
    mod_brk = TorqueEnvelopeModulator({"kind": "constant", "scale": 1.0}, provisional_braking_scale=0.70)
    lo_b, hi_b = mod_brk.apply_limits(lo_nom, hi_nom, dq, sim_t=1.0)
    assert math.isclose(float(lo_b[0]), float(lo_nom[0]) * 0.70, rel_tol=1e-6)
    assert math.isclose(float(hi_b[0]), float(hi_nom[0]), rel_tol=1e-6)


def test_sensor_delay_buffer_actual_delay_jitter_and_dropout():
    import numpy as np
    from train.eval.hw_readiness.sim_engine import SensorDelayBuffer

    buf = SensorDelayBuffer(max_slots=64)
    for k in range(13):  # 0..60 ms at 5 ms steps
        t_s = k * 0.005
        v = float(k * 5)  # encode sample timestamp in ms
        buf.push(t_s, np.full(3, v), np.full(3, v), np.full(16, v), np.full(16, v))

    now = 0.060
    for d_ms, expected_val in [(0.0, 60.0), (10.0, 50.0), (20.0, 40.0), (30.0, 30.0), (40.0, 20.0)]:
        (av, pg, jp, jv), age_ms = buf.sample(now, delay_s=d_ms / 1000.0)
        assert float(av[0]) == pytest.approx(expected_val, abs=1e-5)
        assert age_ms == pytest.approx(d_ms, abs=1e-3)

    # Dropped/repeated frame reuses last delivered frame (older timestamp, never future)
    (av_rep, _, _, _), age_rep = buf.sample(now + 0.020, delay_s=0.020, repeat_prev=True)
    assert float(av_rep[0]) == pytest.approx(20.0, abs=1e-5)
    assert age_rep == pytest.approx(60.0, abs=1e-3)

    # Single-channel delay shifts only target channel
    (av_ch, pg_ch, _, _), age_ch = buf.sample(now, delay_s=0.0, channel_delays_s={"ang_vel": 0.030})
    assert float(av_ch[0]) == pytest.approx(30.0, abs=1e-5)
    assert float(pg_ch[0]) == pytest.approx(60.0, abs=1e-5)
    assert age_ch == pytest.approx(30.0, abs=1e-3)


@pytest.mark.skipif(not (POLICY_PT.is_file() and DEPLOY_YAML.is_file()), reason="submission artifacts not present")
def test_live_delay_derating_and_new_terrains_mujoco():
    from train.eval.hw_readiness.sim_engine import SimScenarioSpec, load_scenario_model

    cfg = ThresholdConfig()
    # 1. Verify new terrain generators compile & load cleanly in MuJoCo
    for terr in (
        "obs_seq:0.20:3:0.10",
        "obs_seq_y:0.30:4:0.10:0.16:3.5:1.5",
        "obs_alt:0.10,0.50,0.20,0.75:0.10",
        "obs_then_ramp:20:3:0.40:0.10",
        "ramp_two:10:25:5:3:4",
    ):
        m = load_scenario_model(
            SimScenarioSpec("T_TER", terr, "Test", "G", "P1", terrain=terr),
            seed=0,
        )
        assert m.ngeom > 50

    # 2. Verify live delay actually changes obs age experienced by policy
    sp_0 = SimScenarioSpec("T_D0", "d0", "Test", "F", "P1", duration=2.0, window=(0.5, 2.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, obs_delay_ms=0.0)
    sp_20 = SimScenarioSpec("T_D20", "d20", "Test", "F", "P1", duration=2.0, window=(0.5, 2.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, obs_delay_ms=20.0)
    r0 = run_single_rollout(sp_0, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    r20 = run_single_rollout(sp_20, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    assert r0["sensor_delay"]["actual_mean_ms"] == 0.0
    assert r20["sensor_delay"]["actual_mean_ms"] >= 18.0
    assert r0["tracking"]["vx"]["rmse"] != r20["tracking"]["vx"]["rmse"]

    # 3. Verify live torque derating changes available torque limits physically
    sp_100 = SimScenarioSpec("T_Q100", "q100", "Test", "E", "P1", duration=2.0, window=(0.5, 2.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, torque_profile={"kind": "constant", "scale": 1.0})
    sp_80 = SimScenarioSpec("T_Q80", "q80", "Test", "E", "P1", duration=2.0, window=(0.5, 2.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, torque_profile={"kind": "constant", "scale": 0.80})
    rq100 = run_single_rollout(sp_100, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    rq80 = run_single_rollout(sp_80, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    ratio = rq80["actuator"]["avail_torque_mean_hi_nm"] / rq100["actuator"]["avail_torque_mean_hi_nm"]
    assert 0.77 <= ratio <= 0.83


def test_wheel_friction_scheduler_and_mujoco_application():
    """Verify per-wheel friction, spatial/time-varying schedules, reproducibility, and MuJoCo dynamics."""
    from train.eval.hw_readiness.sim_engine import WheelFrictionScheduler, load_scenario_model, run_single_rollout
    from train.eval.hw_readiness.scenarios import SimScenarioSpec
    from train.eval.hw_readiness.thresholds import ThresholdConfig
    import mujoco
    import numpy as np
    import sim2sim_mujoco_dhav1w as drv

    # 1. Per-wheel geom_friction in MuJoCo model
    sp_asym = SimScenarioSpec("T_WFR_ASYM", "asym", "Test", "C", "P0", mu=(0.20, 0.80, 0.45, 1.10))
    model = load_scenario_model(sp_asym, seed=0)
    gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    applied = [round(float(model.geom_friction[g, 0]), 4) for g in gids]
    assert applied == [0.20, 0.80, 0.45, 1.10]

    # 2. Random independent friction reproducibility
    s1a = WheelFrictionScheduler({"kind": "random_independent", "mu_min": 0.2, "mu_max": 1.2}, np.full(4, 0.8), seed=42)
    s1b = WheelFrictionScheduler({"kind": "random_independent", "mu_min": 0.2, "mu_max": 1.2}, np.full(4, 0.8), seed=42)
    s2 = WheelFrictionScheduler({"kind": "random_independent", "mu_min": 0.2, "mu_max": 1.2}, np.full(4, 0.8), seed=99)
    assert np.allclose(s1a.base_mus, s1b.base_mus)
    assert not np.allclose(s1a.base_mus, s2.base_mus)

    # 3. Step, ramp, recovery, and spatial schedules
    s_rec = WheelFrictionScheduler({"kind": "recovery", "wheels": {"RL": (1.0, 3.0, 0.18, 0.80)}}, np.full(4, 0.8))
    pos_zero = np.zeros((4, 3))
    assert np.allclose(s_rec.step(0.5, pos_zero), [0.8, 0.8, 0.8, 0.8])
    assert np.allclose(s_rec.step(1.5, pos_zero), [0.8, 0.8, 0.18, 0.8])
    assert np.allclose(s_rec.step(3.5, pos_zero), [0.8, 0.8, 0.8, 0.8])
    assert s_rec.loss_times[2] == 1.5
    assert s_rec.recovery_times[2] == 3.5

    # 4. Live MuJoCo rollout applies per-wheel friction and records per-wheel traction telemetry
    if not POLICY_PT.is_file():
        pytest.skip("submission/final.pt not present")
    cfg = ThresholdConfig()
    sp_live = SimScenarioSpec(
        "T_WFR_LIVE", "live_asym", "Test", "C", "P0",
        duration=2.5, window=(0.5, 2.5), cmd_kind="ramp", cmd_params={"vx": 2.5},
        wheel_mu_schedule={"kind": "recovery", "wheels": {"FL": (0.8, 1.8, 0.18, 0.85)}},
    )
    res = run_single_rollout(sp_live, 0, POLICY_PT, DEPLOY_YAML, thresholds=cfg)
    pw = res["traction"]["per_wheel"]
    assert pw["FL"]["mu_min"] == pytest.approx(0.18, abs=1e-3)
    assert pw["FL"]["mu_max"] == pytest.approx(0.85, abs=1e-3)
    assert pw["FR"]["mu_min"] == pytest.approx(0.8, abs=1e-2)
    assert pw["FL"]["traction_loss_t"] is not None
    assert pw["FL"]["traction_recovery_t"] is not None



