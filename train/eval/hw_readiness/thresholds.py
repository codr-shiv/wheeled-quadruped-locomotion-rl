"""Centralized, versioned, documented threshold calibration for DHAV-1W hardware readiness.

Every threshold carries:
  - class_tier: CLASS_1_HARD_SAFETY | CLASS_2_WARNING | CLASS_3_DIAGNOSTIC
  - source_kind: OFFICIAL_SPEC | ROBOT_GEOMETRY | SIM_NUMERICAL | HEURISTIC
  - provisional: True whenever no official company hardware spec exists
  - old_value / old_location / rationale / requires_hw_validation

No banned robot/motor literals are duplicated here; physical constants are imported from
xterra_loco.mjlab.assets.dhav1w.dhav1w_constants.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import sys

import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))   # this repo's xterra_loco, not the env's editable install (another worktree)
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C  # noqa: E402

THRESHOLD_CONFIG_VERSION = "2.2.0-xterra-selfcol-refined"

CLASS_1_HARD_SAFETY = "CLASS_1_HARD_SAFETY"
CLASS_2_WARNING = "CLASS_2_WARNING"
CLASS_3_DIAGNOSTIC = "CLASS_3_DIAGNOSTIC"

OFFICIAL_SPEC = "OFFICIAL_SPEC"
ROBOT_GEOMETRY = "ROBOT_GEOMETRY"
SIM_NUMERICAL = "SIM_NUMERICAL"
HEURISTIC = "HEURISTIC"


@dataclass(frozen=True)
class ThresholdSpec:
    """Single calibrated threshold with engineering provenance and audit trail."""

    key: str
    value: float | int | bool | str
    unit: str
    class_tier: str
    source_kind: str
    provisional: bool
    old_value: Any
    old_location: str
    rationale: str
    requires_hw_validation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_contact_pair_rules() -> list[dict[str, Any]]:
    """Configurable geometry-pair classification rules (evaluated in priority order).

    Evaluated against exact DHAV-1W MJCF geoms (33 collision geoms across 18 bodies):
      - Base (1): trunk_collision + 4 trunk_{front,rear}_{left,right}_collision bumpers
      - Per leg L in {FL, FR, RL, RR}: L_hip_collision, L_thigh_collision{1,2},
        L_calf_collision{1,2,3}, L_wheel_collision
    """
    return [
        {
            "rule_id": "R0_PERMITTED_ADJACENT_MECHANICAL",
            "category": "PERMITTED_MECHANICAL",
            "description": "Explicitly permitted structurally adjacent joint-pair contacts (trunk<->hip, hip<->thigh, thigh<->calf, calf<->wheel).",
            "permitted_adjacent": True,
            "world_contact": False,
            "base_severity": "INTENDED",
        },
        {
            "rule_id": "R1_INTENDED_WHEEL_TERRAIN",
            "category": "INTENDED",
            "description": "Wheel collision cylinder contacting ground, ramp, or terrain obstacle (world body == 0).",
            "robot_geom_regex": r"^(FL|FR|RL|RR)_wheel_collision$",
            "world_contact": True,
            "base_severity": "INTENDED",
        },
        {
            "rule_id": "R2A_PROHIBITED_TRUNK_WHEEL",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_TRUNK_WHEEL",
            "description": "Trunk or corner bumper contacting any wheel collision cylinder.",
            "geom_a_regex": r"^trunk.*collision$",
            "geom_b_regex": r"^(FL|FR|RL|RR)_wheel_collision$",
            "symmetric": True,
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R2B_PROHIBITED_TRUNK_LEG",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_TRUNK_LEG",
            "description": "Trunk or corner bumper contacting any non-adjacent leg link (thigh/calf; also catches hip if forced).",
            "geom_a_regex": r"^trunk.*collision$",
            "geom_b_regex": r"^(FL|FR|RL|RR)_.*collision.*$",
            "symmetric": True,
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R3A_PROHIBITED_SAME_LEG_HIP_CALF",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_SAME_LEG_HIP_CALF",
            "description": "Same-leg hip-to-calf collision (knee hyper-flexion / abduction fold).",
            "same_leg_pair": ("hip", "calf"),
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R3B_PROHIBITED_SAME_LEG_HIP_WHEEL",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_SAME_LEG_HIP_WHEEL",
            "description": "Same-leg hip-to-wheel collision.",
            "same_leg_pair": ("hip", "wheel"),
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R3C_PROHIBITED_SAME_LEG_THIGH_WHEEL",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_SAME_LEG_THIGH_WHEEL",
            "description": "Same-leg thigh-to-wheel collision (extreme knee over-flexion).",
            "same_leg_pair": ("thigh", "wheel"),
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R4A_PROHIBITED_WHEEL_WHEEL",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_WHEEL_WHEEL",
            "description": "Wheel-to-wheel collision across distinct legs.",
            "geom_a_regex": r"^(FL|FR|RL|RR)_wheel_collision$",
            "geom_b_regex": r"^(FL|FR|RL|RR)_wheel_collision$",
            "symmetric": True,
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R4B_PROHIBITED_LEFT_RIGHT_LEG",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_CROSS_LEG_LR",
            "description": "Left-leg (FL/RL) contacting right-leg (FR/RR) link or wheel.",
            "cross_leg_lr": True,
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R4C_PROHIBITED_FRONT_REAR_LEG",
            "category": "PROHIBITED_SELF",
            "sub_category": "SELF_CROSS_LEG_FR",
            "description": "Front-leg (FL/FR) contacting ipsilateral rear-leg (RL/RR) link or wheel.",
            "cross_leg_fr": True,
            "world_contact": False,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R5_CHASSIS_GROUND_OR_OBSTACLE",
            "category": "CHASSIS_IMPACT",
            "sub_category": "EXT_CHASSIS_WORLD",
            "description": "External diagnostic: trunk/chassis geoms contacting ground or obstacle (excluded from self-collision gate).",
            "robot_geom_regex": r"^trunk.*collision$",
            "world_contact": True,
            "base_severity": "CRITICAL",
        },
        {
            "rule_id": "R6_NONWHEEL_OBSTACLE_IMPACT",
            "category": "OBSTACLE_LEG_IMPACT",
            "sub_category": "EXT_LEG_OBSTACLE",
            "description": "External diagnostic: leg link contacting terrain obstacle (excluded from self-collision gate).",
            "robot_geom_regex": r"^(FL|FR|RL|RR)_(hip|thigh|calf).*collision.*$",
            "world_geom_regex": r"^(d10_|rep_bump_|iso_bump_|hg_|sb_bump_|obs_|narrow_|wall_|curb_|step_|ditch_)",
            "world_contact": True,
            "base_severity": "SEVERITY_FROM_IMPULSE",
        },
        {
            "rule_id": "R7_NONWHEEL_GROUND_CONTACT",
            "category": "LEG_GROUND_IMPACT",
            "sub_category": "EXT_LEG_GROUND",
            "description": "External diagnostic: leg link contacting flat ground or ramp surface (excluded from self-collision gate).",
            "robot_geom_regex": r"^(FL|FR|RL|RR)_(hip|thigh|calf).*collision.*$",
            "world_contact": True,
            "base_severity": "SEVERITY_FROM_IMPULSE",
        },
    ]


def build_default_thresholds() -> dict[str, ThresholdSpec]:
    """Build the authoritative, documented threshold table."""
    specs = [
        # --- Class 1: Fall Detection (Multi-signal, persistence + hysteresis) ---
        ThresholdSpec(
            key="fall_hard_tilt_deg",
            value=70.0,
            unit="deg",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=OFFICIAL_SPEC,
            provisional=False,
            old_value=70.0,
            old_location="sim_engine.py:FALL_TILT_RAD (single sample)",
            rationale="Official XTerra Problem Statement & Endterm Guidelines: 70 deg pitch/roll triggers hardware safety.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="fall_hard_tilt_persist_s",
            value=0.04,
            unit="s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=SIM_NUMERICAL,
            provisional=True,
            old_value=0.0,
            old_location="sim_engine.py:798 (instant single tick)",
            rationale="2 policy ticks (0.04 s) rejects 1-tick IMU/solver spikes while catching genuine >=70 deg tip-over.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="fall_severe_tilt_deg",
            value=50.0,
            unit="deg",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Beyond ~50 deg body tilt on 25 deg ramps or flat, COM projects outside wheel support polygon; confirmed if sustained.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="fall_severe_tilt_persist_s",
            value=0.25,
            unit="s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Sustained >=50 deg tilt for 250 ms distinguishes unrecoverable capsize from transient rebound.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="fall_low_height_m",
            value=0.14,
            unit="m",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=0.14,
            old_location="sim_engine.py:799 & Terrain.py:1196",
            rationale=f"~32% of calibrated STANCE_HEIGHT ({_C.STANCE_HEIGHT:.5f} m); chassis underside sits ~0.057 m below base origin.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="fall_low_height_persist_s",
            value=0.16,
            unit="s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.0,
            old_location="sim_engine.py:799 (instant single tick)",
            rationale="160 ms persistence avoids false fall trigger during deep suspension compression over 10 cm obstacles.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="fall_settle_grace_s",
            value=0.30,
            unit="s",
            class_tier=SIM_NUMERICAL,
            source_kind=SIM_NUMERICAL,
            provisional=False,
            old_value=0.30,
            old_location="sim_engine.py:799 & Terrain.py:1191",
            rationale="Spawn drop settle from INIT_BASE_Z to STANCE_HEIGHT before active fall gating.",
            requires_hw_validation=False,
        ),
        # --- Class 2: Fall Instability / Near-Fall / Hysteresis ---
        ThresholdSpec(
            key="near_fall_tilt_deg",
            value=35.0,
            unit="deg",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=20.0,
            old_location="sim_engine.py:792 (trip_events tilt)",
            rationale="35 deg tilt exceeds max 25 deg ramp + 10 deg dynamic margin, flagging NEAR_FALL if recovered.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="near_fall_height_m",
            value=0.22,
            unit="m",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Half of STANCE_HEIGHT; deep crouch risking underside chassis impact.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="instability_tilt_deg",
            value=22.0,
            unit="deg",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=20.0,
            old_location="sim_engine.py:792",
            rationale="Flags TRANSIENT_INSTABILITY when body roll/pitch exceeds 22 deg or angular rate exceeds 3.0 rad/s.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="instability_ang_rate_rad_s",
            value=3.0,
            unit="rad/s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Roll/pitch rate >= 3.0 rad/s (2x governor 1.5 rad/s threshold) indicates violent jolt.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="recover_tilt_deg",
            value=15.0,
            unit="deg",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=10.0,
            old_location="sim_engine.py:929 (post-push 10 deg)",
            rationale="Hysteresis band <= 15 deg (must hold for recover_hold_s) before declaring RECOVERED.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="recover_height_min_m",
            value=0.28,
            unit="m",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Must restore >= ~64% of STANCE_HEIGHT to count as recovered.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="recover_ang_rate_rad_s",
            value=1.5,
            unit="rad/s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Matches DEPLOYABILITY_RESEARCH.md 1.5 rad/s calm-attitude rate separator.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="recover_hold_s",
            value=0.50,
            unit="s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.50,
            old_location="deploy_audit.py:528 (settle_time hold=0.5)",
            rationale="Continuous 0.50 s hysteresis hold prevents oscillating states from falsely claiming RECOVERED.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="slope_terrain_align_margin_deg",
            value=8.0,
            unit="deg",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=0.0,
            old_location="sim_engine.py:1079 (applied flat gravity tilt threshold directly to 25 deg slopes)",
            rationale="Extra gravity-tilt margin above known support_slope_deg; stability & recovery on slopes check terrain-normal tilt directly against instability/recover thresholds.",
            requires_hw_validation=True,
        ),
        # --- Class 1 / Class 2: Contact & Self-Collision Classification ---
        ThresholdSpec(
            key="collision_eval_mode",
            value="self_only",
            unit="mode",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=OFFICIAL_SPEC,
            provisional=False,
            old_value="all",
            old_location="thresholds.py:2.0.0-xterra-safety",
            rationale="self_only restricts collision verdict & G_SELF_COLLISION/G4_Safety strictly to PROHIBITED_SELF contacts; external world contacts remain diagnostic only.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="self_collision_minor_max_fn_n",
            value=10.0,
            unit="N",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=10.0,
            old_location="contact_monitor.py:192",
            rationale="Prohibited self-contact < 10 N (and < 0.10 N*s, non-destabilizing, single brief touch) is MINOR warning.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="self_collision_minor_max_impulse_ns",
            value=0.10,
            unit="N*s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.10,
            old_location="contact_monitor.py:192",
            rationale="Prohibited self-contact < 0.10 N*s impulse (with < 10 N force) is MINOR warning.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="self_collision_critical_fn_n",
            value=50.0,
            unit="N",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value="self_collision_ticks > 0 (force ignored)",
            old_location="sim_engine.py:943",
            rationale="Prohibited robot-robot contact >= 50 N (or >= 0.5 N*s impulse or >= 0.02 s) is CRITICAL mechanical collision.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="self_collision_critical_impulse_ns",
            value=0.5,
            unit="N*s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Even a 1-tick severe self-impact with >= 0.5 N*s normal impulse is CRITICAL.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="self_collision_critical_duration_s",
            value=0.02,
            unit="s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.02,
            old_location="contact_monitor.py:186",
            rationale="Sustained prohibited self-contact >= 0.02 s (1 policy cycle = 40 physics steps) is CRITICAL.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="self_collision_major_is_hard_fail",
            value=True,
            unit="bool",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=True,
            old_location="documented policy in thresholds.py",
            rationale="Documented self-collision policy: MAJOR (10-50 N or 0.10-0.5 N*s or repeated >=2 or noticeable disturbance) fails safety gate; override False to warn-only.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="chassis_critical_fn_n",
            value=50.0,
            unit="N",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value="trunk_contact_ticks > 0 (any touch)",
            old_location="sim_engine.py:799,943 (missed 4 corner bumpers)",
            rationale="Trunk/chassis or corner-bumper impact >= 50 N (or >= 1.0 N*s impulse or >= 0.03 s) indicates real chassis strike.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="chassis_critical_impulse_ns",
            value=1.0,
            unit="N*s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Impulse threshold capturing brief hard trunk-ground or trunk-obstacle impacts.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="obstacle_minor_max_fn_n",
            value=80.0,
            unit="N",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value="ground_touch_ticks > 0 (all non-wheel contacts failed)",
            old_location="sim_engine.py:856,943",
            rationale="Brief low-force (< 80 N, < 1.0 N*s, < 10 deg delta tilt) leg grazing over obstacle edge is MINOR warning.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="obstacle_minor_max_impulse_ns",
            value=1.0,
            unit="N*s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Normal impulse <= 1.0 N*s without destabilization corresponds to light non-damaging brush.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="obstacle_critical_fn_n",
            value=350.0,
            unit="N",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="~1.5x robot static weight (22.9 kg + 10 kg payload ~ 323 N): leg-obstacle strike >= 350 N is structural CRITICAL collision.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="obstacle_critical_impulse_ns",
            value=5.0,
            unit="N*s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Sustained or high-energy leg-obstacle impulse >= 5.0 N*s is CRITICAL.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="collision_destabilize_delta_tilt_deg",
            value=12.0,
            unit="deg",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Contact causing >= 12 deg pitch/roll jump within 0.25 s upgrades severity to MAJOR/CRITICAL.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="major_collision_is_hard_fail",
            value=True,
            unit="bool",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=True,
            old_location="user judging principle: repeated/severe obstacle collisions must not cleanly pass",
            rationale="Major leg-obstacle impacts (80-350 N or 1-5 N*s) fail safety/gauntlet gates unless scenario expects impact.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="cross_leg_clearance_warn_m",
            value=0.02,
            unit="m",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=0.02,
            old_location="deploy_audit.py:63 (self_clear_m)",
            rationale="2 cm minimum cross-leg/trunk gap (front thigh sits 4.2 cm from trunk at calibrated stance).",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="lr_wheel_sep_warn_m",
            value=0.34,
            unit="m",
            class_tier=CLASS_2_WARNING,
            source_kind=ROBOT_GEOMETRY,
            provisional=True,
            old_value=0.40,
            old_location="sim_engine.py (old lr_leg_clear < 0.40 m false positive)",
            rationale="Nominal CAD wheel center separation is 0.3952 m (calf surface 0.2733 m). < 0.34 m wheel-center warns of severe inward tuck.",
            requires_hw_validation=True,
        ),
        # --- Class 1/2/3: Deployment Contract & Hardware Limits ---
        ThresholdSpec(
            key="policy_dt_s",
            value=0.02,
            unit="s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=OFFICIAL_SPEC,
            provisional=False,
            old_value=0.02,
            old_location="contracts.py:205",
            rationale="Official 50 Hz deployment control loop contract.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="cycle_budget_ms",
            value=20.0,
            unit="ms",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=OFFICIAL_SPEC,
            provisional=False,
            old_value=20.0,
            old_location="contracts.py:488",
            rationale="Hard 20 ms real-time cycle budget for 50 Hz inference.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="wheel_kd_max",
            value=1.5,
            unit="N*m*s/rad",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=OFFICIAL_SPEC,
            provisional=False,
            old_value=None,
            old_location="not previously checked in INT_09",
            rationale="Project constraint: wheel Kd must not exceed 1.5 (current WHEEL_DAMPING=0.5).",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="gpu_parity_atol",
            value=2e-3,
            unit="raw_action",
            class_tier=CLASS_2_WARNING,
            source_kind=SIM_NUMERICAL,
            provisional=True,
            old_value=1e-4,
            old_location="contracts.py:572 (caused TIM_06 false fail at 4.88e-4)",
            rationale="fp32 cuBLAS/TF32 CPU-vs-GPU numerical differences (~5e-4..9e-4 on wheel outputs ~10) are <0.03% relative; paired with rollout behavioral parity.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="gpu_parity_rtol",
            value=2e-3,
            unit="ratio",
            class_tier=CLASS_2_WARNING,
            source_kind=SIM_NUMERICAL,
            provisional=True,
            old_value=0.0,
            old_location="contracts.py:572 (no relative tolerance)",
            rationale="0.2% relative tolerance handles scaled wheel velocity outputs without masking real divergence.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="gpu_rollout_parity_max_diff_m",
            value=0.02,
            unit="m",
            class_tier=CLASS_2_WARNING,
            source_kind=SIM_NUMERICAL,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Verifies CPU vs GPU inference trajectories match physically within 2 cm over rollout.",
            requires_hw_validation=False,
        ),
        # --- Class 3: Diagnostic Metrics (Action std, tracking, drift) ---
        ThresholdSpec(
            key="train_action_std_diag",
            value=0.30,
            unit="rad_or_vel_unit",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=OFFICIAL_SPEC,
            provisional=True,
            old_value=0.30,
            old_location="contracts.py:723 (previously gated NO-GO)",
            rationale="Organisers' training exploration guideline (< 0.3). Diagnostic only: final.pt runs deterministically; does not measure deployment instability.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="obs_perturb_sensitivity_warn",
            value=0.50,
            unit="action_l2_per_obs_eps",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously implemented",
            rationale="Diagnostic Jacobian sensitivity of deployed deterministic final.pt to small observation noise.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="stationary_drift_warn_mps",
            value=0.05,
            unit="m/s",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.10,
            old_location="sim_engine.py (lumped into 0.10 universal drift)",
            rationale="Zero-command creep threshold (Lee et al. idle axis 0.05 m/s).",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="linear_lateral_drift_warn_mps",
            value=0.10,
            unit="m/s",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.10,
            old_location="sim_engine.py (previously failed on slopes/brakes)",
            rationale="Steady-state lateral drift warning on flat pure-linear forward/reverse commands.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="linear_heading_drift_warn_rad_s",
            value=0.10,
            unit="rad/s",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.10,
            old_location="sim_engine.py",
            rationale="Steady-state uncommanded yaw-rate drift warning on flat pure-linear commands.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="track_rel_err_diag",
            value=0.20,
            unit="ratio",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=0.20,
            old_location="deploy_audit.py:78 (Lee et al.)",
            rationale="Diagnostic 20% velocity-tracking benchmark; recorded without triggering safety failures.",
            requires_hw_validation=False,
        ),
        # --- Braking & Velocity Settling (Decoupled from Fall/Stability) ---
        ThresholdSpec(
            key="brake_min_cmd_mps",
            value=1.5,
            unit="m/s",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously separated from ACT_13 fall",
            rationale="Minimum prior planar speed command before a zero-velocity stop segment to trigger braking evaluation.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="brake_min_hold_s",
            value=1.5,
            unit="s",
            class_tier=CLASS_3_DIAGNOSTIC,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously separated",
            rationale="Minimum trailing zero-command window duration to evaluate braking velocity settling.",
            requires_hw_validation=False,
        ),
        ThresholdSpec(
            key="brake_settle_band_mps",
            value=0.20,
            unit="m/s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously separated",
            rationale="Forward speed within +-0.20 m/s of zero counts as settled for braking evaluation.",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="brake_residual_warn_mps",
            value=0.15,
            unit="m/s",
            class_tier=CLASS_2_WARNING,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="not previously separated",
            rationale="Final 0.5 s mean forward residual speed > 0.15 m/s at zero command emits braking creep warning (not a fall).",
            requires_hw_validation=True,
        ),
        ThresholdSpec(
            key="brake_residual_fail_mps",
            value=0.45,
            unit="m/s",
            class_tier=CLASS_1_HARD_SAFETY,
            source_kind=HEURISTIC,
            provisional=True,
            old_value=None,
            old_location="ACT_13 previously mislabeled residual downhill velocity as UNRECOVERABLE_INSTABILITY",
            rationale="Final 0.5 s mean residual speed >= 0.45 m/s after >= 3.0 s zero command fails G_BRAKING (never misclassified as fall).",
            requires_hw_validation=True,
        ),
    ]
    return {s.key: s for s in specs}


@dataclass
class ThresholdConfig:
    """Runtime container for versioned thresholds and contact-pair rules."""

    version: str = THRESHOLD_CONFIG_VERSION
    specs: dict[str, ThresholdSpec] = field(default_factory=build_default_thresholds)
    contact_pair_rules: list[dict[str, Any]] = field(default_factory=default_contact_pair_rules)
    user_overrides: dict[str, Any] = field(default_factory=dict)

    def val(self, key: str) -> Any:
        return self.specs[key].value

    def apply_overrides(self, overrides: dict[str, Any]) -> None:
        for k, v in overrides.items():
            if k not in self.specs:
                raise KeyError(f"Unknown threshold override key: {k}")
            old = self.specs[k]
            self.user_overrides[k] = v
            self.specs[k] = ThresholdSpec(
                key=old.key,
                value=v,
                unit=old.unit,
                class_tier=old.class_tier,
                source_kind=old.source_kind,
                provisional=old.provisional,
                old_value=old.old_value,
                old_location=old.old_location,
                rationale=f"{old.rationale} [overridden: {old.value} -> {v}]",
                requires_hw_validation=old.requires_hw_validation,
            )

    @classmethod
    def from_overrides(cls, overrides: dict[str, Any] | None) -> "ThresholdConfig":
        cfg = cls()
        if overrides:
            cfg.apply_overrides(overrides)
        return cfg

    @classmethod
    def from_file(cls, path: Path | None) -> "ThresholdConfig":
        cfg = cls()
        if path is None:
            return cfg
        raw = path.read_text()
        data = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
        if isinstance(data, dict):
            ov = data.get("thresholds", data)
            if isinstance(ov, dict):
                cfg.apply_overrides(ov)
            if isinstance(data.get("contact_pair_rules"), list):
                cfg.contact_pair_rules = data["contact_pair_rules"]
        return cfg

    def calibration_report(self) -> dict[str, Any]:
        return {
            "threshold_config_version": self.version,
            "classes": {
                CLASS_1_HARD_SAFETY: "Hard safety gates causing SAFETY_FAIL on violation",
                CLASS_2_WARNING: "Warning / severity thresholds indicating conditional or undesirable behavior",
                CLASS_3_DIAGNOSTIC: "Diagnostic metrics recorded without independently causing safety failure",
            },
            "thresholds": {k: v.to_dict() for k, v in self.specs.items()},
            "contact_pair_rules": self.contact_pair_rules,
        }

