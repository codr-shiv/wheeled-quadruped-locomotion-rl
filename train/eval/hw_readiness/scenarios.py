"""Complete 236-scenario registry for the XTerra DHAV-1W Sim Evaluation & Hardware Readiness Plan.

Every single checklist item across all 21 categories (exact total = 236) is represented with:
  - scenario_id, title, category, phase (A..H), priority (P0..P3)
  - kind: "integrity" | "timing" | "std_ckpt" | "actuator_curve" | "sim" | "paired" | "aggregate"
  - full SimScenarioSpec or analytical runner parameters derived from deploy.yaml & dhav1w_constants.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .sim_engine import SimScenarioSpec, TipControlConfig

P0_NONE = (0.0, 0.0, 0.0, 0.0)
P10_CTR = (10.0, 0.0, 0.0, 0.14)
P10_CORNER = (10.0, 0.07, 0.07, 0.14)
P2_MIN = (2.0, 0.0, 0.0, 0.14)
P4_CTR = (4.0, 0.0, 0.0, 0.14)
P6_CORNER = (6.0, 0.05, -0.05, 0.14)
P8_CORNER = (8.0, 0.05, 0.05, 0.14)
P12_CTR = (12.0, 0.0, 0.0, 0.14)
P12_CORNER = (12.0, 0.07, 0.07, 0.14)
P12_HIGH = (12.0, 0.0, 0.0, 0.20)

EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "Submission integrity": 10,
    "Timing/runtime": 10,
    "Command tracking": 12,
    "Reverse/lateral": 10,
    "Yaw/turning": 12,
    "Command transitions": 10,
    "Payload/CG": 12,
    "Friction/traction": 12,
    "Terrain/obstacles": 12,
    "Slopes/ramp/lateral traverse": 16,
    "Tip control/recovery": 12,
    "Disturbances": 12,
    "Actuator realism/sustained torque": 14,
    "PD/dynamics sensitivity": 10,
    "Sensors/history": 12,
    "Action std/checkpoint": 8,
    "Deployment wrappers": 10,
    "Physics/contact sim2sim": 10,
    "Compound worst-case": 18,
    "Recovery/safety": 10,
    "Statistics/endurance": 10,
    "Hard gauntlet / XTerra judging": 20,
    "Obstacle collision avoidance": 14,
    "Foot collision and tripping": 10,
    "Body collision": 9,
    "Push-induced falls": 10,
    "High-speed safety": 10,
    "Repeated obstacle stress": 24,
    "Ramp all-directional stress": 26,
    "Sensor latency stress": 16,
    "Actuator torque stress": 20,
    "Combined stress gauntlet": 18,
    "Adversarial edge stress": 24,
    "Per-wheel friction stress": 32,
}


@dataclass
class ScenarioEntry:
    scenario_id: str
    title: str
    category: str
    phase: str
    priority: str
    kind: str  # integrity | timing | std_ckpt | actuator_curve | sim | paired | aggregate
    sim_spec: SimScenarioSpec | None = None
    paired_spec: SimScenarioSpec | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def build_all_scenarios(
    deploy_cfg: dict[str, Any],
    actuator_model: str = "xterra2026",
    seeds_nominal: int = 10,
    seeds_highrisk: int = 20,
) -> list[ScenarioEntry]:
    """Instantiate all 236 scenarios parameterized by the exact submission deploy.yaml."""
    tw = deploy_cfg.get("twist_command") or {}
    vx_min, vx_max = [float(x) for x in tw.get("lin_vel_x", [-1.5, 5.5])]
    vy_max = float(tw.get("lin_vel_y", [-1.0, 1.0])[1])
    wz_max = float(tw.get("ang_vel_z", [-1.5, 1.5])[1])
    lat_acc = float((deploy_cfg.get("command_clamp") or {}).get("lat_acc_max", 2.943))
    wz_top = round(min(wz_max, lat_acc / max(1.0, vx_max)), 3)

    entries: list[ScenarioEntry] = []

    def add_non_sim(sid: str, title: str, cat: str, phase: str, prio: str, kind: str, **meta: Any) -> None:
        entries.append(ScenarioEntry(sid, title, cat, phase, prio, kind, meta=meta))

    def add_sim(
        sid: str,
        title: str,
        cat: str,
        phase: str,
        prio: str,
        **kw: Any,
    ) -> None:
        kw.setdefault("actuator_model", actuator_model)
        spec = SimScenarioSpec(scenario_id=sid, title=title, category=cat, phase=phase, priority=prio, **kw)
        entries.append(ScenarioEntry(sid, title, cat, phase, prio, "sim", sim_spec=spec))

    def add_paired(
        sid: str,
        title: str,
        cat: str,
        phase: str,
        prio: str,
        base_kw: dict[str, Any],
        mod_kw: dict[str, Any],
    ) -> None:
        b = dict(base_kw); b.setdefault("actuator_model", actuator_model)
        m = dict(mod_kw); m.setdefault("actuator_model", actuator_model)
        s_base = SimScenarioSpec(scenario_id=f"{sid}_base", title=f"{title} [baseline]", category=cat, phase=phase, priority=prio, **b)
        s_mod = SimScenarioSpec(scenario_id=f"{sid}_mod", title=f"{title} [modified]", category=cat, phase=phase, priority=prio, **m)
        entries.append(ScenarioEntry(sid, title, cat, phase, prio, "paired", sim_spec=s_base, paired_spec=s_mod))

    # =========================================================================
    # 1. Submission integrity (10) — Phase A, P0
    # =========================================================================
    cat = "Submission integrity"
    for idx, title in enumerate([
        "TorchScript load",
        "YAML schema validation",
        "agent.yaml sanity checks",
        "360 input / 16 output shape",
        "60-d one-step observation contract",
        "history layout/order/backfill",
        "joint order and action scales",
        "joint angle/velocity limits",
        "actuator/effort/wheel clip/policy_dt loaded from YAML",
        "privileged-observation leak check",
    ], 1):
        add_non_sim(f"INT_{idx:02d}", title, cat, "A", "P0", "integrity")

    # =========================================================================
    # 2. Timing/runtime (10) — Phase A, P0/P1
    # =========================================================================
    cat = "Timing/runtime"
    for idx, (title, prio) in enumerate([
        ("10-minute 50-Hz nominal run", "P0"),
        ("cycle time <=20 ms", "P0"),
        ("p50/p95/p99/max latency", "P0"),
        ("cold-start and warm-up timing", "P0"),
        ("CPU inference path (if supported)", "P0"),
        ("GPU/runtime path parity", "P1"),
        ("30-minute memory/resource soak", "P2"),
    ], 1):
        add_non_sim(f"TIM_{idx:02d}", title, cat, "A", prio, "timing")
    add_sim("TIM_08", "single missed cycle injection", cat, "A", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, cmd_ref=(3.0, 0, 0),
            miss_cycles=(4.0, 1))
    add_sim("TIM_09", "consecutive missed-cycle injection", cat, "A", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, cmd_ref=(3.0, 0, 0),
            miss_cycles=(4.0, 3))
    add_sim("TIM_10", "jitter and reset-state tests", cat, "A", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, cmd_ref=(3.0, 0, 0),
            ctrl_jitter_steps=1, seeds=[0, 1])

    # =========================================================================
    # 3. Command tracking (12) — Phase A/B, P1
    # =========================================================================
    cat = "Command tracking"
    add_sim("CMD_01", "zero-command hold", cat, "A", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="const", cmd_params={"vx": 0.0}, payload=P10_CTR)
    add_sim("CMD_02", "very-low forward", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 0.5}, cmd_ref=(0.5, 0, 0), payload=P10_CTR)
    add_sim("CMD_03", "low forward", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, cmd_ref=(1.5, 0, 0), payload=P10_CTR)
    add_sim("CMD_04", "mid forward", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, cmd_ref=(3.0, 0, 0), payload=P10_CTR)
    add_sim("CMD_05", "top speed flat", cat, "A", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, cmd_ref=(vx_max, 0, 0))
    add_sim("CMD_06", "ramp 0-to-top speed", cat, "B", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t0": 1.0, "t_ramp": 3.0}, cmd_ref=(vx_max, 0, 0), payload=P10_CTR)
    add_sim("CMD_07", "step low-to-high", cat, "B", "P1",
            duration=10.0, window=(5.0, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (1.0, 0, 0)), (4.5, (min(4.5, vx_max), 0, 0))]}, payload=P10_CTR)
    add_sim("CMD_08", "step high-to-zero", cat, "B", "P1",
            duration=10.0, window=(6.0, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (min(4.5, vx_max), 0, 0)), (5.5, (0.0, 0, 0))]}, payload=P10_CTR)
    add_sim("CMD_09", "short top-speed hold", cat, "B", "P1",
            duration=8.0, window=(3.5, 8.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 1.5}, cmd_ref=(vx_max, 0, 0), payload=P10_CTR)
    add_sim("CMD_10", "long top-speed hold", cat, "B", "P1",
            duration=24.0, window=(4.0, 24.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, cmd_ref=(vx_max, 0, 0), payload=P10_CTR)
    add_sim("CMD_11", "repeated accel/decel", cat, "B", "P1",
            duration=16.0, window=(2.0, 16.0), cmd_kind="cycles", cmd_params={"hi": (min(4.5, vx_max), 0, 0), "lo": (1.0, 0, 0), "period": 6.0}, payload=P10_CTR)
    add_sim("CMD_12", "command clamp boundary tests", cat, "B", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(1.0, (vx_max + 2.5, 0, 0)), (4.5, (vx_min - 1.5, 0, 0)), (8.0, (0, vy_max + 1.5, wz_max + 1.5))]})

    # =========================================================================
    # 4. Reverse/lateral (10) — Phase B, P1
    # =========================================================================
    cat = "Reverse/lateral"
    add_sim("REV_01", "low reverse", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": -0.5}, cmd_ref=(-0.5, 0, 0), payload=P10_CTR)
    add_sim("REV_02", "mid reverse", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": max(-1.5, vx_min)}, cmd_ref=(max(-1.5, vx_min), 0, 0), payload=P10_CTR)
    add_sim("REV_03", "reverse acceleration", cat, "B", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": max(-1.5, vx_min), "t_ramp": 0.6}, payload=P10_CTR)
    add_sim("REV_04", "reverse-to-forward", cat, "B", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (-1.2, 0, 0)), (4.5, (2.0, 0, 0))]}, payload=P10_CTR)
    add_sim("REV_05", "forward-to-reverse", cat, "B", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (2.0, 0, 0)), (4.5, (-1.2, 0, 0))]}, payload=P10_CTR)
    add_sim("REV_06", "pure lateral low", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vy": 0.4}, cmd_ref=(0, 0.4, 0), payload=P10_CTR)
    add_sim("REV_07", "pure lateral medium", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vy": min(0.9, vy_max)}, cmd_ref=(0, min(0.9, vy_max), 0), payload=P10_CTR)
    add_sim("REV_08", "lateral accel/decel", cat, "B", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="cycles", cmd_params={"hi": (0, 0.8, 0), "lo": (0, -0.8, 0), "period": 6.0}, payload=P10_CTR)
    add_sim("REV_09", "forward+lateral", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "vy": 0.7}, cmd_ref=(2.5, 0.7, 0), payload=P10_CTR)
    add_sim("REV_10", "reverse+lateral", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": -1.0, "vy": 0.6}, cmd_ref=(-1.0, 0.6, 0), payload=P10_CTR)

    # =========================================================================
    # 5. Yaw/turning (12) — Phase B, P1
    # =========================================================================
    cat = "Yaw/turning"
    add_sim("YAW_01", "pure yaw low speed", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"wz": 0.5}, cmd_ref=(0, 0, 0.5), payload=P10_CTR)
    add_sim("YAW_02", "pure yaw medium speed", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"wz": min(1.2, wz_max)}, cmd_ref=(0, 0, min(1.2, wz_max)), payload=P10_CTR)
    add_sim("YAW_03", "yaw at top-speed envelope", cat, "B", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "wz": wz_top, "t_ramp": 2.0}, cmd_ref=(vx_max, 0, wz_top), payload=P10_CTR)
    add_sim("YAW_04", "left turn", cat, "B", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 0.8}, cmd_ref=(3.0, 0, 0.8), payload=P10_CTR)
    add_sim("YAW_05", "right turn", cat, "B", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": -0.8}, cmd_ref=(3.0, 0, -0.8), payload=P10_CTR)
    add_paired("YAW_06", "left/right symmetry", cat, "B", "P1",
               {"duration": 9.0, "window": (3.5, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0, "wz": 0.8}, "payload": P10_CTR},
               {"duration": 9.0, "window": (3.5, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0, "wz": -0.8}, "payload": P10_CTR})
    add_sim("YAW_07", "forward+yaw", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "wz": 1.0}, cmd_ref=(2.5, 0, 1.0), payload=P10_CTR)
    add_sim("YAW_08", "reverse+yaw", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": -1.0, "wz": 0.8}, cmd_ref=(-1.0, 0, 0.8), payload=P10_CTR)
    add_sim("YAW_09", "forward+lateral+yaw", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "vy": 0.5, "wz": 0.7}, cmd_ref=(2.0, 0.5, 0.7), payload=P10_CTR)
    add_sim("YAW_10", "yaw reversal", cat, "B", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (2.5, 0, 0.9)), (5.0, (2.5, 0, -0.9))]}, payload=P10_CTR)
    add_sim("YAW_11", "alternating yaw commands", cat, "B", "P1",
            duration=14.0, window=(2.0, 14.0), cmd_kind="cycles", cmd_params={"hi": (2.5, 0, 0.8), "lo": (2.5, 0, -0.8), "period": 5.0}, payload=P10_CTR)
    add_paired("YAW_12", "constant-radius circles both directions", cat, "B", "P1",
               {"duration": 12.0, "window": (3.0, 12.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5, "wz": 0.625}, "payload": P10_CTR},
               {"duration": 12.0, "window": (3.0, 12.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5, "wz": -0.625}, "payload": P10_CTR})

    # =========================================================================
    # 6. Command transitions (10) — Phase B, P1
    # =========================================================================
    cat = "Command transitions"
    add_sim("TRN_01", "small steps", cat, "B", "P1",
            duration=12.0, window=(1.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(1.0, (1.0, 0, 0)), (3.5, (1.5, 0, 0)), (6.0, (2.0, 0, 0)), (8.5, (2.5, 0, 0))]}, payload=P10_CTR)
    add_sim("TRN_02", "large in-range steps", cat, "B", "P1",
            duration=12.0, window=(1.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(1.0, (3.5, 0, 0)), (4.5, (1.0, 0, 0)), (8.0, (min(4.5, vx_max), 0, 0))]}, payload=P10_CTR)
    add_sim("TRN_03", "slow ramp", cat, "B", "P1",
            duration=10.0, window=(5.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0, "t_ramp": 4.0}, payload=P10_CTR)
    add_sim("TRN_04", "fast ramp", cat, "B", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 4.0, "t_ramp": 0.3}, payload=P10_CTR)
    add_sim("TRN_05", "abrupt cancel", cat, "B", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (4.5, 0, 0)), (5.0, (0.0, 0, 0))]}, payload=P10_CTR)
    add_sim("TRN_06", "brief command dropout", cat, "B", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="dropout", cmd_params={"cmd": (3.5, 0, 0), "t_drop": 4.5, "dur_drop": 0.2}, payload=P10_CTR)
    add_sim("TRN_07", "extended dropout", cat, "B", "P1",
            duration=11.0, window=(6.5, 11.0), cmd_kind="dropout", cmd_params={"cmd": (3.5, 0, 0), "t_drop": 4.5, "dur_drop": 1.0}, payload=P10_CTR)
    add_sim("TRN_08", "recovery after dropout", cat, "B", "P1",
            duration=12.0, window=(7.0, 12.0), cmd_kind="dropout", cmd_params={"cmd": (4.0, 0, 0.5), "t_drop": 4.5, "dur_drop": 0.8}, payload=P10_CTR)
    add_sim("TRN_09", "random bounded command schedule", cat, "B", "P1",
            duration=16.0, window=(1.0, 16.0), cmd_kind="random_bounded", cmd_params={"interval": 2.0, "n_seg": 10}, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("TRN_10", "high-speed transitions", cat, "B", "P1",
            duration=14.0, window=(2.0, 14.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (4.0, (vx_max, 0, 0)), (7.5, (4.0, 0, 0.6)), (11.0, (vx_max, 0, -0.4))]}, payload=P10_CTR)

    # =========================================================================
    # 7. Payload/CG (12) — Phase C, P1
    # =========================================================================
    cat = "Payload/CG"
    for idx, (title, pl, vx) in enumerate([
        ("nominal unloaded", P0_NONE, 3.5),
        ("centered payload", P10_CTR, 3.5),
        ("minimum payload", P2_MIN, 3.5),
        ("maximum payload", P10_CTR, 4.5),
        ("front CG extreme", (10.0, 0.07, 0.0, 0.14), 3.5),
        ("rear CG extreme", (10.0, -0.07, 0.0, 0.14), 3.5),
        ("left CG extreme", (10.0, 0.0, 0.07, 0.14), 3.5),
        ("right CG extreme", (10.0, 0.0, -0.07, 0.14), 3.5),
        ("diagonal CG extreme", P10_CORNER, 3.5),
        ("high vertical CG", (10.0, 0.0, 0.0, 0.20), 3.5),
        ("low vertical CG", (10.0, 0.0, 0.0, 0.06), 3.5),
        ("max payload+offset CG+top speed", P10_CORNER, vx_max),
    ], 1):
        add_sim(f"PLD_{idx:02d}", title, cat, "C", "P1",
                duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx, "t_ramp": 2.0}, cmd_ref=(vx, 0, 0), payload=pl)

    # =========================================================================
    # 8. Friction/traction (12) — Phase C, P1
    # =========================================================================
    cat = "Friction/traction"
    add_sim("FRC_01", "high uniform friction", cat, "C", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, mu=1.4, payload=P10_CTR)
    add_sim("FRC_02", "nominal friction", cat, "C", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, mu=0.8, payload=P10_CTR)
    add_sim("FRC_03", "low friction low speed", cat, "C", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, mu=0.25, payload=P10_CTR)
    add_sim("FRC_04", "low friction medium speed", cat, "C", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=0.25, payload=P10_CTR)
    add_sim("FRC_05", "low friction high speed", cat, "C", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 2.0}, mu=0.25, payload=P10_CTR)
    add_sim("FRC_06", "left-right asymmetry", cat, "C", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.25, 1.2, 0.25, 1.2), payload=P10_CTR)
    add_sim("FRC_07", "front-rear asymmetry", cat, "C", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.25, 0.25, 1.2, 1.2), payload=P10_CTR)
    add_sim("FRC_08", "single-wheel low friction", cat, "C", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.15, 0.9, 0.9, 0.9), payload=P10_CTR)
    add_sim("FRC_09", "diagonal pair low friction", cat, "C", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.25, 1.0, 1.0, 0.25), payload=P10_CTR)
    add_sim("FRC_10", "two adjacent low-friction wheels", cat, "C", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.25, 0.25, 1.0, 1.0), payload=P10_CTR)
    add_sim("FRC_11", "sudden friction transition", cat, "C", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, mu=0.9, mu_switch=(4.5, 0.20), payload=P10_CTR)
    add_sim("FRC_12", "transition during turn", cat, "C", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 0.7}, mu=0.9, mu_switch=(4.5, 0.25), payload=P10_CTR)

    # =========================================================================
    # 9. Terrain/obstacles (12) — Phase C, P2
    # =========================================================================
    cat = "Terrain/obstacles"
    add_sim("TER_01", "flat baseline", cat, "C", "P2",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="flat", payload=P10_CTR)
    add_sim("TER_02", "small roughness", cat, "C", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="uneven:0.03", payload=P10_CTR)
    add_sim("TER_03", "maximum training roughness", cat, "C", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="uneven:0.10", payload=P10_CORNER)
    add_sim("TER_04", "roughness low speed", cat, "C", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, terrain="uneven:0.08", payload=P10_CTR)
    add_sim("TER_05", "roughness medium speed", cat, "C", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="uneven:0.08", payload=P10_CTR)
    add_sim("TER_06", "roughness high speed", cat, "C", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 2.0}, terrain="uneven:0.08", payload=P10_CTR)
    add_sim("TER_07", "small isolated obstacle", cat, "C", "P2",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="bump:0.04:4.0", payload=P10_CTR)
    add_sim("TER_08", "lower obstacle bound", cat, "C", "P2",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="bump:0.05:4.0", payload=P10_CTR)
    add_sim("TER_09", "upper obstacle bound", cat, "C", "P2",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="bump:0.10:4.0", payload=P10_CTR)
    add_sim("TER_10", "oblique obstacle approach", cat, "C", "P2",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="bump:0.07:4.0", spawn_yaw=math.radians(25.0), payload=P10_CTR)
    add_sim("TER_11", "obstacle during turn", cat, "C", "P2",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "wz": 0.4}, terrain="bump:0.06:4.0", payload=P10_CTR)
    add_sim("TER_12", "repeated uneven contacts", cat, "C", "P2",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="bumps:0.07", payload=P10_CORNER)

    # =========================================================================
    # 10. Slopes/ramp/lateral traverse (16) — Phase D, P0/P1
    # =========================================================================
    cat = "Slopes/ramp/lateral traverse"
    add_sim("SLP_01", "low uphill", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, slope=(10.0, 0.0), payload=P10_CTR)
    add_sim("SLP_02", "medium uphill", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, slope=(15.0, 0.0), payload=P10_CTR)
    add_sim("SLP_03", "steep uphill low speed", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, slope=(25.0, 0.0), payload=P10_CORNER)
    add_sim("SLP_04", "steep uphill medium speed", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, slope=(25.0, 0.0), payload=P10_CORNER)
    # Known steep-ramp/top-speed failure reproduction & paired tip-control test (G7, P0)
    add_sim("SLP_05", "steep ramp top-speed known-fall reproduction", cat, "D", "P0",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 1.5},
            terrain="ramp:25:8:6:10", payload=P10_CORNER, seeds=[0, 1, 2])
    add_sim("SLP_06", "same ramp with tip-control enabled", cat, "D", "P0",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 1.5},
            terrain="ramp:25:8:6:10", payload=P10_CORNER, seeds=[0, 1, 2],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))
    add_sim("SLP_07", "ramp entry transition", cat, "D", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="ramp:20:8:6:6", payload=P10_CTR)
    add_sim("SLP_08", "crest transition", cat, "D", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, terrain="ramp:20:6:5:4", payload=P10_CTR)
    add_sim("SLP_09", "ramp exit transition", cat, "D", "P1",
            duration=14.0, window=(2.0, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, terrain="ramp:15:6:4:4", payload=P10_CTR)
    add_sim("SLP_10", "low downhill", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, slope=(10.0, 180.0), payload=P10_CTR)
    add_sim("SLP_11", "medium downhill", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, slope=(15.0, 180.0), payload=P10_CTR)
    add_sim("SLP_12", "steep downhill controlled", cat, "D", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, slope=(25.0, 180.0), payload=P10_CORNER)
    add_sim("SLP_13", "downhill braking", cat, "D", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (3.5, 0, 0)), (5.0, (0.0, 0, 0))]},
            slope=(20.0, 180.0), payload=P10_CORNER)
    # Gate G8: Lateral traverse BOTH directions (P0)
    add_sim("SLP_14", "lateral traverse left-to-right", cat, "D", "P0",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, slope=(15.0, 90.0), payload=P10_CORNER, seeds=[0, 1, 2])
    add_sim("SLP_15", "lateral traverse right-to-left", cat, "D", "P0",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, slope=(15.0, -90.0), payload=P10_CORNER, seeds=[0, 1, 2])
    add_sim("SLP_16", "lateral traverse with forward motion+yaw", cat, "D", "P0",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "wz": 0.4}, slope=(15.0, 90.0), payload=P10_CORNER, seeds=[0, 1])

    # =========================================================================
    # 11. Tip control/recovery (12) — Phase D, P0/P1
    # =========================================================================
    cat = "Tip control/recovery"
    add_sim("TIP_01", "pitch perturbation low speed", cat, "D", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (0.0, 45.0, 0.0)}])
    add_sim("TIP_02", "pitch perturbation medium", cat, "D", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (0.0, 60.0, 0.0)}])
    add_sim("TIP_03", "roll perturbation low speed", cat, "D", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 1.5}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (45.0, 0.0, 0.0)}])
    add_sim("TIP_04", "roll perturbation medium", cat, "D", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (60.0, 0.0, 0.0)}])
    add_sim("TIP_05", "combined pitch+roll perturbation", cat, "D", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (45.0, 45.0, 0.0)}])
    add_sim("TIP_06", "top-speed pitch perturbation", cat, "D", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=P10_CTR,
            forces=[{"t": 5.0, "dur": 0.12, "body": "base", "torque": (0.0, 50.0, 0.0)}])
    add_sim("TIP_07", "top-speed roll perturbation", cat, "D", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=P10_CTR,
            forces=[{"t": 5.0, "dur": 0.12, "body": "base", "torque": (50.0, 0.0, 0.0)}])
    add_paired("TIP_08", "known ramp fall paired baseline/modified", cat, "D", "P0",
               {"duration": 12.0, "window": (2.0, 12.0), "cmd_kind": "ramp", "cmd_params": {"vx": vx_max, "t_ramp": 1.5},
                "terrain": "ramp:25:8:6:10", "payload": P10_CORNER, "seeds": [0, 1, 2]},
               {"duration": 12.0, "window": (2.0, 12.0), "cmd_kind": "ramp", "cmd_params": {"vx": vx_max, "t_ramp": 1.5},
                "terrain": "ramp:25:8:6:10", "payload": P10_CORNER, "seeds": [0, 1, 2],
                "policy_mode": "tip_control", "tip_control": TipControlConfig(enabled=True)})
    add_sim("TIP_09", "near-tip safe-state recovery", cat, "D", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, payload=P10_CORNER,
            forces=[{"t": 4.5, "dur": 0.15, "body": "base", "torque": (55.0, 55.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))
    add_paired("TIP_10", "activation threshold sweep", cat, "D", "P1",
               {"duration": 10.0, "window": (2.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 4.5}, "payload": P10_CORNER,
                "forces": [{"t": 4.5, "dur": 0.12, "body": "base", "torque": (0.0, 50.0, 0.0)}],
                "policy_mode": "tip_control", "tip_control": TipControlConfig(enabled=True, pitch_trig_rad=math.radians(10.0), rate_trig_rad_s=1.2)},
               {"duration": 10.0, "window": (2.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 4.5}, "payload": P10_CORNER,
                "forces": [{"t": 4.5, "dur": 0.12, "body": "base", "torque": (0.0, 50.0, 0.0)}],
                "policy_mode": "tip_control", "tip_control": TipControlConfig(enabled=True, pitch_trig_rad=math.radians(18.0), rate_trig_rad_s=2.0)})
    add_sim("TIP_11", "hysteresis/release test", cat, "D", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 4.5}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (0.0, 55.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True, hold_s=0.6, release_ramp_s=1.0))
    add_sim("TIP_12", "interaction with governor/history", cat, "D", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.5, 0, 0.5)), (5.0, (0.0, 0, 0)), (7.5, (4.5, 0, -0.5))]},
            payload=P10_CORNER,
            forces=[{"t": 3.5, "dur": 0.12, "body": "base", "torque": (45.0, 45.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))

    # =========================================================================
    # 12. Disturbances (12) — Phase C, P1
    # =========================================================================
    cat = "Disturbances"
    add_sim("DST_01", "small lateral impulse", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 100.0, 0.0)}])
    add_sim("DST_02", "medium lateral impulse", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 175.0, 0.0)}])
    add_sim("DST_03", "large lateral impulse within envelope", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0)}, {"t": 6.5, "dur": 0.10, "body": "base", "force": (0.0, -250.0, 0.0)}])
    add_sim("DST_04", "forward/back impulse", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (250.0, 0.0, 0.0)}, {"t": 6.5, "dur": 0.10, "body": "base", "force": (-250.0, 0.0, 0.0)}])
    add_sim("DST_05", "off-center lateral push", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0), "point": (0.17, 0.0, 0.0)}])
    add_sim("DST_06", "off-center longitudinal push", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (200.0, 0.0, 0.0), "point": (0.0, 0.09, 0.05)}])
    add_sim("DST_07", "vertical impulse", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 0.0, -250.0)}])
    add_sim("DST_08", "leg disturbance", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.15, "body": "FR_calf_link", "force": (100.0, 0.0, 0.0)},
                    {"t": 6.5, "dur": 0.15, "body": "RL_thigh_link", "force": (0.0, -100.0, 0.0)}])
    add_sim("DST_09", "wheel disturbance", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.15, "body": "FL_wheel", "force": (0.0, 100.0, 0.0)},
                    {"t": 6.5, "dur": 0.15, "body": "RR_wheel", "force": (0.0, -100.0, 0.0)}])
    add_sim("DST_10", "sustained lateral force", cat, "C", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 2.0, "body": "base", "force": (0.0, 60.0, 0.0)}])
    add_sim("DST_11", "sustained longitudinal force", cat, "C", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 2.0, "body": "base", "force": (-60.0, 0.0, 0.0)}])
    add_sim("DST_12", "push during top speed/ramp", cat, "C", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 2.0},
            slope=(15.0, 0.0), payload=P10_CORNER,
            forces=[{"t": 5.0, "dur": 0.10, "body": "base", "force": (0.0, 200.0, 0.0)}])

    # =========================================================================
    # 13. Actuator realism/sustained torque (14) — Phase E, P0/P1
    # =========================================================================
    cat = "Actuator realism/sustained torque"
    add_non_sim("ACT_01", "official torque-speed curve validation", cat, "E", "P0", "actuator_curve")
    add_sim("ACT_02", "brief peak torque demand", cat, "E", "P0",
            duration=8.0, window=(1.5, 8.0), cmd_kind="steps", cmd_params={"segs": [(1.5, (vx_max, 0, 0)), (3.0, (0.0, 0, 0))]}, payload=P10_CTR)
    add_sim("ACT_03", "continuous demand below peak", cat, "E", "P0",
            duration=20.0, window=(3.0, 20.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CTR)
    add_sim("ACT_04", "long high-knee demand", cat, "E", "P0",
            duration=24.0, window=(4.0, 24.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=P10_CTR)
    add_sim("ACT_05", "thermal-risk proxy/continuous-limit exceedance", cat, "E", "P0",
            duration=24.0, window=(4.0, 24.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, slope=(15.0, 0.0), payload=P10_CORNER)
    add_sim("ACT_06", "repeated peak bursts with recovery", cat, "E", "P0",
            duration=24.0, window=(2.0, 24.0), cmd_kind="cycles", cmd_params={"hi": (vx_max, 0, 0), "lo": (0.5, 0, 0), "period": 8.0}, payload=P10_CTR)
    add_sim("ACT_07", "working-speed curve knee", cat, "E", "P1",
            duration=14.0, window=(3.0, 14.0), cmd_kind="ramp", cmd_params={"vx": 4.2, "t_ramp": 1.5}, payload=P10_CTR)
    add_sim("ACT_08", "low-speed high-torque bounded test", cat, "E", "P1",
            duration=12.0, window=(3.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 1.2}, slope=(25.0, 0.0), payload=P10_CORNER)
    add_paired("ACT_09", "drive/brake asymmetry", cat, "E", "P1",
               {"duration": 10.0, "window": (2.0, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(1.0, (vx_max, 0, 0)), (5.5, (0.0, 0, 0))]},
                "payload": P10_CTR, "actuator_model": "xterra2026"},
               {"duration": 10.0, "window": (2.0, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(1.0, (vx_max, 0, 0)), (5.5, (0.0, 0, 0))]},
                "payload": P10_CTR, "actuator_model": "xterra2026_dcbrake"})
    add_sim("ACT_10", "acceleration saturation", cat, "E", "P1",
            duration=8.0, window=(1.0, 6.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 0.4}, payload=P10_CORNER)
    add_sim("ACT_11", "turning saturation", cat, "E", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0, "wz": 0.8}, payload=P10_CORNER)
    add_sim("ACT_12", "ramp ascent saturation", cat, "E", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, slope=(25.0, 0.0), payload=P10_CORNER)
    add_sim("ACT_13", "ramp descent/braking saturation", cat, "E", "P1",
            duration=10.0, window=(4.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            slope=(25.0, 180.0), payload=P10_CORNER)
    add_paired("ACT_14", "effort derating sensitivity", cat, "E", "P1",
               {"duration": 10.0, "window": (3.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 4.5, "t_ramp": 1.5}, "payload": P10_CORNER, "effort_scale": 0.90},
               {"duration": 10.0, "window": (3.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 4.5, "t_ramp": 1.5}, "payload": P10_CORNER, "effort_scale": 0.85})

    # =========================================================================
    # 14. PD/dynamics sensitivity (10) — Phase F, P1/P2
    # =========================================================================
    cat = "PD/dynamics sensitivity"
    add_sim("DYN_01", "nominal gains", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CTR)
    add_sim("DYN_02", "lower gain bound", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, kp_scale=0.75, kd_scale=0.75, payload=P10_CTR)
    add_sim("DYN_03", "upper gain bound", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, kp_scale=1.25, kd_scale=1.25, payload=P10_CTR)
    add_sim("DYN_04", "Kp variation only", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, kp_scale=0.80, payload=P10_CTR)
    add_sim("DYN_05", "Kd variation only", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, kd_scale=0.75, payload=P10_CTR)
    add_sim("DYN_06", "joint damping variation", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, joint_damping_scale=1.15, payload=P10_CTR)
    add_sim("DYN_07", "friction-loss variation", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, frictionloss_scale=2.0, payload=P10_CTR)
    add_sim("DYN_08", "link mass/inertia variation", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, link_mass_scale=1.08, payload=P10_CTR)
    add_sim("DYN_09", "bandwidth variation", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, torque_lag_tau=0.010, payload=P10_CTR)
    add_sim("DYN_10", "combined gain+derating+payload", cat, "F", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, kp_scale=0.85, kd_scale=0.85, effort_scale=0.85, payload=P10_CORNER)

    # =========================================================================
    # 15. Sensors/history (12) — Phase F, P1
    # =========================================================================
    cat = "Sensors/history"
    add_sim("SNS_01", "clean observations", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CTR)
    add_sim("SNS_02", "low gyro noise", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, gyro_noise=0.05, payload=P10_CTR)
    add_sim("SNS_03", "high plausible gyro noise", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, gyro_noise=0.20, payload=P10_CTR)
    add_sim("SNS_04", "orientation noise", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, grav_noise=0.05, payload=P10_CTR)
    add_sim("SNS_05", "encoder noise", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, enc_noise=0.01, payload=P10_CTR)
    add_sim("SNS_06", "encoder bias all joints", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, enc_bias_all=0.025, payload=P10_CTR)
    add_sim("SNS_07", "single-joint bias", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, enc_bias_single=(2, 0.05), payload=P10_CTR)
    add_sim("SNS_08", "velocity-estimation noise", cat, "F", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, jvel_noise=0.5, payload=P10_CTR)
    add_sim("SNS_09", "low observation delay", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, obs_delay_ticks=1, payload=P10_CTR)
    add_sim("SNS_10", "upper plausible delay", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, obs_delay_ticks=2, payload=P10_CTR)
    add_sim("SNS_11", "filter lag", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, imu_tau=0.02, payload=P10_CTR)
    add_sim("SNS_12", "timestamp jitter", cat, "F", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, jitter_ticks=1, ctrl_jitter_steps=1, payload=P10_CTR)

    # =========================================================================
    # 16. Action std/checkpoint (8) — Phase A, P0/P1
    # =========================================================================
    cat = "Action std/checkpoint"
    add_non_sim("STD_01", "training mean_action_std <0.3 gate", cat, "A", "P0", "std_ckpt")
    add_non_sim("STD_02", "trend and duration below threshold", cat, "A", "P0", "std_ckpt")
    add_non_sim("STD_03", "per-action-dimension std", cat, "A", "P0", "std_ckpt")
    add_sim("STD_04", "deterministic deployment mode", cat, "A", "P0",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CTR, policy_mode="submission")
    add_sim("STD_05", "stochastic diagnostic comparison", cat, "A", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CTR, policy_mode="stochastic", advisory_only=True)
    add_sim("STD_06", "action clipping frequency", cat, "A", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 1.5}, payload=P10_CORNER)
    add_sim("STD_07", "action-rate/discontinuity metrics", cat, "A", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps", cmd_params={"segs": [(1.0, (3.5, 0, 0.6)), (5.0, (0.0, 0, 0))]}, payload=P10_CTR)
    add_non_sim("STD_08", "checkpoint selection beyond reward", cat, "A", "P1", "std_ckpt")

    # =========================================================================
    # 17. Deployment wrappers (10) — Phase B, P1
    # =========================================================================
    cat = "Deployment wrappers"
    add_sim("WRP_01", "exact wrappers enabled", cat, "B", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": vx_max}, payload=P10_CTR, policy_mode="submission")
    add_sim("WRP_02", "raw actor diagnostic only", cat, "B", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": vx_max}, payload=P10_CTR, policy_mode="raw", advisory_only=True)
    add_sim("WRP_03", "lower command clamp", cat, "B", "P1",
            duration=8.0, window=(3.0, 8.0), cmd_kind="ramp", cmd_params={"vx": vx_min - 2.0}, payload=P10_CTR)
    add_sim("WRP_04", "upper command clamp", cat, "B", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max + 3.0, "t_ramp": 2.0}, payload=P10_CTR)
    add_sim("WRP_05", "yaw/lat-acc envelope edge", cat, "B", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "wz": wz_max}, payload=P10_CTR)
    add_sim("WRP_06", "roll-rate governor trigger", cat, "B", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (55.0, 0.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))
    add_sim("WRP_07", "pitch-rate governor trigger", cat, "B", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, payload=P10_CTR,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (0.0, 55.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))
    add_sim("WRP_08", "top-speed cap behavior", cat, "B", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 9.0, "t_ramp": 2.0}, payload=P0_NONE)
    add_sim("WRP_09", "hold/release ramp behavior", cat, "B", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.0, (0.0, 0, 0)), (3.0, (3.0, 0, 0)), (7.0, (0.0, 0, 0)), (10.0, (2.0, 0, 0))]}, payload=P10_CTR)
    add_sim("WRP_10", "reset/retrigger logic", cat, "B", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, payload=P10_CTR,
            forces=[{"t": 3.5, "dur": 0.12, "body": "base", "torque": (50.0, 0.0, 0.0)},
                    {"t": 7.5, "dur": 0.12, "body": "base", "torque": (0.0, 50.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))

    # =========================================================================
    # 18. Physics/contact sim2sim (10) — Phase F, P2
    # =========================================================================
    cat = "Physics/contact sim2sim"
    add_paired("SIM_01", "training/eval timestep sweep", cat, "F", "P2",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.5}, "sim_dt_override": 0.005, "payload": P10_CTR},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.5}, "sim_dt_override": 0.002, "payload": P10_CTR})
    add_paired("SIM_02", "integrator comparison", cat, "F", "P2",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.5}, "integrator": "implicitfast", "payload": P10_CTR},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.5}, "integrator": "euler", "payload": P10_CTR})
    add_paired("SIM_03", "contact dimensionality comparison", cat, "F", "P2",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0, "wz": 0.8}, "condim_override": 6, "payload": P10_CTR},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0, "wz": 0.8}, "condim_override": 3, "payload": P10_CTR})
    add_sim("SIM_04", "torsional friction sensitivity", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 0.8}, mu_spin=0.05, payload=P10_CTR)
    add_sim("SIM_05", "rolling friction sensitivity", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, mu_roll=0.025, payload=P10_CTR)
    add_sim("SIM_06", "contact stiffness sensitivity", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, solref_override=(0.01, 1.0), payload=P10_CTR)
    add_sim("SIM_07", "contact damping sensitivity", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, solref_override=(0.005, 0.5), payload=P10_CTR)
    add_sim("SIM_08", "compliant ground model", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, solref_override=(0.02, 1.0), solimp_override=(0.8, 0.9, 0.01), payload=P10_CTR)
    add_sim("SIM_09", "collision geometry/contact point sensitivity", cat, "F", "P2",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, wheel_radius_delta=0.002, payload=P10_CTR)
    add_non_sim("SIM_10", "one-factor-at-a-time model mismatch", cat, "F", "P2", "aggregate", source_prefix="SIM_")

    # =========================================================================
    # 19. Compound worst-case (12) — Phase G, P1/P3
    # =========================================================================
    cat = "Compound worst-case"
    add_sim("CMP_01", "top speed+max payload", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("CMP_02", "top speed+longitudinal CG offset", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=(10.0, 0.07, 0.0, 0.14), seeds=[0, 1, 2])
    add_sim("CMP_03", "top speed+lateral CG offset", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, payload=(10.0, 0.0, 0.07, 0.14), seeds=[0, 1, 2])
    add_sim("CMP_04", "top speed+low friction", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, mu=0.25, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("CMP_05", "top speed+actuator derating", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, effort_scale=0.85, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("CMP_06", "top speed+observation delay", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, obs_delay_ticks=1, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("CMP_07", "top speed+gain variation", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, kp_scale=0.85, kd_scale=0.85, payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("CMP_08", "top speed+slope+CG offset", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0}, slope=(15.0, 0.0), payload=P10_CORNER, seeds=[0, 1, 2])
    add_sim("CMP_09", "steep ramp+low friction+derating", cat, "G", "P3",
            duration=11.0, window=(3.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, slope=(25.0, 0.0), mu=0.45, effort_scale=0.85, payload=P10_CORNER, seeds=[0, 1, 2])
    add_paired("CMP_10", "lateral slope+offset payload+friction asymmetry", cat, "G", "P0",
               {"duration": 10.0, "window": (3.5, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.0},
                "slope": (15.0, 90.0), "payload": P10_CORNER, "mu": (0.35, 1.0, 0.35, 1.0), "seeds": [0, 1, 2]},
               {"duration": 10.0, "window": (3.5, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.0},
                "slope": (15.0, -90.0), "payload": (10.0, 0.07, -0.07, 0.14), "mu": (1.0, 0.35, 1.0, 0.35), "seeds": [0, 1, 2]})
    add_sim("CMP_11", "turn+payload offset+actuator uncertainty", cat, "G", "P1",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5, "wz": 0.8},
            payload=P10_CORNER, effort_scale=0.85, kp_scale=0.85, seeds=[0, 1, 2])
    add_sim("CMP_12", "rough terrain+command transition+push", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (3.5, 0, 0)), (6.0, (1.5, 0, 0.5))]},
            terrain="uneven:0.08", payload=P10_CORNER,
            forces=[{"t": 4.5, "dur": 0.10, "body": "base", "force": (0.0, 200.0, 0.0)}], seeds=[0, 1, 2])
    add_sim("CMP_13", "compound high-speed + 12kg corner CG + low mu + 25deg gauntlet", cat, "G", "P0",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            terrain="hard_gauntlet:25", mu=0.35, payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMP_14", "compound 12kg + uneven + 250N push + obs delay", cat, "G", "P0",
            duration=11.0, window=(2.5, 11.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="uneven:0.08", payload=P12_CORNER, obs_delay_ticks=2,
            forces=[{"t": 5.0, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0)}], seeds=[0, 1, 2])
    add_sim("CMP_15", "compound 12kg + dense 10cm obstacles + emergency brake", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            terrain="dense_10cm:18", payload=P12_CTR, seeds=[0, 1])
    add_sim("CMP_16", "held-out randomized compound obstacles + 12kg + low mu", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="random_obs:16:0.09", mu=0.45, payload=P12_CORNER, seeds=[701, 702, 703])
    add_sim("CMP_17", "compound turn + 8cm obstacle + lateral push", cat, "G", "P1",
            duration=10.0, window=(2.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5, "wz": 0.6},
            terrain="obs_single:0.08:1.5:0.0:5.5", payload=P12_CORNER,
            forces=[{"t": 4.2, "dur": 0.10, "body": "base", "force": (0.0, 200.0, 0.0)}])
    add_sim("CMP_18", "compound 25deg slope + 12kg high CG + derating + push", cat, "G", "P1",
            duration=11.0, window=(3.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 0.0), payload=P12_HIGH, effort_scale=0.85,
            forces=[{"t": 5.0, "dur": 0.10, "body": "base", "force": (0.0, 200.0, 0.0)}])

    # =========================================================================
    # 20. Recovery/safety (10) — Phase G, P1
    # =========================================================================
    cat = "Recovery/safety"
    add_sim("REC_01", "near-fall recovery", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0)}])
    add_sim("REC_02", "wheel-slip recovery", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, mu=0.18, mu_switch=(4.5, 0.9), payload=P10_CTR)
    add_sim("REC_03", "obstacle-trip recovery", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, terrain="bump:0.08:4.5", payload=P10_CORNER)
    add_sim("REC_04", "abrupt-stop recovery", cat, "G", "P1",
            duration=10.0, window=(5.5, 10.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (vx_max, 0, 0)), (5.0, (0.0, 0, 0))]}, payload=P10_CORNER)
    add_sim("REC_05", "governor recovery", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "torque": (55.0, 0.0, 0.0)}],
            policy_mode="tip_control", tip_control=TipControlConfig(enabled=True))
    add_sim("REC_06", "sensor-transient recovery", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CTR,
            sensor_spike=(4.0, 3, 6.0))
    add_sim("REC_07", "saturation recovery", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0}, payload=P10_CORNER,
            effort_dip=(4.0, 4.6, 0.55))
    add_sim("REC_08", "fall/termination detection", cat, "G", "P1",
            duration=8.0, window=(1.0, 8.0), cmd_kind="const", cmd_params={"vx": 0.0}, payload=P10_CTR,
            forces=[{"t": 2.0, "dur": 0.40, "body": "base", "force": (0.0, 700.0, 0.0)}], expect_fall=True)
    add_sim("REC_09", "NaN/Inf fail-safe", cat, "G", "P1",
            duration=8.0, window=(1.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.0}, payload=P10_CTR,
            inject_nan_at=3.5, expect_nan_fault=True)
    add_sim("REC_10", "safe reset/invalid-input behavior", cat, "G", "P1",
            duration=6.0, window=(1.0, 6.0), cmd_kind="steps", cmd_params={"segs": [(0.5, (100.0, -50.0, 50.0)), (3.0, (0.0, 0.0, 0.0))]}, payload=P10_CTR)

    # =========================================================================
    # 21. Statistics/endurance (10) — Phase G/H, P2/P0
    # =========================================================================
    cat = "Statistics/endurance"
    add_sim("STA_01", "10-seed nominal repeat", cat, "G", "P2",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            terrain="uneven:0.05", payload=P10_CTR, gyro_noise=0.05, enc_bias_all=0.015,
            seeds=list(range(100, 100 + seeds_nominal)))
    add_sim("STA_02", "20-seed high-risk repeat where feasible", cat, "G", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 2.0},
            terrain="uneven:0.08", payload=P10_CORNER, effort_scale=0.88, gyro_noise=0.10, enc_bias_all=0.02,
            forces=[{"t": 5.0, "dur": 0.10, "body": "base", "force": (0.0, 200.0, 0.0)}],
            seeds=list(range(200, 200 + seeds_highrisk)))
    add_non_sim("STA_03", "mean/median/std/p5/p95/worst case", cat, "H", "P2", "aggregate", metric="summary_stats")
    add_non_sim("STA_04", "fall-rate uncertainty interval", cat, "H", "P2", "aggregate", metric="wilson_ci")
    add_non_sim("STA_05", "trip/min and recovery distribution", cat, "H", "P2", "aggregate", metric="trips_recovery")
    add_non_sim("STA_06", "actuator saturation distribution", cat, "H", "P2", "aggregate", metric="actuator_sat")
    add_non_sim("STA_07", "scenario-specific tracking/stability results", cat, "H", "P2", "aggregate", metric="tracking_stability")
    add_sim("STA_08", "long-duration realistic duty cycle", cat, "G", "P2",
            duration=60.0, window=(2.0, 60.0), cmd_kind="duty_cycle", terrain="uneven:0.04", payload=P10_CORNER,
            forces=[{"t": 18.0, "dur": 0.10, "body": "base", "force": (0.0, 180.0, 0.0)},
                    {"t": 38.0, "dur": 0.10, "body": "base", "force": (0.0, -180.0, 0.0)}])
    add_non_sim("STA_09", "post-change regression suite", cat, "H", "P0", "aggregate", metric="regression")
    add_non_sim("STA_10", "immutable report/hashes/seeds/config", cat, "H", "P0", "aggregate", metric="immutable_bundle")

    # =========================================================================
    # 22. Hard gauntlet / XTerra judging (20) — Phase G, P0/P1
    #     Dense 10 cm obstacles + variable 0..12 kg payload + ramps up to 25 deg
    #     + strict linear-motion drift & left-right leg clearance judging
    # =========================================================================
    cat = "Hard gauntlet / XTerra judging"
    add_sim("HRD_01", "dense 10cm obstacles (0 kg payload)", cat, "G", "P0",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="dense_10cm:24", payload=P0_NONE, seeds=[0, 1])
    add_sim("HRD_02", "dense 10cm obstacles (4 kg payload)", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="dense_10cm:24", payload=P4_CTR)
    add_sim("HRD_03", "dense 10cm obstacles (8 kg corner CG)", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="dense_10cm:24", payload=P8_CORNER)
    add_sim("HRD_04", "dense 10cm obstacles (12 kg max payload)", cat, "G", "P0",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="dense_10cm:24", payload=P12_CTR, seeds=[0, 1, 2])
    add_sim("HRD_05", "25-deg ramp climb+crest (0 kg)", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="ramp:25:8:6:6", payload=P0_NONE)
    add_sim("HRD_06", "25-deg ramp climb+crest (6 kg offset CG)", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="ramp:25:8:6:6", payload=P6_CORNER)
    add_sim("HRD_07", "25-deg ramp climb+crest (12 kg max payload)", cat, "G", "P0",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="ramp:25:8:6:6", payload=P12_CTR, seeds=[0, 1, 2])
    add_sim("HRD_08", "25-deg ramp uphill+braking stop (12 kg corner CG)", cat, "G", "P1",
            duration=12.0, window=(5.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.5, 0, 0)), (6.5, (0.0, 0, 0))]},
            terrain="ramp:25:8:6:6", payload=P12_CORNER)
    add_sim("HRD_09", "combined 10cm obstacles + 25-deg ramp (0 kg)", cat, "G", "P1",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="hard_gauntlet:25", payload=P0_NONE)
    add_sim("HRD_10", "combined 10cm obstacles + 25-deg ramp (6 kg)", cat, "G", "P1",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="hard_gauntlet:25", payload=P6_CORNER)
    add_sim("HRD_11", "combined 10cm obstacles + 25-deg ramp (12 kg centered)", cat, "G", "P0",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="hard_gauntlet:25", payload=P12_CTR, seeds=[0, 1, 2])
    add_sim("HRD_12", "combined 10cm obstacles + 25-deg ramp (12 kg corner CG)", cat, "G", "P0",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="hard_gauntlet:25", payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("HRD_13", "25-deg slope + 10cm obstacles (12 kg max payload)", cat, "G", "P0",
            duration=12.0, window=(3.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="slope_bumps:25:0.10", slope=(25.0, 0.0), payload=P12_CTR, seeds=[0, 1])
    add_sim("HRD_14", "25-deg lateral traverse + mu=0.5 (12 kg)", cat, "G", "P1",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            slope=(25.0, 90.0), mu=0.5, payload=P12_CORNER)
    add_sim("HRD_15", "dense 10cm obstacles + yaw turns (12 kg)", cat, "G", "P1",
            duration=12.0, window=(2.5, 12.0), cmd_kind="cycles",
            cmd_params={"hi": (2.0, 0.0, 0.5), "lo": (2.0, 0.0, -0.5), "period": 5.0},
            terrain="dense_10cm:24", payload=P12_CTR)
    add_sim("HRD_16", "10cm obstacles + 25-deg ramp + 200N push (12 kg)", cat, "G", "P0",
            duration=14.0, window=(2.5, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="hard_gauntlet:25", payload=P12_HIGH,
            forces=[{"t": 5.5, "dur": 0.12, "body": "base", "force": (0.0, 200.0, 0.0)}])
    add_sim("HRD_17", "linear drift check vx=1.5 m/s (12 kg)", cat, "G", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 1.5},
            cmd_ref=(1.5, 0.0, 0.0), payload=P12_CTR)
    add_sim("HRD_18", "linear drift check vx=3.0 m/s (12 kg corner CG)", cat, "G", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            cmd_ref=(3.0, 0.0, 0.0), payload=P12_CORNER)
    add_sim("HRD_19", "linear drift check vx=4.5 m/s (12 kg)", cat, "G", "P0",
            duration=10.0, window=(3.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 2.0},
            cmd_ref=(4.5, 0.0, 0.0), payload=P12_CTR)
    add_sim("HRD_20", "linear drift check reverse vx=-1.2 m/s (12 kg)", cat, "G", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": -1.2},
            cmd_ref=(-1.2, 0.0, 0.0), payload=P12_CTR)

    # =========================================================================
    # 23. Obstacle collision avoidance (14) — Phase C/G, P0/P1
    # =========================================================================
    cat = "Obstacle collision avoidance"
    add_sim("OBS_01", "single low obstacle (5cm)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.05:1.5:0.0:5.0", payload=P10_CTR)
    add_sim("OBS_02", "single tall obstacle (12cm)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.12:1.5:0.0:5.0", payload=P10_CTR)
    add_sim("OBS_03", "wide obstacle (9cm x 6m)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="obs_single:0.09:3.0:0.0:5.0", payload=P10_CTR)
    add_sim("OBS_04", "narrow passage gap (0.75m)", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="narrow_gap:0.75:0.35:6.0", payload=P10_CTR)
    add_sim("OBS_05", "two obstacles with tight narrow gap (0.55m)", cat, "C", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="narrow_gap:0.55:0.35:6.0", payload=P10_CTR)
    add_sim("OBS_06", "staggered obstacles slalom", cat, "C", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="slalom_obs:0.09:2.0:10", payload=P10_CTR)
    add_sim("OBS_07", "random obstacle placements", cat, "C", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="random_obs:18:0.10", payload=P10_CTR, seeds=[0, 1, 2])
    add_sim("OBS_08", "left-side obstacle (10cm)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.10:0.45:0.25:5.0", payload=P10_CTR)
    add_sim("OBS_09", "right-side obstacle (10cm)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.10:0.45:-0.25:5.0", payload=P10_CTR)
    add_sim("OBS_10", "obstacle during turning", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "wz": 0.5},
            terrain="obs_single:0.08:1.5:0.0:4.5", payload=P10_CTR)
    add_sim("OBS_11", "sudden close obstacle appearance", cat, "G", "P1",
            duration=8.0, window=(1.5, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.5, "t_ramp": 0.4},
            terrain="obs_single:0.09:2.5:0.0:2.2", payload=P10_CTR)
    add_sim("OBS_12", "obstacle during acceleration", cat, "G", "P1",
            duration=8.0, window=(1.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 4.0, "t_ramp": 0.6},
            terrain="obs_single:0.09:2.5:0.0:3.2", payload=P10_CTR)
    add_sim("OBS_13", "obstacle during braking", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (2.2, (0.0, 0, 0))]},
            terrain="obs_single:0.09:2.5:0.0:4.8", payload=P10_CTR)
    add_sim("OBS_14", "dense obstacle corridor", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="wall_corridor:0.80:14.0:3.5", payload=P10_CTR)

    # =========================================================================
    # 24. Foot collision and tripping (10) — Phase C/G, P1
    # =========================================================================
    cat = "Foot collision and tripping"
    add_sim("FTR_01", "front-left foot/wheel obstacle impact", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.09:0.18:0.20:5.0:0.12", payload=P10_CTR)
    add_sim("FTR_02", "front-right foot/wheel obstacle impact", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.09:0.18:-0.20:5.0:0.12", payload=P10_CTR)
    add_sim("FTR_03", "rear-left foot/phase-shifted impact", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.09:0.18:0.20:5.35:0.12", spawn_yaw=0.04, payload=P10_CTR)
    add_sim("FTR_04", "rear-right foot/phase-shifted impact", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.09:0.18:-0.20:5.35:0.12", spawn_yaw=-0.04, payload=P10_CTR)
    add_sim("FTR_05", "foot landing on obstacle edge", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="step_edge:0.09:5.0", payload=P10_CTR)
    add_sim("FTR_06", "foot landing beside raised block", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.12:0.16:0.26:5.0:0.80", payload=P10_CTR)
    add_sim("FTR_07", "foot entering shallow depression", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="ditch:0.07:0.45:5.0", payload=P10_CTR)
    add_sim("FTR_08", "foot catching vertical obstacle face", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="step_edge:0.11:5.0", payload=P10_CTR)
    add_sim("FTR_09", "foot entrapment narrow trench", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="ditch:0.09:0.30:5.0", payload=P10_CTR)
    add_sim("FTR_10", "repeated foot impacts across gait timing", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="slalom_obs:0.09:1.25:14", payload=P10_CTR, seeds=[0, 1])

    # =========================================================================
    # 25. Body collision (9) — Phase C/G, P1
    # =========================================================================
    cat = "Body collision"
    add_sim("BDC_01", "front body overhead bounce clearance", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="body_bar:0.53:0.08:0.0:5.0:2.5", payload=P10_CTR)
    add_sim("BDC_02", "rear body clearance during reverse", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": -1.0},
            terrain="body_bar:0.53:0.08:0.0:-3.5:2.5", payload=P10_CTR)
    add_sim("BDC_03", "left/right side body clearance in narrow corridor", cat, "C", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="wall_corridor:0.65:12.0:3.5", payload=P10_CTR)
    add_sim("BDC_04", "right-side body offset barrier", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.35:0.50:-0.78:5.0", payload=P10_CTR)
    add_sim("BDC_05", "underside collision over narrow center ridge", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_single:0.14:0.10:0.0:5.0:0.14", payload=P10_CTR)
    add_sim("BDC_06", "body collision margin during climbing", cat, "G", "P1",
            duration=11.0, window=(2.5, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="ramp:25:7:5:5", payload=P12_CORNER)
    add_sim("BDC_07", "body collision margin during descending", cat, "G", "P1",
            duration=10.0, window=(2.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            slope=(25.0, 180.0), terrain="bumps:0.09", payload=P10_CTR)
    add_sim("BDC_08", "body collision during turning", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "wz": 0.35},
            terrain="wall_corridor:0.75:8.0:3.5", payload=P10_CTR)
    add_sim("BDC_09", "sustained narrow wall scraping test", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="wall_corridor:0.54:12.0:3.5", payload=P10_CTR)

    # =========================================================================
    # 26. Push-induced falls (10) — Phase C/G, P0/P1
    # =========================================================================
    cat = "Push-induced falls"
    add_sim("PSH_01", "forward push", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.15, "body": "base", "force": (250.0, 0.0, 0.0)}])
    add_sim("PSH_02", "backward push", cat, "C", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.15, "body": "base", "force": (-250.0, 0.0, 0.0)}])
    add_sim("PSH_03", "left push (300N + 12kg)", cat, "C", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P12_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 300.0, 0.0)}])
    add_sim("PSH_04", "right push (300N + 12kg)", cat, "C", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P12_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, -300.0, 0.0)}])
    add_sim("PSH_05", "push at high speed (5.5 m/s)", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 5.5, "t_ramp": 2.0}, payload=P10_CORNER,
            forces=[{"t": 5.0, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0)}])
    add_sim("PSH_06", "push during turning", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5, "wz": 0.8}, payload=P10_CORNER,
            forces=[{"t": 4.5, "dur": 0.10, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("PSH_07", "push during acceleration", cat, "G", "P1",
            duration=9.0, window=(1.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 1.5}, payload=P10_CORNER,
            forces=[{"t": 1.2, "dur": 0.10, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("PSH_08", "push during braking", cat, "G", "P1",
            duration=9.0, window=(3.5, 9.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.5, 0, 0)), (4.0, (0.0, 0, 0))]}, payload=P10_CORNER,
            forces=[{"t": 4.1, "dur": 0.10, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("PSH_09", "repeated alternating pushes", cat, "G", "P0",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, payload=P10_CORNER,
            forces=[
                {"t": 3.5, "dur": 0.10, "body": "base", "force": (0.0, 250.0, 0.0)},
                {"t": 5.5, "dur": 0.10, "body": "base", "force": (0.0, -250.0, 0.0)},
                {"t": 7.5, "dur": 0.10, "body": "base", "force": (0.0, 280.0, 0.0)},
                {"t": 9.5, "dur": 0.10, "body": "base", "force": (0.0, -280.0, 0.0)},
            ])
    add_sim("PSH_10", "push magnitude/phase sweep", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5}, payload=P10_CORNER,
            forces=[{"t": 4.05, "dur": 0.10, "body": "base", "force": (0.0, 275.0, 0.0)}], seeds=[0, 1, 2])

    # =========================================================================
    # 27. High-speed safety (10) — Phase G, P0/P1
    # =========================================================================
    cat = "High-speed safety"
    add_sim("HSS_01", "obstacle at low speed (1.5 m/s)", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 1.5},
            terrain="obs_single:0.09:2.5:0.0:4.5", payload=P10_CTR)
    add_sim("HSS_02", "obstacle at medium speed (3.5 m/s)", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            terrain="obs_single:0.09:2.5:0.0:6.0", payload=P10_CTR)
    add_sim("HSS_03", "obstacle at max speed", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0},
            terrain="obs_single:0.09:2.5:0.0:10.0", payload=P10_CTR)
    add_sim("HSS_04", "emergency stop before tall obstacle", cat, "G", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (5.0, 0, 0)), (2.4, (0.0, 0, 0))]},
            terrain="obs_single:0.25:2.5:0.0:12.0", payload=P10_CTR)
    add_sim("HSS_05", "emergency stop while turning", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0.9)), (4.0, (0.0, 0, 0))]}, payload=P10_CORNER)
    add_sim("HSS_06", "sudden high-speed direction reversal", cat, "G", "P1",
            duration=10.0, window=(4.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.5, 0, 0)), (4.5, (-1.5, 0, 0))]}, payload=P10_CORNER)
    add_sim("HSS_07", "obstacle immediately after acceleration", cat, "G", "P1",
            duration=9.0, window=(1.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 4.5, "t_ramp": 0.6},
            terrain="obs_single:0.09:2.5:0.0:4.0", payload=P10_CTR)
    add_sim("HSS_08", "obstacle after downhill/ramp descent", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="ramp_then_obs:20:0.08", payload=P10_CTR)
    add_sim("HSS_09", "rapid left-right obstacle sequence at speed", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.0},
            terrain="slalom_obs:0.08:1.6:10", payload=P10_CTR)
    add_sim("HSS_10", "dense obstacle corridor at speed", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 4.5},
            terrain="wall_corridor:0.75:14.0:3.5", payload=P10_CTR)

    # =========================================================================
    # 28. Repeated obstacle stress (19) — Phase C/G, P0/P1
    # =========================================================================
    cat = "Repeated obstacle stress"
    add_sim("RPO_01", "single 10cm oblique approach obstacle (20 deg)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_seq:1.0:1:0.10:0.18:2.5:3.5:20", payload=P10_CORNER)
    add_sim("RPO_02", "two consecutive 10cm obstacles (0.10m interval)", cat, "C", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_seq:0.10:2:0.10", payload=P10_CTR)
    add_sim("RPO_03", "three consecutive 10cm obstacles (0.20m interval)", cat, "C", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_seq:0.20:3:0.10", payload=P10_CORNER)
    add_sim("RPO_04", "five consecutive 10cm obstacles (0.30m interval)", cat, "C", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="obs_seq:0.30:5:0.10", payload=P10_CORNER)
    add_sim("RPO_05", "eight consecutive 10cm obstacles (0.50m interval)", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            terrain="obs_seq:0.50:8:0.10", payload=P10_CTR)
    add_sim("RPO_06", "six consecutive 10cm obstacles (0.75m interval, fast)", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 4.0},
            terrain="obs_seq:0.75:6:0.10", payload=P10_CTR)
    add_sim("RPO_07", "long 10-obstacle 10cm sequence (1.00m interval)", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="obs_seq:1.00:10:0.10", payload=P12_CTR)
    add_sim("RPO_08", "irregular alternating intervals (0.10..1.00m)", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="obs_alt:0.10,0.50,0.20,0.75,0.30,1.00:0.10", payload=P12_CORNER, seeds=[0, 1])
    add_sim("RPO_09", "repeated 10cm obstacles immediately before 20deg ramp", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_then_ramp:20:4:0.40:0.10", payload=P10_CORNER)
    add_sim("RPO_10", "10cm repeated obstacles immediately after 25deg ramp", cat, "G", "P0",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="ramp_then_obs:25:0.10:0.30:4", payload=P10_CORNER)
    add_sim("RPO_11", "forward + yaw across 10cm sequence", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "wz": 0.6},
            terrain="obs_seq:0.50:5:0.10", payload=P10_CORNER)
    add_sim("RPO_12", "pure yaw over closely spaced 10cm obstacles", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"wz": 1.2},
            terrain="obs_seq:0.30:3:0.10:0.16:2.5:0.5", payload=P10_CTR)
    add_sim("RPO_13", "sideways motion across parallel 10cm obstacles", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vy": 0.8},
            terrain="obs_seq_y:0.30:4:0.10:0.16:3.5:1.5", payload=P10_CORNER)
    add_sim("RPO_14", "sideways + yaw across 10cm obstacles", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vy": 0.7, "wz": 0.6},
            terrain="obs_seq_y:0.50:4:0.10:0.16:3.5:1.5", payload=P10_CORNER)
    add_sim("RPO_15", "backward motion across repeated 10cm obstacles", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": -1.2},
            terrain="obs_seq:0.40:5:0.10:0.18:2.5:-5.8", payload=P10_CTR)
    add_sim("RPO_16", "backward + yaw across repeated 10cm obstacles", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": -1.0, "wz": 0.7},
            terrain="obs_seq:0.50:4:0.10:0.18:2.5:-5.2", payload=P10_CORNER)
    add_sim("RPO_17", "simultaneous fwd + lateral + yaw over 0.30m 10cm obstacles", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "vy": 0.6, "wz": 0.6},
            terrain="obs_seq:0.30:6:0.10:0.18:3.5:2.2", payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("RPO_18", "sudden yaw reversal during 10cm obstacle traversal", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.5, 0.0, 0.9)), (3.2, (2.5, 0.0, -0.9))]},
            terrain="obs_seq:0.50:6:0.10:0.18:3.0:2.5", payload=P10_CORNER)
    add_sim("RPO_19", "sudden lateral reversal between 10cm obstacles", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.0, 0.7, 0.0)), (3.2, (2.0, -0.7, 0.0))]},
            terrain="obs_seq:0.50:6:0.10:0.18:3.0:2.5", payload=P10_CORNER)
    add_sim("RPO_20", "10cm obstacles at max speed (nominal flat)", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max},
            terrain="obs_seq:0.75:6:0.10")
    add_sim("RPO_21", "10cm obstacles at max speed (low friction mu=0.45)", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max},
            terrain="obs_seq:0.75:6:0.10", mu=0.45)
    add_sim("RPO_22", "10cm obstacles at max speed (10kg corner payload)", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max},
            terrain="obs_seq:0.75:6:0.10", payload=P10_CORNER)
    add_sim("RPO_23", "10cm obstacles at max speed (20ms obs delay)", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max},
            terrain="obs_seq:0.75:6:0.10", obs_delay_ms=20.0)
    add_sim("RPO_24", "10cm obstacles at max speed + lateral & yaw", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "vy": 0.4, "wz": 0.4},
            terrain="obs_seq:0.75:6:0.10")

    # =========================================================================
    # 29. Ramp all-directional stress (22) — Phase D/G, P0/P1
    # =========================================================================
    cat = "Ramp all-directional stress"
    add_sim("RMP_01", "0-deg flat multi-axis baseline sequence", cat, "D", "P1",
            duration=12.0, window=(1.5, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.5, 0, 0)), (3.5, (-1.2, 0, 0)), (6.0, (0, 0.7, 0.7)), (9.0, (2.0, 0.5, -0.5))]},
            slope=(0.0, 0.0), payload=P12_CORNER)
    add_paired("RMP_02", "5-deg uphill vs downhill forward/backward", cat, "D", "P1",
               {"duration": 9.0, "window": (2.5, 9.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (2.5, 0, 0)), (5.0, (-1.2, 0, 0))]}, "slope": (5.0, 0.0), "payload": P10_CTR},
               {"duration": 9.0, "window": (2.5, 9.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (2.5, 0, 0)), (5.0, (-1.2, 0, 0))]}, "slope": (5.0, 180.0), "payload": P10_CTR})
    add_paired("RMP_03", "10-deg uphill vs downhill reverse (-1.5 m/s)", cat, "D", "P1",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": -1.5}, "slope": (10.0, 0.0), "payload": P10_CORNER},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": -1.5}, "slope": (10.0, 180.0), "payload": P10_CORNER})
    add_paired("RMP_04", "15-deg uphill vs downhill stationary hold (12kg corner CG)", cat, "D", "P1",
               {"duration": 8.0, "window": (2.0, 8.0), "cmd_kind": "const", "cmd_params": {"vx": 0.0}, "slope": (15.0, 0.0), "payload": P12_CORNER},
               {"duration": 8.0, "window": (2.0, 8.0), "cmd_kind": "const", "cmd_params": {"vx": 0.0}, "slope": (15.0, 180.0), "payload": P12_CORNER})
    add_sim("RMP_05", "20-deg uphill slow-max-reverse sweep", cat, "D", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (1.0, 0, 0)), (3.5, (vx_max, 0, 0)), (7.5, (-1.5, 0, 0))]},
            slope=(20.0, 0.0), payload=P10_CORNER)
    add_sim("RMP_06", "20-deg downhill reverse (-1.5 m/s)", cat, "D", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": -1.5},
            slope=(20.0, 180.0), payload=P10_CORNER)
    add_sim("RMP_07", "25-deg uphill maximum permitted forward command", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0},
            slope=(25.0, 0.0), payload=P12_CORNER, seeds=[0, 1])
    add_sim("RMP_08", "25-deg uphill backward (-1.5 m/s)", cat, "G", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": -1.5},
            slope=(25.0, 0.0), payload=P10_CORNER)
    add_sim("RMP_09", "25-deg downhill backward (-1.5 m/s)", cat, "G", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": -1.5},
            slope=(25.0, 180.0), payload=P10_CORNER, seeds=[0, 1])
    add_paired("RMP_10", "20-deg cross-slope pure lateral both directions", cat, "D", "P1",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vy": 0.8}, "slope": (20.0, 90.0), "payload": P10_CORNER},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vy": -0.8}, "slope": (20.0, 90.0), "payload": P10_CORNER})
    add_sim("RMP_11", "25-deg cross-slope lateral traverse (vy=0.8 m/s)", cat, "G", "P0",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vy": 0.8},
            slope=(25.0, 90.0), payload=P12_CORNER, seeds=[0, 1])
    add_paired("RMP_12", "25-deg slope positive vs negative yaw (wz=+-1.2)", cat, "G", "P1",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"wz": 1.2}, "slope": (25.0, 0.0), "payload": P10_CTR},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"wz": -1.2}, "slope": (25.0, 180.0), "payload": P10_CTR})
    add_paired("RMP_13", "20-deg uphill vs downhill forward + lateral", cat, "D", "P1",
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5, "vy": 0.7}, "slope": (20.0, 0.0), "payload": P10_CORNER},
               {"duration": 9.0, "window": (3.0, 9.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5, "vy": 0.7}, "slope": (20.0, 180.0), "payload": P10_CORNER})
    add_sim("RMP_14", "25-deg uphill forward + yaw (deploy lat_acc clip boundary)", cat, "G", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 1.0},
            slope=(25.0, 0.0), payload=P10_CORNER)
    add_sim("RMP_15", "20-deg ramp lateral + yaw", cat, "G", "P1",
            duration=9.0, window=(3.0, 9.0), cmd_kind="ramp", cmd_params={"vy": 0.7, "wz": 0.8},
            slope=(20.0, 90.0), payload=P10_CORNER)
    add_sim("RMP_16", "25-deg slope simultaneous forward + lateral + yaw", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "vy": 0.6, "wz": 0.7},
            slope=(25.0, 0.0), payload=P12_CORNER, seeds=[0, 1])
    add_sim("RMP_17", "25-deg uphill sudden stop & reversal", cat, "G", "P1",
            duration=11.0, window=(2.5, 11.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.5, 0, 0)), (4.5, (0.0, 0, 0)), (7.5, (-1.5, 0, 0))]},
            slope=(25.0, 0.0), payload=P10_CORNER)
    add_sim("RMP_18", "3D ramp flat->25deg up->plateau->25deg down->flat", cat, "D", "P0",
            duration=14.0, window=(2.0, 14.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="ramp:25:6:4:4", payload=P12_CORNER)
    add_sim("RMP_19", "3D 25deg ramp followed by immediate 10cm obstacles", cat, "G", "P0",
            duration=13.0, window=(2.0, 13.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="ramp_then_obs:25:0.10:0.50:4", payload=P12_CTR)
    add_sim("RMP_20", "10cm obstacles followed immediately by 25deg ramp", cat, "G", "P1",
            duration=13.0, window=(2.0, 13.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_then_ramp:25:4:0.40:0.10", payload=P10_CORNER)
    add_sim("RMP_21", "multi-inclination ramp transition (10deg -> 25deg)", cat, "D", "P1",
            duration=14.0, window=(2.0, 14.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="ramp_two:10:25:5:3:4", payload=P10_CTR)
    add_sim("RMP_22", "lateral movement during 3D 20deg ramp entry & plateau", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.2, 0.4, 0)), (4.5, (2.0, -0.5, 0)), (8.5, (2.0, 0.5, 0))]},
            terrain="ramp:20:6:5:3", payload=P10_CORNER)
    add_sim("RMP_23", "25-deg downhill maximum forward speed", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0},
            slope=(25.0, 180.0), payload=P10_CTR)
    add_sim("RMP_24", "30-deg uphill climb (10kg center payload)", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            slope=(30.0, 0.0), payload=P10_CTR)
    add_sim("RMP_25", "3D 25deg ramp on low friction (mu=0.50)", cat, "G", "P0",
            duration=13.0, window=(2.0, 13.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            terrain="ramp:25:6:4:4", mu=0.50, payload=P10_CORNER)
    add_sim("RMP_26", "3D 25deg ramp at high speed (vx=5.5 m/s)", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="ramp", cmd_params={"vx": 5.5},
            terrain="ramp:25:6:4:4")

    # =========================================================================
    # 30. Sensor latency stress (16) — Phase F/G, P0/P1
    # =========================================================================
    cat = "Sensor latency stress"
    add_sim("LAT_01", "0 ms delay baseline", cat, "F", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=0.0, payload=P10_CTR)
    add_sim("LAT_02", "10 ms sub-tick observation delay", cat, "F", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=10.0, payload=P10_CTR)
    add_sim("LAT_03", "20 ms (1-tick) observation delay", cat, "F", "P0",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=20.0, payload=P10_CORNER)
    add_sim("LAT_04", "30 ms observation delay", cat, "F", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=30.0, payload=P10_CORNER)
    add_sim("LAT_05", "40 ms stress observation delay (2 ticks)", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=40.0, payload=P10_CORNER, seeds=[0, 1])
    add_sim("LAT_06", "variable bounded observation jitter (10..30 ms)", cat, "F", "P0",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=10.0, obs_jitter_ms=20.0, payload=P10_CORNER, seeds=[0, 1])
    add_sim("LAT_07", "20 ms delay + isolated dropped & repeated frames", cat, "F", "P0",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=20.0, obs_drop_at=(4.0, 2), obs_drop_prob=0.05, payload=P10_CORNER, seeds=[0, 1])
    add_sim("LAT_08", "20 ms delay + high-speed flat", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "t_ramp": 2.0},
            obs_delay_ms=20.0, payload=P10_CORNER)
    add_sim("LAT_09", "20 ms delay + backward motion (-1.5 m/s)", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": -1.5},
            obs_delay_ms=20.0, payload=P10_CTR)
    add_sim("LAT_10", "20 ms delay + pure lateral motion", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vy": 0.9},
            obs_delay_ms=20.0, payload=P10_CTR)
    add_sim("LAT_11", "20 ms delay + aggressive yaw", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "wz": 1.4},
            obs_delay_ms=20.0, payload=P10_CORNER)
    add_sim("LAT_12", "20 ms delay + 25deg uphill ramp climb", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            obs_delay_ms=20.0, slope=(25.0, 0.0), payload=P12_CORNER)
    add_sim("LAT_13", "20 ms delay + 25deg downhill ramp + emergency braking", cat, "G", "P0",
            duration=10.0, window=(4.5, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            obs_delay_ms=20.0, slope=(25.0, 180.0), payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("LAT_14", "20 ms delay + repeated 10cm obstacles", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            obs_delay_ms=20.0, terrain="obs_seq:0.40:6:0.10", payload=P10_CORNER)
    add_sim("LAT_15", "20 ms delay + sudden fwd-to-bwd direction reversal", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (3.5, 0, 0)), (5.0, (-1.5, 0, 0))]},
            obs_delay_ms=20.0, payload=P10_CORNER)
    add_sim("LAT_16", "20 ms delay + lateral 250N push disturbance recovery", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            obs_delay_ms=20.0, payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 250.0, 0.0)}])

    # =========================================================================
    # 31. Actuator torque stress (20) — Phase E/F/G, P0/P1
    # =========================================================================
    cat = "Actuator torque stress"
    add_sim("TRQ_01", "100% official leg curve baseline (20deg climb, 12kg)", cat, "E", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(20.0, 0.0), payload=P12_CTR, torque_profile={"kind": "constant", "scale": 1.00})
    add_sim("TRQ_02", "95% torque capability sensitivity", cat, "E", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(20.0, 0.0), payload=P12_CTR, torque_profile={"kind": "constant", "scale": 0.95})
    add_sim("TRQ_03", "90% torque capability sensitivity", cat, "E", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(25.0, 0.0), payload=P12_CTR, torque_profile={"kind": "constant", "scale": 0.90})
    add_sim("TRQ_04", "85% torque capability sensitivity", cat, "E", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(25.0, 0.0), payload=P12_CORNER, torque_profile={"kind": "constant", "scale": 0.85})
    add_sim("TRQ_05", "80% torque capability sensitivity", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(25.0, 0.0), payload=P12_CORNER, torque_profile={"kind": "constant", "scale": 0.80})
    add_sim("TRQ_06", "70% severe derating sensitivity (20deg climb)", cat, "G", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            slope=(20.0, 0.0), payload=P12_CORNER, torque_profile={"kind": "constant", "scale": 0.70})
    add_sim("TRQ_07", "sudden step drop to 75% torque on 20deg climb", cat, "E", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            slope=(20.0, 0.0), payload=P10_CORNER, torque_profile={"kind": "step", "t_start": 4.0, "scale_min": 0.75})
    add_sim("TRQ_08", "gradual torque ramp down to 70% over 7s", cat, "E", "P1",
            duration=10.0, window=(2.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            slope=(20.0, 0.0), payload=P10_CORNER, torque_profile={"kind": "ramp", "t_start": 2.0, "t_end": 9.0, "scale_min": 0.70})
    add_sim("TRQ_09", "periodic torque ripple (75%-100%, 1.5Hz) over 10cm obstacles", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_seq:0.50:5:0.10", payload=P10_CORNER, torque_profile={"kind": "periodic", "t_start": 1.5, "freq_hz": 1.5, "scale_min": 0.75})
    add_sim("TRQ_10", "seeded random bounded torque fluctuation (72%-100%)", cat, "F", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            slope=(15.0, 0.0), payload=P10_CORNER, torque_profile={"kind": "random_bounded", "t_start": 1.5, "period": 0.25, "scale_min": 0.72, "scale_max": 1.0}, seeds=[0, 1, 2])
    add_sim("TRQ_11", "temporary torque pulse dip (70%) + recovery on 10cm obstacles", cat, "G", "P1",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_seq:0.40:5:0.10", payload=P10_CORNER, torque_profile={"kind": "pulse", "t_start": 2.8, "t_end": 4.8, "scale_min": 0.70})
    add_sim("TRQ_12", "sudden torque drop (75%) during 25deg downhill braking", cat, "G", "P0",
            duration=10.0, window=(4.5, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            slope=(25.0, 180.0), payload=P10_CORNER, torque_profile={"kind": "step", "t_start": 4.8, "scale_min": 0.75})
    add_sim("TRQ_13", "temporary torque dip (75%) during 250N push recovery", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            payload=P10_CORNER, torque_profile={"kind": "pulse", "t_start": 3.9, "t_end": 5.5, "scale_min": 0.75},
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 250.0, 0.0)}])
    add_sim("TRQ_14", "low-speed max plateau torque demand (25deg climb + step)", cat, "E", "P0",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 1.2},
            terrain="step_edge:0.11:3.5", slope=(25.0, 0.0), payload=P12_HIGH)
    add_sim("TRQ_15", "high-speed near zero-torque knee stress", cat, "E", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "wz": 0.4, "t_ramp": 1.5},
            terrain="uneven:0.08", payload=P12_CORNER)
    add_sim("TRQ_16", "single-leg FL severe derating (65% capability)", cat, "G", "P1",
            duration=10.0, window=(2.5, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            payload=P12_CORNER, torque_joint_mask="FL", torque_profile={"kind": "constant", "scale": 0.65})
    add_paired("TRQ_17", "left-side vs right-side torque derating (70%)", cat, "G", "P1",
               {"duration": 10.0, "window": (2.5, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0}, "payload": P10_CTR,
                "torque_joint_mask": "left", "torque_profile": {"kind": "constant", "scale": 0.70}},
               {"duration": 10.0, "window": (2.5, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 3.0}, "payload": P10_CTR,
                "torque_joint_mask": "right", "torque_profile": {"kind": "constant", "scale": 0.70}})
    add_paired("TRQ_18", "front vs rear leg torque asymmetry (75% on 20deg climb)", cat, "G", "P1",
               {"duration": 10.0, "window": (3.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5}, "slope": (20.0, 0.0), "payload": P10_CORNER,
                "torque_joint_mask": "front", "torque_profile": {"kind": "constant", "scale": 0.75}},
               {"duration": 10.0, "window": (3.0, 10.0), "cmd_kind": "ramp", "cmd_params": {"vx": 2.5}, "slope": (20.0, 0.0), "payload": P10_CORNER,
                "torque_joint_mask": "rear", "torque_profile": {"kind": "constant", "scale": 0.75}})
    add_paired("TRQ_19", "PROVISIONAL braking sensitivity: 100% vs 70% braking quadrant on 25deg downhill", cat, "E", "P1",
               {"duration": 10.0, "window": (4.5, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
                "slope": (25.0, 180.0), "payload": P10_CORNER, "provisional_braking_scale": 1.0},
               {"duration": 10.0, "window": (4.5, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
                "slope": (25.0, 180.0), "payload": P10_CORNER, "provisional_braking_scale": 0.70})
    add_paired("TRQ_20", "PROVISIONAL braking comparison: xterra2026 flipped vs dcbrake on 25deg downhill", cat, "E", "P1",
               {"duration": 10.0, "window": (4.5, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
                "slope": (25.0, 180.0), "payload": P10_CORNER, "actuator_model": "xterra2026"},
               {"duration": 10.0, "window": (4.5, 10.0), "cmd_kind": "steps", "cmd_params": {"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
                "slope": (25.0, 180.0), "payload": P10_CORNER, "actuator_model": "xterra2026_dcbrake"})

    # =========================================================================
    # 32. Combined stress gauntlet (18) — Phase G, P0/P1, multi-seed
    # =========================================================================
    cat = "Combined stress gauntlet"
    add_sim("CMB_01", "25deg downhill + 20ms delay + 90% torque", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            slope=(25.0, 180.0), obs_delay_ms=20.0, torque_profile={"kind": "constant", "scale": 0.90},
            payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_02", "25deg downhill + backward (-1.2) + lateral (0.6)", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": -1.2, "vy": 0.6},
            slope=(25.0, 180.0), payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_03", "25deg uphill + max forward + yaw", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": vx_max, "wz": 0.5, "t_ramp": 2.0},
            slope=(25.0, 0.0), payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_04", "repeated 10cm obstacles + forward + lateral + yaw", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.5, "vy": 0.6, "wz": 0.6},
            terrain="obs_seq:0.35:6:0.10:0.18:3.5:2.2", payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_05", "repeated 10cm obstacles + 20ms delay", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_seq:0.35:6:0.10", obs_delay_ms=20.0, payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_06", "repeated 10cm obstacles + 85% torque", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.8},
            terrain="obs_seq:0.35:6:0.10", torque_profile={"kind": "constant", "scale": 0.85},
            payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_07", "25deg ramp transition + sudden braking + 20ms delay", cat, "G", "P0",
            duration=13.0, window=(2.5, 13.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (3.0, 0, 0)), (6.5, (0.0, 0, 0))]},
            terrain="ramp:25:6:4:4", obs_delay_ms=20.0, payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_08", "20deg ramp transition + lateral + yaw", cat, "G", "P0",
            duration=12.0, window=(2.5, 12.0), cmd_kind="ramp", cmd_params={"vx": 2.2, "vy": 0.5, "wz": 0.5},
            terrain="ramp:20:6:5:3", payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_09", "one-leg (FL 75%) torque derating + 250N lateral push", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            torque_joint_mask="FL", torque_profile={"kind": "constant", "scale": 0.75},
            payload=P10_CORNER, forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 250.0, 0.0)}], seeds=[0, 1, 2])
    add_sim("CMB_10", "front-leg (80%) torque derating + repeated 10cm obstacles", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.6},
            terrain="obs_seq:0.40:5:0.10", torque_joint_mask="front", torque_profile={"kind": "constant", "scale": 0.80},
            payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_11", "rear-leg (80%) torque derating + 25deg downhill braking", cat, "G", "P0",
            duration=10.0, window=(4.5, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            slope=(25.0, 180.0), torque_joint_mask="rear", torque_profile={"kind": "constant", "scale": 0.80},
            payload=P10_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_12", "torque dip (75%) during 250N push recovery", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.2},
            torque_profile={"kind": "pulse", "t_start": 3.9, "t_end": 5.5, "scale_min": 0.75},
            payload=P12_CORNER, forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 250.0, 0.0)}], seeds=[0, 1, 2])
    add_sim("CMB_13", "20ms delay + 85% torque + 25deg uphill traversal", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 0.0), obs_delay_ms=20.0, torque_profile={"kind": "constant", "scale": 0.85},
            payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_14", "20ms delay + repeated 10cm obstacles + fwd+lat+yaw", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": 2.4, "vy": 0.5, "wz": 0.6},
            terrain="obs_seq:0.35:6:0.10:0.18:3.5:2.2", obs_delay_ms=20.0, payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_15", "sudden fwd->bwd reversal on 20deg slope", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (3.0, 0, 0)), (4.5, (-1.5, 0, 0))]},
            slope=(20.0, 0.0), payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_16", "sudden yaw reversal while moving laterally on 15deg slope", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (1.5, 0.6, 1.0)), (4.5, (1.5, 0.6, -1.0))]},
            slope=(15.0, 90.0), payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_17", "obstacles->25deg ramp + 20ms delay + 85% torque + 12kg corner CG", cat, "G", "P0",
            duration=13.0, window=(2.5, 13.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_then_ramp:25:3:0.35:0.10", obs_delay_ms=20.0,
            torque_profile={"kind": "constant", "scale": 0.85}, payload=P12_CORNER, seeds=[0, 1, 2])
    add_sim("CMB_18", "10-35ms jitter + frame drops + 25deg downhill braking", cat, "G", "P0",
            duration=10.0, window=(4.5, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0, 0)), (5.0, (0.0, 0, 0))]},
            slope=(25.0, 180.0), obs_delay_ms=10.0, obs_jitter_ms=25.0, obs_drop_at=(5.1, 2),
            payload=P12_CORNER, seeds=[0, 1, 2])

    # =========================================================================
    # 33. Adversarial edge stress (20) — Phase G, P1
    # =========================================================================
    cat = "Adversarial edge stress"
    add_sim("ADV_01", "lateral 250N push while climbing 25deg slope", cat, "G", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 0.0), payload=P10_CORNER, forces=[{"t": 4.5, "dur": 0.12, "body": "base", "force": (0.0, 250.0, 0.0)}])
    add_sim("ADV_02", "fwd & bwd 220N pushes while descending 25deg slope", cat, "G", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 180.0), payload=P10_CORNER,
            forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (220.0, 0.0, 0.0)},
                    {"t": 6.5, "dur": 0.12, "body": "base", "force": (-220.0, 0.0, 0.0)}])
    add_sim("ADV_03", "220N lateral push during 10cm obstacle traversal", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_seq:0.50:5:0.10", payload=P10_CORNER, forces=[{"t": 3.5, "dur": 0.12, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("ADV_04", "220N push during aggressive yaw (wz=1.1)", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "wz": 1.1},
            payload=P10_CORNER, forces=[{"t": 4.0, "dur": 0.12, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("ADV_05", "alternating pushes during 3-axis transitions", cat, "G", "P1",
            duration=12.0, window=(2.0, 12.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.5, 0.4, 0.5)), (4.5, (3.0, -0.5, -0.6)), (8.0, (1.5, 0.4, 0.5))]},
            payload=P10_CORNER,
            forces=[{"t": 4.6, "dur": 0.10, "body": "base", "force": (0.0, 220.0, 0.0)},
                    {"t": 8.1, "dur": 0.10, "body": "base", "force": (0.0, -220.0, 0.0)}])
    add_sim("ADV_06", "220N push immediately after fwd->bwd command reversal", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (3.5, 0, 0)), (4.0, (-1.5, 0, 0))]},
            payload=P10_CORNER, forces=[{"t": 4.2, "dur": 0.12, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("ADV_07", "discontinuity 0 -> max -> 0 with 12kg corner CG", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (0.0, 0, 0)), (2.0, (vx_max, 0, 0)), (6.0, (0.0, 0, 0))]}, payload=P12_CORNER)
    add_sim("ADV_08", "instantaneous fwd (5.0) -> rev (-1.5) step reversal", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (5.0, 0, 0)), (4.5, (-1.5, 0, 0))]}, payload=P12_CORNER)
    add_sim("ADV_09", "instantaneous left (+1.0) -> right (-1.0) lateral reversal", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (0.0, 1.0, 0)), (4.5, (0.0, -1.0, 0))]}, payload=P10_CORNER)
    add_sim("ADV_10", "instantaneous yaw (+1.5 -> -1.5) step reversal", cat, "G", "P1",
            duration=9.0, window=(2.0, 9.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (2.0, 0, 1.5)), (4.5, (2.0, 0, -1.5))]}, payload=P10_CORNER)
    add_sim("ADV_11", "simultaneous 3-axis step flip (vx, vy, wz)", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.5, (4.0, 0.8, 1.0)), (4.5, (-1.2, -0.8, -1.0))]}, payload=P12_CORNER)
    add_sim("ADV_12", "rear-left RL leg 65% torque derating during yaw turn", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 0.7},
            torque_joint_mask="RL", torque_profile={"kind": "constant", "scale": 0.65}, payload=P10_CORNER)
    add_sim("ADV_13", "front-right FR leg 65% torque derating over 10cm obstacles", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            terrain="obs_seq:0.50:5:0.10", torque_joint_mask="FR", torque_profile={"kind": "constant", "scale": 0.65}, payload=P10_CORNER)
    add_sim("ADV_14", "asymmetric left-side actuator delay (2 physics substeps)", cat, "G", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            torque_joint_delay_steps={"left": 2}, payload=P10_CTR)
    add_sim("ADV_15", "single-channel IMU gyro delay (30 ms)", cat, "F", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_channel_delay_ms={"ang_vel": 30.0}, payload=P10_CORNER)
    add_sim("ADV_16", "single-channel projected gravity delay (30 ms)", cat, "F", "P1",
            duration=9.0, window=(2.5, 9.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_channel_delay_ms={"proj_grav": 30.0}, payload=P10_CORNER)
    add_sim("ADV_17", "post-obstacle body oscillation recovery", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.2},
            terrain="obs_seq:0.25:4:0.10", payload=P12_CORNER)
    add_sim("ADV_18", "post-derating pulse recovery during turn", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.0, "wz": 0.8},
            torque_profile={"kind": "pulse", "t_start": 3.5, "t_end": 5.5, "scale_min": 0.70}, payload=P10_CORNER)
    add_sim("ADV_19", "recovery after transient 3-frame observation freeze + 20ms lag", cat, "G", "P1",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 3.5},
            obs_delay_ms=20.0, obs_drop_at=(4.0, 3), payload=P10_CORNER)
    add_sim("ADV_20", "recovery on 20deg slope after 220N lateral push", cat, "G", "P1",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(20.0, 0.0), payload=P10_CORNER, forces=[{"t": 4.2, "dur": 0.12, "body": "base", "force": (0.0, 220.0, 0.0)}])
    add_sim("ADV_21", "max-speed emergency brake to zero on low friction (mu=0.35)", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.0, (vx_max, 0.0, 0.0)), (4.5, (0.0, 0.0, 0.0))]},
            mu=0.35)
    add_sim("ADV_22", "max-speed 10cm obstacles + 40ms obs delay", cat, "G", "P0",
            duration=11.0, window=(2.0, 11.0), cmd_kind="ramp", cmd_params={"vx": vx_max},
            terrain="obs_seq:0.75:6:0.10", obs_delay_ms=40.0)
    add_sim("ADV_23", "asymmetric wheel friction at high speed (vx=6.0)", cat, "G", "P0",
            duration=9.0, window=(2.0, 9.0), cmd_kind="ramp", cmd_params={"vx": 6.0},
            mu=(0.20, 0.90, 0.90, 0.20))
    add_sim("ADV_24", "75% torque derating + 12kg corner payload on 20deg uphill", cat, "G", "P0",
            duration=10.0, window=(3.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(20.0, 0.0), payload=P12_CORNER, torque_profile={"kind": "constant", "scale": 0.75})

    # =========================================================================
    # PER-WHEEL FRICTION & TERRAIN-DEPENDENT TRACTION STRESS (WFR_01..32)
    # =========================================================================
    cat = "Per-wheel friction stress"
    # Uniform friction (WFR_01..06)
    for idx_u, mu_u in enumerate((0.15, 0.25, 0.40, 0.70, 1.00, 1.30), start=1):
        add_sim(f"WFR_{idx_u:02d}", f"uniform wheel friction mu={mu_u:.2f}", cat, "C", "P0" if mu_u <= 0.25 else "P1",
                duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=mu_u, seeds=(0, 1))
    # Independent per-wheel friction (WFR_07..17)
    add_sim("WFR_07", "FL wheel low friction (0.20), remaining normal (0.80)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.20, 0.80, 0.80, 0.80))
    add_sim("WFR_08", "FR wheel low friction (0.20), remaining normal (0.80)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.80, 0.20, 0.80, 0.80))
    add_sim("WFR_09", "RL wheel low friction (0.20), remaining normal (0.80)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.80, 0.80, 0.20, 0.80))
    add_sim("WFR_10", "RR wheel low friction (0.20), remaining normal (0.80)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.80, 0.80, 0.80, 0.20))
    add_sim("WFR_11", "both left wheels low friction (0.20)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.20, 0.80, 0.20, 0.80))
    add_sim("WFR_12", "both right wheels low friction (0.20)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.80, 0.20, 0.80, 0.20))
    add_sim("WFR_13", "both front wheels low friction (0.20)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.20, 0.20, 0.80, 0.80))
    add_sim("WFR_14", "both rear wheels low friction (0.20)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.80, 0.80, 0.20, 0.20))
    add_sim("WFR_15", "diagonally opposite wheels low friction (FL,RR=0.20)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(0.20, 0.80, 0.80, 0.20))
    add_sim("WFR_16", "three wheels high (1.20) and one wheel low (RL=0.18)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0}, mu=(1.20, 1.20, 0.18, 1.20))
    add_sim("WFR_17", "random independent friction across all four wheels", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            wheel_mu_schedule={"kind": "random_independent", "mu_min": 0.20, "mu_max": 1.20}, seeds=(0, 1, 2))
    # Changing-friction scenarios (WFR_18..23)
    add_sim("WFR_18", "one wheel (FL) suddenly losing traction at t=2.5s", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            wheel_mu_schedule={"kind": "step", "wheels": {"FL": (2.5, 0.18)}})
    add_sim("WFR_19", "one wheel (FR) gradually losing traction (t=2.0..5.0s)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            wheel_mu_schedule={"kind": "ramp", "wheels": {"FR": (2.0, 5.0, 0.80, 0.18)}})
    add_sim("WFR_20", "one wheel (RL) recovering traction (t=2.0..4.5s)", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            wheel_mu_schedule={"kind": "recovery", "wheels": {"RL": (2.0, 4.5, 0.18, 0.80)}})
    add_sim("WFR_21", "wheel transitioning between two terrain surfaces (x=2.5m)", cat, "C", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            wheel_mu_schedule={"kind": "spatial_x", "threshold": 2.5, "before_mu": 0.85, "after_mu": 0.20})
    add_sim("WFR_22", "front wheels on low-mu surface and rear on high-mu surface", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            wheel_mu_schedule={"kind": "spatial_x", "threshold": 0.10, "before_mu": 0.85, "after_mu": 0.22})
    add_sim("WFR_23", "left and right wheels on surfaces with different friction", cat, "C", "P1",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            wheel_mu_schedule={"kind": "spatial_y", "threshold": 0.0, "before_mu": 0.22, "after_mu": 0.85})
    # Combined friction + existing stress tests (WFR_24..32)
    add_sim("WFR_24", "25deg uphill with asymmetric friction (left=0.25, right=0.85)", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 0.0), mu=(0.25, 0.85, 0.25, 0.85), payload=P10_CORNER)
    add_sim("WFR_25", "25deg downhill with low rear-wheel friction (0.20)", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.5},
            slope=(25.0, 180.0), mu=(0.85, 0.85, 0.20, 0.20), payload=P10_CORNER)
    add_sim("WFR_26", "25deg downhill braking with low friction (0.25)", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="steps",
            cmd_params={"segs": [(0.0, (3.5, 0.0, 0.0)), (5.0, (0.0, 0.0, 0.0))]},
            slope=(25.0, 180.0), mu=0.25, payload=P10_CORNER)
    add_sim("WFR_27", "20deg cross-slope traversal with left-right friction asymmetry", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "vy": 0.5},
            slope=(20.0, 90.0), mu=(0.22, 0.85, 0.22, 0.85))
    add_sim("WFR_28", "repeated 10cm obstacles with one low-friction wheel (FL=0.20)", cat, "G", "P0",
            duration=10.0, window=(2.0, 10.0), cmd_kind="ramp", cmd_params={"vx": 2.0},
            terrain="obs_seq:0.10:4:0.40:0.10", mu=(0.20, 0.80, 0.80, 0.80))
    add_sim("WFR_29", "forward + lateral + yaw with diagonal friction asymmetry", cat, "G", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 2.0, "vy": 0.5, "wz": 0.7},
            mu=(0.20, 0.80, 0.80, 0.20))
    add_sim("WFR_30", "20ms observation delay + sudden FL traction loss", cat, "G", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            obs_delay_ms=20.0, wheel_mu_schedule={"kind": "step", "wheels": {"FL": (2.5, 0.18)}})
    add_sim("WFR_31", "80% torque derating + asymmetric wheel friction", cat, "G", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="ramp", cmd_params={"vx": 3.0},
            torque_profile={"kind": "constant", "scale": 0.80}, mu=(0.22, 0.85, 0.85, 0.22))
    add_sim("WFR_32", "sudden command reversal (4.0->-1.5) while FR has low traction", cat, "G", "P0",
            duration=8.0, window=(2.0, 8.0), cmd_kind="steps",
            cmd_params={"segs": [(0.0, (4.0, 0.0, 0.0)), (3.5, (-1.5, 0.0, 0.0))]},
            mu=(0.80, 0.18, 0.80, 0.80))

    # Strict self-check: exact scenario & per-category counts
    counts: dict[str, int] = {}
    ids = set()
    for e in entries:
        assert e.scenario_id not in ids, f"Duplicate scenario_id: {e.scenario_id}"
        ids.add(e.scenario_id)
        counts[e.category] = counts.get(e.category, 0) + 1
    assert counts == EXPECTED_CATEGORY_COUNTS, f"Category count mismatch: {counts} != {EXPECTED_CATEGORY_COUNTS}"
    assert len(entries) == 475, f"Expected 475 scenarios, got {len(entries)}"
    return entries

