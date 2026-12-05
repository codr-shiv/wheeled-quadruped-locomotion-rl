"""Physics-rate MuJoCo contact monitor and strict self-collision classifier.

Distinguishes:
  - PROHIBITED_SELF     (non-adjacent robot-to-robot link/wheel/trunk contacts)
  - PERMITTED_MECHANICAL (explicitly permitted adjacent link pairs & INTENDED wheel-ground)
  - EXTERNAL diagnostic  (leg-ground, foot-obstacle, chassis-ground/obstacle; body_id == 0)

In `self_only` evaluation mode, external contacts remain available as diagnostic
data ONLY and never trigger self-collision or safety gate failures.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from .thresholds import ThresholdConfig

SEVERITY_RANK = {"NONE": 0, "INTENDED": 0, "MINOR": 1, "MAJOR": 2, "CRITICAL": 3}

_ADJACENT_PART_PAIRS = {
    frozenset(("trunk", "hip")),
    frozenset(("hip", "thigh")),
    frozenset(("thigh", "calf")),
    frozenset(("calf", "wheel")),
}


@dataclass
class ContactClassification:
    category: str
    sub_category: str
    rule_id: str
    base_severity: str
    is_self_contact: bool
    is_obstacle: bool
    is_chassis: bool


@dataclass
class ContactEpisode:
    scenario_id: str
    seed: int
    geom_a_id: int
    geom_b_id: int
    geom_a: str
    geom_b: str
    body_a_id: int
    body_b_id: int
    body_a: str
    body_b: str
    category: str
    sub_category: str
    rule_id: str
    severity: str
    t_start: float
    t_end: float
    duration_s: float
    n_steps: int
    sim_dt: float
    repeat_count: int
    contact_pos: list[float]
    contact_normal: list[float]
    min_dist: float
    peak_normal_force_N: float
    summed_normal_force_N: float
    peak_tangential_force_N: float
    normal_impulse_Ns: float
    tangential_impulse_Ns: float
    robot_state_at_impact: dict[str, Any]
    baseline_tilt_deg: float
    peak_tilt_during_or_post_deg: float
    delta_tilt_deg: float
    destabilized: bool
    caused_fall: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _leg_prefix(name: str) -> str | None:
    for p in ("FL_", "FR_", "RL_", "RR_"):
        if name.startswith(p):
            return p[:-1]
    return None


def _link_part(name: str) -> str | None:
    if name.startswith("trunk"):
        return "trunk"
    for part in ("hip", "thigh", "calf", "wheel"):
        if f"_{part}" in name:
            return part
    return None


def _is_permitted_mechanical_pair(
    geom_a: str,
    geom_b: str,
    body_a_id: int,
    body_b_id: int,
    parent_ids: list[int] | None = None,
) -> bool:
    """True ONLY when a robot-robot pair is same-body or structurally adjacent joint pair.

    When MjModel parent_ids is provided, structural adjacency MUST hold in the MJCF kinematic tree
    (same body or direct parent-child body) AND belong to a permitted link pair — ensuring a whitelist
    can never accidentally exclude trunk<->thigh/calf/wheel, same-leg hip<->calf, thigh<->wheel, or cross-leg pairs.
    """
    if body_a_id <= 0 or body_b_id <= 0:
        return False
    if body_a_id == body_b_id:
        return True
    if parent_ids is not None:
        is_kinematic_adjacent = (
            (0 <= body_a_id < len(parent_ids) and parent_ids[body_a_id] == body_b_id)
            or (0 <= body_b_id < len(parent_ids) and parent_ids[body_b_id] == body_a_id)
        )
        if not is_kinematic_adjacent:
            return False

    pa, pb = _link_part(geom_a), _link_part(geom_b)
    if pa is None or pb is None:
        return False
    la, lb = _leg_prefix(geom_a), _leg_prefix(geom_b)
    if frozenset((pa, pb)) == frozenset(("trunk", "hip")):
        return True
    if la is not None and la == lb and frozenset((pa, pb)) in _ADJACENT_PART_PAIRS:
        return True
    return False


def classify_contact_pair(
    geom_a: str,
    geom_b: str,
    body_a_id: int,
    body_b_id: int,
    rules: list[dict[str, Any]] | None = None,
    parent_ids: list[int] | None = None,
) -> ContactClassification:
    """Classify a MuJoCo contact pair using exact robot-body & configurable geometry rules."""
    is_self = body_a_id > 0 and body_b_id > 0
    if not is_self:
        # External world/terrain contact (body_id == 0): NEVER a self-collision
        rg, wg = (geom_b, geom_a) if body_a_id == 0 else (geom_a, geom_b)
        for rule in (rules or []):
            if not rule.get("world_contact", False):
                continue
            r_pat = rule.get("robot_geom_regex")
            w_pat = rule.get("world_geom_regex")
            if r_pat and not re.search(r_pat, rg):
                continue
            if w_pat and not re.search(w_pat, wg):
                continue
            cat = rule["category"]
            return ContactClassification(
                category=cat,
                sub_category=rule.get("sub_category", cat),
                rule_id=rule["rule_id"],
                base_severity=rule["base_severity"],
                is_self_contact=False,
                is_obstacle=(cat == "OBSTACLE_LEG_IMPACT" or bool(w_pat)),
                is_chassis=(cat == "CHASSIS_IMPACT"),
            )
        return ContactClassification(
            category="LEG_GROUND_IMPACT",
            sub_category="EXT_LEG_GROUND",
            rule_id="FALLBACK_WORLD_CONTACT",
            base_severity="SEVERITY_FROM_IMPULSE",
            is_self_contact=False,
            is_obstacle=False,
            is_chassis=("trunk" in rg),
        )

    # Robot-robot candidate self-collision
    la, lb = _leg_prefix(geom_a), _leg_prefix(geom_b)
    pa, pb = _link_part(geom_a), _link_part(geom_b)

    for rule in (rules or []):
        if rule.get("world_contact", True):
            continue
        if rule.get("permitted_adjacent"):
            if _is_permitted_mechanical_pair(geom_a, geom_b, body_a_id, body_b_id, parent_ids=parent_ids):
                return ContactClassification(
                    category=rule["category"],
                    sub_category="PERMITTED_ADJACENT",
                    rule_id=rule["rule_id"],
                    base_severity="INTENDED",
                    is_self_contact=False,
                    is_obstacle=False,
                    is_chassis=False,
                )
            continue

        matched = False
        if "geom_a_regex" in rule and "geom_b_regex" in rule:
            r_a, r_b = rule["geom_a_regex"], rule["geom_b_regex"]
            m1 = re.search(r_a, geom_a) and re.search(r_b, geom_b)
            m2 = rule.get("symmetric", False) and re.search(r_a, geom_b) and re.search(r_b, geom_a)
            matched = bool(m1 or m2)
            # Distinct legs required when rule compares wheels against wheels
            if matched and rule.get("rule_id") == "R4A_PROHIBITED_WHEEL_WHEEL" and la == lb:
                matched = False
        elif "same_leg_pair" in rule:
            target = frozenset(rule["same_leg_pair"])
            matched = (la is not None and la == lb and pa is not None and pb is not None and frozenset((pa, pb)) == target)
        elif rule.get("same_leg_non_adjacent"):
            matched = (la is not None and la == lb and not _is_permitted_mechanical_pair(geom_a, geom_b, body_a_id, body_b_id, parent_ids))
        elif rule.get("cross_leg_lr"):
            side_a = la[1] if la else None
            side_b = lb[1] if lb else None
            matched = (side_a is not None and side_b is not None and side_a != side_b)
        elif rule.get("cross_leg_fr"):
            fb_a = la[0] if la else None
            fb_b = lb[0] if lb else None
            matched = (fb_a is not None and fb_b is not None and fb_a != fb_b)
        elif rule.get("cross_leg"):
            matched = (la is not None and lb is not None and la != lb)

        if matched:
            return ContactClassification(
                category=rule["category"],
                sub_category=rule.get("sub_category", "SELF_NON_ADJACENT"),
                rule_id=rule["rule_id"],
                base_severity=rule["base_severity"],
                is_self_contact=True,
                is_obstacle=False,
                is_chassis=("trunk" in geom_a or "trunk" in geom_b),
            )

    return ContactClassification(
        category="PROHIBITED_SELF",
        sub_category="SELF_OTHER_NONADJACENT",
        rule_id="FALLBACK_SELF_CONTACT",
        base_severity="CRITICAL",
        is_self_contact=True,
        is_obstacle=False,
        is_chassis=("trunk" in geom_a or "trunk" in geom_b),
    )


def score_contact_severity(
    cls: ContactClassification,
    peak_fn: float,
    normal_impulse: float,
    duration_s: float,
    delta_tilt_deg: float,
    repeat_count: int,
    cfg: ThresholdConfig,
    caused_fall: bool = False,
) -> tuple[str, bool, str]:
    """Evaluate physical severity (INTENDED | MINOR | MAJOR | CRITICAL) from impulse/force/state."""
    if cls.base_severity == "INTENDED":
        return "INTENDED", False, ""

    destab = caused_fall or (delta_tilt_deg >= float(cfg.val("collision_destabilize_delta_tilt_deg")))

    if cls.is_self_contact:
        minor_fn = float(cfg.val("self_collision_minor_max_fn_n"))
        minor_imp = float(cfg.val("self_collision_minor_max_impulse_ns"))
        crit_fn = float(cfg.val("self_collision_critical_fn_n"))
        crit_imp = float(cfg.val("self_collision_critical_impulse_ns"))
        crit_dur = float(cfg.val("self_collision_critical_duration_s"))
        if (
            caused_fall
            or peak_fn >= crit_fn
            or normal_impulse >= crit_imp
            or duration_s >= crit_dur
            or (destab and peak_fn >= minor_fn)
        ):
            return (
                "CRITICAL",
                True if (caused_fall or destab) else False,
                f"critical self-collision ({cls.sub_category}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dur={duration_s:.3f}s)",
            )
        if peak_fn >= minor_fn or normal_impulse >= minor_imp or destab or repeat_count >= 2:
            return (
                "MAJOR",
                destab,
                f"major self-collision ({cls.sub_category}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, repeats={repeat_count})",
            )
        return (
            "MINOR",
            False,
            f"minor self-graze ({cls.sub_category}, fn={peak_fn:.1f}N, imp={normal_impulse:.3f}Ns)",
        )

    if cls.is_chassis:
        c_fn = float(cfg.val("chassis_critical_fn_n"))
        c_imp = float(cfg.val("chassis_critical_impulse_ns"))
        if caused_fall or destab or peak_fn >= c_fn or normal_impulse >= c_imp or duration_s >= 0.03:
            return (
                "CRITICAL",
                True,
                f"external chassis impact ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dur={duration_s:.3f}s)",
            )
        return "MAJOR", destab, f"external chassis brush ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns)"

    # Non-wheel leg vs external obstacle or ground (diagnostic only in self_only mode)
    minor_fn = float(cfg.val("obstacle_minor_max_fn_n"))
    minor_imp = float(cfg.val("obstacle_minor_max_impulse_ns"))
    crit_fn = float(cfg.val("obstacle_critical_fn_n"))
    crit_imp = float(cfg.val("obstacle_critical_impulse_ns"))

    if caused_fall or peak_fn >= crit_fn or normal_impulse >= crit_imp or (destab and peak_fn >= minor_fn):
        return (
            "CRITICAL",
            True,
            f"external {cls.category.lower()} (fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dtilt={delta_tilt_deg:.1f}deg)",
        )
    if peak_fn >= minor_fn or normal_impulse >= minor_imp or duration_s >= 0.04 or destab or repeat_count >= 2:
        return (
            "MAJOR",
            destab,
            f"external {cls.category.lower()} (fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, repeats={repeat_count})",
        )
    return "MINOR", False, f"external minor graze ({cls.category.lower()}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns)"


class ContactMonitor:
    """Physics-step MuJoCo contact accumulator grouping contacts into physical episodes."""

    def __init__(
        self,
        model: mujoco.MjModel,
        scenario_id: str,
        seed: int,
        cfg: ThresholdConfig,
    ) -> None:
        self.model = model
        self.scenario_id = scenario_id
        self.seed = seed
        self.cfg = cfg
        self.sim_dt = float(model.opt.timestep)
        self._f6 = np.zeros(6, dtype=np.float64)
        self._gnames = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in range(model.ngeom)
        ]
        self._bnames = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in range(model.nbody)
        ]
        self._parent_ids = [int(model.body_parentid[b]) for b in range(model.nbody)]
        self._active: dict[tuple[int, int], dict[str, Any]] = {}
        self._closed: list[dict[str, Any]] = []
        self._tilt_watch: list[tuple[dict[str, Any], float]] = []

        self.intended_wheel_ticks = 0
        self.self_contact_steps = 0
        self.chassis_contact_steps = 0
        self.nonwheel_world_steps = 0
        self.max_friction_util = 0.0

    def step(
        self,
        data: mujoco.MjData,
        sim_t: float,
        robot_state: dict[str, Any],
        current_tilt_deg: float,
    ) -> dict[str, int]:
        """Inspect all active MuJoCo contacts after mj_step and update active episodes."""
        keep_watch = []
        for ep, t_until in self._tilt_watch:
            if current_tilt_deg > ep["peak_tilt_deg"]:
                ep["peak_tilt_deg"] = current_tilt_deg
            if sim_t <= t_until:
                keep_watch.append((ep, t_until))
        self._tilt_watch = keep_watch

        step_pairs: dict[tuple[int, int], dict[str, Any]] = {}
        has_self = False
        has_chassis = False
        has_nonwheel = False

        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if b1 == 0 and b2 == 0:
                continue

            mujoco.mj_contactForce(self.model, data, ci, self._f6)
            fn = abs(float(self._f6[0]))
            ft = math.hypot(float(self._f6[1]), float(self._f6[2]))

            ga_id, gb_id = (g1, g2) if g1 <= g2 else (g2, g1)
            ba_id, bb_id = (b1, b2) if g1 <= g2 else (b2, b1)
            key = (ga_id, gb_id)
            ga_name, gb_name = self._gnames[ga_id], self._gnames[gb_id]
            cls = classify_contact_pair(
                ga_name, gb_name, ba_id, bb_id, self.cfg.contact_pair_rules, parent_ids=self._parent_ids
            )

            if cls.base_severity == "INTENDED":
                if not cls.is_self_contact and (ba_id == 0 or bb_id == 0):
                    mu_c = max(1e-3, float(c.friction[0]))
                    self.max_friction_util = max(self.max_friction_util, ft / (mu_c * max(1e-3, fn)))
                    self.intended_wheel_ticks += 1
                continue

            if cls.is_self_contact:
                has_self = True
            elif cls.is_chassis:
                has_chassis = True
            else:
                has_nonwheel = True

            cur = step_pairs.get(key)
            if cur is None:
                step_pairs[key] = {
                    "cls": cls,
                    "ga_id": ga_id,
                    "gb_id": gb_id,
                    "ga": ga_name,
                    "gb": gb_name,
                    "ba_id": ba_id,
                    "bb_id": bb_id,
                    "ba": self._bnames[ba_id],
                    "bb": self._bnames[bb_id],
                    "fn": fn,
                    "ft": ft,
                    "dist": float(c.dist),
                    "pos": np.asarray(c.pos, dtype=float).copy(),
                    "normal": np.asarray(c.frame[:3], dtype=float).copy(),
                }
            else:
                cur["fn"] += fn
                cur["ft"] += ft
                if c.dist < cur["dist"]:
                    cur["dist"] = float(c.dist)
                    cur["pos"] = np.asarray(c.pos, dtype=float).copy()

        if has_self:
            self.self_contact_steps += 1
        if has_chassis:
            self.chassis_contact_steps += 1
        if has_nonwheel:
            self.nonwheel_world_steps += 1

        ended_keys = [k for k in self._active if k not in step_pairs]
        for k in ended_keys:
            self._closed.append(self._active.pop(k))

        for k, info in step_pairs.items():
            if k not in self._active:
                ep = {
                    "cls": info["cls"],
                    "ga_id": info["ga_id"],
                    "gb_id": info["gb_id"],
                    "ga": info["ga"],
                    "gb": info["gb"],
                    "ba_id": info["ba_id"],
                    "bb_id": info["bb_id"],
                    "ba": info["ba"],
                    "bb": info["bb"],
                    "t_start": sim_t,
                    "t_end": sim_t,
                    "n_steps": 1,
                    "peak_fn": info["fn"],
                    "sum_fn": info["fn"],
                    "peak_ft": info["ft"],
                    "sum_ft": info["ft"],
                    "min_dist": info["dist"],
                    "pos_at_peak": info["pos"],
                    "normal": info["normal"],
                    "state_at_impact": dict(robot_state),
                    "baseline_tilt_deg": current_tilt_deg,
                    "peak_tilt_deg": current_tilt_deg,
                }
                self._active[k] = ep
                self._tilt_watch.append((ep, sim_t + 0.25))
            else:
                ep = self._active[k]
                ep["t_end"] = sim_t
                ep["n_steps"] += 1
                ep["sum_fn"] += info["fn"]
                ep["sum_ft"] += info["ft"]
                if info["fn"] > ep["peak_fn"]:
                    ep["peak_fn"] = info["fn"]
                    ep["pos_at_peak"] = info["pos"]
                ep["peak_ft"] = max(ep["peak_ft"], info["ft"])
                ep["min_dist"] = min(ep["min_dist"], info["dist"])
                ep["peak_tilt_deg"] = max(ep["peak_tilt_deg"], current_tilt_deg)
                self._tilt_watch.append((ep, sim_t + 0.25))

        return {
            "self_steps": int(has_self),
            "chassis_steps": int(has_chassis),
            "nonwheel_steps": int(has_nonwheel),
        }

    def finalize(self, fell: bool = False, t_fall: float | None = None) -> list[ContactEpisode]:
        """Close all open episodes, compute impulses and final severities."""
        all_raw = list(self._closed) + list(self._active.values())
        self._closed.clear()
        self._active.clear()
        all_raw.sort(key=lambda e: e["t_start"])

        episodes: list[ContactEpisode] = []
        counts: dict[tuple[str, str], int] = {}
        for ep in all_raw:
            pair_key = (ep["ga"], ep["gb"])
            counts[pair_key] = counts.get(pair_key, 0) + 1
            repeat_n = counts[pair_key]
            dur_s = round(ep["n_steps"] * self.sim_dt, 4)
            imp_n = ep["sum_fn"] * self.sim_dt
            imp_t = ep["sum_ft"] * self.sim_dt
            delta_tilt = max(0.0, ep["peak_tilt_deg"] - ep["baseline_tilt_deg"])
            near_fall_time = fell and t_fall is not None and (ep["t_start"] <= t_fall <= ep["t_end"] + 0.60)
            sev, destab, reason = score_contact_severity(
                ep["cls"],
                ep["peak_fn"],
                imp_n,
                dur_s,
                delta_tilt,
                repeat_n,
                self.cfg,
                caused_fall=near_fall_time,
            )
            episodes.append(
                ContactEpisode(
                    scenario_id=self.scenario_id,
                    seed=self.seed,
                    geom_a_id=ep["ga_id"],
                    geom_b_id=ep["gb_id"],
                    geom_a=ep["ga"],
                    geom_b=ep["gb"],
                    body_a_id=ep["ba_id"],
                    body_b_id=ep["bb_id"],
                    body_a=ep["ba"],
                    body_b=ep["bb"],
                    category=ep["cls"].category,
                    sub_category=ep["cls"].sub_category,
                    rule_id=ep["cls"].rule_id,
                    severity=sev,
                    t_start=round(ep["t_start"], 4),
                    t_end=round(ep["t_end"], 4),
                    duration_s=dur_s,
                    n_steps=ep["n_steps"],
                    sim_dt=self.sim_dt,
                    repeat_count=repeat_n,
                    contact_pos=[round(float(x), 4) for x in ep["pos_at_peak"]],
                    contact_normal=[round(float(x), 4) for x in ep["normal"]],
                    min_dist=round(float(ep["min_dist"]), 5),
                    peak_normal_force_N=round(float(ep["peak_fn"]), 2),
                    summed_normal_force_N=round(float(ep["sum_fn"]), 2),
                    peak_tangential_force_N=round(float(ep["peak_ft"]), 2),
                    normal_impulse_Ns=round(float(imp_n), 4),
                    tangential_impulse_Ns=round(float(imp_t), 4),
                    robot_state_at_impact=ep["state_at_impact"],
                    baseline_tilt_deg=round(float(ep["baseline_tilt_deg"]), 2),
                    peak_tilt_during_or_post_deg=round(float(ep["peak_tilt_deg"]), 2),
                    delta_tilt_deg=round(float(delta_tilt), 2),
                    destabilized=bool(destab),
                    caused_fall=bool(near_fall_time),
                    reason=reason,
                )
            )
        return episodes


def audit_robot_collision_geometry(
    model: mujoco.MjModel,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit all robot bodies, collision geometries, bitmasks, and pair rules in MJCF.

    Verifies:
      - Every robot body (body_id > 0) has >= 1 active collision geom (contype/conaffinity > 0).
      - Trunk and all 4 corner bumpers plus all leg links & wheels have collision geoms.
      - Collision masks (contype & conaffinity) do not suppress any prohibited non-adjacent pair.
      - Permitted adjacent pairs strictly match same-body or parent-child MJCF joint pairs.
      - No trunk-leg, cross-leg, wheel-wheel, or non-adjacent same-leg pair is accidentally whitelisted.
    """
    active_rules = rules if rules is not None else ThresholdConfig().contact_pair_rules
    parent_ids = [int(model.body_parentid[b]) for b in range(model.nbody)]
    gnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}" for g in range(model.ngeom)]
    bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in range(model.nbody)]

    robot_bodies = [b for b in range(1, model.nbody)]
    robot_coll_geoms = [
        g for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) > 0 and (int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0)
    ]

    geoms_per_body: dict[str, list[str]] = {bnames[b]: [] for b in robot_bodies}
    for g in robot_coll_geoms:
        geoms_per_body[bnames[int(model.geom_bodyid[g])]].append(gnames[g])

    bodies_without_coll = [bname for bname, gs in geoms_per_body.items() if not gs]
    expected_bumpers = [
        "trunk_collision",
        "trunk_front_left_collision",
        "trunk_front_right_collision",
        "trunk_rear_left_collision",
        "trunk_rear_right_collision",
    ]
    coll_geom_set = {gnames[g] for g in robot_coll_geoms}
    missing_trunk_geoms = [n for n in expected_bumpers if n not in coll_geom_set]

    permitted_pairs: list[dict[str, Any]] = []
    prohibited_pairs: list[dict[str, Any]] = []
    masked_prohibited_pairs: list[dict[str, Any]] = []
    whitelisted_non_adjacent_pairs: list[dict[str, Any]] = []
    excluded_parent_child_pairs: list[dict[str, Any]] = []

    for i, g1 in enumerate(robot_coll_geoms):
        for g2 in robot_coll_geoms[i + 1 :]:
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            n1, n2 = gnames[g1], gnames[g2]
            is_kin_adj = b1 == b2 or parent_ids[b1] == b2 or parent_ids[b2] == b1
            can_collide = (
                ((int(model.geom_contype[g1]) & int(model.geom_conaffinity[g2])) != 0)
                or ((int(model.geom_contype[g2]) & int(model.geom_conaffinity[g1])) != 0)
            )
            cls = classify_contact_pair(n1, n2, b1, b2, active_rules, parent_ids=parent_ids)
            entry = {
                "geom_a": n1,
                "geom_b": n2,
                "body_a": bnames[b1],
                "body_b": bnames[b2],
                "category": cls.category,
                "sub_category": cls.sub_category,
                "rule_id": cls.rule_id,
                "kinematic_adjacent": is_kin_adj,
                "can_collide_mask": can_collide,
            }
            if cls.category == "PERMITTED_MECHANICAL" and not cls.is_self_contact:
                permitted_pairs.append(entry)
                if not is_kin_adj:
                    whitelisted_non_adjacent_pairs.append(entry)
            else:
                prohibited_pairs.append(entry)
                if is_kin_adj:
                    excluded_parent_child_pairs.append(entry)
                elif not can_collide:
                    masked_prohibited_pairs.append(entry)

    passed = (
        len(bodies_without_coll) == 0
        and len(missing_trunk_geoms) == 0
        and len(masked_prohibited_pairs) == 0
        and len(whitelisted_non_adjacent_pairs) == 0
        and len(excluded_parent_child_pairs) == 0
        and len(prohibited_pairs) > 0
    )
    return {
        "passed": passed,
        "total_bodies": int(model.nbody),
        "robot_bodies_count": len(robot_bodies),
        "robot_bodies_without_collision_geom": bodies_without_coll,
        "robot_collision_geoms_count": len(robot_coll_geoms),
        "geoms_per_body": geoms_per_body,
        "missing_trunk_geoms": missing_trunk_geoms,
        "total_robot_geom_pairs": len(permitted_pairs) + len(prohibited_pairs),
        "permitted_adjacent_pairs_count": len(permitted_pairs),
        "prohibited_self_pairs_count": len(prohibited_pairs),
        "masked_prohibited_pairs": masked_prohibited_pairs,
        "whitelisted_non_adjacent_pairs": whitelisted_non_adjacent_pairs,
        "excluded_parent_child_pairs": excluded_parent_child_pairs,
    }
