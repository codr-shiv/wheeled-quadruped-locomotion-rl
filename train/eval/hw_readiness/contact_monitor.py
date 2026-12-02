"""Physics-rate MuJoCo contact monitor and severity classifier.

Classifies every robot contact episode into:
  - INTENDED (wheel-ground / wheel-terrain / wheel-obstacle)
  - MINOR    (brief, low-force, low-impulse grazing without destabilization)
  - MAJOR    (significant leg-obstacle or leg-ground impact, or repeated hits)
  - CRITICAL (chassis/trunk impact, prohibited self-collision, high-energy impact, or balance loss)

Classification depends on impulse, peak force, duration, penetration, geometry pair,
and resulting robot state disturbance — never on raw tick count alone.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco
import numpy as np

from .thresholds import ThresholdConfig

SEVERITY_RANK = {"INTENDED": 0, "MINOR": 1, "MAJOR": 2, "CRITICAL": 3}


@dataclass
class ContactClassification:
    category: str
    rule_id: str
    base_severity: str
    is_self_contact: bool
    is_obstacle: bool
    is_chassis: bool


@dataclass
class ContactEpisode:
    scenario_id: str
    seed: int
    geom_a: str
    geom_b: str
    body_a: str
    body_b: str
    category: str
    rule_id: str
    severity: str
    t_start: float
    t_end: float
    duration_s: float
    n_steps: int
    sim_dt: float
    contact_pos: list[float]
    contact_normal: list[float]
    min_dist: float
    peak_normal_force_N: float
    normal_impulse_Ns: float
    peak_tangential_force_N: float
    tangential_impulse_Ns: float
    robot_state_at_impact: dict[str, Any]
    baseline_tilt_deg: float
    peak_tilt_during_or_post_deg: float
    delta_tilt_deg: float
    destabilized: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _leg_prefix(name: str) -> str | None:
    for p in ("FL_", "FR_", "RL_", "RR_"):
        if name.startswith(p):
            return p[:-1]
    return None


def classify_contact_pair(
    geom_a: str,
    geom_b: str,
    body_a_id: int,
    body_b_id: int,
    rules: list[dict[str, Any]] | None = None,
) -> ContactClassification:
    """Classify a MuJoCo contact pair using the configurable rule table."""
    is_self = body_a_id > 0 and body_b_id > 0
    if not is_self:
        # Normalize so robot geom is rg and world/terrain geom is wg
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
                rule_id=rule["rule_id"],
                base_severity=rule["base_severity"],
                is_self_contact=False,
                is_obstacle=(cat == "OBSTACLE_LEG_IMPACT" or bool(w_pat)),
                is_chassis=(cat == "CHASSIS_IMPACT"),
            )
        # Safe fallback for unknown world contact (treat as non-intended leg/body contact)
        return ContactClassification(
            category="LEG_GROUND_IMPACT",
            rule_id="FALLBACK_WORLD_CONTACT",
            base_severity="SEVERITY_FROM_IMPULSE",
            is_self_contact=False,
            is_obstacle=False,
            is_chassis=("trunk" in rg),
        )

    # Robot-robot (self) contact
    la, lb = _leg_prefix(geom_a), _leg_prefix(geom_b)
    for rule in (rules or []):
        if rule.get("world_contact", True):
            continue
        if "geom_a_regex" in rule and "geom_b_regex" in rule:
            pa, pb = rule["geom_a_regex"], rule["geom_b_regex"]
            m1 = re.search(pa, geom_a) and re.search(pb, geom_b)
            m2 = rule.get("symmetric", False) and re.search(pa, geom_b) and re.search(pb, geom_a)
            if m1 or m2:
                return ContactClassification(
                    category=rule["category"],
                    rule_id=rule["rule_id"],
                    base_severity=rule["base_severity"],
                    is_self_contact=True,
                    is_obstacle=False,
                    is_chassis=("trunk" in geom_a or "trunk" in geom_b),
                )
        elif rule.get("same_leg_non_adjacent"):
            if la is not None and la == lb:
                return ContactClassification(
                    category=rule["category"],
                    rule_id=rule["rule_id"],
                    base_severity=rule["base_severity"],
                    is_self_contact=True,
                    is_obstacle=False,
                    is_chassis=False,
                )
        elif rule.get("cross_leg"):
            if la is not None and lb is not None and la != lb:
                return ContactClassification(
                    category=rule["category"],
                    rule_id=rule["rule_id"],
                    base_severity=rule["base_severity"],
                    is_self_contact=True,
                    is_obstacle=False,
                    is_chassis=False,
                )

    return ContactClassification(
        category="PROHIBITED_SELF",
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
        crit_fn = float(cfg.val("self_collision_critical_fn_n"))
        crit_imp = float(cfg.val("self_collision_critical_impulse_ns"))
        if caused_fall or peak_fn >= crit_fn or normal_impulse >= crit_imp or duration_s >= 0.02:
            return (
                "CRITICAL",
                destab,
                f"prohibited self-collision ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dur={duration_s:.3f}s)",
            )
        if peak_fn >= 10.0 or normal_impulse >= 0.10 or destab:
            return "MAJOR", destab, f"self-contact ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns)"
        return "MINOR", False, f"brief self-graze ({cls.rule_id}, fn={peak_fn:.1f}N)"

    if cls.is_chassis:
        c_fn = float(cfg.val("chassis_critical_fn_n"))
        c_imp = float(cfg.val("chassis_critical_impulse_ns"))
        if caused_fall or destab or peak_fn >= c_fn or normal_impulse >= c_imp or duration_s >= 0.03:
            return (
                "CRITICAL",
                True,
                f"chassis impact ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dur={duration_s:.3f}s)",
            )
        return "MAJOR", destab, f"chassis brush ({cls.rule_id}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns)"

    # Non-wheel leg vs obstacle or ground
    minor_fn = float(cfg.val("obstacle_minor_max_fn_n"))
    minor_imp = float(cfg.val("obstacle_minor_max_impulse_ns"))
    crit_fn = float(cfg.val("obstacle_critical_fn_n"))
    crit_imp = float(cfg.val("obstacle_critical_impulse_ns"))

    if caused_fall or peak_fn >= crit_fn or normal_impulse >= crit_imp or (destab and peak_fn >= minor_fn):
        return (
            "CRITICAL",
            True,
            f"severe {cls.category.lower()} (fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, dtilt={delta_tilt_deg:.1f}deg)",
        )
    if peak_fn >= minor_fn or normal_impulse >= minor_imp or duration_s >= 0.04 or destab or repeat_count >= 2:
        return (
            "MAJOR",
            destab,
            f"major {cls.category.lower()} (fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns, repeats={repeat_count})",
        )
    return "MINOR", False, f"minor graze ({cls.category.lower()}, fn={peak_fn:.1f}N, imp={normal_impulse:.2f}Ns)"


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
        self._active: dict[tuple[int, int], dict[str, Any]] = {}
        self._closed: list[dict[str, Any]] = []
        self._pair_repeats: dict[tuple[str, str], int] = {}
        self._tilt_watch: list[tuple[dict[str, Any], float]] = []

        # Aggregate counters (for fast metrics & compatibility)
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
        # Update 0.25 s post-impact tilt watch on recently started/closed contacts
        keep_watch = []
        for ep, t_until in self._tilt_watch:
            if current_tilt_deg > ep["peak_tilt_deg"]:
                ep["peak_tilt_deg"] = current_tilt_deg
            if sim_t <= t_until:
                keep_watch.append((ep, t_until))
        self._tilt_watch = keep_watch

        # Aggregate contacts by canonical geom pair in this physics step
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

            key = (min(g1, g2), max(g1, g2))
            ga_name, gb_name = self._gnames[key[0]], self._gnames[key[1]]
            ba_id, bb_id = (b1, b2) if g1 <= g2 else (b2, b1)
            cls = classify_contact_pair(ga_name, gb_name, ba_id, bb_id, self.cfg.contact_pair_rules)

            if cls.base_severity == "INTENDED":
                mu_c = max(1e-3, float(c.friction[0]))
                self.max_friction_util = max(self.max_friction_util, ft / (mu_c * max(1e-3, fn)))
                self.intended_wheel_ticks += 1
                continue

            if cls.is_self_contact:
                has_self = True
            if cls.is_chassis:
                has_chassis = True
            if not cls.is_self_contact and not cls.is_chassis:
                has_nonwheel = True

            cur = step_pairs.get(key)
            if cur is None:
                step_pairs[key] = {
                    "cls": cls,
                    "ga": ga_name,
                    "gb": gb_name,
                    "ba": self._bnames[ba_id],
                    "bb": self._bnames[bb_id],
                    "fn": fn,
                    "ft": ft,
                    "dist": float(c.dist),
                    "pos": np.asarray(c.pos, dtype=float).copy(),
                    "normal": np.asarray(c.frame[:3], dtype=float).copy(),
                }
            else:
                # Multiple contact points on same geom pair in one step: sum forces, keep worst dist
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

        # Close ended episodes
        ended_keys = [k for k in self._active if k not in step_pairs]
        for k in ended_keys:
            ep = self._active.pop(k)
            self._closed.append(ep)

        # Start or extend active episodes
        for k, info in step_pairs.items():
            if k not in self._active:
                ep = {
                    "cls": info["cls"],
                    "ga": info["ga"],
                    "gb": info["gb"],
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
                    geom_a=ep["ga"],
                    geom_b=ep["gb"],
                    body_a=ep["ba"],
                    body_b=ep["bb"],
                    category=ep["cls"].category,
                    rule_id=ep["cls"].rule_id,
                    severity=sev,
                    t_start=round(ep["t_start"], 4),
                    t_end=round(ep["t_end"], 4),
                    duration_s=dur_s,
                    n_steps=ep["n_steps"],
                    sim_dt=self.sim_dt,
                    contact_pos=[round(float(x), 4) for x in ep["pos_at_peak"]],
                    contact_normal=[round(float(x), 4) for x in ep["normal"]],
                    min_dist=round(float(ep["min_dist"]), 5),
                    peak_normal_force_N=round(float(ep["peak_fn"]), 2),
                    normal_impulse_Ns=round(float(imp_n), 4),
                    peak_tangential_force_N=round(float(ep["peak_ft"]), 2),
                    tangential_impulse_Ns=round(float(imp_t), 4),
                    robot_state_at_impact=ep["state_at_impact"],
                    baseline_tilt_deg=round(float(ep["baseline_tilt_deg"]), 2),
                    peak_tilt_during_or_post_deg=round(float(ep["peak_tilt_deg"]), 2),
                    delta_tilt_deg=round(float(delta_tilt), 2),
                    destabilized=bool(destab),
                    reason=reason,
                )
            )
        return episodes

