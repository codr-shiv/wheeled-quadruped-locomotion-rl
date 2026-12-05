"""Pure PBT decision logic for the reward-group search (docs/PBT_IMPLEMENTATION_PLAN.md, Parts D and G.4).

No torch, no mjlab: unit-tested in tests/test_pbt_core.py. Every input is a plain dict produced by
train/pbt/eval_member.py; every output is JSON-serialisable and is written to logs/pbt/rounds/rNN/decision.json.
"""
from __future__ import annotations

import math
import random

GROUPS = ("G1", "G2", "G3", "G4")
SCALE_MIN, SCALE_MAX = 0.25, 4.0
# Audit checks whose loss vs REF vetoes a member (deployability "flat-out fails", Review Meet + guidelines).
CRITICAL_RULES = ("no self-contact", "self-clearance gap", "no knee/base ground touch", "no fall (70 deg tilt)",
                  "recovers from 250 N push", "hips near 0", "front wheels ahead of COM",
                  "front wheels not behind hips", "stance matches default_joint_pos")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def speed_index(m: dict) -> float:
    """Mean Terrain.py speed over the three schedules (m/s)."""
    return (m["v_cruise55"] + m["v_steer4"] + m["v_stopgo"]) / 3.0


def units(n_runs: int) -> dict:
    """Noise units: falls ~1 SD of a paired difference at p~5 %, scaled with sqrt(N); speed 2 % at 144 runs."""
    s = math.sqrt(n_runs / 144.0)
    return {"falls": 3.0 * s, "speed_rel": 0.02 / s, "yaw": 0.03}


def fitness(m: dict, ref: dict) -> dict:
    """F = 2*zf + zs + 0.5*zt, every z in noise units, positive = better than REF (the start stage's selected checkpoint)."""
    u = units(m["runs"])
    zf = (ref["falls"] * m["runs"] / ref["runs"] - m["falls"]) / u["falls"]
    zs = (speed_index(m) - speed_index(ref)) / (u["speed_rel"] * speed_index(ref))
    zt = (ref["turn_yaw_err"] - m["turn_yaw_err"]) / u["yaw"]
    return {"F": 2.0 * zf + zs + 0.5 * zt, "zf": zf, "zs": zs, "zt": zt}


def vetoes(m: dict, ref: dict) -> list[str]:
    v = []
    if m.get("health") not in (None, "ok"):
        v.append(f"V6 training health: {m['health']}")
    if m.get("audit_errors"):
        v.append(f"V0 audit errors: {m['audit_errors']}")
    if m["audit_self_contact"] > 0 or m["audit_falls"] > 0:
        v.append(f"V1 audit self-contact {m['audit_self_contact']} / falls {m['audit_falls']}")
    lost = sorted(k for k, ok in ref["checks"].items() if ok and not m["checks"].get(k, False))
    crit = [k for k in lost if k.split("|", 1)[1] in CRITICAL_RULES]
    if crit:
        v.append(f"V2 lost critical audit checks {crit}")
    if ref["audit_pass"] - m["audit_pass"] > 3:
        v.append(f"V2 audit {m['audit_pass']} < REF {ref['audit_pass']} - 3")
    # REF - 0.1 (FINE_TUNING_COMPAT.md 1.5): the old max(5.0, ...) floor vetoed every member when REF < 5.0
    floor = min(ref["top0"], ref["top10"]) - 0.1
    if min(m["top0"], m["top10"]) < floor:
        v.append(f"V3 top speed {m['top0']:.2f}/{m['top10']:.2f} < {floor:.2f}")
    if m["cot"] > 1.05 * ref["cot"]:
        v.append(f"V4 CoT {m['cot']:.3f} > 1.05 x REF {ref['cot']:.3f}")
    if wilson(m["lat40_falls"], m["lat40_runs"])[0] > wilson(ref["lat40_falls"], ref["lat40_runs"])[1]:
        v.append(f"V5 40 ms falls {m['lat40_falls']}/{m['lat40_runs']} significantly worse than REF")
    return v


def perturb(scales: dict, rng: random.Random) -> dict:
    """Explore: every group x 0.8 or x 1.25 (p = 0.5 each), clipped to [0.25, 4], 3 decimals."""
    out = {}
    for g in GROUPS:
        f = rng.choice((0.8, 1.25))
        out[g] = round(min(SCALE_MAX, max(SCALE_MIN, float(scales.get(g, 1.0)) * f)), 3)
    return out


def decide(metrics: dict, ref: dict, scales: dict, rnd: int, seed: int = 42, margin: float = 2.0) -> dict:
    """One genetic step. metrics/scales: {member_id: ...} for round ``rnd``. Returns the decision record."""
    rng = random.Random(seed * 100003 + rnd)
    rows = {}
    for mid, m in metrics.items():
        rows[mid] = {**fitness(m, ref), "vetoes": vetoes(m, ref), "falls": m["falls"], "cot": m["cot"]}
    ok = [k for k, r in rows.items() if not r["vetoes"]]
    rank = sorted(ok, key=lambda k: (-rows[k]["F"], rows[k]["falls"], rows[k]["cot"], k))
    actions = {k: {"action": "continue", "parent": k, "scales": dict(scales[k])} for k in metrics}
    replace = [k for k in metrics if rows[k]["vetoes"]]                       # vetoed: always replaced
    if rank and len(rank) >= 2 and rows[rank[0]]["F"] - rows[rank[-1]]["F"] >= margin:
        replace.append(rank[-1])                                              # truncation: bottom one
    if not rank:                                                              # nobody eligible: nothing to copy
        for k in replace:
            actions[k] = {"action": "restart_from_ref", "parent": "REF", "scales": dict(scales[k])}
        return {"round": rnd, "rows": rows, "rank": rank, "actions": actions}
    for i, k in enumerate(dict.fromkeys(replace)):
        parent = rank[min(i, len(rank) - 1)] if k != rank[0] else rank[0]
        if parent == k:
            continue
        actions[k] = {"action": "exploit", "parent": parent, "scales": perturb(scales[parent], rng)}
    return {"round": rnd, "rows": rows, "rank": rank, "actions": actions}
