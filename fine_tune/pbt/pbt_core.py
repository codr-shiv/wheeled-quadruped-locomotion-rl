"""Pure PBT decision logic for the reward-group search (fine_tune/PBT_PORT_PLAN.md Parts D and G.4; copied from
fine_tune/pbt_kit/fine_tune/pbt/pbt_core.py, vetoes adapted to the user's 2026-12-01 answers, see vetoes()).

No torch, no mjlab: unit-tested in tests/test_pbt_core.py. Every input is a plain dict produced by
fine_tune/pbt/eval_member.py; every output is JSON-serialisable and is written to <hub>/rounds/rNN/decision.json.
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
# User 2026-12-01 (after round 1): the five margin / posture checks with team-chosen limits veto only when missed by
# more than a tolerance; within it they are reported only. (direction, tolerance): "min" = value must be >= limit.
# The four actual-failure checks (self-contact, ground touch, fall, push recovery) stay strict.
MARGIN_TOL = {"self-clearance gap": ("min", 0.005), "front wheels ahead of COM": ("min", 0.01),
              "front wheels not behind hips": ("max", 0.01), "hips near 0": ("max", 0.05),
              "stance matches default_joint_pos": ("max", 0.05)}
# F weights (source). A top-speed term (+1 z_v) was added 2026-12-01 22:40 and removed by the user 2026-12-02.
W_FALLS, W_SPEED, W_YAW = 2.0, 1.0, 0.5


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def check_values(a: dict) -> dict:
    """{"scenario|rule": [value, threshold]} from a deploy_audit audit.json (for the margin tolerance in vetoes())."""
    return {f"{c['scenario']}|{c['rule']}": [c.get("value"), c.get("threshold")] for c in a["checks"]}


def beyond_tolerance(key: str, m: dict) -> bool:
    """True if a lost critical check vetoes: always for the strict rules; for a MARGIN_TOL rule only when the value is
    past the limit by more than the tolerance (a missing value counts as beyond, strict like Q20)."""
    rule = key.split("|", 1)[1]
    if rule not in MARGIN_TOL:
        return True
    vt = (m.get("check_values") or {}).get(key)
    if not vt or vt[0] is None or vt[1] is None or (isinstance(vt[0], float) and math.isnan(vt[0])):
        return True
    side, tol = MARGIN_TOL[rule]
    return vt[0] < vt[1] - tol if side == "min" else vt[0] > vt[1] + tol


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
    return {"F": W_FALLS * zf + W_SPEED * zs + W_YAW * zt, "zf": zf, "zs": zs, "zt": zt}


def ww_worse(ref_n: int, new_n: int) -> bool:
    """= run_pipeline.ww_worse: same-side wheel contacts worse only beyond Poisson noise."""
    return new_n > ref_n + 2.0 * math.sqrt(ref_n + 1.0) + 2.0


def vetoes(m: dict, ref: dict) -> list[str]:
    """Vetoes vs REF on the same seeds. Port decisions (user 2026-12-01, fine_tune/PBT_PORT_PLAN.md):
    V3 = REF - 0.1 per payload on the speed probe's best over its commands (top0 / top10 in metrics.json);
    V5 (40 ms latency) dropped; V6 strict (a missing health is a veto); V7 slopes ("no new slope fall", no new
    slope self-contact); V8 same-side wheel contacts beyond Poisson noise."""
    v = []
    if m.get("eval_failed"):
        return [f"V0 evaluation failed: {m.get('eval_failed')}"]
    if m.get("health") != "ok":
        v.append(f"V6 training health: {m.get('health')}")
    if m.get("audit_errors"):
        v.append(f"V0 audit errors: {m['audit_errors']}")
    if m["audit_self_contact"] > 0 or m["audit_falls"] > 0:
        v.append(f"V1 audit self-contact {m['audit_self_contact']} / falls {m['audit_falls']}")
    lost = sorted(k for k, ok in ref["checks"].items() if ok and not m["checks"].get(k, False))
    # margin checks lost within MARGIN_TOL are reported (report.py), not vetoed
    crit = [k for k in lost if k.split("|", 1)[1] in CRITICAL_RULES and beyond_tolerance(k, m)]
    if crit:
        v.append(f"V2 lost critical audit checks {crit}")
    if ref["audit_pass"] - m["audit_pass"] > 3:
        v.append(f"V2 audit {m['audit_pass']} < REF {ref['audit_pass']} - 3")
    for k in ("top0", "top10"):
        floor = ref[k] - 0.1
        if m[k] < floor:
            v.append(f"V3 {k} {m[k]:.2f} < REF {ref[k]:.2f} - 0.1")
    if m["cot"] > 1.05 * ref["cot"]:
        v.append(f"V4 CoT {m['cot']:.3f} > 1.05 x REF {ref['cot']:.3f}")
    if m["slope_falls"] > ref["slope_falls"]:
        v.append(f"V7 slope falls {m['slope_falls']} > REF {ref['slope_falls']}")
    if m["slope_selfc"] > ref["slope_selfc"]:
        v.append(f"V7 slope self-contact scenarios {m['slope_selfc']} > REF {ref['slope_selfc']}")
    if ww_worse(ref["ww_events"], m["ww_events"]):
        v.append(f"V8 same-side wheel contacts {m['ww_events']} vs REF {ref['ww_events']} (beyond Poisson noise)")
    return v


def perturb(scales: dict, rng: random.Random) -> dict:
    """Explore: every group x 0.8 or x 1.25 (p = 0.5 each), clipped to [0.25, 4], 3 decimals."""
    out = {}
    for g in GROUPS:
        f = rng.choice((0.8, 1.25))
        out[g] = round(min(SCALE_MAX, max(SCALE_MIN, float(scales.get(g, 1.0)) * f)), 3)
    return out


def decide(metrics: dict, ref: dict, scales: dict, rnd: int, seed: int = 42, margin: float = 2.0,
           best: str | None = None) -> dict:
    """One genetic step. metrics/scales: {member_id: ...} for round ``rnd``. Returns the decision record.

    ``best`` (user rule 2026-12-01: the user picks each round's best member after reading the round report): that
    member is rank 1 even if vetoed (its vetoes stay recorded, marked waived), every replaced member (vetoed, plus
    the bottom-ranked one by the margin rule) copies it with perturbed scales, and it continues itself. None = the
    automatic source rule (top-down parents among the non-vetoed members)."""
    rng = random.Random(seed * 100003 + rnd)
    rows = {}
    for mid, m in metrics.items():
        if m.get("eval_failed"):   # source I.3: a second evaluation failure = V0 this round (no numbers to rank)
            rows[mid] = {"F": float("-inf"), "zf": None, "zs": None, "zt": None, "vetoes": vetoes(m, ref),
                         "falls": None, "cot": None}
            continue
        rows[mid] = {**fitness(m, ref), "vetoes": vetoes(m, ref), "falls": m["falls"], "cot": m["cot"]}
    if best is not None and best not in metrics:
        raise ValueError(f"best member {best!r} is not in this round")
    if best is not None and rows[best]["falls"] is None:
        raise ValueError(f"best member {best!r} has no evaluation (cannot be a parent)")
    ok = [k for k, r in rows.items() if not r["vetoes"] and k != best]
    rank = sorted(ok, key=lambda k: (-rows[k]["F"], rows[k]["falls"], rows[k]["cot"], k))
    if best is not None:
        rank = [best] + rank
        rows[best]["veto_waived_by_user"] = bool(rows[best]["vetoes"])
    actions = {k: {"action": "continue", "parent": k, "scales": dict(scales[k])} for k in metrics}
    replace = [k for k in metrics if rows[k]["vetoes"] and k != best]         # vetoed: always replaced
    if rank and len(rank) >= 2 and rows[rank[0]]["F"] - rows[rank[-1]]["F"] >= margin:
        replace.append(rank[-1])                                              # truncation: bottom one
    if not rank:                                                              # nobody eligible: nothing to copy
        for k in replace:
            actions[k] = {"action": "restart_from_ref", "parent": "REF", "scales": dict(scales[k])}
        return {"round": rnd, "rows": rows, "rank": rank, "actions": actions}
    for i, k in enumerate(dict.fromkeys(replace)):
        if best is not None:
            parent = best
        else:
            parent = rank[min(i, len(rank) - 1)] if k != rank[0] else rank[0]
        if parent == k:
            continue
        actions[k] = {"action": "exploit", "parent": parent, "scales": perturb(scales[parent], rng)}
    return {"round": rnd, "rows": rows, "rank": rank, "actions": actions, "best_by_user": best}
