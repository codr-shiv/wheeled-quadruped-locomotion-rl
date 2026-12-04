"""speedmaxnew decision logic (copied from fine_tune/pbt/pbt_rm_new.py 2026-12-04): the same CDCL memory, dual penalized
ridge fit and soft recovery, with SPEED as the objective: F = F_speed (S_surr = F_speed - P_pen drives the surrogate),
robustness R breaks speed ties; members must still pass every robustness bound vs REF (= the robustness winner).

Pure Python (no torch / mjlab / numpy). Fits coef_R (R - P_pen) and coef_S (F_speed - 0.5*P_pen) across ALL finite
completed segments so vetoed runs still train the surrogate gradient; uses lexicographic noise-band ranking and
soft recovery (low-P_pen parent) before falling back to restart_from_ref.
"""
from __future__ import annotations

import itertools
import math
import random

import pbt_sm as sm
import pbt_v2 as v2
import speedmaxnew as rm

GROUPS = rm.GROUPS
HARD = ("V0", "V6")
GRACE_ROUNDS = 1
STEP = (0.8, 1.25)
STEP_ACTIVE = (0.9, 1.1)
TRUST0, TRUST_MIN, TRUST_MAX, TRUST_STEP = 0.6, 0.5, 0.9, 0.1
MODEL_MIN_POINTS = 6
FLAT_GRAD_TOL = 0.15


def full(scales: dict) -> dict:
    return {g: round(float(scales.get(g, 1.0)), 3) for g in GROUPS}


def clip(g: str, x: float) -> float:
    lo, hi = rm.CLIP[g]
    return round(min(hi, max(lo, x)), 3)


def is_hard(vetoes: list[str]) -> bool:
    return any(v.startswith(HARD) for v in vetoes)


def has_safety_fail(m: dict) -> bool:
    a, s = m["audit"], m["slope"]
    return (int(a["audit_falls"]) + int(a["audit_self_contact"]) + int(s["slope_falls"]) + int(s["slope_selfc"])) > 0


def score_entry(e: dict, ref: dict, limits: dict) -> dict:
    ref = e.get("ref_metrics") or ref
    m = e.get("metrics")
    out = dict(e)
    out.update({"R": None, "R_fall": None, "R_margin": None, "F_speed": None, "P_pen": None,
                "R_surr": None, "S_surr": None, "vetoes": [], "hard": False})
    if e["id"] == "REF":
        out.update({"R": 0.0, "R_fall": 0.0, "R_margin": 0.0, "F_speed": 0.0, "P_pen": 0.0, "R_surr": 0.0, "S_surr": 0.0})
        return out
    if not m:
        return out
    if m.get("eval_failed"):
        out.update({"vetoes": rm.vetoes(m, ref, limits), "hard": True})
        return out
    v = rm.vetoes(m, ref, limits)
    sc = rm.R_score(m, ref)
    ppen = rm.penalty(m, ref, limits)
    out.update({**sc, "P_pen": ppen, "R_surr": sc["R"] - 0.5 * ppen, "S_surr": sc["F_speed"] - ppen,
                "vetoes": v, "hard": is_hard(v)})
    return out


def features(scales: dict, parent_R: float) -> list[float]:
    s = full(scales)
    return [1.0] + [math.log(s[g]) for g in GROUPS] + [float(parent_R)]


def fit_model(arc: dict) -> dict:
    """Fit ridge models on ALL finite completed segments via penalized targets R_surr and S_surr."""
    pts = []
    for e in sorted(arc.values(), key=lambda x: x["id"]):
        if e["id"] == "REF" or e["R_surr"] is None or e["S_surr"] is None:
            continue
        p = arc.get(e["parent"] or "REF")
        if p is None or p["R"] is None:
            continue
        pts.append({"id": e["id"], "x": features(e["scales_full"], p["R"]),
                    "R_surr": e["R_surr"], "S_surr": e["S_surr"]})
    model = {"points": pts, "n": len(pts)}
    if len(pts) < MODEL_MIN_POINTS:
        model["active"] = False
        return model
    br = v2.ridge([p["x"] for p in pts], [p["R_surr"] for p in pts])
    bs = v2.ridge([p["x"] for p in pts], [p["S_surr"] for p in pts])
    grad_r = {g: br[1 + i] for i, g in enumerate(GROUPS)}
    grad_s = {g: bs[1 + i] for i, g in enumerate(GROUPS)}
    grad = {g: (grad_r[g] if abs(grad_s[g]) < FLAT_GRAD_TOL and abs(grad_r[g]) > 1e-9 else grad_s[g])
            for g in GROUPS}   # speed first: the speed gradient, robustness only where speed is flat
    model.update({"active": True, "coef_R": br, "coef_S": bs, "grad_R": grad_r, "grad_S": grad_s, "grad_F": grad})
    return model


def predict_R(model: dict, scales: dict, parent_R: float) -> float:
    return sum(a * b for a, b in zip(model["coef_R"], features(scales, parent_R)))


def predict_S(model: dict, scales: dict, parent_R: float) -> float:
    return sum(a * b for a, b in zip(model["coef_S"], features(scales, parent_R)))


def apply_dirs(base: dict, dirs: dict, act: dict) -> dict:
    s = full(base)
    return {g: clip(g, s[g] * ((STEP_ACTIVE if act[g] else STEP)[1 if dirs[g] > 0 else 0])) for g in GROUPS}


def propose(rng: random.Random, base: dict, parent: str, parent_R: float, arc: dict, model: dict, trust: float,
            rules: list[dict], iters: int, tabu: list[dict] | None = None,
            planned: list[tuple[str, dict]] | None = None) -> dict:
    act = sm.activity(rules)
    dirs, srcs = {}, {}
    for g in GROUPS:
        u, coin = rng.random(), rng.choice((-1, 1))
        if model.get("active") and u < trust:
            dirs[g], srcs[g] = (1 if model["grad_F"][g] >= 0 else -1), "model"
        else:
            dirs[g], srcs[g] = coin, "random"
    tabu = [full(t) for t in (tabu or [])]

    def bad(sc):
        t = sm.tried(arc, parent, sc)
        dup = any(p == parent and full(q) == full(sc) for p, q in (planned or []))
        return (sm.blocked_by(rules, arc, parent, sc, iters) + (["same as a failed segment"] if full(sc) in tabu else [])
                + ([f"already trained: {t}"] if t else []) + (["already planned this round"] if dup else []))

    sc = apply_dirs(base, dirs, act)
    rejected = []
    why = bad(sc)
    if why:
        rejected.append({"scales": sc, "blocked_by": why})
        combos = [dict(zip(GROUPS, c)) for c in itertools.product((-1, 1), repeat=len(GROUPS))]
        if model.get("active"):
            combos.sort(key=lambda d: (-predict_S(model, apply_dirs(base, d, act), parent_R),
                                       -predict_R(model, apply_dirs(base, d, act), parent_R)))
        else:
            rng.shuffle(combos)
        sc = None
        for d in combos:
            cand = apply_dirs(base, d, act)
            w = bad(cand)
            if not w:
                sc, dirs = cand, d
                srcs = {g: "rules" for g in GROUPS}
                break
            rejected.append({"scales": cand, "blocked_by": w})
    nudges = [] if sc is None else [{"group": g, "dir": dirs[g], "src": srcs[g]} for g in GROUPS]
    return {"scales": sc, "nudges": nudges, "rejected": rejected}


def decide(inp: dict) -> dict:
    """One speedmaxnew round step: speed-first rank, penalized dual surrogate, soft recovery."""
    r = int(inp["round"])
    rng = random.Random(int(inp["seed"]) * 100003 + r)
    ref, L = inp["ref"], inp["limits"]
    arc = {k: score_entry(e, ref, L) for k, e in inp["archive"].items()}
    for e in arc.values():
        e["scales_full"] = full(e.get("scales") or {})
    for e in arc.values():
        e["grace"] = sm.grace_count(arc, e["id"]) if e["id"] != "REF" else 0
    rules = sm.active_rules(inp["rules"], r)
    model = fit_model(arc)
    tr = sm.update_trust(float(inp.get("trust_prev", TRUST0)), inp.get("prev_nudges") or [], model)
    trust = tr["after"]
    iters = int(inp["iters"])
    mem = inp["members"]

    rows = {}
    for m, i in mem.items():
        e = arc[i]
        mt = e.get("metrics") or {}
        rows[m] = {"id": i, "F": e["F_speed"], "R": e["R"], "R_fall": e["R_fall"], "R_margin": e["R_margin"],
                   "F_speed": e["F_speed"], "P_pen": e["P_pen"], "R_surr": e["R_surr"],
                   "vetoes": e["vetoes"], "hard": e["hard"], "grace": e["grace"],
                   "falls": (mt.get("screen") or {}).get("falls"),
                   "fresh_falls": (mt.get("fresh") or {}).get("falls"),
                   "torque": (mt.get("torque") or {}).get("nm"),
                   "gap_min": (mt.get("audit") or {}).get("gap_min")}

    ok = [m for m in mem if not arc[mem[m]]["vetoes"] and arc[mem[m]]["R"] is not None]
    scores = {m: {"R": arc[mem[m]]["R"], "F_speed": arc[mem[m]]["F_speed"]} for m in ok}
    rank = rm.rank_members(ok, scores, eps_S=float(L.get("speed_tie_band", 1.0)))
    top = mem[rank[0]] if rank else None

    # Soft recovery: if every member was vetoed, pick safest improving member (no audit/slope safety fail)
    soft_parent = None
    if top is None:
        cands = [m for m in mem if arc[mem[m]]["R_surr"] is not None and not arc[mem[m]]["hard"]
                 and not has_safety_fail(arc[mem[m]]["metrics"])
                 and (arc[mem[m]]["P_pen"] <= 4.0 or (arc[mem[m]]["F_speed"] > 0 and arc[mem[m]]["S_surr"] > 0))]
        if cands:
            cands.sort(key=lambda m: (arc[mem[m]]["P_pen"], -arc[mem[m]]["S_surr"], m))
            soft_parent = mem[cands[0]]

    past = [m for m in rank if arc[mem[m]]["grace"] >= GRACE_ROUNDS]
    bottom = past[-1] if len(past) >= 2 and top and arc[top]["F_speed"] - arc[mem[past[-1]]]["F_speed"] >= float(inp["margin"]) else None
    planned: list[tuple[str, dict]] = []

    def nudge_from(parent_id, base_scales, action, tabu=None):
        pR = arc[parent_id]["R"] if parent_id in arc and arc[parent_id]["R"] is not None else 0.0
        p = propose(rng, base_scales, parent_id, pR, arc, model, trust, rules, iters, tabu, planned)
        if p["scales"] is None:
            return {"action": "restart_from_ref", "parent": "REF", "scales": {}, "why": "every nudge blocked",
                    "rejected": p["rejected"], "nudges": []}
        return {"action": action, "parent": parent_id, "scales": p["scales"], "nudges": p["nudges"],
                "rejected": p["rejected"]}

    actions = {}
    for m in mem:
        eid = mem[m]
        e = arc[eid]
        if rank and m == rank[0]:
            why = "rank 1 (fastest / most robust in the speed noise band)"
        elif e["R"] is None or e["hard"]:
            why = "hard failure: " + "; ".join(e["vetoes"])
        elif e["vetoes"]:
            why = "veto: " + "; ".join(e["vetoes"])
        elif e["grace"] < GRACE_ROUNDS:
            why = f"grace (round {e['grace']} on these scales)"
        elif e["parent"] in arc and arc[e["parent"]]["F_speed"] is not None and e["F_speed"] <= arc[e["parent"]]["F_speed"] - float(inp["margin"]):
            why = (f"backjump: F_speed {e['F_speed']:.2f} <= parent {e['parent']} F_speed "
                   f"{arc[e['parent']]['F_speed']:.2f} - {inp['margin']}")
        elif m == bottom:
            why = "bottom (speed gap to best >= margin)"
        else:
            why = "continue"

        if why.startswith(("hard failure", "veto", "bottom")):
            if top is not None:
                a = nudge_from(top, arc[top]["scales_full"], "exploit")
            elif soft_parent is not None:
                a = nudge_from(soft_parent, arc[soft_parent]["scales_full"], "exploit_soft",
                               tabu=[e["scales_full"]] if eid != soft_parent else None)
                why += f" [soft recovery <- {soft_parent}]"
            else:
                a = nudge_from("REF", {}, "restart_from_ref", tabu=[e["scales_full"]])
        elif why.startswith("backjump"):
            a = nudge_from(e["parent"], e["scales_full"], "backjump", tabu=[e["scales_full"]])
        else:
            blk = sm.blocked_by(rules, arc, eid, e["scales_full"], iters) + \
                [f"already trained: {t}" for t in sm.tried(arc, eid, e["scales_full"])]
            if blk:
                a = nudge_from(eid, e["scales_full"], "continue_nudged")
                why += f"; own scales blocked by {blk}"
            else:
                a = {"action": "continue", "parent": eid, "scales": dict(e.get("scales") or {}), "nudges": [],
                     "rejected": []}
        a["why"] = why
        actions[m] = a
        planned.append((a["parent"], a["scales"]))

    return {"round": r, "version": "speedmaxnew", "rows": rows, "rank": [mem[m] for m in rank],
            "best": top, "best_F": arc[top]["F_speed"] if top else None,
            "best_R": arc[top]["R"] if top else None,
            "best_speed": arc[top]["F_speed"] if top else None,
            "soft_parent": soft_parent, "actions": actions, "rules_active": [x["id"] for x in rules],
            "trust": tr, "model": {k: model[k] for k in ("active", "n", "coef_R", "coef_S", "grad_R", "grad_S", "grad_F")
                                    if k in model},
            "model_points": [p["id"] for p in model["points"]]}
