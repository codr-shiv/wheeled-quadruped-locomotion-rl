"""speedmax decision logic (docs/speed6/SPEEDMAX_METHOD.md): search v2's mechanism (pbt_v2.py: archive + backjump,
learned rules as tabu, exact-repeat block, direction model with earned trust) with the speedmax score:
F = speed vs REF in noise units (speedmax.F), every robustness measure a veto (speedmax.vetoes), five groups
(G5 = thigh_drive, x0.5-x2). Pure: plain dicts in, JSON-serialisable dicts out.

decide(inputs) is the whole decision: the coordinator writes `inputs` to rounds/rRR/decision_inputs.json first, so
`coordinator.py redecide R --check` recomputes decision.json from it byte for byte.
"""
from __future__ import annotations

import itertools
import math
import random

import pbt_v2 as v2
import speedmax as S

GROUPS = S.GROUPS
HARD = ("V0", "V6")            # evaluation failed / training health: no numbers to trust
GRACE_ROUNDS = 1
STEP = (0.8, 1.25)
STEP_ACTIVE = (0.9, 1.1)
TRUST0, TRUST_MIN, TRUST_MAX, TRUST_STEP = 0.6, 0.5, 0.9, 0.1
MODEL_MIN_POINTS = 8


def full(scales: dict) -> dict:
    return {g: round(float(scales.get(g, 1.0)), 3) for g in GROUPS}


def clip(g: str, x: float) -> float:
    lo, hi = S.CLIP[g]
    return round(min(hi, max(lo, x)), 3)


def is_hard(vetoes: list[str]) -> bool:
    return any(v.startswith(HARD) for v in vetoes)


def score_entry(e: dict, ref: dict, limits: dict) -> dict:
    ref = e.get("ref_metrics") or ref
    m = e.get("metrics")
    out = dict(e)
    out.update({"F": None, "vetoes": [], "hard": False})
    if e["id"] == "REF":
        out["F"] = 0.0
        return out
    if not m:
        return out
    if m.get("eval_failed"):
        out.update({"vetoes": S.vetoes(m, ref, limits), "hard": True})
        return out
    v = S.vetoes(m, ref, limits)
    out.update({"F": S.F(m, ref), "vetoes": v, "hard": is_hard(v)})
    return out


# ---- chain / grace / rules / repeats: pbt_v2's, on the five groups ---------------------------------------------- #
def chain(arc: dict, eid: str) -> list[dict]:
    return v2.chain(arc, eid)


def grace_count(arc: dict, eid: str) -> int:
    return v2.grace_count(arc, eid)


def active_rules(rules: list[dict], r: int) -> list[dict]:
    return v2.active_rules(rules, r)


def _holds(rule: dict, scales: dict) -> bool:
    s = full(scales)
    return all((s[c["group"]] <= c["value"] + 1e-9) if c["op"] == "<=" else (s[c["group"]] >= c["value"] - 1e-9)
               for c in rule["when"])


def sustained(rule: dict, arc: dict, parent: str, scales: dict, iters: int) -> int:
    if not _holds(rule, scales):
        return 0
    n = iters
    for e in reversed(chain(arc, parent)):
        if not _holds(rule, e["scales_full"]):
            break
        n += int(e["iters"])
    return n


def blocked_by(rules: list[dict], arc: dict, parent: str, scales: dict, iters: int) -> list[str]:
    return [x["id"] for x in rules if sustained(x, arc, parent, scales, iters) >= int(x.get("min_iters", 0))]


def tried(arc: dict, parent: str, scales: dict) -> list[str]:
    s = full(scales)
    return sorted(e["id"] for e in arc.values() if e.get("parent") == parent and e.get("scales_full") == s)


def activity(rules: list[dict]) -> dict:
    a = {g: 0 for g in GROUPS}
    for x in rules:
        for c in x["when"]:
            a[c["group"]] += 1
    return a


# ---- direction model: ridge regression of F (speed) on [1, log s_G1..G5, parent F] ------------------------------ #
def features(scales: dict, parent_F: float) -> list[float]:
    s = full(scales)
    return [1.0] + [math.log(s[g]) for g in GROUPS] + [float(parent_F)]


def fit_model(arc: dict) -> dict:
    """Points = every non-vetoed scored entry with a scored parent (a vetoed member's speed is not a direction the
    search may follow)."""
    pts = []
    for e in sorted(arc.values(), key=lambda e: e["id"]):
        if e["id"] == "REF" or e["F"] is None or e["vetoes"]:
            continue
        p = arc.get(e["parent"] or "REF")
        if p is None or p["F"] is None:
            continue
        pts.append({"id": e["id"], "x": features(e["scales_full"], p["F"]), "F": e["F"]})
    model = {"points": pts, "n": len(pts)}
    if len(pts) < MODEL_MIN_POINTS:
        model["active"] = False
        return model
    b = v2.ridge([p["x"] for p in pts], [p["F"] for p in pts])
    model.update({"active": True, "coef": b, "grad_F": {g: b[1 + i] for i, g in enumerate(GROUPS)}})
    return model


def predict_F(model: dict, scales: dict, parent_F: float) -> float:
    return sum(a * b for a, b in zip(model["coef"], features(scales, parent_F)))


def update_trust(trust: float, nudges: list[dict], model: dict) -> dict:
    rec = {"before": trust, "after": trust, "hit_model": None, "hit_random": None, "n_model": 0, "n_random": 0}
    if not model.get("active") or not nudges:
        return rec
    hits = {"model": [], "random": []}
    for n in nudges:
        if n["src"] not in hits:
            continue
        hits[n["src"]].append(1.0 if n["dir"] * model["grad_F"][n["group"]] > 0 else 0.0)
    rec["n_model"], rec["n_random"] = len(hits["model"]), len(hits["random"])
    if not hits["model"] or not hits["random"]:
        return rec
    hm, hr = sum(hits["model"]) / len(hits["model"]), sum(hits["random"]) / len(hits["random"])
    rec["hit_model"], rec["hit_random"] = hm, hr
    step = TRUST_STEP if hm > hr else (-TRUST_STEP if hr > hm else 0.0)
    rec["after"] = round(min(TRUST_MAX, max(TRUST_MIN, trust + step)), 3)
    return rec


def apply_dirs(base: dict, dirs: dict, act: dict) -> dict:
    s = full(base)
    out = {}
    for g in GROUPS:
        lo, hi = STEP_ACTIVE if act[g] else STEP
        out[g] = clip(g, s[g] * (hi if dirs[g] > 0 else lo))
    return out


def propose(rng: random.Random, base: dict, parent: str, parent_F: float, arc: dict, model: dict, trust: float,
            rules: list[dict], iters: int, tabu: list[dict] | None = None,
            planned: list[tuple[str, dict]] | None = None) -> dict:
    act = activity(rules)
    dirs, srcs = {}, {}
    for g in GROUPS:   # fixed order and fixed RNG calls per group: deterministic
        u, coin = rng.random(), rng.choice((-1, 1))
        if model.get("active") and u < trust:
            dirs[g], srcs[g] = (1 if model["grad_F"][g] > 0 else -1), "model"
        else:
            dirs[g], srcs[g] = coin, "random"
    tabu = [full(t) for t in (tabu or [])]

    def bad(sc):
        t = tried(arc, parent, sc)
        dup = any(p == parent and full(q) == full(sc) for p, q in (planned or []))
        return (blocked_by(rules, arc, parent, sc, iters) + (["same as a failed segment"] if full(sc) in tabu else [])
                + ([f"already trained: {t}"] if t else []) + (["already planned this round"] if dup else []))
    sc = apply_dirs(base, dirs, act)
    rejected = []
    why = bad(sc)
    if why:
        rejected.append({"scales": sc, "blocked_by": why})
        combos = [dict(zip(GROUPS, c)) for c in itertools.product((-1, 1), repeat=len(GROUPS))]
        if model.get("active"):
            combos.sort(key=lambda d: -predict_F(model, apply_dirs(base, d, act), parent_F))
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
    """inp: round, members {m: archive id}, ref (REF bounds record), archive {id: entry}, rules, best (None),
    trust_prev, prev_nudges, seed, margin, iters, limits."""
    r = int(inp["round"])
    rng = random.Random(int(inp["seed"]) * 100003 + r)
    ref, L = inp["ref"], inp["limits"]
    arc = {k: score_entry(e, ref, L) for k, e in inp["archive"].items()}
    for e in arc.values():
        e["scales_full"] = full(e.get("scales") or {})
    for e in arc.values():
        e["grace"] = grace_count(arc, e["id"]) if e["id"] != "REF" else 0
    rules = active_rules(inp["rules"], r)
    model = fit_model(arc)
    tr = update_trust(float(inp.get("trust_prev", TRUST0)), inp.get("prev_nudges") or [], model)
    trust = tr["after"]
    iters = int(inp["iters"])
    mem = inp["members"]
    rows = {}
    for m, i in mem.items():
        e = arc[i]
        mt = e.get("metrics") or {}
        rows[m] = {"id": i, "F": e["F"], "vetoes": e["vetoes"], "hard": e["hard"], "grace": e["grace"],
                   "speed": mt.get("speed"), "falls": (mt.get("screen") or {}).get("falls"),
                   "fresh_falls": (mt.get("fresh") or {}).get("falls"), "torque": (mt.get("torque") or {}).get("nm")}
    ok = [m for m in mem if not arc[mem[m]]["vetoes"] and arc[mem[m]]["F"] is not None]
    rank = sorted(ok, key=lambda m: S.rank_key(m, arc[mem[m]]["metrics"], arc[mem[m]]["F"]))
    top = mem[rank[0]] if rank else None
    past = [m for m in rank if arc[mem[m]]["grace"] >= GRACE_ROUNDS]
    bottom = past[-1] if len(past) >= 2 and top and arc[top]["F"] - arc[mem[past[-1]]]["F"] >= float(inp["margin"]) \
        else None
    planned: list[tuple[str, dict]] = []

    def nudge_from(parent_id, base_scales, action, tabu=None):
        pF = arc[parent_id]["F"] if parent_id in arc and arc[parent_id]["F"] is not None else 0.0
        p = propose(rng, base_scales, parent_id, pF, arc, model, trust, rules, iters, tabu, planned)
        if p["scales"] is None:
            return {"action": "restart_from_ref", "parent": "REF", "scales": {}, "why": "every nudge blocked",
                    "rejected": p["rejected"], "nudges": []}
        return {"action": action, "parent": parent_id, "scales": p["scales"], "nudges": p["nudges"],
                "rejected": p["rejected"]}

    actions = {}
    for m in mem:   # fixed member order: deterministic RNG use
        eid = mem[m]
        e = arc[eid]
        if rank and m == rank[0]:
            why = "rank 1 (fastest member that passes every bound)"
        elif e["F"] is None or e["hard"]:
            why = "hard failure: " + "; ".join(e["vetoes"])
        elif e["vetoes"]:
            why = "veto: " + "; ".join(e["vetoes"])
        elif e["grace"] < GRACE_ROUNDS:
            why = f"grace (round {e['grace']} on these scales)"
        elif e["parent"] in arc and arc[e["parent"]]["F"] is not None and e["F"] <= arc[e["parent"]]["F"] - float(inp["margin"]):
            why = f"backjump: F {e['F']:.2f} <= parent {e['parent']} F {arc[e['parent']]['F']:.2f} - {inp['margin']}"
        elif m == bottom:
            why = "bottom (F gap to the best >= margin)"
        else:
            why = "continue"
        if why.startswith(("hard failure", "veto", "bottom")):
            if top is None:   # nobody passes: back to REF, nudged from REF's scales (never the vetoed recipe again)
                a = nudge_from("REF", {}, "restart_from_ref", tabu=[e["scales_full"]])
            else:
                a = nudge_from(top, arc[top]["scales_full"], "exploit")
        elif why.startswith("backjump"):
            a = nudge_from(e["parent"], e["scales_full"], "backjump", tabu=[e["scales_full"]])
        else:
            blk = blocked_by(rules, arc, eid, e["scales_full"], iters) + \
                [f"already trained: {t}" for t in tried(arc, eid, e["scales_full"])]
            if blk:
                a = nudge_from(eid, e["scales_full"], "continue_nudged")
                why += f"; own scales blocked by {blk}"
            else:
                a = {"action": "continue", "parent": eid, "scales": dict(e.get("scales") or {}), "nudges": [],
                     "rejected": []}
        a["why"] = why
        actions[m] = a
        planned.append((a["parent"], a["scales"]))
    return {"round": r, "version": "speedmax", "rows": rows, "rank": [mem[m] for m in rank], "best": top,
            "best_F": arc[top]["F"] if top else None, "actions": actions,
            "rules_active": [x["id"] for x in rules], "trust": tr,
            "model": {k: model[k] for k in ("active", "n", "coef", "grad_F") if k in model},
            "model_points": [p["id"] for p in model["points"]]}
