"""Search v2 decision logic (fine_tune/PBT_PORT_PLAN.md Part L; user 2026-12-02): archive + backjumping, grace round,
learned rules (CDCL-style "nogoods", tabu on nudges, activity = smaller steps), direction model (PB2-lite ridge fit)
with earned trust. Pure: plain dicts in, JSON-serialisable dicts out; no torch / mjlab / numpy.

User decisions (2026-12-02): discarded runs count as evidence (they enter the archive as non-parent entries); hard
failures = actual events (V0 evaluation, V1 audit fall / self-contact, V6 health, V7 slopes, V8 wheel contacts);
round 2 restarts from the user's round-1 pick (m2); nudge direction by earned trust (start 0.6, kept in [0.5, 0.9]).

decide(inputs) is the whole decision: the coordinator writes `inputs` to rounds/rRR/decision_inputs.json first, so
`coordinator.py redecide R --check` can recompute decision.json from it byte for byte.
"""
from __future__ import annotations

import itertools
import math
import random

import pbt_core as pc

GROUPS = pc.GROUPS
HARD_VETOES = ("V0", "V1", "V6", "V7", "V8")       # user 2026-12-02 option A: actual events
GRACE_ROUNDS = 1                                   # rounds on the same scales before soft judgement applies; 1 = no
                                                   # grace (user 2026-12-02 "Turn grace off": judged after every round)
STEP = (0.8, 1.25)                                 # source explore factors
STEP_ACTIVE = (0.9, 1.1)                           # groups named by an active rule (activity >= 1)
TRUST0, TRUST_MIN, TRUST_MAX, TRUST_STEP = 0.6, 0.5, 0.9, 0.1
MODEL_MIN_POINTS = 8
RIDGE = 1.0


# --------------------------------------------------------------------------- #
# Archive helpers. An entry: {"id", "parent" (id or None for REF), "scales", "iters", "parent_ok" (may be a parent),
# "metrics" (or None), "F", "zf", "zs", "vetoes", "hard", "grace"}.
# --------------------------------------------------------------------------- #
def is_hard(vetoes: list[str]) -> bool:
    return any(v.startswith(HARD_VETOES) for v in vetoes)


def pool(m: dict, f: dict) -> dict:
    """Pooled ranking (user 2026-12-02 "Yes, apply now"): a member's search-seed metrics merged with its fresh-seed
    Terrain.py runs (falls and runs add, per-schedule speeds weighted by runs). Audit / probe / slope fields unchanged."""
    out = dict(m)
    ps = {}
    for s in set(m["per_scen"]) | set(f["per_scen"]):
        a, b = m["per_scen"].get(s), f["per_scen"].get(s)
        if a is None or b is None:
            ps[s] = dict(a or b)
            continue
        n = a["n"] + b["n"]
        ps[s] = {"n": n, "falls": a["falls"] + b["falls"], "v_mean": (a["v_mean"] * a["n"] + b["v_mean"] * b["n"]) / n}
    out.update({"falls": m["falls"] + f["falls"], "runs": m["runs"] + f["runs"], "per_scen": ps,
                "pooled": {"search": {"falls": m["falls"], "runs": m["runs"]},
                           "fresh": {"falls": f["falls"], "runs": f["runs"], "seed0": f.get("seed0")}}})
    for s, v in ps.items():
        out[f"v_{s}"] = v["v_mean"]
    return out


def score_entry(e: dict, ref: dict) -> dict:
    """Fill F / z / vetoes / hard from e["metrics"] (current formula; partial metrics give zf only). An entry with
    "ref_metrics" (pooled: REF on the same search + fresh seeds) is scored against that instead of `ref`."""
    ref = e.get("ref_metrics") or ref
    m = e.get("metrics")
    out = dict(e)
    out.update({"F": None, "zf": None, "zs": None, "vetoes": [], "hard": False})
    if e["id"] == "REF":
        out.update({"F": 0.0, "zf": 0.0, "zs": 0.0})
        return out
    if not m:
        return out
    if m.get("eval_failed"):
        out.update({"vetoes": pc.vetoes(m, ref), "hard": True})
        return out
    if m.get("partial"):   # evidence only (e.g. a stopped evaluation): falls on fewer runs
        u = pc.units(m["runs"])
        out["zf"] = (ref["falls"] * m["runs"] / ref["runs"] - m["falls"]) / u["falls"]
        return out
    f = pc.fitness(m, ref)
    v = pc.vetoes(m, ref)
    out.update({"F": f["F"], "zf": f["zf"], "zs": f["zs"], "vetoes": v, "hard": is_hard(v)})
    return out


def chain(arc: dict, eid: str) -> list[dict]:
    """Entries from the first segment after REF to eid (REF excluded)."""
    out = []
    while eid and eid != "REF":
        e = arc[eid]
        out.append(e)
        eid = e["parent"]
    return out[::-1]


def grace_count(arc: dict, eid: str) -> int:
    """Consecutive segments ending at eid trained with eid's scales (1 = first round on them)."""
    c = chain(arc, eid)
    n = 0
    for e in reversed(c):
        if e["scales_full"] != c[-1]["scales_full"]:
            break
        n += 1
    return n


def full(scales: dict) -> dict:
    return {g: round(float(scales.get(g, 1.0)), 3) for g in GROUPS}


# --------------------------------------------------------------------------- #
# Learned rules ("nogoods"): {"id", "when": [{"group", "op" ("<=" | ">="), "value"}], "min_iters", "approved",
# "expires_after_round", "effect", "confidence", "evidence"}.
# --------------------------------------------------------------------------- #
def active_rules(rules: list[dict], r: int) -> list[dict]:
    return [x for x in rules if x.get("approved") and (x.get("expires_after_round") is None
                                                       or r <= int(x["expires_after_round"]))]


def _holds(rule: dict, scales: dict) -> bool:
    s = full(scales)
    return all((s[c["group"]] <= c["value"] + 1e-9) if c["op"] == "<=" else (s[c["group"]] >= c["value"] - 1e-9)
               for c in rule["when"])


def sustained(rule: dict, arc: dict, parent: str, scales: dict, iters: int) -> int:
    """Iterations the rule's condition would have held, consecutively, if a segment with `scales` follows `parent`."""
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
    """Exact-repeat block (user 2026-12-02): archive entries (evidence included) already trained from `parent` with
    these scales. Their outcome is known, so the search never spends a slot re-training them."""
    s = full(scales)
    return sorted(e["id"] for e in arc.values() if e.get("parent") == parent and e.get("scales_full") == s)


def activity(rules: list[dict]) -> dict:
    a = {g: 0 for g in GROUPS}
    for x in rules:
        for c in x["when"]:
            a[c["group"]] += 1
    return a


# --------------------------------------------------------------------------- #
# Direction model: ridge regression of zf and zs on [1, log s_G1..G4, parent F].
# --------------------------------------------------------------------------- #
def features(scales: dict, parent_F: float) -> list[float]:
    s = full(scales)
    return [1.0] + [math.log(s[g]) for g in GROUPS] + [float(parent_F)]


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for i in range(n):
            if i != c:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def ridge(X: list[list[float]], y: list[float], lam: float = RIDGE) -> list[float]:
    k = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i > 0 else 0.0) for j in range(k)] for i in range(k)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(k)]
    return _solve(A, b)


def fit_model(arc: dict) -> dict:
    """Points = every non-REF entry with a scored parent; zf from all of them, zs from full evaluations only."""
    pts = []
    for e in sorted(arc.values(), key=lambda e: e["id"]):
        if e["id"] == "REF" or e["zf"] is None:
            continue
        p = arc.get(e["parent"] or "REF")
        if p is None or p["F"] is None:
            continue
        pts.append({"id": e["id"], "x": features(e["scales_full"], p["F"]), "zf": e["zf"], "zs": e["zs"]})
    model = {"points": pts, "n_zf": len(pts), "n_zs": sum(1 for p in pts if p["zs"] is not None)}
    if model["n_zf"] < MODEL_MIN_POINTS or model["n_zs"] < MODEL_MIN_POINTS:
        model["active"] = False
        return model
    bf = ridge([p["x"] for p in pts], [p["zf"] for p in pts])
    zs_pts = [p for p in pts if p["zs"] is not None]
    bs = ridge([p["x"] for p in zs_pts], [p["zs"] for p in zs_pts])
    model.update({"active": True, "coef_zf": bf, "coef_zs": bs,
                  "grad_F": {g: pc.W_FALLS * bf[1 + i] + pc.W_SPEED * bs[1 + i] for i, g in enumerate(GROUPS)}})
    return model


def predict_F(model: dict, scales: dict, parent_F: float) -> float:
    x = features(scales, parent_F)
    return (pc.W_FALLS * sum(a * b for a, b in zip(model["coef_zf"], x))
            + pc.W_SPEED * sum(a * b for a, b in zip(model["coef_zs"], x)))


def update_trust(trust: float, nudges: list[dict], model: dict) -> dict:
    """Earned trust (user 2026-12-02): with the model refitted on this round's results, how often did last round's
    model-chosen vs random-chosen nudge directions point the right way? Model better -> +0.1, random better -> -0.1."""
    rec = {"before": trust, "after": trust, "hit_model": None, "hit_random": None, "n_model": 0, "n_random": 0}
    if not model.get("active") or not nudges:
        return rec
    hits = {"model": [], "random": []}
    for n in nudges:   # directions forced by the rules fallback (src "rules") were neither choice: not counted
        if n["src"] not in hits:
            continue
        g = model["grad_F"][n["group"]]
        hits[n["src"]].append(1.0 if n["dir"] * g > 0 else 0.0)
    rec["n_model"], rec["n_random"] = len(hits["model"]), len(hits["random"])
    if not hits["model"] or not hits["random"]:
        return rec
    hm, hr = sum(hits["model"]) / len(hits["model"]), sum(hits["random"]) / len(hits["random"])
    rec["hit_model"], rec["hit_random"] = hm, hr
    step = TRUST_STEP if hm > hr else (-TRUST_STEP if hr > hm else 0.0)
    rec["after"] = round(min(TRUST_MAX, max(TRUST_MIN, trust + step)), 3)
    return rec


# --------------------------------------------------------------------------- #
# Nudge proposal (explore) with rules as tabu.
# --------------------------------------------------------------------------- #
def apply_dirs(base: dict, dirs: dict, act: dict) -> dict:
    s = full(base)
    out = {}
    for g in GROUPS:
        lo, hi = STEP_ACTIVE if act[g] else STEP
        f = hi if dirs[g] > 0 else lo
        out[g] = round(min(pc.SCALE_MAX, max(pc.SCALE_MIN, s[g] * f)), 3)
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


# --------------------------------------------------------------------------- #
# The decision.
# --------------------------------------------------------------------------- #
def decide(inp: dict) -> dict:
    """inp: round, members {m: archive id of this round's snapshot}, ref (metrics), archive {id: entry without
    scores}, rules (snapshot), best (archive id or None), trust_prev, prev_nudges, seed, margin, iters."""
    r = int(inp["round"])
    rng = random.Random(int(inp["seed"]) * 100003 + r)
    ref = inp["ref"]
    arc = {k: score_entry(e, ref) for k, e in inp["archive"].items()}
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
    best = inp.get("best")
    if best is not None and (best not in arc or not arc[best].get("parent_ok")):
        raise ValueError(f"best {best!r} is not an archive entry that may be a parent")
    if best is not None and arc[best]["F"] is None:
        raise ValueError(f"best {best!r} has no evaluation")
    rows = {m: {k: arc[i][k] for k in ("id", "F", "zf", "zs", "vetoes", "hard", "grace")} for m, i in mem.items()}
    for m in mem:
        rows[m]["zt"] = pc.fitness(arc[mem[m]]["metrics"], arc[mem[m]].get("ref_metrics") or ref)["zt"] \
            if arc[mem[m]]["F"] is not None else None
        if (arc[mem[m]].get("metrics") or {}).get("pooled"):   # only then: earlier decisions recompute byte for byte
            rows[m]["pooled"] = arc[mem[m]]["metrics"]["pooled"]
    ok = [m for m in mem if not arc[mem[m]]["vetoes"] and arc[mem[m]]["F"] is not None and mem[m] != best]
    rank = sorted(ok, key=lambda m: (-arc[mem[m]]["F"], arc[mem[m]]["metrics"]["falls"], arc[mem[m]]["metrics"]["cot"], m))
    top = best or (mem[rank[0]] if rank else None)
    if best is not None:
        rows_best = [m for m in mem if mem[m] == best]
        if rows_best:
            rows[rows_best[0]]["veto_waived_by_user"] = bool(arc[best]["vetoes"])
    rank_ids = ([best] if best else []) + [mem[m] for m in rank]
    actions = {}
    past = [m for m in rank if arc[mem[m]]["grace"] >= GRACE_ROUNDS]
    bottom = past[-1] if len(past) >= 2 and top and arc[top]["F"] - arc[mem[past[-1]]]["F"] >= float(inp["margin"]) \
        else None

    def nudge_from(m, parent_id, base_scales, action, tabu=None):
        pF = arc[parent_id]["F"] if parent_id in arc and arc[parent_id]["F"] is not None else 0.0
        p = propose(rng, base_scales, parent_id, pF, arc, model, trust, rules, iters, tabu, planned)
        if p["scales"] is None:   # every direction blocked: restart from REF with the initial (all-1) scales
            return {"action": "restart_from_ref", "parent": "REF", "scales": {}, "why": "every nudge blocked by rules",
                    "rejected": p["rejected"], "nudges": []}
        return {"action": action, "parent": parent_id, "scales": p["scales"], "nudges": p["nudges"],
                "rejected": p["rejected"]}

    planned: list[tuple[str, dict]] = []   # (parent, scales) already given to an earlier member this round
    for m in mem:   # fixed member order: deterministic RNG use
        eid = mem[m]
        e = arc[eid]
        if eid == best or (best is None and rank and m == rank[0]):
            why = "best (user's pick)" if eid == best else "rank 1"
        elif e["F"] is None or e["hard"]:
            why = "hard failure: " + "; ".join(e["vetoes"])
        elif e["grace"] < GRACE_ROUNDS:
            why = f"grace (round {e['grace']} on these scales)"
        elif e["vetoes"]:
            why = "soft veto: " + "; ".join(e["vetoes"])
        elif e["parent"] in arc and arc[e["parent"]]["F"] is not None and e["F"] <= arc[e["parent"]]["F"] - float(inp["margin"]):
            why = f"backjump: F {e['F']:.2f} <= parent {e['parent']} F {arc[e['parent']]['F']:.2f} - {inp['margin']}"
        elif m == bottom:
            why = "bottom (F gap to the best >= margin)"
        else:
            why = "continue"
        if why.startswith(("hard failure", "soft veto", "bottom")):
            if top is None:
                a = {"action": "restart_from_ref", "parent": "REF", "scales": dict(e["scales_full"]), "nudges": [],
                     "rejected": []}
            else:
                a = nudge_from(m, top, arc[top]["scales_full"], "exploit")
        elif why.startswith("backjump"):
            a = nudge_from(m, e["parent"], e["scales_full"], "backjump", tabu=[e["scales_full"]])
        else:   # continue on its own scales, unless an active rule forbids sustaining them
            blk = blocked_by(rules, arc, eid, e["scales_full"], iters) + \
                [f"already trained: {t}" for t in tried(arc, eid, e["scales_full"])]
            if blk:
                a = nudge_from(m, eid, e["scales_full"], "continue_nudged")
                why += f"; own scales blocked by {blk}"
            else:
                a = {"action": "continue", "parent": eid, "scales": dict(e.get("scales") or {}), "nudges": [],
                     "rejected": []}
        a["why"] = why
        actions[m] = a
        planned.append((a["parent"], a["scales"]))
    return {"round": r, "version": 2, "rows": rows, "rank": rank_ids, "best": top, "best_by_user": best,
            "best_F": arc[top]["F"] if top else None,
            "actions": actions, "rules_active": [x["id"] for x in rules], "trust": tr, "model": {
                k: model[k] for k in ("active", "n_zf", "n_zs", "coef_zf", "coef_zs", "grad_F") if k in model},
            "model_points": [p["id"] for p in model["points"]]}
