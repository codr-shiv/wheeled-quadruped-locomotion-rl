"""Search v2 (fine_tune/PBT_PORT_PLAN.md Part L): the archive of every evaluated snapshot and the complete input
record of one decision. Everything is rebuilt from files in the hub (no hidden state), and every file that feeds a
decision is listed with its sha256 in rounds/rRR/decision_inputs.json.
"""
from __future__ import annotations

from pathlib import Path

import yaml

import common as K
import pbt_v2 as v2


def eid(r: int, m: str, prefix: str = "") -> str:
    return f"{prefix}r{r:02d}/{m}"


def parent_id(ins: dict) -> str:
    p = ins["parent"]
    return "REF" if p["kind"] == "REF" else eid(int(p["round"]), p["member"])


def ref_fresh(H: Path, r: int) -> Path:
    return H / "ref" / "fresh" / f"r{r:02d}.json"


def _entries(root: Path, prefix: str, parent_ok: bool, upto: int | None, files: dict, H: Path,
             pooled: bool = False, ref: dict | None = None) -> dict:
    out = {}
    rounds = root / "rounds" if (root / "rounds").exists() else root
    for rd in sorted(rounds.glob("r[0-9][0-9]")):
        r = int(rd.name[1:])
        if upto is not None and r > upto:
            continue
        for md in sorted(p for p in rd.iterdir() if p.is_dir()):
            ins = K.read_json(md / "instruction.json")
            if ins is None:
                continue
            mf = md / "metrics.json"
            met = K.read_metrics(mf) if mf.exists() else None
            if met is None and (md / "metrics_partial.json").exists():
                mf = md / "metrics_partial.json"
                met = K.read_json(mf)
            if met is not None:
                files[str(mf.relative_to(H))] = K.sha256(mf)
            ref_m = None
            ff, rf = md / "fresh.json", ref_fresh(H, r)
            if pooled and met is not None and not met.get("eval_failed") and not met.get("partial") \
                    and ff.exists() and rf.exists():   # pooled only when REF ran the same fresh seeds
                files[str(ff.relative_to(H))] = K.sha256(ff)
                files[str(rf.relative_to(H))] = K.sha256(rf)
                met = v2.pool(met, K.read_json(ff))
                ref_m = v2.pool(ref, K.read_json(rf))
            dn = K.read_json(md / "done.json") or {}
            out[eid(r, md.name, prefix)] = {
                "id": eid(r, md.name, prefix), "parent": parent_id(ins), "scales": ins["scales"],
                "iters": int(ins["iters_arg"]), "seed": ins["seed"],
                "parent_ok": bool(parent_ok and dn.get("health") == "ok" and dn.get("path")),
                "metrics": met, **({"ref_metrics": ref_m} if ref_m else {})}
    return out


def build(C: dict, H: Path, upto: int) -> tuple[dict, dict]:
    """Archive {id: entry} with REF, the hub's rounds 1..upto and the configured evidence dirs; plus {file: sha256}."""
    files = {}
    ref = K.read_metrics(H / "ref" / "metrics.json")
    files["ref/metrics.json"] = K.sha256(H / "ref" / "metrics.json")
    arc = {"REF": {"id": "REF", "parent": None, "scales": {}, "iters": 0, "seed": None, "parent_ok": True,
                   "metrics": ref}}
    pooled = bool(((C.get("v2") or {}).get("fresh") or {}).get("pooled", False))
    arc.update(_entries(H, "", True, upto, files, H, pooled, ref))
    for d in (C.get("v2") or {}).get("evidence", []):
        root = H / d
        if not root.exists():
            raise SystemExit(f"v2.evidence {d} does not exist in {H}")
        arc.update(_entries(root, f"{d}:", False, None, files, H))
    return arc, files


def load_rules(C: dict) -> tuple[list, str | None]:
    p = K.REPO / (C.get("v2") or {}).get("rules", "fine_tune/pbt_rules.yaml")
    if not p.exists():
        return [], None
    return (yaml.safe_load(open(p)) or {}).get("rules", []) or [], K.sha256(p)


def resolve_best(C: dict, r: int, best: str | None) -> str | None:
    """'auto'/None -> None; 'm2' -> this round's snapshot; 'r01/m2' -> that archive entry (user: pick from any round)."""
    if best in (None, "auto"):
        return None
    if best in C["members"]:
        return eid(r, best)
    return best


def inputs(C: dict, H: Path, r: int, best: str | None) -> dict:
    """The complete input of round r's decision (written to rounds/rRR/decision_inputs.json before deciding)."""
    arc, files = build(C, H, r)
    rules, rules_sha = load_rules(C)
    prev = K.read_json(K.rdir(H, r - 1) / "decision.json") if r > 1 else None
    trust_prev = prev["trust"]["after"] if prev and prev.get("version") == 2 else v2.TRUST0
    nudges = []
    for m in C["members"]:
        nudges += (K.read_json(K.mdir(H, r, m) / "instruction.json") or {}).get("nudges", []) or []
    return {"round": r, "members": {m: eid(r, m) for m in C["members"]}, "ref": arc["REF"]["metrics"],
            "archive": arc, "rules": rules, "rules_sha256": rules_sha, "best": resolve_best(C, r, best),
            "trust_prev": trust_prev, "prev_nudges": nudges, "seed": int(C["decision_seed"]),
            "margin": float(C["exploit_margin"]), "iters": int(C["iters_arg"]), "files": files,
            "code_hash": K.code_hash(C)}


def parent_entry(H: Path, pid: str) -> dict:
    """instruction.json parent block for an archive id (REF or a hub snapshot rRR/mM)."""
    if pid == "REF":
        return {"kind": "REF", "path": "ref/model_REF.pt", "sha256": K.read_json(H / "ref" / "ref_meta.json")["sha256"]}
    if ":" in pid:
        raise SystemExit(f"{pid} is evidence only, never a parent")
    r, m = int(pid.split("/")[0][1:]), pid.split("/")[1]
    u = K.passed_on(H, r, m)   # the scored checkpoint (user 2026-12-04)
    return {"kind": "member", "round": r, "member": m, "path": u["path"], "sha256": u["sha256"]}


# --------------------------------------------------------------------------- #
# speedmax (docs/speed6/SPEEDMAX_METHOD.md): entries carry the member's fresh-seed screen under metrics["fresh"] and
# REF's bounds on the same fresh seeds under ref_metrics; REF's GPU-probe bounds = max over its repeated probes.
# --------------------------------------------------------------------------- #
def ref_sm(H: Path, files: dict) -> dict:
    """REF's bounds record: ref/metrics.json with ww / selfcol = max over ref/gpu_runs/*.json (speedmax.ref_bounds)."""
    import speedmax as S

    base = K.read_json(H / "ref" / "metrics.json")
    files["ref/metrics.json"] = K.sha256(H / "ref" / "metrics.json")
    runs = []
    for p in sorted((H / "ref" / "gpu_runs").glob("run*.json")):
        files[str(p.relative_to(H))] = K.sha256(p)
        g = K.read_json(p)
        runs.append({**base, "ww": g["ww"], "selfcol": g["selfcol"]})
    if not runs:
        raise SystemExit("REF has no ref/gpu_runs/run*.json (run `coordinator.py ref`)")
    return S.ref_bounds(runs)


def build_sm(C: dict, H: Path, upto: int) -> tuple[dict, dict]:
    files = {}
    ref = ref_sm(H, files)
    arc = {"REF": {"id": "REF", "parent": None, "scales": {}, "iters": 0, "seed": None, "parent_ok": True,
                   "metrics": ref}}
    for rd in sorted((H / "rounds").glob("r[0-9][0-9]")):
        r = int(rd.name[1:])
        if r > upto:
            continue
        rf = ref_fresh(H, r)
        for md in sorted(p for p in rd.iterdir() if p.is_dir()):
            ins = K.read_json(md / "instruction.json")
            if ins is None:
                continue
            mf, ff = md / "metrics.json", md / "fresh.json"
            met = K.read_json(mf)
            ref_m = None
            if met is not None:
                files[str(mf.relative_to(H))] = K.sha256(mf)
                if not met.get("eval_failed"):
                    fr = K.read_json(ff)
                    if fr is not None:
                        files[str(ff.relative_to(H))] = K.sha256(ff)
                    rfr = K.read_json(rf)
                    if rfr is not None:
                        files[str(rf.relative_to(H))] = K.sha256(rf)
                    met = {**met, "fresh": fr}
                    ref_m = {**ref, "fresh": rfr}
            dn = K.read_json(md / "done.json") or {}
            out = {"id": eid(r, md.name), "parent": parent_id(ins), "scales": ins["scales"],
                   "iters": int(ins["iters_arg"]), "seed": ins["seed"],
                   "parent_ok": bool(dn.get("health") == "ok" and dn.get("path")), "metrics": met}
            if ref_m is not None:
                out["ref_metrics"] = ref_m
            arc[out["id"]] = out
    return arc, files


def inputs_sm(C: dict, H: Path, r: int) -> dict:
    import pbt_rm_new as rm_new
    import pbt_sm

    arc, files = build_sm(C, H, r)
    rules, rules_sha = load_rules(C)
    prev = K.read_json(K.rdir(H, r - 1) / "decision.json") if r > 1 else None
    t0 = rm_new.TRUST0 if K.mode(C) == "robustmaxnew" else pbt_sm.TRUST0
    nudges = []
    for m in C["members"]:
        nudges += (K.read_json(K.mdir(H, r, m) / "instruction.json") or {}).get("nudges", []) or []
    return {"round": r, "members": {m: eid(r, m) for m in C["members"]}, "ref": arc["REF"]["metrics"],
            "archive": arc, "rules": rules, "rules_sha256": rules_sha, "best": None,
            "trust_prev": prev["trust"]["after"] if prev else t0, "prev_nudges": nudges,
            "seed": int(C["decision_seed"]), "margin": float(C["exploit_margin"]), "iters": int(C["iters_arg"]),
            "limits": dict(C["limits"]), "files": files, "code_hash": K.code_hash(C)}
