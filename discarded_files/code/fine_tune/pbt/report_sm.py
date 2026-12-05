"""Human report of one speedmax round: every member vs REF, every bound (read-only; not part of the search).

usage: report_sm.py --config fine_tune/speedmax.yaml [--round R]   -> <hub>/reports/round_RR.md (also printed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive as A  # noqa: E402
import common as K  # noqa: E402
import speedmax as S  # noqa: E402


def f(x, n=2):
    if x is None:
        return "-"
    return f"{x:.{n}f}" if isinstance(x, float) else str(x)


def rows_of(name: str, m: dict | None) -> list[str]:
    if not m or m.get("eval_failed"):
        return [name, "-", (m or {}).get("eval_failed", "no metrics")] + ["-"] * 13
    sc, fr = m["screen"], m.get("fresh") or {}
    return [name, f(m["speed"], 3), f"{sc['falls']}/{sc['runs']}", f"{fr.get('falls', '-')}/{fr.get('runs', '-')}",
            "/".join(str(sc["falls_scen"].get(s, 0)) for s in S.SCEN),
            "/".join(str(sc["falls_corner"].get(c, 0)) for c in S.CORNERS),
            f(sc["falls_gate144"]), f(sc["falls_sub72"]), f"{sc['fast_trip_falls']}/{sc['fast_trips']}",
            f(sc["trips_per_min"]), f(sc["unrecovered"]),
            f"{m['audit']['audit_pass']}/{m['audit']['audit_total']}", f(m["audit"]["gap_min"], 4),
            f"{m['ww']['ww_events']} ({m['ww']['ww_fall_after']})", f(sum(m["selfcol"].values())),
            f(m["torque"]["nm"])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--round", type=int, default=None)
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    H = K.hub(C)
    st = K.read_json(H / "state.json")
    r = a.round or int(st["round"])
    arc, _ = A.build_sm(C, H, r)
    dec = K.read_json(K.rdir(H, r) / "decision.json") or {}
    meta = K.read_json(H / "ref" / "ref_meta.json")
    ref = {**arc["REF"]["metrics"], "fresh": K.read_json(A.ref_fresh(H, r))}
    head = ["policy", "speed obj m/s", "falls 288", "falls fresh", "cruise/steer/stopgo", "FL/FR/RL/RR", "gate144",
            "sub72", "fast-trip falls", "trips/min", "unrecov.", "audit", "min gap m", "ww (fall)", "selfcol", "torque"]
    L = [f"# speedmax round {r} ({K.now()})", "",
         f"REF = {meta.get('label')} ({meta.get('source')}, cap {meta.get('cap')}). Screen = seeds 200-295 (288 runs, the "
         f"user's sx table); fresh = seeds {int(C['fresh']['seed0_base']) + 100 * (r - 1)}+{C['fresh']['seeds']}. "
         f"Limits: falls <= {C['limits']['fall_cap']}/288, every other measure <= REF (fall breakdowns REF + "
         f"{max(0, int(C['limits']['fall_cap']) - ref['screen']['falls'])}), torque <= {C['limits']['torque_max']} "
         f"N*m. Speed objective = mean flat speed at cmd 6.5 / 7.0 x 0 / 10 kg.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    L.append("| " + " | ".join(rows_of("REF", ref)) + " |")
    for m in C["members"]:
        e = arc.get(f"r{r:02d}/{m}")
        L.append("| " + " | ".join(rows_of(m, (e or {}).get("metrics"))) + " |")
    if dec:
        L += ["", f"Decision: best {dec.get('best')} (F {f(dec.get('best_F'))}); rank {dec.get('rank')}", ""]
        for m, row in dec["rows"].items():
            L.append(f"- {m}: {'PASSES every bound' if not row['vetoes'] else 'vetoed: ' + '; '.join(row['vetoes'])}"
                     f" -> {dec['actions'][m]['action']} <- {dec['actions'][m]['parent']} "
                     f"{dec['actions'][m]['scales']}")
    (H / "reports").mkdir(parents=True, exist_ok=True)
    (H / "reports" / f"round_{r:02d}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
