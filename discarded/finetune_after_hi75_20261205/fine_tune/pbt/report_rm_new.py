"""Human report of one robustmaxnew round: robustness margin R, speed tie-break F_speed, and all aligned gates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive as A  # noqa: E402
import common as K  # noqa: E402
import robustmaxnew as rm  # noqa: E402
import speedmax as S  # noqa: E402


def _f(x, n=2):
    if x is None:
        return "-"
    return f"{x:.{n}f}" if isinstance(x, float) else str(x)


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

    head = ["policy", "R (fall/mgn)", "F_spd", "P_pen", "W34 10/0kg", "W33 10/0kg", "falls 288/fr",
            "unrecov", "audit", "gap m", "ww (fall)", "selfcol", "torque N*m"]
    L = [f"# robustmaxnew round {r} ({K.now()})", "",
         f"REF = {meta.get('label')} ({meta.get('source')}, cap {meta.get('cap')}). W=34.0 eval + W=33/35 speed checks.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def row_of(name: str, mt: dict | None, rw: dict | None = None) -> str:
        if not mt or mt.get("eval_failed"):
            return "| " + " | ".join([name, "-", "-", "-", (mt or {}).get("eval_failed", "no metrics")] + ["-"] * 8) + " |"
        sc, fr = mt["screen"], mt.get("fresh") or {}
        r_str = "-" if not rw or rw.get("R") is None else f"{rw['R']:+.2f} ({rw['R_fall']:+.1f}/{rw['R_margin']:+.1f})"
        fs = "-" if not rw or rw.get("F_speed") is None else f"{rw['F_speed']:+.2f}"
        pp = "-" if not rw or rw.get("P_pen") is None else f"{rw['P_pen']:.2f}"
        v34 = f"{rm.mean_payload_speed(mt['probe'], 10.0):.2f}/{rm.mean_payload_speed(mt['probe'], 0.0):.2f}"
        v33 = (f"{rm.mean_payload_speed(mt['probe33'], 10.0):.2f}/{rm.mean_payload_speed(mt['probe33'], 0.0):.2f}"
               if mt.get("probe33") else "-")
        vals = [name, r_str, fs, pp, v34, v33,
                f"{sc['falls']}/{fr.get('falls', '-')}", str(sc["unrecovered"]),
                f"{mt['audit']['audit_pass']}/{mt['audit']['audit_total']}", _f(mt["audit"]["gap_min"], 4),
                f"{mt['ww']['ww_events']} ({mt['ww']['ww_fall_after']})", str(sum(mt["selfcol"].values())),
                _f(mt["torque"]["nm"])]
        return "| " + " | ".join(vals) + " |"

    L.append(row_of("REF", ref, {"R": 0.0, "R_fall": 0.0, "R_margin": 0.0, "F_speed": 0.0, "P_pen": 0.0}))
    for m in C["members"]:
        e = arc.get(f"r{r:02d}/{m}")
        L.append(row_of(m, (e or {}).get("metrics"), (dec.get("rows") or {}).get(m)))
    if dec:
        L += ["", f"Decision: best {dec.get('best')} (R {_f(dec.get('best_R'))}, F_speed {_f(dec.get('best_speed'))}); rank {dec.get('rank')}", ""]
        for m, row in dec["rows"].items():
            L.append(f"- {m}: {'PASSES every gate' if not row['vetoes'] else 'vetoed: ' + '; '.join(row['vetoes'])}"
                     f" -> {dec['actions'][m]['action']} <- {dec['actions'][m]['parent']} "
                     f"{dec['actions'][m]['scales']}")
    (H / "reports").mkdir(parents=True, exist_ok=True)
    (H / "reports" / f"round_{r:02d}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
