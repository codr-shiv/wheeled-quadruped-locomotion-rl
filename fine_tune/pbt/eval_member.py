"""Evaluate one PBT member (or REF, or a final candidate) -> metrics.json (fine_tune/PBT_PORT_PLAN.md D.3, G.5).

usage: eval_member.py (--ckpt <model.pt> | --policy <final.pt>) --out <dir> --cap <REF cap>
                      [--seeds 48 --seed0 500 [700 ...]] [--speed-cmds 5.0 5.5 6.0 6.5] [--health ok]
                      [--ww <ww.json>] [--metrics <metrics.json>] [--config fine_tune/pbt.yaml]

Same tools and settings as every pipeline gate (train/run_pipeline.py), on CPU:
  1. export at the cap with the config's export flags (zero-command wheel lock), forward-clamp line checked
  2. deploy audit, xterra2026 law (user Q10), 1 worker, serialised by the hub audit lock
  3. speed probe at --speed-cmds x 0 / 10 kg; top0 / top10 = best speed over the commands (user Q9)
  4. Terrain.py screen (gates.screen = broad, user Q6; gates.workers = 8, user Q17), cruise55 / stopgo / steer4,
     --seeds per --seed0
  5. slope battery 15 / 20 / 25 deg (run_pipeline.slope_gate, user Q7), under the audit lock
  6. same-side wheel contacts from --ww (ww_probe ran on the GPU right after training)
No 40 ms latency runs (user Q8).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import pbt_core as pc  # noqa: E402
import run_pipeline as rp  # noqa: E402

LAW = "xterra2026"
COT_SCEN = ("fwd_4mps", "fwd_5mps", "top_speed_0kg")
YAW_STAND = ("yaw_+1_mu0.4", "yaw_+1_mu1", "yaw_+1_mu1.6", "yaw_-1_mu1.6")


def audit_fields(a: dict) -> dict:
    """The audit fields run_pipeline.gate() reads, plus the source's checks map, yaw and CoT."""
    checks = {f"{c['scenario']}|{c['rule']}": bool(c["pass"]) for c in a["checks"]}
    turn = [c["value"] for c in a["checks"] if c["rule"] == "tracks wz" and c["scenario"].startswith("turn")]
    yaw = {c["scenario"]: c["value"] for c in a["checks"] if c["rule"] == "tracks wz" and c["scenario"] in YAW_STAND}
    cot = [a["results"][s].get("cot_mech") for s in COT_SCEN if s in a["results"]]
    cot = [x for x in cot if x is not None]
    return {"audit_pass": sum(c["pass"] for c in a["checks"]), "audit_total": len(a["checks"]), "checks": checks,
            "check_values": pc.check_values(a),
            "audit_self_contact": sum(1 for r in a["results"].values() if r.get("self_contact_ticks")),
            "audit_falls": sum(1 for r in a["results"].values() if r.get("fell")),
            "turn_yaw_err": float(turn[0]) if turn else None, "yaw_stand": yaw,
            "cot": statistics.mean(cot) if cot else None, "audit_errors": sorted((a.get("errors") or {}).keys())}


def probe_fields(rows: list[dict]) -> dict:
    out = {}
    for kg, key in ((0.0, "top0"), (10.0, "top10")):
        v = [float(r["vx_mean"]) for r in rows if float(r.get("kg", -1)) == kg]
        out[key] = max(v) if v else None
    out["probe"] = {f"{float(r['v_cmd']):g}@{float(r['kg']):g}kg": float(r["vx_mean"]) for r in rows}
    return out


def evaluate(C: dict, H: Path, out: Path, cap: float, ckpt: Path | None = None, policy: Path | None = None,
             seeds: int = 48, seed0s: tuple[int, ...] = (500,), speed_cmds=(5.0, 5.5, 6.0, 6.5),
             health: str | None = None, ww: Path | None = None, metrics: Path | None = None) -> dict:
    import subprocess

    P = rp.load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    env1 = {**__import__("os").environ, "OMP_NUM_THREADS": "1"}
    if ckpt is not None:
        pol = rp.export(ckpt, out / "export", vx_max=cap, P=P)
        txt = (out / "export.export.log").read_text(errors="replace")
        if f"[export] forward clamp {float(cap)} m/s" not in txt:
            raise SystemExit(f"export of {ckpt}: forward clamp {cap} not confirmed in {out / 'export.export.log'}")
    else:
        pol = Path(policy).resolve()
    with K.lock(H, "audit"):
        rc = subprocess.call([K.PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers",
                              str(C["eval"]["audit_workers"]), "--actuator-model", LAW, "--out", str(out / "audit")],
                             cwd=K.REPO, stdout=open(out / "audit.log", "w"), stderr=subprocess.STDOUT, env=env1)
    a = K.read_json(out / "audit" / "audit.json")
    if a is None:
        raise SystemExit(f"audit produced no audit.json (rc {rc}, see {out / 'audit.log'})")
    rc = subprocess.call([K.PY, str(rp.EVAL / "speed_probe.py"), str(pol), "--cmds", *[f"{c:g}" for c in speed_cmds],
                          "--payloads", "0", "10", "--workers", "4", "--actuator-model", LAW,
                          "--out", str(out / "speedprobe.json")],
                         cwd=K.REPO, stdout=open(out / "probe.log", "w"), stderr=subprocess.STDOUT, env=env1)
    probe = K.read_json(out / "speedprobe.json")
    if not probe:
        raise SystemExit(f"speed probe produced nothing (rc {rc}, see {out / 'probe.log'})")
    rows = []
    for s0 in seed0s:
        r = rp.terrain([pol], out / f"terrain_{s0}.json", seeds, s0, P, law=LAW, stage="final")
        if not r:
            raise SystemExit(f"Terrain.py screen seed0 {s0} produced 0 runs (see {out / f'terrain_{s0}.log'})")
        rows += r
    t = rp.summarize_terrain(rows)
    with K.lock(H, "audit"):
        sl = rp.slope_gate(P, pol, out)
    m = {"policy": str(pol), "ckpt": str(ckpt) if ckpt else None, "cap": cap, "seeds": seeds, "seed0": list(seed0s),
         "screen": rp.screen_of(P, "final"), "law": LAW, "falls": t["falls"], "runs": t["runs"],
         "falls_ci": t["falls_ci"], **{f"v_{s}": v["v_mean"] for s, v in t["per_scen"].items()},
         "per_scen": t["per_scen"], **audit_fields(a), **probe_fields(probe),
         "slope_falls": sl["slope_falls"], "slope_runs": sl["slope_runs"], "slope_selfc": sl["slope_selfc"],
         "slope": sl, "health": health}
    wwd = K.read_json(ww) if ww else None
    m["ww_events"] = len(wwd["events"]) if wwd else None
    missing = [k for k in ("turn_yaw_err", "cot", "top0", "top10", "ww_events") if m.get(k) is None]
    if missing:
        raise SystemExit(f"metrics incomplete: {missing}")
    K.write_json(metrics or out / "metrics.json", m)
    return m


def fresh(C: dict, policy: Path, out: Path, seed0: int, seeds: int, dest: Path) -> dict:
    """Search v2 L.4: Terrain.py only (same settings as evaluate) on never-used seeds -> dest (fresh.json)."""
    P = rp.load_cfg()
    rows = rp.terrain([Path(policy).resolve()], out / f"fresh_{seed0}.json", seeds, seed0, P, law=LAW, stage="final")
    if not rows:
        raise SystemExit(f"fresh-seed screen seed0 {seed0} produced 0 runs (see {out / f'fresh_{seed0}.log'})")
    t = rp.summarize_terrain(rows)
    m = {"policy": str(policy), "seed0": seed0, "seeds": seeds, "law": LAW, "screen": rp.screen_of(P, "final"),
         "falls": t["falls"], "runs": t["runs"], "falls_ci": t["falls_ci"], "per_scen": t["per_scen"],
         "terrain_sha256": K.sha256(out / f"fresh_{seed0}.json")}
    K.write_json(dest, m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", type=Path)
    g.add_argument("--policy", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--seed0", type=int, nargs="+", default=None)
    ap.add_argument("--speed-cmds", type=float, nargs="+", default=None)
    ap.add_argument("--health", default=None)
    ap.add_argument("--ww", type=Path, default=None)
    ap.add_argument("--metrics", type=Path, default=None, help="where metrics.json goes (default <out>/metrics.json)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--fresh", action="store_true", help="v2 fresh-seed check only (needs --policy, --seed0, --metrics)")
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    if a.fresh:
        fresh(C, a.policy, a.out.resolve(), int(a.seed0[0]), a.seeds or int(C["eval"]["seeds"]), a.metrics.resolve())
        return 0
    evaluate(C, K.hub(C), a.out.resolve(), a.cap, ckpt=a.ckpt.resolve() if a.ckpt else None, policy=a.policy,
             seeds=a.seeds or int(C["eval"]["seeds"]), seed0s=tuple(a.seed0 or [int(C["eval"]["seed0"])]),
             speed_cmds=tuple(a.speed_cmds or C["eval"]["speed_cmds"]), health=a.health,
             ww=a.ww.resolve() if a.ww else None, metrics=a.metrics.resolve() if a.metrics else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
