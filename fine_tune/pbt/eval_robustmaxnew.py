"""Evaluate one robustmaxnew member (or REF) on CPU -> metrics.json (docs/speed6/robustmaxnew.md).

Two-stage evaluation on 34.0 rad/s (plus 33.0 / 35.0 rad/s speed checks):
  * Stage A (when --ckpts-json provides {tag: {ckpt, gpu}} for m300 / m500), at W=34.0 (user 2026-12-04): 144
    Terrain.py runs (seeds 200+24 and 3000+24), deploy_audit's 250 N push battery and speed_probe; the checkpoint
    with the fewest push-test falls, then Terrain.py falls, then slow push recoveries, then speed gets the full battery.
  * Stage B: rp.gate (48 seeds + deploy_audit + --slopes), 288-run Terrain.py screen, W=34/33/35 speed_probe, and
    torque_rms_probe (5.5 / 6.5 x 0 / 10 kg) under XT_EVAL_WHEEL_WMAX=34.0.
  * --fresh: 288-run Terrain.py on novel seeds under XT_EVAL_WHEEL_WMAX=34.0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _read_nonempty(p: Path):
    if not p.exists() or p.stat().st_size == 0:
        return None
    with open(p) as f:
        return json.load(f)


def _probe_dict(rows: list[dict]) -> tuple[dict[str, float], int]:
    out, falls = {}, 0
    for r in rows:
        if "error" in r or "vx_mean" not in r:
            falls += 1
            out[f"{float(r['v_cmd']):g}@{float(r['kg']):g}kg"] = 0.0
        else:
            out[f"{float(r['v_cmd']):g}@{float(r['kg']):g}kg"] = float(r["vx_mean"])
    return out, falls


def _run_stage_a(ckpts: dict, out: Path, wmax: str, mode: str, cap: float, workers: int, P: dict, K, rp, S) -> tuple[str, Path, Path]:
    X7 = (("7.0",) if float(cap) >= 7.0 else ()) + (("7.5",) if float(cap) >= 7.5 else ())   # probe up to the cap
    sa = out / "stage_a"
    sa.mkdir(parents=True, exist_ok=True)
    env34 = {**os.environ, "OMP_NUM_THREADS": "1", "XT_EVAL_WHEEL_WMAX": wmax, "XT_EVAL_WHEEL_MODE": mode}
    scored = []
    for tag, info in sorted(ckpts.items()):
        ck = Path(info["ckpt"]).resolve()
        d = sa / tag
        d.mkdir(parents=True, exist_ok=True)
        pol = rp.export(ck, d / "export", vx_max=cap, P=P)
        unc = d / "export" / "final_unclamped.pt"
        pol_unc = unc if unc.exists() else pol
        sp_p, tr_p = d / "speed72.json", d / "terrain72.json"
        if _read_nonempty(sp_p) is None:
            subprocess.run(
                [K.PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "5.5", "6.0", "6.5", *X7,
                 "--payloads", "0", "10", "--workers", "4", "--actuator-model", "xterra2026", "--out", str(sp_p)],
                cwd=K.REPO, env=env34, stdout=open(d / "speed72.log", "w"), stderr=subprocess.STDOUT, check=False,
            )
        rows = _read_nonempty(tr_p)
        if not rows or len(rows) != 72:
            rows = rp.terrain([pol], tr_p, 24, int(P["gates"]["select_seed0"]), P, stage="S4V")
        # user 2026-12-04: a second, never-used seed set (72 more runs -> 144) and the 250 N push battery
        tr_b = d / "terrain72b.json"
        rows_b = _read_nonempty(tr_b)
        if not rows_b or len(rows_b) != 72:
            rows_b = rp.terrain([pol], tr_b, 24, STAGE_A_SEED0_B, P, stage="S4V")
        push = _push_fails(pol, d / "push", env34, K)
        sp_rows = _read_nonempty(sp_p) or []
        pr, _ = _probe_dict(sp_rows)
        falls = (sum(1 for r in rows if r["fell"]) if rows else 999) + (sum(1 for r in rows_b if r["fell"]) if rows_b else 999)
        hc = ("6", "6.5") + tuple(f"{float(x):g}" for x in X7)   # same weights as robustmaxnew.F_speed
        v_score = sum(0.70 / len(hc) * pr.get(f"{c}@10kg", 0.0) + 0.30 / len(hc) * pr.get(f"{c}@0kg", 0.0) for c in hc)
        scored.append((push, falls, -v_score, tag, ck, Path(info["gpu"])))
    best = choose_stage_a([(t, pf, f, -nv) for pf, f, nv, t, _, _ in scored])
    _, _, _, best_tag, best_ck, best_gpu = next(x for x in scored if x[3] == best)
    K.write_json(sa / "selection.json", {
        "chosen": best_tag, "rule": "fewest falls in the 250 N push tests, then fewest Terrain.py falls on 144 runs "
                                     f"(seeds {int(P['gates']['select_seed0'])}+24 and {STAGE_A_SEED0_B}+24), then fewest "
                                     "slow push recoveries, then speed",
        "candidates": {t: {"push_failed": pf, "falls144": f, "v_score": -vs}
                       for pf, f, vs, t, _, _ in scored},
    })
    return best_tag, best_ck, best_gpu


STAGE_A_SEED0_B = 3000   # second pre-check seed set: never used by the gates (200+), the search's fresh screens
                         # (800 + 100 r), its final (600 / 700 / 1700) or step 18 (2000)
PUSH_SCENARIOS = ("stand_push_corner10kg", "push_moving_1mps", "push_moving_3mps", "push_moving_5mps")
PUSH_RULES = ("no fall", "recovers from 250 N push")


def _push_fails(pol: Path, out: Path, env: dict, K) -> list[str]:
    """deploy_audit's 250 N push scenarios (10 kg corner payload) on one export -> the failed critical checks
    ("<scenario>|<rule>" for no-fall and push recovery); a missing result counts as failed."""
    f = out / "audit.json"
    if _read_nonempty(f) is None:
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run([K.PY, "scripts/deploy_audit.py", "--policy", str(pol), "--only", *PUSH_SCENARIOS,
                        "--workers", "4", "--actuator-model", "xterra2026", "--out", str(out)],
                       cwd=K.REPO, env=env, stdout=open(out / "audit.log", "w"), stderr=subprocess.STDOUT, check=False)
    a = _read_nonempty(f)
    if not a:
        return [f"{s}|no result" for s in PUSH_SCENARIOS]
    seen = {c["scenario"] for c in a["checks"]}
    bad = [f"{c['scenario']}|{c['rule']}" for c in a["checks"]
           if c["scenario"] in PUSH_SCENARIOS and c["rule"].startswith(PUSH_RULES) and not c["pass"]]
    return bad + [f"{s}|no result" for s in PUSH_SCENARIOS if s not in seen]


def choose_stage_a(cands: list[tuple[str, list[str], int, float]]) -> str:
    """[(tag, failed push checks, falls on 144 runs, speed score)] -> tag (user 2026-12-04): fewest falls in the push
    tests, then fewest Terrain.py falls, then fewest slow push recoveries (no fall), then the higher speed score
    (ties: model_300 before the last). A failed check is "<scenario>|<rule>"; a missing result counts as a fall."""
    def key(c):
        tag, pf, falls, v = c
        push_falls = sum(1 for x in pf if x.split("|", 1)[1].startswith(("no fall", "no result")))
        return (push_falls, falls, len(pf) - push_falls, -v, 0 if tag == "m300" else 1)
    return min(cands, key=key)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--ckpts-json", type=Path, default=None)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--health", default=None)
    ap.add_argument("--gpu", type=Path, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--fresh-seed0", type=int, default=None)
    ap.add_argument("--fresh-seeds", type=int, default=96)
    ap.add_argument("--fresh-metrics", type=Path, default=None)
    ap.add_argument("--iter", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--wmax", default="34.0")
    ap.add_argument("--wmode", default="damping")
    ap.add_argument("--cap", type=float, default=6.5)
    a = ap.parse_args()
    X7 = (("7.0",) if float(a.cap) >= 7.0 else ()) + (("7.5",) if float(a.cap) >= 7.5 else ())   # probe / torque up to the cap (user 2026-12-05: hi75 trained to 7.5)

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["XT_PIPE_DIR"] = str(out)
    os.environ["XT_EVAL_WHEEL_WMAX"] = str(a.wmax)
    os.environ["XT_EVAL_WHEEL_MODE"] = str(a.wmode)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common as K  # noqa: E402
    import run_pipeline as rp  # noqa: E402
    import speedmax as S  # noqa: E402
    import pbt_core as pc  # noqa: E402

    P = rp.load_cfg()
    if a.workers:
        P["gates"]["workers"] = int(a.workers)
    s0 = int(P["gates"]["select_seed0"])
    if a.fresh:
        pol = a.policy.resolve()
        f = out / f"fresh_{a.seed0}.json"
        rows = rp.terrain([pol], f, a.seeds, a.seed0, P, stage="S4V")
        if not rows:
            raise SystemExit(f"fresh screen seed0 {a.seed0}: 0 runs (see {f.with_suffix('.log')})")
        K.write_json(a.metrics, {**S.stats(rows, a.seed0), "policy": str(pol), "seeds": a.seeds,
                                 "terrain_sha256": K.sha256(f)})
        return 0

    ck, gpu_path, selected_tag = a.ckpt, a.gpu, "single"
    if a.ckpts_json and a.ckpts_json.exists():
        ckpts = K.read_json(a.ckpts_json)
        if len(ckpts) >= 2:
            selected_tag, ck, gpu_path = _run_stage_a(
                ckpts, out, str(a.wmax), str(a.wmode), float(a.cap), int(P["gates"]["workers"]), P, K, rp, S,
            )
    ck = ck.resolve()
    tail = ck.stem.split("_")[-1]
    n = int(tail) if tail.isdigit() else a.iter
    if n is None:
        raise SystemExit(f"{ck.name}: no iteration in the name, pass --iter")

    g = rp.gate(P, "S4V", ck, n, int(P["gates"]["stage_seeds"]))
    G = out / "S4V" / "gates" / str(n)
    pol = G / "export" / "final.pt"
    unc = G / "export" / "final_unclamped.pt"
    pol_unc = unc if unc.exists() else pol
    rows = rp.terrain([pol], out / "terrain288.json", 96, s0, P, stage="S4V")
    if len(rows) != 288:
        raise SystemExit(f"288-run screen produced {len(rows)} runs (see {out / 'terrain288.log'})")

    base_env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_EVAL_WHEEL_MODE": str(a.wmode)}
    jobs = (
        ([K.PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "3.0", "5.5", "6.0", "6.5", *X7,
          "--payloads", "0", "10", "--workers", "4", "--actuator-model", "xterra2026",
          "--out", str(out / "speedprobe_hi.json")], out / "speedprobe_hi.log", str(a.wmax)),
        ([K.PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "6.0", "6.5", *X7,
          "--payloads", "0", "10", "--workers", "4", "--actuator-model", "xterra2026",
          "--out", str(out / "speedprobe_33.json")], out / "speedprobe_33.log", "33.0"),
        ([K.PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "6.0", "6.5", *X7,
          "--payloads", "0", "10", "--workers", "4", "--actuator-model", "xterra2026",
          "--out", str(out / "speedprobe_35.json")], out / "speedprobe_35.log", "35.0"),
        ([K.PY, "train/eval/torque_rms_probe.py", f"m={pol_unc}", "--cmds", "5.5", "6.5", *X7,
          "--payloads", "0", "10", "--workers", "4", "--out", str(out / "torque_rms.json")],
         out / "torque_rms.log", str(a.wmax)),
    )
    for cmd, log, wm in jobs:
        with open(log, "w") as f:
            subprocess.run(cmd, cwd=K.REPO, stdout=f, stderr=subprocess.STDOUT,
                           env={**base_env, "XT_EVAL_WHEEL_WMAX": wm}, check=False)

    probe34 = _read_nonempty(out / "speedprobe_hi.json")
    probe33 = _read_nonempty(out / "speedprobe_33.json")
    probe35 = _read_nonempty(out / "speedprobe_35.json")
    torque = _read_nonempty(out / "torque_rms.json")
    audit = _read_nonempty(G / "audit" / "audit.json")
    gpu = _read_nonempty(gpu_path) if gpu_path else None
    missing = [k for k, v in (("speed probe 34", probe34), ("speed probe 33", probe33),
                              ("torque probe", torque), ("audit", audit), ("gpu probes", gpu)) if not v]
    if missing:
        raise SystemExit(f"metrics incomplete: {missing}")

    pr34, _ = _probe_dict(probe34)
    pr33, pr33_falls = _probe_dict(probe33)
    pr35, _ = _probe_dict(probe35 or [])
    m = {
        "ckpt": str(ck), "selected_tag": selected_tag, "policy": str(pol), "policy_unclamped": str(pol_unc),
        "health": a.health, "wmax": float(a.wmax), "screen": S.stats(rows, s0),
        "probe": pr34, "probe33": pr33, "probe33_falls": pr33_falls, "probe35": pr35,
        "torque": S.torque_max(torque), "audit": S.audit_fields(audit),
        "check_values": pc.check_values(audit),
        "slope": {k: g.get(k) for k in ("slope_falls", "slope_runs", "slope_selfc", "slope_targets_met")},
        "gate144": {k: g.get(k) for k in ("falls", "runs", "audit_pass", "audit_total", "cruise_v")},
        "ww": gpu["ww"], "selfcol": gpu["selfcol"],
        "files": {str(p.relative_to(out)): K.sha256(p) for p in (
            out / "terrain288.json", out / "speedprobe_hi.json", out / "speedprobe_33.json",
            out / "torque_rms.json", G / "audit" / "audit.json", G / "gate.json",
        )},
    }
    if g.get("falls") != m["screen"]["falls_gate144"]:
        raise SystemExit(f"gate 144 falls {g.get('falls')} != screen first-48-seed falls {m['screen']['falls_gate144']}")
    K.write_json(a.metrics, m)
    if a.fresh_seed0 is not None and a.fresh_metrics is not None and not a.fresh_metrics.exists():
        ff = out / f"fresh_{a.fresh_seed0}.json"
        frows = rp.terrain([pol], ff, int(a.fresh_seeds), int(a.fresh_seed0), P, stage="S4V")
        if len(frows) != 3 * int(a.fresh_seeds):
            raise SystemExit(f"fresh screen seed0 {a.fresh_seed0}: {len(frows)}/{3 * int(a.fresh_seeds)} runs")
        K.write_json(a.fresh_metrics, {**S.stats(frows, int(a.fresh_seed0)), "policy": str(pol),
                                       "seeds": int(a.fresh_seeds), "terrain_sha256": K.sha256(ff)})
    print(json.dumps({"ckpt": selected_tag, "screen_falls": m["screen"]["falls"], "torque": m["torque"],
                      "gap_min": m["audit"]["gap_min"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
