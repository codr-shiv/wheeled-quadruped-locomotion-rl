"""Evaluate one speedmax member (or REF) on the CPU -> metrics.json (docs/speed6/SPEEDMAX_METHOD.md).

usage: eval_speedmax.py --ckpt <model.pt> --out <dir> --metrics <metrics.json> [--health ok] [--gpu <gpu.json>]
       eval_speedmax.py --fresh --policy <final.pt> --out <dir> --seed0 S --seeds 96 --metrics <fresh.json>

The procedure is train/branches/eval_speed6.py's, i.e. exactly how X2 model_399's numbers were produced
(logs/speed6/eval/x2_m399): run_pipeline's own S4V gate (wheel-lock export, deploy_audit, gate speed probe, broad
Terrain.py 48 seeds from 200, slope battery; configs/pipeline.yaml = the S4V gate config) with XT_PIPE_DIR = <out>,
then the 288-run screen (96 seeds from 200, the screen of the user's X2 table), the speed probe at 5.5-7.0 m/s x 0 /
10 kg on the unclamped export, and torque_rms_probe at 5.5 / 6.5 / 7.0 x 0 / 10 kg. CPU only: the GPU probes (ww,
selfcol) run in the worker right after training (--gpu = their combined record).
--fresh: the same 288-run screen on never-used seeds (the anti-luck repetition), nothing else.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--health", default=None)
    ap.add_argument("--gpu", type=Path, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--fresh-seed0", type=int, default=None,
                    help="also run the round's fresh-seed screen right after the evaluation (user 2026-12-03)")
    ap.add_argument("--fresh-out", type=Path, default=None, help="where that fresh screen's record goes (fresh.json)")
    ap.add_argument("--iter", type=int, default=None, help="checkpoint iteration when the file name has none (REF)")
    ap.add_argument("--workers", type=int, default=None,
                    help="Terrain.py / slope workers (default configs/pipeline.yaml gates.workers = 8); results are per "
                         "seed, identical for any worker count")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["XT_PIPE_DIR"] = str(out)   # read by run_pipeline at import: every gate output goes under <out>
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common as K  # noqa: E402
    import run_pipeline as rp  # noqa: E402
    import speedmax as S  # noqa: E402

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
    ck = a.ckpt.resolve()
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
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    for cmd, log in (
            ([K.PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "5.5", "6.0", "6.5", "7.0", "--payloads", "0",
              "10", "--workers", "4", "--actuator-model", "xterra2026", "--out", str(out / "speedprobe_hi.json")],
             out / "speedprobe_hi.log"),
            ([K.PY, "train/eval/torque_rms_probe.py", f"m={pol_unc}", "--cmds", "5.5", "6.5", "7.0", "--payloads", "0",
              "10", "--workers", "4", "--out", str(out / "torque_rms.json")], out / "torque_rms.log")):
        with open(log, "w") as f:
            subprocess.run(cmd, cwd=K.REPO, stdout=f, stderr=subprocess.STDOUT, env=env1, check=False)
    probe = K.read_json(out / "speedprobe_hi.json")
    torque = K.read_json(out / "torque_rms.json")
    audit = K.read_json(G / "audit" / "audit.json")
    gpu = K.read_json(a.gpu) if a.gpu else None
    missing = [k for k, v in (("speed probe", probe), ("torque probe", torque), ("audit", audit), ("gpu probes", gpu))
               if not v]
    if missing:
        raise SystemExit(f"metrics incomplete: {missing}")
    m = {"ckpt": str(ck), "policy": str(pol), "policy_unclamped": str(pol_unc), "health": a.health,
         "screen": S.stats(rows, s0), "speed": S.speed_objective(probe), "probe": {
             f"{float(r['v_cmd']):g}@{float(r['kg']):g}kg": float(r["vx_mean"]) for r in probe},
         "torque": S.torque_max(torque), "audit": S.audit_fields(audit),
         "slope": {k: g.get(k) for k in ("slope_falls", "slope_runs", "slope_selfc", "slope_targets_met")},
         "gate144": {k: g.get(k) for k in ("falls", "runs", "audit_pass", "audit_total", "cruise_v")},
         "ww": gpu["ww"], "selfcol": gpu["selfcol"],
         "files": {str(p.relative_to(out)): K.sha256(p) for p in (out / "terrain288.json", out / "speedprobe_hi.json",
                                                                  out / "torque_rms.json", G / "audit" / "audit.json",
                                                                  G / "gate.json")}}
    if g.get("falls") != m["screen"]["falls_gate144"]:   # the gate's 144 runs are the screen's first 48 seeds
        raise SystemExit(f"gate 144 falls {g.get('falls')} != the screen's first-48-seed falls "
                         f"{m['screen']['falls_gate144']}: the evaluator is not deterministic here, stop")
    K.write_json(a.metrics, m)
    print(json.dumps({"screen_falls": m["screen"]["falls"], "speed": m["speed"], "torque": m["torque"]}))
    if a.fresh_seed0 is not None and a.fresh_out is not None and not a.fresh_out.exists():
        # user 2026-12-03: the fresh screen right after the member's own evaluation (it overlaps the next training);
        # the same screen, seeds and record as the round-end fresh check, which then finds it done
        f = out / f"fresh_{a.fresh_seed0}.json"
        rows = rp.terrain([pol], f, a.seeds, a.fresh_seed0, P, stage="S4V")
        if not rows:
            raise SystemExit(f"fresh screen seed0 {a.fresh_seed0}: 0 runs (see {f.with_suffix('.log')})")
        K.write_json(a.fresh_out, {**S.stats(rows, a.fresh_seed0), "policy": str(pol), "seeds": a.seeds,
                                   "terrain_sha256": K.sha256(f)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
