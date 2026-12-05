"""Step 18 (action-std convergence) checkpoint choice: the start model and conv2's std-0.25 checkpoints are evaluated
with the fine-tune's own battery and judged by the fine-tune's own bounds (plan: docs/handover/e2e_live/STD_CONVERGENCE.md
section 7; user 2026-12-04).

    python train/branches/select_std.py --start <ckpt> --run-dir <conv2 run dir> --its 1000 1100 1199 \
        --out logs/speed6/18_conv2/eval --hub <fine-tune hub with ref/> [--config fine_tune/robustmaxnew.yaml]

Per tag (start, m1000, m1100, m1199): GPU probes (worker.gpu_probes: ww + self-contact) -> <out>/<tag>/gpu/,
then fine_tune/pbt/eval_robustmaxnew.py (cap from the config's ref.cap: 288 screen + 288 fresh on seeds FRESH_SEED0,
deploy audit + slopes, W 34 / 33 / 35 speed probes, torque) -> <out>/<tag>/metrics.json (+ "fresh"). Every tag uses
the same seeds, so start and candidates are compared like for like.
Choice (choose()): a candidate must pass robustmaxnew.vetoes(candidate, start, limits) (falls / fresh caps, audit
drop, W34 / W33 speed tolerance, torque, self-contacts, ...); among those, robustmaxnew.rank_members (robustness R
first, speed within the tie band). -> <out>/selection.json; prints CHOSEN <it>; exit 2 when none passes.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
FRESH_SEED0 = 2000   # never used by the search (800 + 100 r), its final (600 / 700 / 1700) or the pipeline (200)


def choose(cands: dict[str, dict], start: dict, limits: dict, eps_R: float = 2.5) -> dict:
    """{tag: metrics} vs the start model's metrics -> {"verdict": {tag: {...}}, "chosen": tag | None}."""
    import robustmaxnew as rm

    verdict, ok = {}, []
    for tag, m in sorted(cands.items()):
        v = rm.vetoes(m, start, limits)
        sc = rm.R_score(m, start) if not m.get("eval_failed") else {"R": None, "F_speed": None}
        verdict[tag] = {"vetoes": v, "R": sc["R"], "F_speed": sc["F_speed"],
                        "screen_falls": (m.get("screen") or {}).get("falls"),
                        "fresh_falls": (m.get("fresh") or {}).get("falls"),
                        "audit_pass": (m.get("audit") or {}).get("audit_pass"),
                        "torque_nm": (m.get("torque") or {}).get("nm")}
        if not v:
            ok.append(tag)
    ranked = rm.rank_members(ok, {t: verdict[t] for t in ok}, eps_R=eps_R) if ok else []
    return {"verdict": verdict, "ranked": ranked, "chosen": ranked[0] if ranked else None}


def evaluate(tag: str, ckpt: Path, out: Path, C: dict, H: Path) -> dict:
    import common as K
    import worker

    d = out / tag
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "gpu" / "gpu.json").exists():
        K.write_json(d / "gpu" / "gpu.json", worker.gpu_probes(C, H, ckpt, d / "gpu"))
    if not (d / "metrics.json").exists():
        env = {k: v for k, v in os.environ.items() if k not in K.EXTRA_SCRUB}
        env["OMP_NUM_THREADS"] = "1"
        it = ckpt.stem.split("_")[-1]
        cmd = [K.PY, "fine_tune/pbt/eval_robustmaxnew.py", "--ckpt", str(ckpt), "--out", str(d),
               "--metrics", str(d / "metrics.json"), "--health", "ok", "--gpu", str(d / "gpu" / "gpu.json"),
               "--cap", repr(float(C["ref"]["cap"])), "--fresh-seed0", str(FRESH_SEED0),
               "--fresh-seeds", str(int((C.get("fresh") or {}).get("seeds", 96))),
               "--fresh-metrics", str(d / "fresh.json"), "--workers", str(int(C.get("eval_workers", 8)))]
        if not it.isdigit():
            cmd += ["--iter", "0"]
        with open(d / "eval.log", "a") as f:
            subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    m = K.read_json(d / "metrics.json")
    if m is None:
        return {"eval_failed": f"no metrics (see {d / 'eval.log'})"}
    fr = K.read_json(d / "fresh.json")
    return {**m, "fresh": fr} if fr else m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--its", type=int, nargs="+", default=[1000, 1100, 1199])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hub", type=Path, required=True)
    ap.add_argument("--config", default=str(REPO / "fine_tune" / "robustmaxnew.yaml"))
    a = ap.parse_args()
    import common as K

    C = K.load_cfg(a.config)
    out = a.out.resolve()
    start = evaluate("start", a.start.resolve(), out, C, a.hub.resolve())
    if start.get("eval_failed"):
        raise SystemExit(f"start model evaluation failed: {start['eval_failed']}")
    cands = {f"m{it}": evaluate(f"m{it}", (a.run_dir / f"model_{it}.pt").resolve(), out, C, a.hub.resolve())
             for it in a.its}
    res = choose(cands, start, C["limits"], float(C["limits"].get("tie_band", 2.5)))
    res.update({"start": str(a.start), "run_dir": str(a.run_dir), "its": a.its, "fresh_seed0": FRESH_SEED0,
                "limits": C["limits"], "written": K.now()})
    K.write_json(out / "selection.json", res)
    for t, v in res["verdict"].items():
        print(f"{t}: falls {v['screen_falls']}+{v['fresh_falls']} audit {v['audit_pass']} torque {v['torque_nm']} "
              f"R {v['R']} F_speed {v['F_speed']} vetoes {v['vetoes'] or '-'}")
    if res["chosen"] is None:
        print("CHOSEN none")
        return 2
    print(f"CHOSEN {res['chosen'][1:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
