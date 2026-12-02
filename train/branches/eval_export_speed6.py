"""Evaluate an ALREADY EXPORTED final.pt (e.g. the friend's submission/final.pt) exactly like eval_speed6.py judges
our checkpoints, minus the export step: deploy_audit + slope battery + gate speed probe + broad Terrain.py 144 runs
(seeds 200+48) + 288-run screen (seeds 200-295; first 24 seeds = the doc's 72-run screen) + speed probe 5.5-7.0 +
torque RMS, all on the official leg curve (xterra2026). ww_probe needs training weights: run only when a checkpoint
with actor_state_dict is given (--weights).
usage: eval_export_speed6.py <export_dir with final.pt + deploy.yaml> <tag> [--weights ckpt.pt]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC, TAG = Path(sys.argv[1]).resolve(), sys.argv[2]
WEIGHTS = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else None
OUT = REPO / "logs" / "speed6" / "eval" / TAG
os.environ["XT_PIPE_DIR"] = str(OUT)
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402

PY = sys.executable


def run(cmd, log, env=None):
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, check=False)


def main() -> int:
    G = OUT / "export"
    G.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "deploy.yaml", "agent.yaml"):
        if (SRC / f).exists() and not (G / f).exists():
            shutil.copy2(SRC / f, G / f)
    (G / "params").mkdir(exist_ok=True)
    shutil.copy2(G / "deploy.yaml", G / "params" / "deploy.yaml")
    pol = G / "final.pt"
    P = rp.load_cfg()
    e1 = {"OMP_NUM_THREADS": "1"}
    if not (OUT / "audit" / "audit.json").exists():
        run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers", "3", "--actuator-model", "xterra2026",
             "--out", str(OUT / "audit")], OUT / "audit.log", e1)
    slope = rp.slope_gate(P, pol, OUT)
    run([PY, "train/eval/speed_probe.py", str(pol), "--cmds", "5.5", "6.0", "6.5", "7.0", "--payloads", "0", "10",
         "--workers", "4", "--actuator-model", "xterra2026", "--out", str(OUT / "speedprobe_hi.json")],
        OUT / "speedprobe_hi.log", e1)
    s144 = rp.summarize_terrain(rp.terrain([pol], OUT / "terrain144.json", int(P["gates"]["stage_seeds"]),
                                           int(P["gates"]["select_seed0"]), P, stage="S4V"))
    s288 = rp.summarize_terrain(rp.terrain([pol], OUT / "terrain288.json", 96, int(P["gates"]["select_seed0"]), P,
                                           stage="S4V"))
    rows = json.load(open(OUT / "terrain288.json"))
    s72 = rp.summarize_terrain([r for r in rows if int(r["seed"]) < int(P["gates"]["select_seed0"]) + 24])
    run([PY, "train/eval/torque_rms_probe.py", f"{TAG}={pol}", "--cmds", "5.5", "6.5", "7.0", "--payloads", "0", "10",
         "--workers", "4", "--out", str(OUT / "torque_rms.json")], OUT / "torque_rms.log", e1)
    if WEIGHTS:
        run([PY, "train/eval/ww_probe.py", "--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", "--ckpt", WEIGHTS,
             "--out", str(OUT / "ww_probe.json")], OUT / "ww_probe.log",
            {"OMP_NUM_THREADS": "2", "XT_E2E_CONFIG": str(REPO / "configs/pipeline.yaml"), "XT_E2E_CAP": "6.5",
             "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json")})
    a = json.load(open(OUT / "audit" / "audit.json"))
    audit = {"audit_pass": sum(c["pass"] for c in a["checks"]), "audit_total": len(a["checks"]),
             "audit_self_contact": sum(1 for r in a["results"].values() if r.get("self_contact_ticks")),
             "audit_falls": sum(1 for r in a["results"].values() if r.get("fell"))}
    summary = {"tag": TAG, "policy": str(SRC / "final.pt"), "gate144": {**s144, **audit, **slope},
               "screen288": s288, "screen72_first24": s72}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("tag", "screen288", "screen72_first24")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
