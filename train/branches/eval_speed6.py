"""Evaluate one checkpoint exactly as S4V's checkpoints were judged (docs/speed6/SPEED6_REBUILD.md section 5).

Nothing new is measured differently: this calls train/run_pipeline.py's own `gate` (export with the wheel lock ->
deploy_audit -> speed probe -> broad Terrain.py screen 48 seeds x cruise55/stopgo/steer4 = 144 runs from seed 200 ->
slope battery), configs/pipeline.yaml as the gate config (the S4V gate), outputs under logs/speed6/eval/<tag>/ instead
of logs/pipeline/ (XT_PIPE_DIR). Then, with the same tools:
  * selection screen: 96 seeds from 200 = 288 runs (S4V model_3000: the figure the pipeline selected on);
  * the doc's 72-run screen = the first 24 seeds of those 288 (seeds 200-223), reported separately;
  * speed probe at 5.5 / 6.0 / 6.5 / 7.0 m/s, 0 and 10 kg, on the unclamped export;
  * ww_probe (same-side wheel contacts) in S4V's training env at cap 6.5 (configs/pipeline.yaml, the same env for
    every candidate);
  * torque_rms_probe (5 s motor-side RMS) at 5.5 / 6.5 / 7.0 m/s;
  * step_probe: instant command steps from rest in Terrain.py (stalls; added 2026-12-03).
usage: eval_speed6.py <ckpt.pt> <tag>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TAG = sys.argv[2]
OUT = REPO / "logs" / "speed6" / "eval" / TAG
os.environ["XT_PIPE_DIR"] = str(OUT)
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402

PY = sys.executable


def run(cmd: list[str], log: Path, env: dict | None = None) -> None:
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, check=False)


def main() -> int:
    ck = Path(sys.argv[1]).resolve()
    n = int(ck.stem.split("_")[1])
    OUT.mkdir(parents=True, exist_ok=True)
    P = rp.load_cfg()
    g = rp.gate(P, "S4V", ck, n, int(P["gates"]["stage_seeds"]))
    G = OUT / "S4V" / "gates" / str(n)
    pol = G / "export" / "final.pt"
    s288 = rp.summarize_terrain(rp.terrain([pol], OUT / "terrain288.json", 96, int(P["gates"]["select_seed0"]), P,
                                           stage="S4V"))
    rows = json.load(open(OUT / "terrain288.json"))
    first24 = [r for r in rows if int(r["seed"]) < int(P["gates"]["select_seed0"]) + 24]
    s72 = rp.summarize_terrain(first24)
    unc = G / "export" / "final_unclamped.pt"
    pol_unc = unc if unc.exists() else pol
    env1 = {"OMP_NUM_THREADS": "1"}
    run([PY, "train/eval/speed_probe.py", str(pol_unc), "--cmds", "5.5", "6.0", "6.5", "7.0", "--payloads", "0", "10",
         "--workers", "4", "--actuator-model", "xterra2026", "--out", str(OUT / "speedprobe_hi.json")],
        OUT / "speedprobe_hi.log", env1)
    run([PY, "train/eval/ww_probe.py", "--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", "--ckpt", str(ck),
         "--out", str(OUT / "ww_probe.json")], OUT / "ww_probe.log",
        {"OMP_NUM_THREADS": "2", "XT_E2E_CONFIG": str(REPO / "configs/pipeline.yaml"), "XT_E2E_CAP": "6.5",
         "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json")})
    run([PY, "train/eval/torque_rms_probe.py", f"{TAG}={pol_unc}", "--cmds", "5.5", "6.5", "7.0", "--payloads", "0",
         "10", "--workers", "4", "--out", str(OUT / "torque_rms.json")], OUT / "torque_rms.log", env1)
    run([PY, "train/eval/step_probe.py", str(pol), "--out", str(OUT / "step_probe.json"), "--workers", "6"],
        OUT / "step_probe.log", env1)   # instant command steps (Terrain.py keys); added 2026-12-03 after wheel34
    summary = {"tag": TAG, "ckpt": str(ck), "gate144": g, "screen288": s288, "screen72_first24": s72}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("tag", "screen288", "screen72_first24")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
