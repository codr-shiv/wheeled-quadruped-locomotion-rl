"""Evaluate a checkpoint on the new wheels (xTerra hardware notice 2026-12-03: actual max wheel speed 33-35 rad/s).

Same tools as eval_speed6.py, with the evaluation plant's wheel top speed set by XT_WHEEL_W / XT_WHEEL_MODE
(scripts/_wheel_limit.py). Every CPU sweep runs with --workers 4, one after another.
  1. export (zero-command wheel lock, lateral-acceleration envelope; clamped final.pt + final_unclamped.pt)
  2. speed probe, unclamped export, 0 / 10 kg, cmd 3.0 5.5 6.0 6.5 7.0: W 34 damping, W 34 vnl, W 33 / 35 damping
  3. Terrain.py broad screen at W 34 damping: --seeds N (24 -> 72 runs; 96 -> 288), seed0 200, 10 kg, clamped export
  4. deploy_audit at W 34 damping (+ --slopes with --slopes)
  5. torque RMS probe at W 34 damping (5.5 / 6.5 m/s, 0 / 10 kg)
usage: eval_wheel34.py <model_N.pt with params/ next to it> <tag> [--seeds 24] [--slopes] [--skip-audit]
Outputs: logs/speed6/eval_wheel34/<tag>/ (summary.json).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
LOCK = ["--wheel-lock", "--lock-cmd-eps", "0.05", "--lock-w-eps", "8.0"]


def run(cmd, log: Path, w: float | None = None, mode: str = "damping") -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_ACT_LAW": "xterra2026"}
    env.pop("XT_WHEEL_W", None)
    if w is not None:
        env.update(XT_WHEEL_W=f"{w:g}", XT_WHEEL_MODE=mode)
    print(f"[eval_wheel34] {log.name}: {' '.join(map(str, cmd[1:4]))} ... W={w} {mode}", flush=True)
    with open(log, "w") as f:
        subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("tag")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--slopes", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--cap", type=float, default=7.0, help="trained forward cap: export clamp, and cmd 7.5 probed above 7.0")
    a = ap.parse_args()
    ck = Path(a.ckpt).resolve()
    out = REPO / "logs" / "speed6" / "eval_wheel34" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    ex = out / "export"
    if not (ex / "final.pt").exists():
        run([PY, "scripts/export_deploy.py", ck, "--out", ex, "--lat-acc", "2.943", "--vx-max", f"{a.cap:g}", *LOCK],
            out / "export.log")
    pol, unc = ex / "final.pt", ex / "final_unclamped.pt"
    if not pol.exists():
        raise SystemExit(f"export failed: {out / 'export.log'}")
    unc = unc if unc.exists() else pol
    probes = [(34.0, "damping"), (34.0, "vnl"), (33.0, "damping"), (35.0, "damping")]
    for w, mode in probes:
        cmds = ["3.0", "5.5", "6.0", "6.5", "7.0"] + (["7.5"] if a.cap > 7.0 else []) if w == 34.0 else ["3.0", "6.0", "6.5"]
        run([PY, "train/eval/speed_probe.py", unc, "--cmds", *cmds, "--payloads", "0", "10", "--workers", "4",
             "--actuator-model", "xterra2026", "--out", out / f"speed_{w:g}_{mode}.json"], out / f"speed_{w:g}_{mode}.log",
            w, mode)
    run([PY, "train/eval/terrain_broad.py", "--models", pol, "--scen", "cruise55", "stopgo", "steer4",
         "--seeds", str(a.seeds), "--seed0", "200", "--workers", "4", "--out", out / f"terrain{3 * a.seeds}.json"],
        out / f"terrain{3 * a.seeds}.log", 34.0)
    if not a.skip_audit:
        run([PY, "scripts/deploy_audit.py", "--policy", pol, "--workers", "4", "--actuator-model", "xterra2026",
             "--out", out / "audit"], out / "audit.log", 34.0)
        if a.slopes:
            run([PY, "scripts/deploy_audit.py", "--policy", pol, "--slopes", "--workers", "4",
                 "--actuator-model", "xterra2026", "--out", out / "slope"], out / "slope.log", 34.0)
    run([PY, "train/eval/torque_rms_probe.py", f"{a.tag}={unc}", "--cmds", "5.5", "6.5", "--payloads", "0", "10",
         "--workers", "4", "--out", out / "torque_rms.json"], out / "torque_rms.log", 34.0)
    summ = {"tag": a.tag, "ckpt": str(ck)}
    for f in sorted(out.glob("*.json")):
        if f.name != "summary.json":
            try:
                summ[f.stem] = json.load(open(f))
            except Exception as e:   # noqa: BLE001
                summ[f.stem] = f"unreadable: {e}"
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=str)
    print(f"[eval_wheel34] done -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
