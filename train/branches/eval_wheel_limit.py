"""Evaluate a checkpoint (or exported TorchScript final.pt) under custom wheel max speed (e.g. 34 rad/s).

Runs:
  1. Export with the standard wheel-lock wrapper (optional if a TorchScript .pt is passed directly);
  2. speed_probe at 5.5 / 6.0 / 6.5 / 7.0 m/s (0 and 10 kg) under XT_EVAL_WHEEL_WMAX;
  3. Broad Terrain.py screen (default 24 seeds x 3 = 72 runs, or --seeds 96 for 288 runs) under XT_EVAL_WHEEL_WMAX.

usage:
  python train/branches/eval_wheel_limit.py <ckpt_or_final.pt> <tag> [--wmax 34.0] [--mode damping] [--seeds 24]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402


def _export_ckpt(ckpt: Path, out_dir: Path) -> Path:
    cmd = [
        sys.executable, "scripts/export_deploy.py",
        str(ckpt),
        "--out", str(out_dir),
        "--vx-max", os.environ.get("XT_E2E_CAP", "7.0"),
        "--lat-acc", "2.943",
        "--wheel-lock",
        "--lock-cmd-eps", "0.05",
        "--lock-w-eps", "8.0",
        "--lock-brake-k", "0.0",
    ]
    subprocess.run(cmd, cwd=REPO, check=True)
    return out_dir / "final.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="Training checkpoint model_*.pt OR exported final.pt")
    ap.add_argument("tag", help="Output folder tag under logs/speed6/eval_wheel/<tag>/")
    ap.add_argument("--wmax", type=float, default=34.0)
    ap.add_argument("--mode", choices=("damping", "vnl"), default="damping")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-terrain", action="store_true")
    a = ap.parse_args()

    out = REPO / "logs" / "speed6" / "eval_wheel" / a.tag
    out.mkdir(parents=True, exist_ok=True)

    p = Path(a.target).resolve()
    if p.name not in ("final.pt", "final_unclamped.pt"):
        pol = _export_ckpt(p, out / "export")
    else:
        pol = p

    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "XT_EVAL_WHEEL_WMAX": str(a.wmax),
        "XT_EVAL_WHEEL_MODE": a.mode,
    }

    sp_out = out / "speedprobe.json"
    subprocess.run(
        [sys.executable, "train/eval/speed_probe.py", str(pol),
         "--cmds", "5.5", "6.0", "6.5", "7.0", "--payloads", "0", "10",
         "--workers", str(min(a.workers, 8)), "--actuator-model", "xterra2026", "--out", str(sp_out)],
        cwd=REPO, env=env, check=True,
    )

    tr_sum = None
    if not a.skip_terrain:
        tr_out = out / "terrain.json"
        subprocess.run(
            [sys.executable, "train/eval/terrain_broad.py",
             "--models", str(pol), "--seeds", str(a.seeds), "--seed0", str(a.seed0),
             "--workers", str(a.workers), "--out", str(tr_out)],
            cwd=REPO, env=env, check=True,
        )
        rows = json.load(open(tr_out))
        tr_sum = rp.summarize_terrain(rows)

    sp_rows = json.load(open(sp_out))
    summary = {
        "tag": a.tag,
        "target": str(p),
        "policy": str(pol),
        "wmax": a.wmax,
        "mode": a.mode,
        "speedprobe": [
            {
                "cmd": r["v_cmd"],
                "kg": r["kg"],
                "vx": round(r["vx_mean"], 2) if "vx_mean" in r else None,
                "height": round(r["height"], 3) if "height" in r else None,
                "wheel_rad_s_mean": [round(x, 2) for x in r["wheel_rad_s_mean"]] if "wheel_rad_s_mean" in r else None,
                "wheel_rad_s_p95": [round(x, 2) for x in r["wheel_rad_s_p95"]] if "wheel_rad_s_p95" in r else None,
                "wheel_rad_s_max": [round(x, 2) for x in r["wheel_rad_s_max"]] if "wheel_rad_s_max" in r else None,
                "thigh_spd95": round(r["thigh"]["speed_p95"], 2) if "thigh" in r else None,
                "calf_spd95": round(r["calf"]["speed_p95"], 2) if "calf" in r else None,
                "stride_hz": round(r["stride_hz"], 2) if "stride_hz" in r else None,
                "error": r.get("error"),
            }
            for r in sp_rows
        ],
        "terrain": tr_sum,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
