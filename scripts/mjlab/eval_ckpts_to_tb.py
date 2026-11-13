#!/usr/bin/env python3
"""Evaluate a run's checkpoints per commanded speed and log them to TensorBoard.

Training only logs fleet averages over random commands. This runs the
straight-line launch eval (``eval_drift.evaluate_speed``) on every N-th
checkpoint and writes one chart PER METRIC PER COMMANDED SPEED into the run's
own TensorBoard directory, at the checkpoint's iteration -- so the curves sit
on the same x-axis as the training curves.

Charts (TensorBoard sections; one chart per speed inside each):
  Eval [terrain] Drift angle deg     signed heading change from start (+ = left)
  Eval [terrain] Drift angle abs deg
  Eval [terrain] Lateral drift m per 10m
  Eval [terrain] Speed achieved mps  speed along the start heading, steady state
  Eval [terrain] Track ratio         achieved / commanded
  Eval [terrain] Fall rate
  Eval [terrain] Episode reward      summed reward per launch (until a fall)
  Eval [terrain] Yaw rate abs
  Eval [terrain] Gait all4 down      fraction of time all four wheels on ground
  Eval [terrain] Gait step Hz        touchdowns per wheel per second
  Eval [terrain] Gait airborne       fraction of time with no wheel down
  Eval [terrain] Summary/...         top speed held (fall < 10%, ratio > 0.9), mean fall rate

Usage:
  # backfill every 500 iterations, then keep watching for new checkpoints
  python scripts/mjlab/eval_ckpts_to_tb.py <TASK> <run_dir> [<run_dir> ...] --every 500 --watch
"""
import argparse
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_drift import build_eval_env, evaluate_speed  # noqa: E402  (also fixes sys.path)

from torch.utils.tensorboard import SummaryWriter  # noqa: E402

METRICS = [  # (result key, section title)
    ("drift_deg", "Drift angle deg"),
    ("drift_deg_abs", "Drift angle abs deg"),
    ("lat_per_10m", "Lateral drift m per 10m"),
    ("v_track", "Speed achieved mps"),
    ("track_ratio", "Track ratio"),
    ("fall_rate", "Fall rate"),
    ("episode_reward", "Episode reward"),
    ("yaw_rate_abs", "Yaw rate abs"),
    ("all4", "Gait all4 down"),
    ("step_hz", "Gait step Hz"),
    ("airborne", "Gait airborne"),
]


def _ckpts(run: pathlib.Path) -> list[tuple[int, pathlib.Path]]:
    out = []
    for p in run.glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("runs", nargs="+", help="run directories holding model_*.pt")
    ap.add_argument("--speeds", default="0.5,1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0")
    ap.add_argument("--every", type=int, default=500, help="evaluate iterations divisible by this")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--payload-kg", type=float, default=0.0,
                    help="extra trunk mass on every env (COM randomized as in training)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--watch", action="store_true", help="keep polling for new checkpoints")
    ap.add_argument("--poll-s", type=int, default=120)
    a = ap.parse_args()

    terrain = "flat" if a.flat else "rough"
    speeds = [float(s) for s in a.speeds.split(",")]
    runs = [pathlib.Path(r).resolve() for r in a.runs]
    env, runner = build_eval_env(a.task, a.num_envs, a.steps, a.flat, a.device, a.payload_kg)
    writers = {r: SummaryWriter(log_dir=str(r), filename_suffix=f".eval_{terrain}") for r in runs}
    state_files = {r: r / f"eval_tb_{terrain}.json" for r in runs}
    done = {r: set(json.loads(state_files[r].read_text())) if state_files[r].exists() else set()
            for r in runs}

    while True:
        did = False
        for run in runs:
            for it, path in _ckpts(run):
                if it % a.every or it in done[run]:
                    continue
                if time.time() - path.stat().st_mtime < 15:  # still being written
                    continue
                t0 = time.time()
                runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=a.device)
                policy = runner.get_inference_policy(device=a.device)
                w = writers[run]
                held, falls = 0.0, []
                for v in speeds:
                    r = evaluate_speed(env, policy, v, a.steps)
                    falls.append(r["fall_rate"])
                    for key, title in METRICS:
                        if key in r:
                            w.add_scalar(f"Eval [{terrain}] {title}/v={v:.1f}", r[key], it)
                    if r.get("survivors") and r["fall_rate"] < 0.1 and r["track_ratio"] > 0.9:
                        held = max(held, r["v_track"])
                w.add_scalar(f"Eval [{terrain}] Summary/top speed held mps", held, it)
                w.add_scalar(f"Eval [{terrain}] Summary/mean fall rate", sum(falls) / len(falls), it)
                w.flush()
                done[run].add(it)
                state_files[run].write_text(json.dumps(sorted(done[run])))
                print(f"[eval] {run.name} it={it} top_speed_held={held:.2f} "
                      f"mean_fall={sum(falls)/len(falls):.2f} ({time.time()-t0:.0f}s)", flush=True)
                did = True
        if not a.watch:
            break
        if not did:
            time.sleep(a.poll_s)


if __name__ == "__main__":
    main()
