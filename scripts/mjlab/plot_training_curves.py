#!/usr/bin/env python3
"""Plot a 2x3 training-curve panel per run from rsl_rl / mjlab TensorBoard logs.

Panels (same layout as your A2C sheet):
  episode return | episode length | fall rate
  velocity error | max commanded vx | env steps / s

Usage (from the repo root, inside the `robo` env):

  python scripts/plot_training_curves.py \
      logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-07_14-00-11_twofold_6k

  # several runs, custom smoothing window (in iterations), custom output folder
  python scripts/plot_training_curves.py RUN_A RUN_B --smooth 60 --out analysis/curves

Each run gets <out>/<run_name>.png (default out: analysis/curves).
If a tag is missing the panel says so and the script prints the tags it did find,
so you can fix the TAGS table below.

Tag mapping (rsl_rl 5.x logger + mjlab extras):
  return         Train/mean_reward
  length         Train/mean_episode_length
  fall rate      Episode_Termination/fell_over divided by the sum of all
                 Episode_Termination/* tags (so it is a fraction 0..1)
  velocity err   Metrics/twist/error_vel_xy  (xy speed error, not vx only)
  max cmd vx     Curriculum/twofold/cap_x    (the curriculum's forward cap)
  env steps/s    Perf/total_fps

The title verdict compares the mean return of the last 10% of iterations with
the 10% before it: up by more than 2% of the return's range = "still improving",
down by more than 2% = "degrading", otherwise "plateaued".
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # headless: save files, never open a window

import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = {
    "return": "Train/mean_reward",
    "length": "Train/mean_episode_length",
    "fell": "Episode_Termination/fell_over",
    "verr": "Metrics/twist/error_vel_xy",
    "cap": "Curriculum/twofold/cap_x",
    "fps": "Perf/total_fps",
}
TERM_PREFIX = "Episode_Termination/"


def load_scalars(run_dir: Path):
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})  # 0 = keep every point
    acc.Reload()
    tags = acc.Tags().get("scalars", [])

    def get(tag):
        if tag not in tags:
            return None
        ev = acc.Scalars(tag)
        return (np.array([e.step for e in ev], dtype=float),
                np.array([e.value for e in ev], dtype=float))

    return tags, get


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing moving average; early points average over what exists so far."""
    y = np.asarray(y, dtype=float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def verdict(ret: np.ndarray) -> str:
    n = len(ret)
    if n < 20:
        return "too few points"
    k = max(5, n // 10)
    last, prev = ret[-k:].mean(), ret[-2 * k:-k].mean()
    span = max(float(ret.max() - ret.min()), 1e-9)
    d = (last - prev) / span
    if d > 0.02:
        return "still improving"
    if d < -0.02:
        return "degrading"
    return "plateaued"


def fall_rate(tags, get):
    fell = get(TAGS["fell"])
    if fell is None:
        return None
    x, f = fell
    total = np.zeros_like(f)
    for t in tags:
        if t.startswith(TERM_PREFIX):
            other = get(t)
            if other is not None and len(other[1]) == len(f):
                total = total + other[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(total > 0, f / total, f)
    return x, np.clip(r, 0.0, 1.0)


def panel(ax, series, title, w, ylim=None, missing_tag=""):
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    if series is None:
        ax.text(0.5, 0.5, f"tag not found\n{missing_tag}", ha="center", va="center",
                transform=ax.transAxes, fontsize=8)
        return
    x, y = series
    ax.plot(x, y, color="tab:blue", alpha=0.35, linewidth=0.8)
    ax.plot(x, smooth(y, w), color="tab:orange", linewidth=1.6)
    ax.set_xlabel("iteration", fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(labelsize=8)


def plot_run(run_dir: Path, out_dir: Path, smooth_w):
    tags, get = load_scalars(run_dir)
    if not tags:
        print(f"[plot] no scalar tags found in {run_dir} (is this the run folder with the events.out.tfevents files?)")
        return False

    ret = get(TAGS["return"])
    n = len(ret[1]) if ret else max((len(get(t)[1]) for t in tags), default=0)
    w = smooth_w or max(10, n // 30)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    panel(axes[0, 0], ret, "episode return", w, missing_tag=TAGS["return"])
    panel(axes[0, 1], get(TAGS["length"]), "episode length", w, missing_tag=TAGS["length"])
    panel(axes[0, 2], fall_rate(tags, get), "fall rate", w, ylim=(0, 1),
          missing_tag=TAGS["fell"])
    panel(axes[1, 0], get(TAGS["verr"]), "velocity error xy [m/s]", w, missing_tag=TAGS["verr"])
    panel(axes[1, 1], get(TAGS["cap"]), "max commanded vx (curriculum cap) [m/s]", w,
          missing_tag=TAGS["cap"])
    panel(axes[1, 2], get(TAGS["fps"]), "env steps / s", w, missing_tag=TAGS["fps"])

    v = verdict(ret[1]) if ret else "no return data"
    fig.suptitle(f"{run_dir.name}: {v}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{run_dir.name}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[plot] {run_dir.name}: {n} iterations, smoothing window {w} -> {out}")

    missing = [t for t in TAGS.values() if t not in tags]
    if missing:
        print(f"[plot]   missing tags: {missing}")
        print("[plot]   tags actually present (first 60):")
        for t in sorted(tags)[:60]:
            print(f"           {t}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run folder(s) that contain events.out.tfevents.* files.")
    ap.add_argument("--smooth", type=int, default=None,
                    help="Moving-average window in iterations (default: about 1/30 of the run, min 10).")
    ap.add_argument("--out", default="analysis/curves", help="Output folder for the PNGs.")
    args = ap.parse_args()

    ok = True
    for r in args.runs:
        p = Path(r)
        if not p.is_dir():
            print(f"[plot] not a folder: {p}", file=sys.stderr)
            ok = False
            continue
        ok = plot_run(p, Path(args.out), args.smooth) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()