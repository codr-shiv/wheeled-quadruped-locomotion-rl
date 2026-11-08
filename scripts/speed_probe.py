#!/usr/bin/env python3
"""Measure the speed a checkpoint actually reaches and log it to TensorBoard.

    python scripts/speed_probe.py <checkpoint.pt> <iteration> <tb_logdir>

Runs the CPU MuJoCo evaluator (scripts/eval_policy_dhav1w.py) on flat ground
with forward commands 1..7 m/s, 7 s each (2 s acceleration discarded), and
writes to <tb_logdir>/_speedprobe at step <iteration>:

  Speed/top_speed      fastest mean forward speed over rollouts that did not fall
  Speed/median_speed   median mean forward speed over the same rollouts
  Speed/mean_speed     average of the mean forward speeds over the same rollouts
  Speed/vx_at_cmd_<N>  mean forward speed reached at command N m/s
  Speed/wheel_peak_at_top  peak wheel speed (rad/s) in the top-speed rollout
                       (body > 3.44 m/s with wheels <= ~40 rad/s means the legs
                       are adding speed, i.e. skating)

CPU only, so it does not slow a training run on the GPU.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMDS = ("1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0")


def probe(ckpt: str) -> dict:
    out = tempfile.mkdtemp(prefix="speedprobe_")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(
        [sys.executable, "scripts/eval_policy_dhav1w.py", "--policy", ckpt, "--terrain", "flat",
         "--axes", "forward", "--vx", *CMDS, "--duration", "7", "--transient", "2", "--out", out],
        cwd=REPO, capture_output=True, text=True, env=env,
    )
    path = os.path.join(out, "runs.csv")
    if r.returncode != 0 or not os.path.exists(path):
        raise RuntimeError((r.stdout + r.stderr)[-800:])
    rows = [x for x in csv.DictReader(open(path)) if x["axis"] == "forward"]
    res = {"per_cmd": {}, "fell": {}}
    ok = []
    for x in rows:
        c, vx = float(x["cmd_vx"]), float(x["vx_mean"])
        fell = str(x.get("fell", "")).strip().lower() in ("1", "true", "1.0")
        res["per_cmd"][c] = vx
        res["fell"][c] = fell
        if not fell:
            ok.append((vx, float(x.get("wheel_speed_peak", "nan")), c))
    if ok:
        top = max(ok)
        res["top_speed"], res["wheel_peak_at_top"], res["top_cmd"] = top
        vs = sorted(v for v, _, _ in ok)
        res["median_speed"] = vs[len(vs) // 2] if len(vs) % 2 else 0.5 * (vs[len(vs) // 2 - 1] + vs[len(vs) // 2])
        res["mean_speed"] = sum(vs) / len(vs)
    else:
        res["top_speed"] = res["median_speed"] = res["mean_speed"] = res["wheel_peak_at_top"] = float("nan")
        res["top_cmd"] = float("nan")
    return res


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    ckpt, it, logdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    res = probe(os.path.abspath(ckpt))
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(os.path.join(logdir, "_speedprobe"))
    w.add_scalar("Speed/top_speed", res["top_speed"], it)
    w.add_scalar("Speed/median_speed", res["median_speed"], it)
    w.add_scalar("Speed/mean_speed", res["mean_speed"], it)
    w.add_scalar("Speed/wheel_peak_at_top", res["wheel_peak_at_top"], it)
    for c, v in res["per_cmd"].items():
        w.add_scalar(f"Speed/vx_at_cmd_{c:g}", v, it)
    w.close()
    falls = [f"{c:g}" for c, f in res["fell"].items() if f]
    print(f"SPEED top {res['top_speed']:.2f} median {res['median_speed']:.2f} "
          f"wheel_peak {res['wheel_peak_at_top']:.1f} fell_at {','.join(falls) or 'none'} "
          f"per_cmd {' '.join(f'{c:g}:{v:.2f}' for c, v in res['per_cmd'].items())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
