#!/usr/bin/env python3
"""Log xTerra-benchmark results (MuJoCo driver, exported final.pt) to a run's TensorBoard.

    python scripts/xterra_bench_tb.py <run_dir> <iteration> flat_0kg=6.1 load_10kg=5.2 falls=0 knee_hits=0 \
        tilt_max=27.5 yaw_6ms=0.8 yaw_6ms_side=0.6

Writes ``Bench/<name>`` scalars at step ``<iteration>`` into ``<run_dir>/_probe`` (which
``scripts/tb_important.py`` mirrors next to the training curves), plus ``Bench/flat_0kg_best``:
the highest flat no-payload speed measured so far in this run folder (kept in
``_probe/bench_best.json``). Only measured values are logged; nothing is computed here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    run, step = Path(sys.argv[1]), int(sys.argv[2])
    vals = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])}
    out = run / "_probe"
    out.mkdir(parents=True, exist_ok=True)
    best_f = out / "bench_best.json"
    best = json.loads(best_f.read_text()) if best_f.exists() else {}
    w = SummaryWriter(str(out))
    for k, v in vals.items():
        w.add_scalar(f"Bench/{k}", v, step)
    if "flat_0kg" in vals:
        prev = best.get("flat_0kg", float("-inf"))
        if vals["flat_0kg"] > prev:
            best = {"flat_0kg": vals["flat_0kg"], "iteration": step}
            best_f.write_text(json.dumps(best))
        w.add_scalar("Bench/flat_0kg_best", best["flat_0kg"], step)
    w.close()
    print(f"[bench] {run.name} step {step}: {vals}; best flat {best.get('flat_0kg')} at {best.get('iteration')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
