#!/usr/bin/env python3
"""Mirror only the important TensorBoard curves of a run into ``<run>/_important``.

    python scripts/tb_important.py <run_dir> [--every 120]
    tensorboard --logdir <run_dir>/_important

The training log carries ~150 curves; this copies only the ones in the Skate10
dashboard layout (``tb_dashboard.SKATE10_LAYOUT``: speed, falls and knees,
turning, load sharing, predictor accuracy, training health) from the run's
event files and the MuJoCo checker (``_probe``), every ``--every`` seconds,
and writes the same Custom Scalars layout next to them. The run's own logs are
only read, never changed.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_dashboard import SKATE10_LAYOUT  # noqa: E402

PATTERNS = [re.compile(p) for sec in SKATE10_LAYOUT.values() for _, (_, ps) in sec.items() for p in ps]


def wanted(tag: str) -> bool:
    return any(p.search(tag) for p in PATTERNS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--every", type=float, default=120.0)
    a = ap.parse_args()
    out = a.run / "_important"
    w = SummaryWriter(str(out))
    w.add_custom_scalars(SKATE10_LAYOUT)
    last: dict[str, int] = {}
    while True:
        for src in (a.run, a.run / "_probe"):
            if not src.is_dir():
                continue
            ea = EventAccumulator(str(src), size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ea.Tags().get("scalars", []):
                if not wanted(tag):
                    continue
                for e in ea.Scalars(tag):
                    if e.step > last.get(tag, -1):
                        w.add_scalar(tag, e.value, e.step)
                        last[tag] = e.step
        w.flush()
        time.sleep(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
