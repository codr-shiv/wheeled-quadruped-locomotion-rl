"""TensorBoard of this folder: S0 -> S4V exactly as the pipeline's view (train/eval/tb_sync.py, unchanged), then the
speed-6 stages A2 -> P -> stage1 -> stage2 -> stage4 on the same continuous x axis (docs/speed6/SPEED6_REBUILD.md).

The pipeline's own tb_sync code does all the work (same curves, same warm-up rule, same Gate/... curves, same
custom-scalars layout). Only its inputs are extended:
  * stage runs: S0..S4V from logs/pipeline/state.json, with the run dirs read from THIS folder's copies
    (logs/him_rsl_rl/...), then each speed-6 stage's run dir (logs/him_rsl_rl/.../*_branch_speed6_<stage>);
  * gates: S0..S4V from logs/pipeline/<stage>/gates (copied), speed-6 gates from logs/speed6/eval/<stage>_m<N>/S4V/
    gates/<N> (the same run_pipeline gate), exposed through logs/speed6/tbpipe/ (symlinks only);
  * Pipeline/stage: S4V = 7, then V6A2 8, V6P 9, V6S1 10, V6S2 11, V6S4 12, V6S5 13 (stage 5 = stage 4 + more tall obstacles; stage 3 = the doc's ablation, not run);
  * S4V is cut at its selected checkpoint (logs/pipeline/S4V/selected/model_3000.pt; user 2026-12-02 "Yes, cut at
    3000"): training curves and gates after iteration 3000 are left out, so the speed-6 chain, which warm-starts from
    model_3000, begins where its parent was saved. S0-S4T are shown as in the pipeline's own view.
Output: logs/tensorboard/pipeline (this folder).  Usage: tb_sync_speed6.py [--loop 120]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "eval"))
import tb_sync as T  # noqa: E402

PIPE_SRC = REPO / "logs" / "pipeline"
TB = REPO / "logs" / "him_rsl_rl" / "mjlab" / "e2e" / "dhav1w"
VPIPE = REPO / "logs" / "speed6" / "tbpipe"
EVAL = REPO / "logs" / "speed6" / "eval"
BASE_STAGES = ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V")
SPEED6 = (("V6A2", "A2"), ("V6P", "P"), ("V6S1", "stage1"), ("V6S2", "stage2"), ("V6S4", "stage4"), ("V6S5", "stage5"))   # stage 3 = doc ablation, not run

T.STAGES = BASE_STAGES + tuple(t for t, _ in SPEED6)
T.PIPE = VPIPE
T.OUT = REPO / "logs" / "tensorboard" / "pipeline"
T.CURSOR = T.OUT / "_cursor.json"
T.HINT["Pipeline/stage"] = "stage index (S0..S4 = 0..4, S4S 5, S4T 6, S4V 7; speed-6: A2 8, P 9, stage1 10, stage2 11, stage4 12, stage5 13)"


def _local(p: str) -> Path:
    """A run dir recorded in state.json (absolute path of the original checkout) -> this folder's copy."""
    q = Path(p)
    parts = q.parts
    i = parts.index("logs")
    return REPO.joinpath(*parts[i:])


CUT = {"S4V": int(next((PIPE_SRC / "S4V" / "selected").glob("model_*.pt")).stem.split("_")[1])}


def _virtual_pipe() -> None:
    VPIPE.mkdir(parents=True, exist_ok=True)
    for s in BASE_STAGES:
        link = VPIPE / s
        if s in CUT:   # only the gates up to the cut, as symlinks
            d = link / "gates"
            d.mkdir(parents=True, exist_ok=True)
            for g in (PIPE_SRC / s / "gates").glob("*"):
                if g.name.isdigit() and int(g.name) <= CUT[s] and not (d / g.name).exists():
                    os.symlink(os.path.relpath(g, d), d / g.name)
            continue
        if not link.exists():
            os.symlink(os.path.relpath(PIPE_SRC / s, VPIPE), link)
    for tag, name in SPEED6:
        for ev in sorted(EVAL.glob(f"{name}_m*")):
            n = ev.name.split("_m")[-1]
            g = ev / "S4V" / "gates" / n
            if not (g / "gate.json").exists():
                continue
            d = VPIPE / tag / "gates"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / n).exists():
                os.symlink(os.path.relpath(g, d), d / n)


def _stage_runs() -> list[tuple[str, list[Path], int | None]]:
    st = json.load(open(PIPE_SRC / "state.json"))["stages"]
    out = []
    for tag in BASE_STAGES:
        dirs = [_local(d) for d in st.get(tag, {}).get("run_dirs", [])]
        dirs = [d for d in dirs if d.exists()]
        if dirs:
            out.append((tag, dirs, CUT.get(tag)))
    for tag, name in SPEED6:
        dirs = sorted(TB.glob(f"*_branch_speed6_{name}"))
        if dirs:
            out.append((tag, dirs, None))
    return out


T._stage_runs = _stage_runs
_sync = T.sync


def sync() -> int:
    _virtual_pipe()
    return _sync()


T.sync = sync

if __name__ == "__main__":
    raise SystemExit(T.main())
