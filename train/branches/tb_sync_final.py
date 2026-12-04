"""ONE continuous TensorBoard run from S0 iteration 0 through X2 -> m4_300 -> m5_300 -> hi7_299 -> robustness fine-tune -> speed fine-tune (-> conv2)
(logs/tensorboard/curriculum). The pipeline's own train/eval/tb_sync.py does all the work (same curves, same warm-up
rule, same Gate/... curves, same custom-scalars layout); only its inputs are set here:
  * S0 .. S4V: the pipeline's runs (logs/pipeline/state.json -> logs/pipeline/<stage>/runs/<run>), each cut at its
    SELECTED checkpoint (S0 6000, S1 500, S2 1500, S3 1500, S4 1500, S4S 1000, S4T 1500, S4V 3000): the checkpoint
    the next stage started from; the iterations each stage trained after it are not on the path;
  * the speed-6 & wheel-limit chain, each cut at the checkpoint the next stage started from: A2 (m399) -> P (m399) ->
    stage1 (m200) -> stage2 (m399) -> stage4 (m399) -> X2 (m399) -> m4 (m4_300, wheel 35 -> 33-35 rad/s) ->
    m5 (m5_300, held [33, 35] rad/s polish) -> hi7 (hi7_299, cap 7.0) -> fine-tune (robustmaxnew winner lineage) -> optional conv2 action-std reduction;
  * Gate/... points: pipeline gates (S0-S4V) and the evaluation gate of each path checkpoint (logs/speed6/eval/...,
    logs/speed6/<NN>/eval), plus flat speed at cmd 6.0 / 6.5 / 7.0 from the evaluations' speedprobe_hi.json;
Pipeline/stage: S0..S4 = 0..4, S4S 5, S4T 6, S4V 7, A2 8, P 9, stage1 10, stage2 11, stage4 12, X2 13,
wheel_m4 14, wheel_m5 15, hi7 16, robustness fine-tune 17 and speed fine-tune 18 (one piece per winner-lineage segment), conv2 19.
x axis = cumulative iteration. usage: tb_sync_final.py [--loop 120]   (rebuilds from scratch when run without --loop)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))   # this repo's xterra_loco, not the env's editable install (another worktree)
sys.path.insert(0, str(REPO / "train" / "eval"))
import tb_sync as T  # noqa: E402

PIPE_SRC = REPO / "logs" / "pipeline"
SP6 = REPO / "logs" / "speed6"
EVAL6 = SP6 / "eval"
VPIPE = REPO / "logs" / "_tb_pipe"          # symlinks only, outside the TensorBoard logdir, not tracked
BASE = ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V")
# (TB tag, logs/speed6 folder, cut = the checkpoint used next, evaluation folders (eval tag prefix))
CHAIN = (("V6A2", "08_A2", 399, "A2"), ("V6P", "09_P", 399, "P"), ("V6S1", "10_stage1", 200, "stage1"),
         ("V6S2", "11_stage2", 399, "stage2"), ("V6S4", "12_stage4", 399, "stage4"),
         ("X2", "13_x2_anchor399", 399, "x2"), ("WM4", "14_wheel_m4", None, "wheel_m4"),
         ("WM5", "15_wheel_m5", None, "wheel_m5"), ("HI7", "16_wheel_m5_hi7", None, "wheel_m5_hi7"),
         ("FT", "17_finetune", None, "finetune"), ("FTS", "18_speedtune", None, "speedtune"),
         ("CONV2", "19_conv2", None, "conv2"))


def _selected(folder: str) -> int | None:
    p = sorted((SP6 / folder / "selected").glob("model_*.pt"))
    return int(p[-1].stem.split("_")[1]) if p else None


CHAIN = tuple((t, f, c if c is not None else _selected(f), e) for t, f, c, e in CHAIN)
# every pipeline stage is cut at its SELECTED checkpoint (the one the next stage warm-started from); the stages kept
# training after it until their exit rule, and those iterations are not on the path
CUT = {s: int(Path(json.load(open(PIPE_SRC / "state.json"))["stages"][s]["selected"]).stem.split("_")[1]) for s in BASE}

T.STAGES = BASE + tuple(c[0] for c in CHAIN)
T.PIPE = VPIPE
T.OUT = REPO / "logs" / "tensorboard" / "curriculum"
T.CURSOR = T.OUT / "_cursor.json"
T.HINT["Pipeline/stage"] = ("stage index (S0..S4 = 0..4, S4S 5, S4T 6, S4V 7; speed-6: A2 8, P 9, stage1 10, stage2 11, "
                            "stage4 12, X2 13; wheel_m4 14, wheel_m5 15, hi7 16, fine-tune 17, speed fine-tune 18, conv2 19)")
T.IMPORTANT = tuple(T.IMPORTANT) + ("Curriculum/wheel_limit/frac", "Curriculum/wheel_limit/w_lo",
                                    "Curriculum/wheel_limit/w_hi")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() and src.exists():
        os.symlink(src.resolve(), dst)


def _virtual_pipe() -> None:
    for s in BASE:
        for g in (PIPE_SRC / s / "gates").glob("*"):
            if g.name.isdigit() and int(g.name) <= CUT[s]:
                _link(g, VPIPE / s / "gates" / g.name)
    for tag, folder, cut, ev in CHAIN:
        gates = [e / "S4V" / "gates" / e.name.split("_m")[-1] for e in EVAL6.glob(f"{ev}_m*")
                 if e.name.split("_m")[-1].isdigit()]
        gates += list((SP6 / folder / "eval" / "S4V" / "gates").glob("*")) + list((EVAL6 / ev / "S4V" / "gates").glob("*"))
        for g in gates:
            if g.name.isdigit() and cut is not None and int(g.name) <= cut and (g / "gate.json").exists():
                _link(g, VPIPE / tag / "gates" / g.name)


def _stage_runs():
    st = json.load(open(PIPE_SRC / "state.json"))["stages"]
    out = []
    for tag in BASE:
        dirs = [PIPE_SRC / tag / "runs" / Path(d).name for d in st.get(tag, {}).get("run_dirs", [])]
        dirs = [d for d in dirs if d.exists()]
        if dirs:
            out.append((tag, dirs, CUT[tag]))
    for tag, folder, cut, _ in CHAIN:
        dirs = sorted((SP6 / folder / "runs").glob("*"))
        if tag in ("FT", "FTS"):   # fine-tunes: the winner's segments in order, each cut at the checkpoint it passed on
            for d in dirs:   # runs/NN_rRR_mM/segment.json (train/run_all.py step_finetune)
                seg = json.load(open(d / "segment.json"))
                out.append((f"{tag}_{d.name}", [d], int(seg["cut"])))
            continue
        if dirs and cut is not None:   # only stages on the path (a checkpoint was selected)
            out.append((tag, dirs[-1:], cut))
    return out


HI_CMDS = (6.0, 6.5, 7.0)   # flat speed at the speed-6 commands (the gate's own probe stops at 5.5)
T.IMPORTANT = tuple(T.IMPORTANT) + tuple(f"Gate/flat_speed_mps/cmd{c:g}_{kg}kg" for c in HI_CMDS for kg in (0, 10)
                                         if f"Gate/flat_speed_mps/cmd{c:g}_{kg}kg" not in T.IMPORTANT)
_gate_scalars = T._gate_scalars


def gate_scalars(gdir: Path) -> dict:
    s = _gate_scalars(gdir)
    if not s:
        return s
    hi = Path(gdir).resolve().parents[2] / "speedprobe_hi.json"
    try:
        for r in json.load(open(hi)):
            if any(abs(float(r["v_cmd"]) - c) < 1e-6 for c in HI_CMDS):
                s[f"Gate/flat_speed_mps/cmd{float(r['v_cmd']):g}_{int(r['kg'])}kg"] = float(r["vx_mean"])
    except Exception:  # noqa: BLE001
        pass
    return s


_run_scalars = T._scalars


def _wheel_event(run_dir: Path) -> dict | None:
    """The run's own wheel_max_speed reset-event params (params/env.yaml), or None (stage before the wheel limit)."""
    f = Path(run_dir) / "params" / "env.yaml"
    if not f.exists():
        return None
    lines = f.read_text().splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "wheel_max_speed:":
            p = {}
            for x in lines[i + 3:i + 12]:
                k, _, v = x.strip().partition(": ")
                if k in ("steps_per_iter", "anneal_iters", "w_start", "w_lo_end", "w_hi_end"):
                    p[k] = float(v)
            return p if len(p) == 5 else None
    return None


def run_scalars(run_dir: Path) -> dict:
    """+ Curriculum/wheel_limit/{w_lo,w_hi,frac}: the wheel top-speed band each iteration trained with, recomputed
    exactly from the run's logged event params with the training code's own wheel_band_at_step (not logged live)."""
    out = _run_scalars(run_dir)
    p = _wheel_event(run_dir)
    its = sorted({it for it, _ in out.get("Train/mean_reward", [])})
    if p and its:
        from xterra_loco.mjlab.tasks.velocity.mdp.speed6_terms import wheel_band_at_step
        for it in its:
            lo, hi, fr = wheel_band_at_step(it * int(p["steps_per_iter"]), int(p["steps_per_iter"]),
                                            int(p["anneal_iters"]), p["w_start"], p["w_lo_end"], p["w_hi_end"])
            for k, v in (("w_lo", lo), ("w_hi", hi), ("frac", fr)):
                out.setdefault(f"Curriculum/wheel_limit/{k}", []).append((it, v))
    return out


T._scalars = run_scalars
T._gate_scalars = gate_scalars
T._stage_runs = _stage_runs
_sync = T.sync


def sync() -> int:
    _virtual_pipe()
    return _sync()


T.sync = sync

if __name__ == "__main__":
    if "--loop" not in sys.argv:   # one-shot = a clean rebuild into a single event file
        shutil.rmtree(T.OUT, ignore_errors=True)
        shutil.rmtree(VPIPE, ignore_errors=True)
    raise SystemExit(T.main())
