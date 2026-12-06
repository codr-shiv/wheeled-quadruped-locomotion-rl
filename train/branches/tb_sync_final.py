"""ONE continuous TensorBoard run from S0 iteration 0 through SX -> SW1_300 -> SW2_300 -> S70_299 -> S75_300 -> FT1_300
-> C75 (logs/tensorboard/curriculum). The pipeline's own train/eval/tb_sync.py does all the work (same curves, same warm-up
rule, same Gate/... curves, same custom-scalars layout); only its inputs are set here:
  * S0 .. S4V: the pipeline's runs (logs/pipeline/state.json -> logs/pipeline/<stage>/runs/<run>), each cut at its
    SELECTED checkpoint (S0 6000, S1 500, S2 1500, S3 1500, S4 1500, S4S 1000, S4T 1500, S4V 3000): the checkpoint
    the next stage started from; the iterations each stage trained after it are not on the path;
  * the speed-6 & wheel-limit chain, each cut at the checkpoint the next stage started from: S5A (m399) -> S5P (m399) ->
    S6 (m200) -> S7 (m399) -> S8 (m399) -> SX (m399) -> SW1 (SW1_300, wheel 35 -> 33-35 rad/s) ->
    SW2 (SW2_300, held [33, 35] rad/s polish) -> S70 (S70_299, cap 7.0) -> S75 (S75_300, cap 7.5) -> FT1 (fine-tune on
    S75_300, logs/finetune/FT1) -> C75 (action-std convergence of FT1_300, method B, logs/convergence/C75, cut at its
    automatically chosen checkpoint = final.pt); a stage enters once its checkpoint is selected
    (logs/speed6/<NN>/selected, logs/finetune/<FT>/selected, logs/convergence/C75/selected). FT1's event file is rebuilt from its console log
    (train/branches/tb_from_console.py: every printed scalar; GPU3's own event file was not kept);
  * Gate/... points: pipeline gates (S0-S4V) and the evaluation gate of each path checkpoint (logs/speed6/eval/...,
    logs/speed6/<NN>/eval, FT1: GPU3's gate 300 in logs/finetune/FT1/gpu3_r01_m1/eval), plus flat speed at cmd
    6.0 / 6.5 / 7.0 from the evaluations' speedprobe_hi.json;
Pipeline/stage: S0..S4 = 0..4, S4S 5, S4T 6, S4V 7, S5A 8, S5P 9, S6 10, S7 11, S8 12, SX 13,
SW1 14, SW2 15, S70 16, S75 17, FT1 18, C75 19.
Convergence curves (C75; also present in every KL-anchored stage before it): Loss/anchor (method B: rises ~10x during
the anneal), Loss/std_schedule_mean (the std schedule, 0.25 from it 1000), Loss/act_perturb_sigma (the policy noise
moved into the environment: 0.12 -> ~1.84), Policy/std_min / std_max (every dimension 0.25 from it 1000).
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
FTD = REPO / "logs" / "finetune"
CVD = REPO / "logs" / "convergence"
EVAL6 = SP6 / "eval"
VPIPE = REPO / "logs" / "_tb_pipe"          # symlinks only, outside the TensorBoard logdir, not tracked
BASE = ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V")
# (TB tag, logs/speed6 folder, cut = the checkpoint used next, evaluation folders (eval tag prefix))
CHAIN = (("S5A", "08_S5A", 399, "S5A"), ("S5P", "09_S5P", 399, "S5P"), ("S6", "10_S6", 200, "S6"),
         ("S7", "11_S7", 399, "S7"), ("S8", "12_S8", 399, "S8"),
         ("SX", "13_SX", 399, "SX"), ("SW1", "14_SW1", None, "SW1"),
         ("SW2", "15_SW2", None, "SW2"), ("S70", "16_S70", None, "S70"),
         ("S75", "17_S75", None, "S75"), ("FT1", "FT1", None, "FT1"), ("C75", "C75", None, "C75"))


def _dir(folder: str) -> Path:
    if folder == "C75":
        return CVD / folder
    return FTD / folder if folder.startswith("FT") else SP6 / folder


def _selected(folder: str) -> int | None:
    p = sorted((_dir(folder) / "selected").glob("model_*.pt"))
    return int(p[-1].stem.split("_")[1]) if p else None


CHAIN = tuple((t, f, c if c is not None else _selected(f), e) for t, f, c, e in CHAIN)
# every pipeline stage is cut at its SELECTED checkpoint (the one the next stage warm-started from); the stages kept
# training after it until their exit rule, and those iterations are not on the path
CUT = {s: int(Path(json.load(open(PIPE_SRC / "state.json"))["stages"][s]["selected"]).stem.split("_")[1]) for s in BASE}

T.STAGES = BASE + tuple(c[0] for c in CHAIN)
T.PIPE = VPIPE
T.OUT = REPO / "logs" / "tensorboard" / "curriculum"
T.CURSOR = T.OUT / "_cursor.json"
T.HINT["Pipeline/stage"] = ("stage index (S0..S4 = 0..4, S4S 5, S4T 6, S4V 7; speed-6: S5A 8, S5P 9, S6 10, S7 11, "
                            "S8 12, SX 13; SW1 14, SW2 15, S70 16, S75 17; fine-tune FT1 18; convergence C75 19)")
CONV_TAGS = ("Loss/anchor", "Loss/std_schedule_mean", "Loss/act_perturb_sigma", "Policy/std_min", "Policy/std_max")
T.IMPORTANT = tuple(T.IMPORTANT) + tuple(t for t in CONV_TAGS if t not in T.IMPORTANT)
T.HINT["Policy/mean_std"] = "slowly DOWN, no blow-up; C75: geometric to 0.25 at its iteration 1000, then held"
T.HINT["Loss/std_schedule_mean"] = "C75 only: the std schedule (geometric to 0.25 over 1000 it, then held)"
T.HINT["Loss/act_perturb_sigma"] = "C75 only: environment action noise sqrt(s0^2 - s^2), UP 0.12 -> ~1.84, then flat"
T.HINT["Loss/anchor"] = "small; C75 (method B, beta 0.3): rises ~10x during the anneal, flat or lower in the hold"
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
        gates += list((_dir(folder) / "eval" / "S4V" / "gates").glob("*")) + list((EVAL6 / ev / "S4V" / "gates").glob("*"))
        gates += list(_dir(folder).glob("gpu3_*/eval/S4V/gates/*"))   # FT stages trained on GPU3: their own gate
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
        dirs = sorted((_dir(folder) / "runs").glob("*"))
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
