"""ONE continuous TensorBoard run from S0 to the speedmax search's current best (user 2026-12-03: "build the single
continuous tensorboard run").

The pipeline's own train/eval/tb_sync.py does all the work (same curves, warm-up rule, Gate/... curves, custom-scalars
layout); only its inputs are set here (as train/branches/tb_sync_speed6.py does for the speed-6 view):
  * S0 .. S4V: the pipeline's run dirs (logs/pipeline/state.json), read from this repository's tracked copies
    logs/pipeline/<stage>/runs, S4V cut at its selected model_3000 (its iterations after 3000 were not used);
  * the speed-6 chain X2 was trained from, each cut at the checkpoint the next stage warm-started from:
    A2 (m399) -> P (m399) -> stage1 (m200) -> stage2 (m399) -> stage4 (m399) -> X2 = branch_speed6_x2_anchor399
    (m399, the speedmax REF); read from logs/speed6/<NN_stage>/runs (copies of the original runs, 2026-12-03);
  * the speedmax segments of the CURRENT BEST's lineage (latest decided round's best, followed back through each
    instruction's parent to REF), each 0..500. When the best changes, the whole line is rebuilt (TensorBoard points
    cannot be replaced); the other members stay visible as their own runs (logdir `members`).
  * gates: S0-S4V from the pipeline, speed-6 stages and X2 from logs/speed6/eval/<tag>/S4V/gates/<N>,
    speedmax segments from hub rounds/rRR/mM/eval/S4V/gates/500 (all the same run_pipeline gate record).
Pipeline/stage: S4V 7, A2 8, P 9, stage1 10, stage2 11, stage4 12, X2 13, speedmax round r segment 13 + r.
Output: logs/tensorboard/speedmax/line (unit xt-speedmax-tbsync, every 120 s; TensorBoard xt-speedmax-tb :6008).
usage: tb_sync_speedmax.py [--loop 120]
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "eval"))
import tb_sync as T  # noqa: E402

PIPE_SRC = REPO / "logs" / "pipeline"                       # S0-S4V: tracked runs/<run> (events + params) per stage
SP6 = REPO / "logs" / "speed6"                              # speed-6 path: <NN_stage>/runs/<run>, eval/<tag>
EVAL6 = SP6 / "eval"
HUB = REPO / "logs" / "speedmax" / "hub"
ROOT = REPO / "logs" / "tensorboard" / "speedmax"
VPIPE = REPO / "logs" / "speedmax" / "tb_pipe"             # symlinks only; outside the TensorBoard logdir
BASE = ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V")
# (TB tag, run-dir suffix, cut = the checkpoint the next stage warm-started from, speed-6 eval tag prefix)
CHAIN = (("V6A2", "branch_speed6_A2", 399, "A2"), ("V6P", "branch_speed6_P", 399, "P"),
         ("V6S1", "branch_speed6_stage1", 200, "stage1"), ("V6S2", "branch_speed6_stage2", 399, "stage2"),
         ("V6S4", "branch_speed6_stage4", 399, "stage4"), ("X2", "branch_speed6_x2_anchor399", 399, "x2"))
ROUNDS = tuple(f"SM{r:02d}" for r in range(1, 21))
CUT_S4V = int(next((PIPE_SRC / "S4V" / "selected").glob("model_*.pt")).stem.split("_")[1])

T.STAGES = BASE + tuple(c[0] for c in CHAIN) + ROUNDS + ("CONV",)
T.PIPE = VPIPE
T.OUT = ROOT / "line"
T.CURSOR = T.OUT / "_cursor.json"
T.HINT["Pipeline/stage"] = ("stage index (S0..S4 = 0..4, S4S 5, S4T 6, S4V 7; speed-6: A2 8, P 9, stage1 10, stage2 11, "
                            "stage4 12, X2 13; speedmax round r of the current best's lineage: 13 + r)")


def _local(stage: str, p: str) -> Path:
    """state.json run dir -> this repository's tracked copy logs/pipeline/<stage>/runs/<run>."""
    return PIPE_SRC / stage / "runs" / Path(p).name


def lineage() -> list[dict]:
    """Segments REF -> current best (latest decided round), oldest first; [] before the first decision."""
    best = None
    for d in sorted((HUB / "rounds").glob("r[0-9][0-9]/decision.json")):
        b = json.load(open(d)).get("best")
        best = b or best
    out = []
    while best and best != "REF":
        r, m = int(best.split("/")[0][1:]), best.split("/")[1]
        M = HUB / "rounds" / f"r{r:02d}" / m
        ins, dn = json.load(open(M / "instruction.json")), json.load(open(M / "done.json"))
        out.append({"id": best, "round": r, "member": m, "run_dir": dn.get("run_dir"), "gate": M / "eval" / "S4V" /
                    "gates" / "500"})
        p = ins["parent"]
        best = "REF" if p["kind"] == "REF" else f"r{int(p['round']):02d}/{p['member']}"
    return out[::-1]


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() and src.exists():
        os.symlink(src, dst)


def _virtual_pipe(lin: list[dict]) -> None:
    VPIPE.mkdir(parents=True, exist_ok=True)
    for s in BASE:
        if s == "S4V":   # gates up to the cut only
            for g in (PIPE_SRC / s / "gates").glob("*"):
                if g.name.isdigit() and int(g.name) <= CUT_S4V:
                    _link(g, VPIPE / s / "gates" / g.name)
        else:
            _link(PIPE_SRC / s, VPIPE / s)
    for tag, _, cut, ev in CHAIN:
        for e in EVAL6.glob(f"{ev}_m*"):
            n = e.name.split("_m")[-1]
            if n.isdigit() and int(n) <= cut and (e / "S4V" / "gates" / n / "gate.json").exists():
                _link(e / "S4V" / "gates" / n, VPIPE / tag / "gates" / n)
    for k, seg in enumerate(lin):
        tag = seg.get("tag", f"SM{k + 1:02d}")
        if seg.get("gate") is not None and (seg["gate"] / "gate.json").exists():
            _link(seg["gate"], VPIPE / tag / "gates" / seg["gate"].name)


def _stage_runs_for(lin: list[dict]):
    st = json.load(open(PIPE_SRC / "state.json"))["stages"]
    out = []
    for tag in BASE:
        dirs = [d for d in (_local(tag, x) for x in st.get(tag, {}).get("run_dirs", [])) if d.exists()]
        if dirs:
            out.append((tag, dirs, CUT_S4V if tag == "S4V" else None))
    for tag, suffix, cut, _ in CHAIN:
        dirs = sorted(SP6.glob(f"[0-9][0-9]_*/runs/*_{suffix}"))
        if dirs:
            out.append((tag, dirs[-1:], cut))
    for k, seg in enumerate(lin):
        if seg["run_dir"] and Path(seg["run_dir"]).exists():
            out.append((seg.get("tag", f"SM{k + 1:02d}"), [Path(seg["run_dir"])], seg.get("cut", 500)))
    return out


# flat speed at cmd 6.0 / 6.5 / 7.0 (user 2026-12-03 "cmd 6 and 7 graphs too"): the gate's own probe stops at 5.5;
# the speed-6 / speedmax evaluations also ran speed_probe at 5.5-7.0 x 0 / 10 kg on the unclamped export
# (<eval>/speedprobe_hi.json, two levels above <eval>/S4V/gates/<N>). Same curve family Gate/flat_speed_mps/...
HI_CMDS = (6.0, 6.5, 7.0)
HI_TAGS = tuple(f"Gate/flat_speed_mps/cmd{c:g}_{kg}kg" for c in HI_CMDS for kg in (0, 10))
T.IMPORTANT = tuple(T.IMPORTANT) + tuple(t for t in HI_TAGS if t not in T.IMPORTANT)
_gate_scalars = T._gate_scalars


def gate_scalars(gdir: Path) -> dict[str, float]:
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


T._gate_scalars = gate_scalars
_sync = T.sync
CONV = REPO / "logs" / "convergence"
SEGS = REPO / "logs" / "speedmax" / "segments"


def candidate_lines() -> dict:
    """One continuous line per candidate (user 2026-12-03: "prepare for all 3 ... logs continuous"): S0 -> X2 ->
    the candidate's speedmax segments (logs/speedmax/segments/<rRR_mM>) -> its std convergence (logs/convergence/
    <name>, tag CONV, Pipeline/stage 34). Output logs/tensorboard/speedmax/cand_<name>/."""
    cf = CONV / "candidates.json"
    if not cf.exists():
        return {}
    out = {}
    for name, c in json.load(open(cf)).items():
        if name == "rules":
            continue
        lin = []
        for sid in c["segments"]:
            runs = sorted((SEGS / sid.replace("/", "_") / "runs").glob("*"))
            lin.append({"id": sid, "run_dir": runs[-1] if runs else None,
                        "gate": HUB / "rounds" / sid / "eval" / "S4V" / "gates" / "500"})
        runs = sorted((CONV / name / "runs").glob("*"))
        if runs:
            g = sorted((CONV / name / "eval" / "S4V" / "gates").glob("*"))
            lin.append({"id": f"conv:{name}", "tag": "CONV", "run_dir": runs[-1], "cut": 999,
                        "gate": g[-1] if g else None})
        out[f"cand_{name}"] = lin
    return out


def _sync_line(name: str, lin: list[dict]) -> int:
    global VPIPE
    out_dir = ROOT / name
    sig = [s["id"] + ("" if s.get("run_dir") else ":missing") for s in lin]
    sf = out_dir / "_lineage.json"
    old = json.load(open(sf)) if sf.exists() else None
    vp = VPIPE.parent / f"tb_pipe_{name}" if name != "line" else VPIPE
    if old is not None and old != sig:   # lineage changed: rebuild that line (points cannot be replaced)
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(vp, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(sig, open(sf, "w"))
    keep = VPIPE
    VPIPE = vp
    try:
        _virtual_pipe(lin)
        T.PIPE, T.OUT, T.CURSOR = vp, out_dir, out_dir / "_cursor.json"
        T._stage_runs = lambda: _stage_runs_for(lin)
        return _sync()
    finally:
        VPIPE = keep


def sync() -> int:
    n = _sync_line("line", lineage())          # the search's current best (live view)
    for name, lin in candidate_lines().items():
        n += _sync_line(name, lin)
    return n


T.sync = sync

if __name__ == "__main__":
    raise SystemExit(T.main())
