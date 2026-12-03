"""ONE command: the whole training from iteration 0 to the submitted final.pt.

    PY=/home/team8914/miniconda3/envs/dhav/bin/python      # conda env `dhav` (requirements.txt)
    $PY train/run_all.py              # resume: every finished step is skipped (its output exists)
    $PY train/run_all.py --dry        # print the plan and which steps are done
    $PY train/run_all.py --from-zero  # move every earlier output to logs/_previous_<ts>/ first, then run everything

Steps (each one's output is the next one's input; nothing is picked by hand):
  1. E2E pipeline S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V   (train/run_pipeline.py run, configs/pipeline.yaml)
     -> logs/pipeline/<stage>/{runs,gates,selected}; S4V's selected checkpoint = model_3000
  2. speed-6 chain on S4V's selected checkpoint (train/branches/launch_speedlane.sh, configs/branches/speed6_*.yaml,
     seed 42, task E2E-S4V, domain-randomisation ranges = S4V's carried ranges; docs/speed6/SPEED6_REBUILD.md):
       08 A2 (dash lane, cap 6.5, 400 it) -> 09 P (cap 6.5, 400) -> 10 stage1 (cap 6.5, 201; model_200 used) ->
       11 stage2 (cap 7.0, 400) -> 12 stage4 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       13 X2 (stage5 config, cap 7.0, 400 it, warm start + KL anchor 0.3 = stage4 model_399, every command)
  3. 14 action-std reduction of X2 (docs/handover/e2e_live/STD_CONVERGENCE.md 4B, "convergence v2"; organisers: mean action std < 0.3):
     train/branches/launch_conv2.sh, X2's training env (stage5 config, task E2E-S4V, cap 7.0), anchor = X2 (scale =
     current std), entropy 0, std annealed to 0.25 over 700 it, 1000 it in total, exploration noise moved into the
     environment (perturb 1.0), seed 42. -> logs/speed6/14_x2_std
     Every training step -> logs/speed6/<NN_stage>/{runs (tfevents, params), selected (checkpoint used next), train.log}
  4. evaluation of the final checkpoint (train/branches/eval_speed6.py: the S4V gate (deploy audit, speed probe,
     Terrain.py 144 runs, slope battery), 288-run screen, speed probe 5.5-7.0 m/s x 0/10 kg, wheel-contact probe,
     torque RMS probe) -> logs/speed6/eval/x2_std; summary for the guidelines (speed, CoT, push recovery, payload)
     -> logs/eval/EVALUATION.md
  5. export: scripts/export_deploy.py (clamp vx -1.5..7.0 / vy 1 / wz 1.5, lateral envelope 2.943, heading hold k 2.0, zero-command wheel lock) -> final.pt +
     deploy.yaml at the root and in submission/; runners/policy.py + scripts/export_final.py --check
  6. one continuous TensorBoard run S0 -> std reduction: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum
Every step appends to logs/run_all.log. Reproducible = the same procedure from this one command, not bit-identical
(GPU nondeterminism). Leg motor = the posted o40 curve (`xterra2026`) everywhere; nothing is committed or pushed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
LOG = REPO / "logs" / "run_all.log"
TB = REPO / "logs" / "him_rsl_rl" / "mjlab" / "e2e" / "dhav1w"
SP6 = REPO / "logs" / "speed6"
CAP = 7.0
CARRIED = "logs/pipeline/S4V/carried_ranges.json"
# (dir, run name, config, cap, iterations, checkpoint used next, warm from, anchor ref, anchor cmd max)
CHAIN = (
    ("08_A2", "branch_speed6_A2", "configs/branches/speed6_dash_lane.yaml", 6.5, 400, 399, "S4V", "S4V", "5.5"),
    ("09_P", "branch_speed6_P", "configs/branches/speed6_P.yaml", 6.5, 400, 399, "08_A2", "S4V", "5.5"),
    ("10_stage1", "branch_speed6_stage1", "configs/branches/speed6_stage1.yaml", 6.5, 201, 200, "09_P", "S4V", "5.5"),
    ("11_stage2", "branch_speed6_stage2", "configs/branches/speed6_stage2.yaml", 7.0, 400, 399, "10_stage1", "S4V", "5.5"),
    ("12_stage4", "branch_speed6_stage4", "configs/branches/speed6_stage4.yaml", 7.0, 400, 399, "11_stage2", "S4V", "5.5"),
    ("13_x2_anchor399", "branch_speed6_x2_anchor399", "configs/branches/speed6_stage5.yaml", 7.0, 400, 399, "12_stage4",
     "12_stage4", ""),
)
STD = {"dir": "14_x2_std", "run": "branch_conv2_x2", "from": "13_x2_anchor399", "config": "configs/branches/speed6_stage5.yaml",
       "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", "anneal": 700, "iters": 1000, "beta": 0.3, "perturb": 1.0}
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", "7.0", "--heading-hold", "2.0"]   # user 2026-12-03: heading hold k 2.0; clamp = trained range


def log(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd: list, out: Path | None = None, env: dict | None = None) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    f = open(out, "a") if out else None
    try:
        return subprocess.call([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT if f else None,
                               env={**os.environ, **(env or {})})
    finally:
        if f:
            f.close()


def sha(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def s4v_selected() -> Path | None:
    p = sorted(glob.glob(str(REPO / "logs/pipeline/S4V/selected/model_*.pt")))
    return Path(p[-1]) if p else None


def ckpt_of(tag: str) -> Path | None:
    if tag == "S4V":
        return s4v_selected()
    p = sorted((SP6 / tag / "selected").glob("model_*.pt"))
    return p[-1] if p else None


def collect(run: str, dest: Path, used: int, log_file: Path) -> Path:
    """Copy a finished run (tfevents, params, the checkpoint used next + its params, console log) into its folder."""
    src = sorted(TB.glob(f"*_{run}"))[-1]
    r = dest / "runs" / src.name
    r.mkdir(parents=True, exist_ok=True)
    for ev in src.glob("events.out.tfevents.*"):
        shutil.copy2(ev, r / ev.name)
    if (r / "params").exists():
        shutil.rmtree(r / "params")
    shutil.copytree(src / "params", r / "params")
    (dest / "selected").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / f"model_{used}.pt", dest / "selected" / f"model_{used}.pt")
    if not (dest / "selected" / "params").exists():   # the exporter reads params/ next to the checkpoint
        shutil.copytree(src / "params", dest / "selected" / "params")
    if log_file.exists():
        shutil.copy2(log_file, dest / "train.log")
    return dest / "selected" / f"model_{used}.pt"


def step_pipeline(dry: bool) -> bool:
    if s4v_selected():
        log(f"[1 pipeline] done: S4V selected {s4v_selected().relative_to(REPO)}")
        return True
    if dry:
        log("[1 pipeline] TODO: train/run_pipeline.py run (S0 -> S4V)")
        return False
    rc = sh([PY, "train/run_pipeline.py", "run"], REPO / "logs" / "run_all_pipeline.log")
    if not s4v_selected():
        raise SystemExit(f"[1 pipeline] FAILED (rc {rc}): no logs/pipeline/S4V/selected/model_*.pt")
    return True


def step_chain(dry: bool) -> None:
    for tag, run, cfg, cap, iters, used, warm, anchor, cmax in CHAIN:
        if ckpt_of(tag):
            log(f"[2 speed-6] {tag} done: {ckpt_of(tag).relative_to(REPO)}")
            continue
        if dry:
            log(f"[2 speed-6] TODO {tag}: {run} cfg {cfg} cap {cap} {iters} it, warm {warm}, anchor {anchor} <= {cmax or 'all'}")
            continue
        w, a = ckpt_of(warm), ckpt_of(anchor)
        if w is None or a is None:
            raise SystemExit(f"[2 speed-6] {tag}: missing warm start / anchor ({warm}, {anchor})")
        lf = SP6 / f"{run}.train.log"
        lf.parent.mkdir(parents=True, exist_ok=True)
        sh(["bash", "train/branches/launch_speedlane.sh", run, cfg, a.relative_to(REPO), "0.3", cmax, iters, f"{cap:g}",
            w.relative_to(REPO)], lf)
        if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
            raise SystemExit(f"[2 speed-6] {tag} FAILED: no model_{used}.pt (see {lf})")
        p = collect(run, SP6 / tag, used, lf)
        log(f"[2 speed-6] {tag} done: {p.relative_to(REPO)} sha {sha(p)[:12]}")


def step_std(dry: bool) -> Path | None:
    D, last = SP6 / STD["dir"], STD["iters"] - 1
    if ckpt_of(STD["dir"]):
        log(f"[3 std] done: {ckpt_of(STD['dir']).relative_to(REPO)}")
        return ckpt_of(STD["dir"])
    if dry:
        log(f"[3 std] TODO: launch_conv2.sh on {STD['from']} ({STD})")
        return None
    x2 = ckpt_of(STD["from"])
    lf = SP6 / f"{STD['run']}.train.log"
    sh(["bash", "train/branches/launch_conv2.sh", STD["run"], x2.relative_to(REPO), STD["config"], STD["task"],
        f"{CAP:g}", CARRIED, STD["anneal"], STD["iters"], STD["beta"], STD["perturb"]], lf)
    if not sorted(TB.glob(f"*_{STD['run']}/model_{last}.pt")):
        raise SystemExit(f"[3 std] FAILED: no model_{last}.pt (see {lf})")
    p = collect(STD["run"], D, last, lf)
    log(f"[3 std] done: {p.relative_to(REPO)} sha {sha(p)[:12]}")
    return p


def mean_std_last(run_dir: Path) -> float | None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    vals = []
    for f in sorted(run_dir.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        if "Policy/mean_std" in ea.Tags().get("scalars", []):
            vals += [(e.step, e.value) for e in ea.Scalars("Policy/mean_std")]
    return max(vals)[1] if vals else None


def write_evaluation(ck: Path, ev: Path) -> None:
    """logs/eval/EVALUATION.md (guidelines section 2: speed, CoT, push recovery, payload) from the evaluation files."""
    out = REPO / "logs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    gate = sorted(ev.glob("S4V/gates/*/gate.json"))[-1].parent
    a = json.load(open(gate / "audit" / "audit.json"))
    res = a["results"]
    probe = json.load(open(ev / "speedprobe_hi.json"))
    rows = json.load(open(ev / "terrain288.json"))
    sp = {f"{float(r['v_cmd']):g}@{float(r['kg']):g}": float(r["vx_mean"]) for r in probe}
    std = mean_std_last(sorted((ck.parent.parent / "runs").glob("*"))[-1])
    falls = sum(1 for r in rows if r["fell"])
    corner = {}
    for r in rows:
        sx, sy = r["dr"]["corner"]
        c = ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")
        corner.setdefault(c, [0, 0])
        corner[c][1] += 1
        corner[c][0] += bool(r["fell"])
    L = ["# Evaluation of final.pt (simulation, official leg curve `xterra2026`)", "",
         f"Checkpoint `{ck.relative_to(REPO)}` (X2 + action-std reduction); final mean action std "
         f"**{std:.3f}** (organisers' guideline < 0.3). Files: `{ev.relative_to(REPO)}`.", "",
         "## Speed (flat ground, speed probe, final.pt unclamped)", "", "| command m/s | 0 kg | 10 kg |", "|---|---|---|"]
    for c in (5.5, 6.0, 6.5, 7.0):
        L.append(f"| {c:g} | {sp.get(f'{c:g}@0', float('nan')):.2f} | {sp.get(f'{c:g}@10', float('nan')):.2f} |")
    for s in ("top_speed_0kg", "top_speed_10kg"):
        if s in res:
            L.append(f"\nAudit `{s}` (ramp to 8 m/s): mean {res[s]['vx_mean']:.2f} m/s, peak "
                     f"{res[s].get('top_speed_mps', float('nan')):.2f} m/s.")
    L += ["", "## Cost of transport (mechanical, deploy audit)", "", "| scenario | CoT |", "|---|---|"]
    for s in ("fwd_4mps", "fwd_5mps", "top_speed_0kg", "top_speed_10kg"):
        if s in res and res[s].get("cot_mech") is not None:
            L.append(f"| {s} | {res[s]['cot_mech']:.3f} |")
    L += ["", "## Push recovery (250 N pushes / kicks, deploy audit)", "", "| scenario | fell |", "|---|---|"]
    for s in sorted(k for k in res if k.startswith(("push", "kick", "stand_push"))):
        L.append(f"| {s} | {'yes' if res[s].get('fell') else 'no'} |")
    L += ["", "## Payload (10 kg at the four corners, Terrain.py broad screen, seeds 200-295, 288 runs)", "",
          f"Falls {falls}/288.", "", "| payload corner | falls / runs |", "|---|---|"]
    for c, (k, n) in sorted(corner.items()):
        L.append(f"| {c} | {k}/{n} |")
    L += ["", f"Deploy audit: {sum(c['pass'] for c in a['checks'])}/{len(a['checks'])} checks pass."]
    (out / "EVALUATION.md").write_text("\n".join(L) + "\n")
    for f in (gate / "audit" / "audit.json", ev / "speedprobe_hi.json", ev / "terrain288.json"):
        shutil.copy2(f, out / f.name)
    log(f"[4 eval] logs/eval/EVALUATION.md written (std {std:.3f}, falls {falls}/288)")


def step_eval(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_speed6.py on the std-reduced checkpoint -> logs/eval")
        return
    ev = SP6 / "eval" / "x2_std"
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_speed6.py", ck, "x2_std"], SP6 / "eval" / "x2_std.log")
    write_evaluation(ck, ev)


def step_export(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[5 export] TODO")
        return
    out = SP6 / STD["dir"] / "export"
    flags = subprocess.run([PY, "train/run_pipeline.py", "export-flags"], cwd=REPO, capture_output=True,
                           text=True).stdout.split()
    if sh([PY, "scripts/export_deploy.py", ck, "--out", out, *EXPORT_FLAGS, *flags]):
        raise SystemExit("[5 export] FAILED")
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(out / f, REPO / f)
    for f in ("final.pt", "deploy.yaml", "agent.yaml", "final_weights.pt"):
        if (out / f).exists():
            shutil.copy2(out / f, REPO / "submission" / f)
    sh([PY, "runners/policy.py", "final.pt"])
    sh([PY, "scripts/export_final.py", "--check", "final.pt"])
    log(f"[5 export] final.pt = {ck.relative_to(REPO)} (sha {sha(REPO / 'final.pt')[:12]})")


def step_tensorboard(dry: bool) -> None:
    if dry:
        log("[6 tensorboard] TODO: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum")
        return
    sh([PY, "train/branches/tb_sync_final.py"])


def from_zero() -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = REPO / "logs" / f"_previous_{ts}"
    for p in ("pipeline", "speed6", "eval", "tensorboard", "him_rsl_rl"):
        if (REPO / "logs" / p).exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(REPO / "logs" / p), str(dst / p))
    (REPO / "logs" / "pipeline").mkdir(parents=True, exist_ok=True)
    log(f"[from-zero] earlier outputs moved to {dst.relative_to(REPO)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--from-zero", action="store_true")
    a = ap.parse_args()
    if a.from_zero and not a.dry:
        from_zero()
    log(f"[run_all] start (dry {a.dry})")
    step_pipeline(a.dry)
    step_chain(a.dry)
    ck = step_std(a.dry)
    step_eval(ck, a.dry)
    step_export(ck, a.dry)
    step_tensorboard(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
