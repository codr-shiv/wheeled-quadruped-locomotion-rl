"""ONE command: the whole training from iteration 0 to the submitted final.pt.

    PY=/home/team8914/miniconda3/envs/dhav/bin/python      # conda env `dhav` (requirements.txt)
    $PY train/run_all.py              # resume: every finished step is skipped (its output exists)
    $PY train/run_all.py --dry        # print the plan and which steps are done
    $PY train/run_all.py --from-zero  # move every earlier output to logs/_previous_<ts>/ first, then run everything
    $PY train/run_all.py --export     # + evaluate the last step (C75) and export it to final.pt (user's call)

Stage names (user 2026-12-05): S0 .. S4V, S5A, S5P, S6, S7, S8, SX, SW1, SW2, S70, S75, E75, C75 (logs/STAGE_NAMES.md maps
them to the earlier names). The curriculum is S0 -> ... -> S75 -> E75 -> C75 (a launch-lane stage L75 on E75_399 was tried on 2026-12-05 and
dropped: discarded/l75_launch_lane_20261205/, discarded_logs/L75_*). The robustness fine-tunes on S70 / S75 and
the earlier action-std tests on S75 are off the path: code in discarded/finetune_after_hi75_20261205/, logs in
discarded_logs/ (kept, not deleted).

Steps (each one's output is the next one's input; nothing is picked by hand):
  1. E2E pipeline S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V   (train/run_pipeline.py run, configs/pipeline.yaml)
     -> logs/pipeline/<stage>/{runs,gates,selected}; S4V's selected checkpoint = model_3000
  2. speed-6 chain on S4V's selected checkpoint (train/branches/launch_speedlane.sh, configs/branches/<STAGE>.yaml,
     seed 42, task E2E-S4V, domain-randomisation ranges = S4V's carried ranges; docs/speed6/SPEED6_REBUILD.md):
       08 S5A (dash lane, cap 6.5, 400 it) -> 09 S5P (cap 6.5, 400) -> 10 S6 (cap 6.5, 201; model_200 used) ->
       11 S7 (cap 7.0, 400) -> 12 S8 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       13 SX (SX.yaml, cap 7.0, 400 it, warm start + KL anchor 0.3 = S8 model_399, every command)
       14 SW1 (Lim_33-35: actual max wheel speed 33-35 rad/s): SX's env + configs/branches/SW1.yaml
          (mixed damping / v_nl; 35 -> [33, 35] rad/s over 300 it, held 200; gates shifted to 2.924 / 2.45),
          500 it, cap 7.0, warm start + KL anchor 0.2 = SX model_399, every command; SW1_300 (`model_300.pt`) used next.
       15 SW2 (Lim_33-35 speed polish): SW1_300's env + configs/branches/SW2.yaml (held [33, 35] rad/s,
          anneal_iters 0, boosted wide/progress/thigh_drive/stroke_headroom), 400 it, cap 6.5, warm start + KL
          anchor 0.25 = SW1_300, every command; SW2_300 (`model_300.pt`) used next.
       16 S70 (cap extension, docs/speed6/REPRODUCE_SX_TO_S75.md): SW2's config with cap 7.0, 300 it,
          warm start + KL anchor 0.25 = SW2_300, every command; S70_299 (`model_299.pt`) used next.
       17 S75 (same doc, stage 4): S70's setup at cap 7.5, 500 it, warm start + KL anchor 0.25 = S70_299;
          S75_300 (`model_300.pt`) used next.
       18 E75 (edge-case stage, docs/speed6/REPRODUCE_SX_TO_C75.md 4B): configs/branches/E75.yaml (exact +20 ms sensor
          delay on half the robots, extra self-clearance pairs, 3D pyramid slopes <= 25 deg, fast multi-directional
          box / slope lanes), 400 it, cap 7.5, warm start + KL anchor 0.35 = S75_300, every command; model_399 (the
          final checkpoint, user 2026-12-05) used next.
     Every training step -> logs/speed6/<NN_stage>/{runs (tfevents, params), selected (checkpoint used next), train.log}
  3. C75: action-std convergence of E75's selected checkpoint (model_399) (train/branches/launch_conv2.sh, AnchoredPPO: std
     -> 0.25 over 1000 it, held to 1200, KL anchor 0.3 at the current std, exploration noise moved into the env,
     entropy 0; E75's env); the checkpoint used is recorded in logs/speed6/19_C75/selection.json.
  4. only with --export: evaluation of the last step on 34 rad/s wheels (`XT_EVAL_WHEEL_WMAX=34.0`,
     `XT_EVAL_WHEEL_MODE=damping`, `train/branches/eval_speed6.py`) -> logs/eval/EVALUATION.md, then export: scripts/export_deploy.py (clamp vx -1.5..7.0 / vy 1 / wz 1.5, lateral envelope 2.943, heading hold k 2.0, zero-command wheel lock) -> final.pt +
     deploy.yaml at the root and in submission/; runners/policy.py + scripts/export_final.py --check
  5. one continuous TensorBoard run S0 -> C75: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum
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
# (dir, run name, config, cap, iterations, checkpoint used next (None = WHEEL34_RULE), warm from, anchor ref,
#  anchor cmd max, anchor beta)
# Wheel plant per step (XT_WHEEL_ERA, dhav1w_constants.WHEEL_ERAS): the pipeline and 08..13 were trained on the
# 40 rad/s wheels (before commit 0913daa); the wheel-limit steps from 14 on use the organisers' 35 rad/s wheels.
W40_STEPS = ("08_S5A", "09_S5P", "10_S6", "11_S7", "12_S8", "13_SX")


def wheel_env(tag: str) -> dict:
    return {"XT_WHEEL_ERA": "w40" if tag in W40_STEPS or tag == "pipeline" else "w35"}


CHAIN = (
    ("08_S5A", "S5A", "configs/branches/S5A.yaml", 6.5, 400, 399, "S4V", "S4V", "5.5", 0.3),
    ("09_S5P", "S5P", "configs/branches/S5P.yaml", 6.5, 400, 399, "08_S5A", "S4V", "5.5", 0.3),
    ("10_S6", "S6", "configs/branches/S6.yaml", 6.5, 201, 200, "09_S5P", "S4V", "5.5", 0.3),
    ("11_S7", "S7", "configs/branches/S7.yaml", 7.0, 400, 399, "10_S6", "S4V", "5.5", 0.3),
    ("12_S8", "S8", "configs/branches/S8.yaml", 7.0, 400, 399, "11_S7", "S4V", "5.5", 0.3),
    ("13_SX", "SX", "configs/branches/SX.yaml", 7.0, 400, 399, "12_S8",
     "12_S8", "", 0.3),
    ("14_SW1", "SW1", "configs/branches/SW1.yaml", 7.0, 500, 300, "13_SX",
     "13_SX", "", 0.2),
    ("15_SW2", "SW2", "configs/branches/SW2.yaml", 6.5, 400, 300, "14_SW1",
     "14_SW1", "", 0.25),
    ("16_S70", "S70", "configs/branches/SW2.yaml", 7.0, 300, 299,
     "15_SW2", "15_SW2", "", 0.25),
    # 17 S75 (user 2026-12-04 ~23:55; docs/speed6/REPRODUCE_SX_TO_S75.md stage 4): S70's setup at cap 7.5, 500 it,
    # warm start + KL anchor 0.25 = S70_299 at every command, seed 42; S75_300 (model_300.pt) used next.
    ("17_S75", "S75", "configs/branches/SW2.yaml", 7.5, 500, 300,
     "16_S70", "16_S70", "", 0.25),
    # 18 E75 (user 2026-12-05, docs/speed6/REPRODUCE_SX_TO_C75.md 4B): edge-case stage on S75_300, cap 7.5, 400 it,
    # warm start + KL anchor 0.35 = S75_300 at every command, seed 42; model_399 used next (the final checkpoint, user
    # 2026-12-05; recorded in logs/speed6/18_E75/selection.json).
    ("18_E75", "E75", "configs/branches/E75.yaml", 7.5, 400, 399, "17_S75", "17_S75", "", 0.35),
)
WHEEL_W = "34.0"
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", "7.5", "--heading-hold", "2.0"]   # heading hold k 2.0 (user 2026-12-04); clamp 7.5 m/s = S75's trained cap (user 2026-12-05)
# 19 C75 action-std convergence (user 2026-12-05; organisers: mean action std in training < 0.3): conv2 on E75's selected
# checkpoint (model_399) in E75's own env (AnchoredPPO, anchor at the current std, exploration noise moved into the env,
# std 0.25 over 1000 it, held to 1200, entropy 0, seed 42; train/branches/launch_conv2.sh). Two arms, trained one
# after the other (user 2026-12-05), method B first: the two methods of final_submission's sub_metB / sub_metA,
# C75B = method B (anchor beta 0.3, passed every check of our battery on S75), C75A = method A (beta 3.0). logs/speed6/19_C75/selection.json {"run": <arm>, "selected": N}; until then --export has nothing to ship.
STD = {"dir": "19_C75", "arms": {"C75B": 0.3, "C75A": 3.0}, "from": "18_E75", "anneal": 1000, "iters": 1200,
       "perturb": 1.0, "cap": 7.5, "config": "configs/branches/E75.yaml",
       "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V"}


def selected_from(tag: str) -> int | None:
    """The checkpoint a selection step recorded (logs/speed6/<tag>/selection.json {"selected": n}), else None."""
    f = SP6 / tag / "selection.json"
    return int(json.load(open(f))["selected"]) if f.exists() else None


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
    rc = sh([PY, "train/run_pipeline.py", "run"], REPO / "logs" / "run_all_pipeline.log", wheel_env("pipeline"))
    if not s4v_selected():
        raise SystemExit(f"[1 pipeline] FAILED (rc {rc}): no logs/pipeline/S4V/selected/model_*.pt")
    return True


def _speed(rows: list, cmds, kg: float) -> float:
    v = [float(r["vx_mean"]) for r in rows if float(r["kg"]) == kg and any(abs(float(r["v_cmd"]) - c) < 1e-6 for c in cmds)]
    return sum(v) / len(v) if v else float("nan")


def wheel34_score(ev: Path) -> tuple:
    """WHEEL34_RULE sort key of one eval_wheel34.py output folder (smaller = better)."""
    rows = json.load(open(ev / "terrain72.json"))
    falls = sum(1 for r in rows if r["fell"])
    au = json.load(open(ev / "audit" / "audit.json"))["results"]
    bad = sum(1 for r in au.values() if r.get("fell") or (r.get("self_contact_ticks") or 0) > 0)
    sp = json.load(open(ev / "speed_34_damping.json"))
    return (falls, bad, -_speed(sp, (6.0, 6.5), 10.0), -_speed(sp, (6.0, 6.5), 0.0))


def select_wheel34(run: str) -> int:
    src = sorted(TB.glob(f"*_{run}"))[-1]
    scores = {}
    for n in WHEEL34_CANDIDATES:
        ev = SP6 / "eval_wheel34" / f"wheel34_m{n}"
        if not (ev / "summary.json").exists():
            sh([PY, "train/branches/eval_wheel34.py", src / f"model_{n}.pt", f"wheel34_m{n}"],
               SP6 / "eval_wheel34" / f"wheel34_m{n}.log")
        scores[n] = wheel34_score(ev)
        log(f"[2 speed-6] wheel34 model_{n}: (terrain falls, audit falls+selfc, -v10, -v0) = {scores[n]}")
    best = min(scores, key=lambda n: scores[n])
    json.dump({"rule": "fewest terrain falls, audit falls+selfc, fastest 10 kg then 0 kg at cmd 6.0/6.5 (W 34)",
               "scores": {str(k): v for k, v in scores.items()}, "selected": best},
              open(SP6 / "eval_wheel34" / "selection.json", "w"), indent=1)
    return best


def step_chain(dry: bool) -> None:
    for tag, run, cfg, cap, iters, used, warm, anchor, cmax, beta in CHAIN:
        if ckpt_of(tag):
            log(f"[2 speed-6] {tag} done: {ckpt_of(tag).relative_to(REPO)}")
            continue
        if dry:
            log(f"[2 speed-6] TODO {tag} ({wheel_env(tag)['XT_WHEEL_ERA']}): {run} cfg {cfg} cap {cap} {iters} it, warm {warm}, anchor {anchor} "
                f"beta {beta} <= {cmax or 'all'}" + (" (checkpoint by WHEEL34_RULE)" if used is None else "")
                + (" (checkpoint from its selection.json)" if used == "selection" else ""))
            continue
        w, a = ckpt_of(warm), ckpt_of(anchor)
        if w is None or a is None:
            raise SystemExit(f"[2 speed-6] {tag}: missing warm start / anchor ({warm}, {anchor})")
        lf = SP6 / f"{run}.train.log"
        lf.parent.mkdir(parents=True, exist_ok=True)
        if not sorted(TB.glob(f"*_{run}/model_{iters - 1}.pt")):   # not trained yet (an earlier launch may have)
            sh(["bash", "train/branches/launch_speedlane.sh", run, cfg, a.relative_to(REPO), f"{beta:g}", cmax, iters,
                f"{cap:g}", w.relative_to(REPO)], lf, wheel_env(tag))
        if used is None:
            used = select_wheel34(run)
        if used == "selection":
            used = selected_from(tag)
            if used is None:
                log(f"[2 speed-6] {tag} trained; waiting for its checkpoint selection "
                    f"(logs/speed6/{tag}/selection.json): the chain stops here")
                return
        if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
            raise SystemExit(f"[2 speed-6] {tag} FAILED: no model_{used}.pt (see {lf})")
        p = collect(run, SP6 / tag, used, lf)
        log(f"[2 speed-6] {tag} done: {p.relative_to(REPO)} sha {sha(p)[:12]}")


def write_evaluation(ck: Path, ev: Path, desc: str = "the last step of the curriculum") -> None:
    """logs/eval/EVALUATION.md (guidelines section 2: speed, CoT, push recovery, payload) from the evaluation files:
    an eval_speed6.py folder (S4V gate audit + speedprobe_hi.json + terrain288.json) or an eval_wheel34.py folder
    (audit/ + speed_34_damping.json + terrain288.json)."""
    out = REPO / "logs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    gates = sorted(ev.glob("S4V/gates/*/gate.json"))
    audit_f = gates[-1].parent / "audit" / "audit.json" if gates else ev / "audit" / "audit.json"
    probe_f = ev / "speedprobe_hi.json" if (ev / "speedprobe_hi.json").exists() else ev / "speed_34_damping.json"
    a = json.load(open(audit_f))
    res = a["results"]
    probe = json.load(open(probe_f))
    rows = json.load(open(ev / "terrain288.json"))
    sp = {f"{float(r['v_cmd']):g}@{float(r['kg']):g}": float(r["vx_mean"]) for r in probe}
    import torch   # the shipped checkpoint's own action std (not the training log's last iteration)
    _sd = torch.load(ck, map_location="cpu", weights_only=False)
    _sd = _sd.get("actor_state_dict", _sd.get("model_state_dict", _sd))
    std = float(next(v for k, v in _sd.items() if k.endswith("std_param")).mean())
    falls = sum(1 for r in rows if r["fell"])
    corner = {}
    for r in rows:
        sx, sy = r["dr"]["corner"]
        c = ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")
        corner.setdefault(c, [0, 0])
        corner[c][1] += 1
        corner[c][0] += bool(r["fell"])
    L = ["# Evaluation of final.pt (simulation, official leg curve `xterra2026`)", "",
         f"Checkpoint `{ck.relative_to(REPO)}` ({desc}); wheels at the new top speed "
         f"{WHEEL_W} rad/s (XT_EVAL_WHEEL_WMAX, damping law); final mean action std "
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
    for f in (audit_f, probe_f, ev / "terrain288.json"):
        shutil.copy2(f, out / f.name)
    for extra in ("slope/audit.json", "torque_rms.json", "speed_34_vnl.json", "speed_33_damping.json", "speed_35_damping.json"):
        if (ev / extra).exists():
            shutil.copy2(ev / extra, out / extra.replace("/", "_"))
    log(f"[4 eval] logs/eval/EVALUATION.md written (std {std:.3f}, falls {falls}/288)")


def step_eval(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_speed6.py on the final checkpoint -> logs/eval")
        return
    name = f"{CHAIN[-1][0]}_m{int(ck.stem.split('_')[1])}"
    ev = SP6 / "eval" / name
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_speed6.py", ck, name], SP6 / "eval" / f"{name}.log",
           {"XT_EVAL_WHEEL_WMAX": WHEEL_W, "XT_EVAL_WHEEL_MODE": "damping"})
    write_evaluation(ck, ev)


def step_export(ck: Path | None, dry: bool, folder: str = CHAIN[-1][0]) -> None:
    if dry or ck is None:
        log("[5 export] TODO")
        return
    out = SP6 / folder / "export"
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


def step_std(dry: bool) -> Path | None:
    """Step 19 C75: the conv2 arms on E75's selected checkpoint, trained one after the other (B, then A), then the arm +
    checkpoint recorded in logs/speed6/19_C75/selection.json is collected into logs/speed6/19_C75."""
    if ckpt_of(STD["dir"]):
        log(f"[3 C75] done: {ckpt_of(STD['dir']).relative_to(REPO)}")
        return ckpt_of(STD["dir"])
    start = ckpt_of(STD["from"])
    if start is None:
        log(f"[3 C75] waiting for {STD['from']}'s selected checkpoint")
        return None
    if dry:
        for run, beta in STD["arms"].items():
            log(f"[3 C75] TODO {run}: launch_conv2.sh beta {beta} on {start.relative_to(REPO)}")
        return None
    for run, beta in STD["arms"].items():
        if sorted(TB.glob(f"*_{run}/model_{STD['iters'] - 1}.pt")):
            continue
        sh(["bash", "train/branches/launch_conv2.sh", run, start.relative_to(REPO), STD["config"], STD["task"],
            f"{STD['cap']:g}", CARRIED, STD["anneal"], STD["iters"], beta, STD["perturb"]], SP6 / f"{run}.train.log",
           wheel_env(STD["dir"]))
    f = SP6 / STD["dir"] / "selection.json"
    if not f.exists():
        log("[3 C75] trained; waiting for the arm / checkpoint selection (logs/speed6/19_C75/selection.json)")
        return None
    sel = json.load(open(f))
    run, used = sel["run"], int(sel["selected"])
    lf = SP6 / f"{run}.train.log"
    if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
        raise SystemExit(f"[3 C75] FAILED: no {run} model_{used}.pt (see {lf})")
    p = collect(run, SP6 / STD["dir"], used, lf)
    log(f"[3 C75] done: {run} {p.relative_to(REPO)} sha {sha(p)[:12]}")
    return p


def write_evaluation_std(ck: Path) -> None:
    """logs/eval/EVALUATION.md for C75 from its battery (eval_actionreduction.py metrics in logs/speed6/19_C75/eval:
    C75_metrics.json and start_metrics.json = E75's selected checkpoint, same seeds)."""
    E = SP6 / STD["dir"] / "eval"
    c = json.load(open(E / "C75_metrics.json"))
    s = json.load(open(E / "start_metrics.json"))
    out = REPO / "logs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    row = lambda name, f: f"| {name} | {f(c)} | {f(s)} |"   # noqa: E731
    L = ["# Evaluation of final.pt (simulation, official leg curve `xterra2026`, 35 rad/s wheels)", "",
         f"Checkpoint `{ck.relative_to(REPO)}` (step 19 C75: action-std convergence of E75_399, "
         f"arm {json.load(open(SP6 / STD['dir'] / 'selection.json'))['run']}). Battery: `train/branches/eval_actionreduction.py`, "
         f"same seeds for both columns. Files: `{E.relative_to(REPO)}`.", "",
         "| measure | final.pt | E75 (before std reduction) |", "|---|---|---|",
         row("mean action std (organisers: < 0.3)", lambda m: f"{m['std']:.3f}"),
         row("Terrain.py falls, screen + fresh (288 + 288)", lambda m: f"{m['falls_screen']} + {m['falls_fresh']}"),
         row("deploy audit (pass / total)", lambda m: f"{m['audit_pass']} / {m['audit_total']}"),
         row("slope falls (15 / 20 / 25 deg)", lambda m: f"{m['slope_falls']} / {m['slope_runs']}"),
         row("worst 5 s thigh RMS torque N*m", lambda m: f"{m['thigh_win5s_max']:.2f}"), "",
         "## Speed (flat, m/s): ramped speed probe and organiser starter evaluator (step command from standstill)", "",
         "| cell | final.pt | E75 |", "|---|---|---|"]
    for k in s["speed"]:
        L.append(f"| probe {k} | {c['speed'].get(k)} | {s['speed'][k]:.2f} |")
    for k in s.get("org", {}):
        L.append(f"| organiser {k} | {c['org'].get(k)} | {s['org'][k]:.2f} |")
    (out / "EVALUATION.md").write_text("\n".join(L) + "\n")
    log("[4 eval] logs/eval/EVALUATION.md written (step 19 C75 battery)")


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
    ap.add_argument("--export", action="store_true",
                    help="evaluate and export the last step (C75 once selected) to final.pt")
    a = ap.parse_args()
    if a.from_zero and not a.dry:
        from_zero()
    log(f"[run_all] start (dry {a.dry}, export {a.export})")
    step_pipeline(a.dry)
    step_chain(a.dry)
    ck19 = step_std(a.dry)
    if a.export:
        if ck19 is not None:   # C75 selected: its own battery is the evaluation
            write_evaluation_std(ck19)
            step_export(ck19, a.dry, STD["dir"])
        else:
            log("[5 export] nothing to export: C75 has no selected checkpoint yet")
    step_tensorboard(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
