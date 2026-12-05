"""ONE command: the whole training from iteration 0 to the submitted final.pt.

    PY=/home/team8914/miniconda3/envs/dhav/bin/python      # conda env `dhav` (requirements.txt)
    $PY train/run_all.py              # resume: every finished step is skipped (its output exists)
    $PY train/run_all.py --dry        # print the plan and which steps are done
    $PY train/run_all.py --from-zero  # move every earlier output to logs/_previous_<ts>/ first, then run everything
    $PY train/run_all.py --stop-after chain   # run / collect up to the end of the speed-6 chain, then TensorBoard
    $PY train/run_all.py --skip-std   # final.pt = wheel34's selected checkpoint, no std reduction (final.pt of 2026-12-03)

Steps (each one's output is the next one's input; nothing is picked by hand):
  1. E2E pipeline S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V   (train/run_pipeline.py run, configs/pipeline.yaml)
     -> logs/pipeline/<stage>/{runs,gates,selected}; S4V's selected checkpoint = model_3000
  2. speed-6 chain on S4V's selected checkpoint (train/branches/launch_speedlane.sh, configs/branches/speed6_*.yaml,
     seed 42, task E2E-S4V, domain-randomisation ranges = S4V's carried ranges; docs/speed6/SPEED6_REBUILD.md):
       08 s5a (dash lane, cap 6.5, 400 it) -> 09 s5p (cap 6.5, 400) -> 10 s6 (cap 6.5, 201; model_200 used) ->
       11 s7 (cap 7.0, 400) -> 12 s8 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       13 sx (stage5 config, cap 7.0, 400 it, warm start + KL anchor 0.3 = s8 model_399, every command)
       14 sw1 (Lim_33-35: actual max wheel speed 33-35 rad/s): sx's env + configs/branches/speed6_sw1.yaml
          (mixed damping / v_nl; 35 -> [33, 35] rad/s over 300 it, held 200; gates shifted to 2.924 / 2.45),
          500 it, cap 7.0, warm start + KL anchor 0.2 = sx model_399, every command; sw1_300 (`model_300.pt`) used next.
       15 sw2 (Lim_33-35 speed polish): sw1_300's env + configs/branches/speed6_sw2.yaml (held [33, 35] rad/s,
          anneal_iters 0, boosted wide/progress/thigh_drive/stroke_headroom), 400 it, cap 6.5, warm start + KL
          anchor 0.25 = sw1_300, every command; sw2_300 (`model_300.pt`) used next.
       16 s70 (cap extension, docs/speed6/REPRODUCE_SX_TO_S70.md): sw2's config with cap 7.0, 300 it,
          warm start + KL anchor 0.25 = sw2_300, every command; s70_299 (`model_299.pt`) used next.
       17 s75 (same doc, stage 4): s70's setup at cap 7.5, 500 it, warm start + KL anchor 0.25 = s70_299;
          s75_300 (`model_300.pt`) used next. (Steps 18-19: robustness fine-tune, std reduction.)
  3. conv2 action-std reduction on s70_299 (std -> 0.25 over 1000 it, held to 1200; anchor 0.3, cap 7.0)
     -> `logs/speed6/17_conv2` (`launch_conv2.sh`). The doc's Stage 4 "Finetune" is an empty placeholder.
     Every training step -> logs/speed6/<NN_stage>/{runs (tfevents, params), selected (checkpoint used next), train.log}
  4. evaluation of the final checkpoint on 34 rad/s wheels (`XT_EVAL_WHEEL_WMAX=34.0`, `XT_EVAL_WHEEL_MODE=damping`):
     `train/branches/eval_speed6.py` + `train/branches/eval_wheel_limit.py`.
  5. export: scripts/export_deploy.py (clamp vx -1.5..7.0 / vy 1 / wz 1.5, lateral envelope 2.943, heading hold k 2.0, zero-command wheel lock) -> final.pt +
     deploy.yaml at the root and in submission/; runners/policy.py + scripts/export_final.py --check
  6. one continuous TensorBoard run S0 -> fine-tuning: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum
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
W40_STEPS = ("s5a", "s5p", "s6", "s7", "s8", "sx")


def wheel_env(tag: str) -> dict:
    return {"XT_WHEEL_ERA": "w40" if tag in W40_STEPS or tag == "pipeline" else "w35"}


CHAIN = (
    ("s5a", "branch_speed6_s5a", "configs/branches/speed6_s5a.yaml", 6.5, 400, 399, "S4V", "S4V", "5.5", 0.3),
    ("s5p", "branch_speed6_s5p", "configs/branches/speed6_s5p.yaml", 6.5, 400, 399, "s5a", "S4V", "5.5", 0.3),
    ("s6", "branch_speed6_s6", "configs/branches/speed6_s6.yaml", 6.5, 201, 200, "s5p", "S4V", "5.5", 0.3),
    ("s7", "branch_speed6_s7", "configs/branches/speed6_s7.yaml", 7.0, 400, 399, "s6", "S4V", "5.5", 0.3),
    ("s8", "branch_speed6_s8", "configs/branches/speed6_s8.yaml", 7.0, 400, 399, "s7", "S4V", "5.5", 0.3),
    ("sx", "branch_speed6_sx", "configs/branches/speed6_sx.yaml", 7.0, 400, 399, "s8",
     "s8", "", 0.3),
    ("sw1", "branch_speed6_sw1", "configs/branches/speed6_sw1.yaml", 7.0, 500, 300, "sx",
     "sx", "", 0.2),
    ("sw2", "branch_speed6_sw2", "configs/branches/speed6_sw2.yaml", 6.5, 400, 300, "sw1",
     "sw1", "", 0.25),
    ("s70", "branch_speed6_s70", "configs/branches/speed6_sw2.yaml", 7.0, 300, 299,
     "sw2", "sw2", "", 0.25),
    # 17 s75 (user 2026-12-04 ~23:55; docs/speed6/REPRODUCE_SX_TO_S70.md stage 4): s70's setup at cap 7.5, 500 it,
    # warm start + KL anchor 0.25 = s70_299 at every command, seed 42; s75_300 (model_300.pt) used next.
    ("s75", "branch_speed6_s75", "configs/branches/speed6_sw2.yaml", 7.5, 500, 300,
     "s70", "s70", "", 0.25),
    # 18 r75 (user 2026-12-06, docs/handover/e2e_live/ROBUST_NO_SPEED_LOSS_PLAN.md): robustness without speed loss on
    # s75_300 = s75's env + E75's latency / clearance / ramps + gap lane, downhill braking, slippery wheels,
    # moving-only edge-box lane; 400 it, cap 7.5, warm start + KL anchor 0.35 = s75_300 at every command, seed 42.
    # Collected checkpoint: model_399 until the r75 gate (eval) picks one.
    ("r75", "branch_speed6_r75", "r75/r75.yaml", 7.5, 400, 399,
     "s75", "s75", "", 0.35),
)
WHEEL_W = "34.0"
# 18 r75 = the robustness stage (not a PBT / CDCL fine-tune): a CHAIN step above (code and config in r75/, README there).
# 19 action-std convergence (plan: docs/handover/e2e_live/STD_CONVERGENCE.md section 7): conv2 (anchor at the current
# std, beta 0.3; exploration noise moved into the env, k 1.0; entropy 0; std set after the update), 1000-it anneal to
# 0.25 + 200 held, in the start model's OWN env (std_env()); the checkpoint = train/branches/select_std.py's choice
# among SELECT_ITS (all std 0.25) vs the start model under the fine-tune's bounds; none passes -> stop, ship nothing.
STD = {"dir": "19_std", "run": "branch_std_r75", "from": "r75", "cap": 7.5, "config": "r75/r75.yaml",
       "anneal": 1000, "iters": 1200, "beta": 3.0, "perturb": 1.0, "select_its": (1000,)}
S70_ENV = ("configs/branches/speed6_sw2.yaml", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V")   # s70's own env
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", "7.5", "--heading-hold", "2.0"]   # user 2026-12-04: heading hold k 2.0; clamp 7.0 m/s (trained to 7.0)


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
                f"beta {beta} <= {cmax or 'all'}" + (" (checkpoint by WHEEL34_RULE)" if used is None else ""))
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
        if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
            raise SystemExit(f"[2 speed-6] {tag} FAILED: no model_{used}.pt (see {lf})")
        p = collect(run, SP6 / tag, used, lf)
        log(f"[2 speed-6] {tag} done: {p.relative_to(REPO)} sha {sha(p)[:12]}")


def std_env() -> tuple[str, str, str]:
    """(config, task, why) the std step trains in = its start model's own training env (r75's, r75/r75.yaml)."""
    return STD["config"], "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", f"{STD['from']}'s own env"


def step_std(dry: bool) -> Path | None:
    D, last = SP6 / STD["dir"], STD["iters"] - 1
    if ckpt_of(STD["dir"]):
        log(f"[3 std] done: {ckpt_of(STD['dir']).relative_to(REPO)}")
        return ckpt_of(STD["dir"])
    cfg, task, why = std_env()
    if dry:
        log(f"[3 std] TODO: launch_conv2.sh on {STD['from']} in {why} ({task}, {cfg}); {STD}")
        return None
    sx = ckpt_of(STD["from"])
    lf = SP6 / f"{STD['run']}.train.log"
    if not sorted(TB.glob(f"*_{STD['run']}/model_{last}.pt")):
        sh(["bash", "train/branches/launch_conv2.sh", STD["run"], sx.relative_to(REPO), cfg, task,
            f"{STD['cap']:g}", CARRIED, STD["anneal"], STD["iters"], STD["beta"], STD["perturb"]], lf,
           wheel_env(STD["dir"]))
    if not sorted(TB.glob(f"*_{STD['run']}/model_{last}.pt")):
        raise SystemExit(f"[3 std] FAILED: no model_{last}.pt (see {lf})")
    run_dir = sorted(TB.glob(f"*_{STD['run']}"))[-1]
    # the r75 gate (r75/eval_r75.py) with the organisers' std < 0.3 limit, vs r75's selected checkpoint
    start = f"r75_{json.load(open(SP6 / 'r75' / 'selection.json'))['selected']}"
    tags = [f"std_{i}" for i in STD["select_its"]]
    for t, i in zip(tags, STD["select_its"]):
        sh([PY, "r75/eval_r75.py", "eval", t, run_dir / f"model_{i}.pt"], SP6 / "r75" / "eval" / f"{t}.log")
    sel = subprocess.run([PY, "r75/eval_r75.py", "select", "--with-std", "--start", start, "--cands", *tags],
                         cwd=REPO, capture_output=True, text=True, env={**os.environ, **wheel_env(STD["dir"])})
    (D / "eval").mkdir(parents=True, exist_ok=True)
    (D / "eval" / "select.log").write_text(sel.stdout + sel.stderr)
    chosen = [ln.split()[1] for ln in sel.stdout.splitlines() if ln.startswith("CHOSEN ")]
    if not chosen or chosen[-1] == "none":
        raise SystemExit(f"[3 std] no checkpoint passed the bounds vs {STD['from']} (see {D / 'eval' / 'selection.json'}): "
                         "nothing shipped; fallback recipe (anneal 1500, beta 0.5) needs the user's go")
    p = collect(STD["run"], D, int(chosen[-1]), lf)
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


def write_evaluation(ck: Path, ev: Path, desc: str = "s75 -> robustness fine-tune -> action-std reduction") -> None:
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


def step_eval_wheel34(ck: Path | None, dry: bool) -> None:
    """--skip-std: evaluate sw2_300 at 34 rad/s via eval_wheel_limit.py."""
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_wheel_limit.py --wmax 34.0 --seeds 96 on selected checkpoint")
        return
    ev = SP6 / "eval_wheel" / "sw2_final"
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_wheel_limit.py", ck, "sw2_final", "--wmax", WHEEL_W, "--seeds", "96"],
           SP6 / "eval_wheel" / "sw2_final.log")


def step_eval(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_speed6.py on the final checkpoint -> logs/eval")
        return
    ev = SP6 / "eval" / "sw2_std"
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_speed6.py", ck, "sw2_std"], SP6 / "eval" / "sw2_std.log",
           {"XT_EVAL_WHEEL_WMAX": WHEEL_W, "XT_EVAL_WHEEL_MODE": "damping"})
    write_evaluation(ck, ev, "sx -> sw1_300 -> sw2_300 -> conv2")


def step_export(ck: Path | None, dry: bool, folder: str = STD["dir"]) -> None:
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


def step_tensorboard(dry: bool) -> None:
    if dry:
        log("[6 tensorboard] TODO: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum")
        return
    sh([PY, "train/branches/tb_sync_final.py"])


def from_zero() -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = REPO / "logs" / f"_previous_{ts}"
    for p in ("pipeline", "speed6", "eval", "tensorboard", "him_rsl_rl", "robustmaxnew"):
        if (REPO / "logs" / p).exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(REPO / "logs" / p), str(dst / p))
    (REPO / "logs" / "pipeline").mkdir(parents=True, exist_ok=True)
    log(f"[from-zero] earlier outputs moved to {dst.relative_to(REPO)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--from-zero", action="store_true")
    ap.add_argument("--stop-after", choices=("chain", "finetune", "std", "eval", "export"), default=None,
                    help="stop after this step (then rebuild TensorBoard); e.g. collect a chain step only")
    ap.add_argument("--skip-std", action="store_true",
                    help="ship the last chain step's selected checkpoint (wheel34) without the std reduction: "
                         "evaluate it (eval_wheel34.py) and export it (how final.pt of 2026-12-03 was built)")
    a = ap.parse_args()
    if a.from_zero and not a.dry:
        from_zero()
    log(f"[run_all] start (dry {a.dry}, stop after {a.stop_after or '-'})")
    step_pipeline(a.dry)
    step_chain(a.dry)
    if a.skip_std and a.stop_after != "chain":
        ck = ckpt_of(CHAIN[-1][0]) if not a.dry else None
        step_eval_wheel34(ck, a.dry)
        if a.stop_after != "eval":
            step_export(ck, a.dry, CHAIN[-1][0])
    elif a.stop_after != "chain":
        ft = ckpt_of("r75")   # step 18 (the fine-tune) is the r75 CHAIN step
        ck = step_std(a.dry) if (ft or a.dry) and a.stop_after != "finetune" else None
        if a.stop_after not in ("std", "finetune"):
            step_eval(ck, a.dry)
            if a.stop_after != "eval":
                step_export(ck, a.dry)
    step_tensorboard(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
