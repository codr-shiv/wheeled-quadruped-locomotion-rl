"""ONE command: the whole training from iteration 0 to the submitted final.pt (team 8914, DHAV-Hy).

    PY=python                          # conda env `dhav` (requirements.txt), from the repository root
    $PY train/run_all.py --dry         # print the plan and which steps are already done
    $PY train/run_all.py --from-zero   # move existing outputs to logs/_previous_<ts>/, then train everything
    $PY train/run_all.py               # resume: every finished step is skipped (its output exists)
    $PY train/run_all.py --export      # + evaluate C75 and export it to final.pt / deploy.yaml / submission/

Stage names: logs/STAGE_NAMES.md. Curriculum: S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V -> S5A -> S5P -> S6 -> S7
-> S8 -> SX -> SW1 -> SW2 -> S70 -> S75 -> E75 -> C75 (final.pt = C75 model_1000).

Steps (each step warm-starts from the previous step's selected checkpoint; nothing is picked by hand):
  1. E2E pipeline S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V   (train/run_pipeline.py run, configs/pipeline.yaml)
     -> logs/pipeline/<stage>/{runs,gates,selected}; S4V's selected checkpoint = model_3000
  2. speed-6 and wheel-limit chain on S4V's selected checkpoint (train/branches/launch_speedlane.sh,
     configs/branches/<STAGE>.yaml, seed 42, task E2E-S4V, domain-randomisation ranges = S4V's carried ranges):
       08 S5A (dash lane, cap 6.5, 400 it) -> 09 S5P (cap 6.5, 400) -> 10 S6 (cap 6.5, 201; model_200 used) ->
       11 S7 (cap 7.0, 400) -> 12 S8 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       13 SX (SX.yaml, cap 7.0, 400 it, warm start + KL anchor 0.3 = S8 model_399, every command)
       14 SW1 (actual max wheel speed 33-35 rad/s): SX's env + configs/branches/SW1.yaml
          (mixed damping / v_nl; 35 -> [33, 35] rad/s over 300 it, held 200; gates shifted to 2.924 / 2.45),
          500 it, cap 7.0, warm start + KL anchor 0.2 = SX model_399, every command; SW1_300 (`model_300.pt`) used next.
       15 SW2 (speed polish): SW1_300's env + configs/branches/SW2.yaml (held [33, 35] rad/s, anneal_iters 0,
          boosted wide/progress/thigh_drive/stroke_headroom), 400 it, cap 6.5, warm start + KL anchor 0.25 = SW1_300,
          every command; SW2_300 (`model_300.pt`) used next.
       16 S70 (cap extension, docs/speed6/REPRODUCE_SX_TO_S75.md): SW2's config with cap 7.0, 300 it,
          warm start + KL anchor 0.25 = SW2_300, every command; S70_299 (`model_299.pt`) used next.
       17 S75 (same doc, stage 4): S70's setup at cap 7.5, 500 it, warm start + KL anchor 0.25 = S70_299;
          S75_300 (`model_300.pt`) used next.
       18 E75 (edge cases, docs/speed6/REPRODUCE_SX_TO_C75.md 4B): configs/branches/E75.yaml = SW2.yaml + exact +20 ms
          sensor delay on half the robots, extra self-clearance pairs, 3D pyramid slopes <= 25 deg, fast multi-directional
          box / slope lanes with random spawn yaw; 400 it, cap 7.5, warm start + KL anchor 0.35 = S75_300, every command;
          E75_399 (`model_399.pt`) used next.
     Every training step -> logs/speed6/<NN_stage>/{runs (tfevents, params), selected (checkpoint used next), train.log}
  3. 19 C75 action-std convergence of E75_399 (train/branches/launch_conv2.sh, AnchoredPPO, method A): std 1.86 ->
     0.25 over 1000 it, held to 1200, KL anchor beta 3.0 to E75_399 scaled by the current std, the exploration noise
     moved into the environment, entropy 0, seed 42, E75's env (E75.yaml, cap 7.5); model_1000 -> logs/speed6/19_C75.
  4. only with --export: logs/eval/EVALUATION.md from C75's evaluation battery (train/branches/eval_c75.py:
     Terrain.py screen + fresh seeds + 20 ms sensor delay, flat speed probe 0 / 10 kg, deploy audit incl. CoT and pushes, slopes, torque,
     organiser starter evaluator), then export: scripts/export_deploy.py (clamp vx -1.5..7.5 / vy 1 / wz 1.5, lateral
     envelope 2.943, heading hold k 2.0, zero-command wheel lock) -> final.pt + deploy.yaml at the root and in
     submission/; runners/policy.py + scripts/export_final.py --check
  5. one continuous TensorBoard run S0 -> C75: train/branches/tb_sync_final.py -> logs/tensorboard/curriculum
Wheel plant: S0 -> SX on the earlier 40 rad/s wheels (XT_WHEEL_ERA=w40, set here), SW1 on the 35 rad/s wheels.
Every step appends to logs/run_all.log. Reproducible = the same procedure from this one command, not bit-identical
(GPU nondeterminism). Leg motor = the official XTerra curve (`xterra2026`) everywhere.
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
# (dir, run name, config, cap, iterations, checkpoint used next, warm from, anchor ref,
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
    # 18 E75 edge-case stage (docs/speed6/REPRODUCE_SX_TO_C75.md 4B): configs/branches/E75.yaml, cap 7.5, 400 it, warm start
    # + KL anchor 0.35 = S75_300 at every command, seed 42; model_399 (the final checkpoint) used next.
    ("18_E75", "E75", "configs/branches/E75.yaml", 7.5, 400, 399, "17_S75", "17_S75", "", 0.35),
)
WHEEL_W = "34.0"
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", "7.5", "--heading-hold", "2.0"]   # heading hold k 2.0 (user 2026-12-04); clamp 7.5 m/s = S75's trained cap (user 2026-12-05)
# 19 C75 action-std convergence (organisers: mean action std in training < 0.3): conv2 on E75_399 in E75's own env
# (configs/branches/E75.yaml at cap 7.5; AnchoredPPO with the KL anchor to E75_399 scaled by the CURRENT std, beta 3.0
# = method A; std 1.86 -> 0.25 geometric over 1000 it, held to 1200; the exploration noise taken from the policy is
# put into the environment (XT_ACT_PERTURB 1.0); entropy 0; seed 42; train/branches/launch_conv2.sh). model_1000 (std
# 0.250, the end of the anneal) is the submitted policy.
STD = {"dir": "19_C75", "run": "C75", "from": "18_E75", "beta": 3.0, "used": 1000, "anneal": 1000, "iters": 1200,
       "perturb": 1.0, "cap": 7.5, "config": "configs/branches/E75.yaml", "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V"}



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


def step_chain(dry: bool) -> None:
    for tag, run, cfg, cap, iters, used, warm, anchor, cmax, beta in CHAIN:
        if ckpt_of(tag):
            log(f"[2 speed-6] {tag} done: {ckpt_of(tag).relative_to(REPO)}")
            continue
        if dry:
            log(f"[2 speed-6] TODO {tag} ({wheel_env(tag)['XT_WHEEL_ERA']}): {run} cfg {cfg} cap {cap} {iters} it, warm {warm}, anchor {anchor} "
                f"beta {beta} <= {cmax or 'all'}, model_{used} used next")
            continue
        w, a = ckpt_of(warm), ckpt_of(anchor)
        if w is None or a is None:
            raise SystemExit(f"[2 speed-6] {tag}: missing warm start / anchor ({warm}, {anchor})")
        lf = SP6 / f"{run}.train.log"
        lf.parent.mkdir(parents=True, exist_ok=True)
        if not sorted(TB.glob(f"*_{run}/model_{iters - 1}.pt")):   # not trained yet (an earlier launch may have)
            sh(["bash", "train/branches/launch_speedlane.sh", run, cfg, a.relative_to(REPO), f"{beta:g}", cmax, iters,
                f"{cap:g}", w.relative_to(REPO)], lf, wheel_env(tag))
        if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
            raise SystemExit(f"[2 speed-6] {tag} FAILED: no model_{used}.pt (see {lf})")
        p = collect(run, SP6 / tag, used, lf)
        log(f"[2 speed-6] {tag} done: {p.relative_to(REPO)} sha {sha(p)[:12]}")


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
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(out / f, REPO / "submission" / f)
    shutil.copy2(ck, REPO / "submission" / "final_weights.pt")             # the training checkpoint (actor + critic)
    shutil.copy2(ck.parent / "params" / "agent.yaml", REPO / "submission" / "agent.yaml")   # its PPO / runner config
    sh([PY, "runners/policy.py", "final.pt"])
    sh([PY, "scripts/export_final.py", "--check", "final.pt"])
    log(f"[5 export] final.pt = {ck.relative_to(REPO)} (sha {sha(REPO / 'final.pt')[:12]})")


def step_std(dry: bool) -> Path | None:
    """Step 19 C75: conv2 (method A) on E75_399, trained (or found) and model_1000 collected into logs/speed6/19_C75."""
    if ckpt_of(STD["dir"]):
        log(f"[3 C75] done: {ckpt_of(STD['dir']).relative_to(REPO)}")
        return ckpt_of(STD["dir"])
    start = ckpt_of(STD["from"])
    if start is None:
        log(f"[3 C75] waiting for {STD['from']}'s selected checkpoint")
        return None
    run = STD["run"]
    if dry:
        log(f"[3 C75] TODO {run}: launch_conv2.sh beta {STD['beta']} on {start.relative_to(REPO)}, keep model_{STD['used']}")
        return None
    lf = SP6 / f"{run}.train.log"
    if not sorted(TB.glob(f"*_{run}/model_{STD['iters'] - 1}.pt")):
        sh(["bash", "train/branches/launch_conv2.sh", run, start.relative_to(REPO), STD["config"], STD["task"],
            f"{STD['cap']:g}", CARRIED, STD["anneal"], STD["iters"], STD["beta"], STD["perturb"]], lf,
           wheel_env(STD["dir"]))
    if not sorted(TB.glob(f"*_{run}/model_{STD['used']}.pt")):
        raise SystemExit(f"[3 C75] FAILED: no model_{STD['used']}.pt (see {lf})")
    p = collect(run, SP6 / STD["dir"], int(STD["used"]), lf)
    log(f"[3 C75] done: {p.relative_to(REPO)} sha {sha(p)[:12]}")
    return p


def write_evaluation_std(ck: Path) -> None:
    """logs/eval/EVALUATION.md (guidelines section 2: speed, CoT, push recovery, payload) for C75 from its evaluation
    battery (train/branches/eval_c75.py) in logs/speed6/19_C75/eval: C75_m1000/ = final.pt, E75_399/ = the
    checkpoint before the std reduction, same seeds. The evidence files are copied next to it."""
    E = SP6 / STD["dir"] / "eval"
    C = E / f"C75_m{STD['used']}"
    c = json.load(open(C / "metrics.json"))
    s = json.load(open(E / "E75_399" / "metrics.json"))
    audit = json.load(open(C / "audit" / "audit.json"))
    res = audit["results"]
    rows = json.load(open(C / "screen288.json")) + json.load(open(C / "fresh288.json"))
    out = REPO / "logs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f2 = lambda v: "fell" if v is None else f"{float(v):.2f}"   # noqa: E731
    row = lambda name, f: f"| {name} | {f(c)} | {f(s)} |"   # noqa: E731
    L = ["# Evaluation of final.pt (simulation: official XTerra leg curve `xterra2026`, wheels 14 N.m / 35 rad/s)", "",
         f"`final.pt` = `{ck.relative_to(REPO)}` (step 19 C75: action-std convergence of E75_399, method A, beta "
         f"{STD['beta']}, model_{STD['used']}), exported with the command clamp (vx -1.5..7.5, vy +-1.0, wz +-1.5), "
         "lateral-acceleration envelope 2.943 m/s^2, heading hold k 2.0 and the zero-command wheel lock. Battery: "
         f"`train/branches/eval_c75.py`; files: `{E.relative_to(REPO)}`; the E75_399 column is the same "
         "battery on the checkpoint before the std reduction (same seeds).", "",
         "## Summary", "", "| measure | final.pt | E75_399 |", "|---|---|---|",
         row("mean action std (organisers: < 0.3)", lambda m: f"{m['std']:.3f}"),
         row("Terrain.py broad screen falls, 10 kg at a corner + random wheel friction (seeds 200-295 / 300-395)",
             lambda m: f"{m['falls_screen']}/{m['runs_screen']} + {m['falls_fresh']}/{m['runs_fresh']}"),
         row("the same screen with every sensor reading 20 ms late (seeds 200-295)",
             lambda m: f"{m['falls_lat20']}/{m['runs_lat20']}"),
         row("deploy audit checks passed", lambda m: f"{m['audit_pass']}/{m['audit_total']}"),
         row("slope battery falls (15 / 20 / 25 deg)", lambda m: f"{m['slope_falls']}/{m['slope_runs']}"),
         row("worst 5 s thigh RMS torque (N.m)", lambda m: f"{m['thigh_win5s_max']:.2f}"), "",
         "## Speed (flat ground, m/s)", "",
         "Speed probe: command ramped from rest, mean over 5-12 s. Organiser starter evaluator "
         "(`scripts/eval_policy_dhav1w.py`): step command from standstill, mean over 4-12 s.", "",
         "| command | probe 0 kg | probe 10 kg | organiser 0 kg | organiser 10 kg |", "|---|---|---|---|---|"]
    cmds = sorted({float(k.split("@")[1]) for k in list(c["speed"]) + list(c.get("org", {}))})
    for v in cmds:
        k = f"{v:.1f}"
        L.append(f"| {v:g} | {f2(c['speed'].get('0kg@' + k)) if '0kg@' + k in c['speed'] else '-'} | "
                 f"{f2(c['speed'].get('10kg@' + k)) if '10kg@' + k in c['speed'] else '-'} | "
                 f"{f2(c['org'].get('0kg@' + k)) if '0kg@' + k in c.get('org', {}) else '-'} | "
                 f"{f2(c['org'].get('10kg@' + k)) if '10kg@' + k in c.get('org', {}) else '-'} |")
    for t in ("top_speed_0kg", "top_speed_10kg"):
        if t in res:
            L.append(f"\nAudit `{t}` (ramp to 8 m/s): mean {res[t]['vx_mean']:.2f} m/s.")
    L += ["", "## Cost of transport (mechanical, deploy audit, flat)", "", "| scenario | speed m/s | CoT |", "|---|---|---|"]
    for t in ("fwd_1mps", "fwd_2mps", "fwd_3mps", "fwd_4mps", "fwd_5mps", "top_speed_0kg", "top_speed_10kg"):
        if t in res and res[t].get("cot_mech") is not None:
            L.append(f"| {t} | {res[t]['vx_mean']:.2f} | {res[t]['cot_mech']:.3f} |")
    L += ["", "## Push recovery (deploy audit: 250 N pushes / kicks, standing and moving)", "",
          "| scenario | fell | max tilt (deg) |", "|---|---|---|"]
    import math
    for t in sorted(k for k in res if "push" in k or "kick" in k):
        L.append(f"| {t} | {'yes' if res[t].get('fell') else 'no'} | {math.degrees(res[t].get('max_tilt_rad', 0.0)):.1f} |")
    L += ["", "## Lateral and yaw tracking (deploy audit)", "", "| scenario | vx | vy | wz | fell |", "|---|---|---|---|---|"]
    for t in sorted(k for k in res if k.startswith(("lat_", "yaw_", "turn_"))):
        r = res[t]
        L.append(f"| {t} | {r['vx_mean']:.2f} | {r['vy_mean']:.2f} | {r['wz_mean']:.2f} | {'yes' if r.get('fell') else 'no'} |")
    corner = {}
    for r in rows:
        sx, sy = r["dr"]["corner"]
        k = ("front" if sx > 0 else "rear") + ("-left" if sy > 0 else "-right")
        corner.setdefault(k, [0, 0])
        corner[k][1] += 1
        corner[k][0] += bool(r["fell"])
    L += ["", "## Payload (10 kg at the four corners, Terrain.py broad screen + fresh seeds, 576 runs)", "",
          "| payload corner | falls / runs |", "|---|---|"]
    for k, (n_f, n) in sorted(corner.items()):
        L.append(f"| {k} | {n_f}/{n} |")
    if "stand_10kg" in res:
        L.append(f"\nAudit `stand_10kg`: fell {'yes' if res['stand_10kg'].get('fell') else 'no'}; "
                 f"10 kg flat speed at cmd 6.5: {f2(c['speed'].get('10kg@6.5'))} m/s (probe).")
    (out / "EVALUATION.md").write_text("\n".join(L) + "\n")
    for src, dst in ((C / "metrics.json", "metrics_final.json"), (E / "E75_399" / "metrics.json", "metrics_E75_399.json"),
                     (C / "audit" / "audit.json", "audit.json"), (C / "speedprobe.json", "speedprobe.json"),
                     (C / "screen288.json", "terrain_screen288.json"), (C / "fresh288.json", "terrain_fresh288.json"),
                     (C / "slope" / "audit.json", "slope_audit.json"), (C / "torque_rms.json", "torque_rms.json")):
        if src.exists():
            shutil.copy2(src, out / dst)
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
            log("[5 export] nothing to export: C75 is not trained yet")
    step_tensorboard(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
