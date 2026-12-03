"""ONE command: the whole training from iteration 0 to the submitted final.pt (user 2026-12-03: "ensure one single file
runs the training from 0 to the end, including reducing standard error").

    PY=/home/team8914/miniconda3/envs/dhav/bin/python
    $PY train/run_all.py            # resume: every finished step is skipped (its output exists)
    $PY train/run_all.py --dry      # print the plan and which steps are done
    $PY train/run_all.py --from-zero   # move every earlier output to logs/_previous_<ts>/ first, then run all

Steps (each one's output is the next one's input; nothing is picked by hand):
  1. E2E pipeline S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V   (train/run_pipeline.py run, configs/pipeline.yaml)
     -> logs/pipeline/<stage>/{runs,gates,selected}
  2. speed-6 chain on S4V's selected checkpoint (train/branches/launch_speedlane.sh, configs/branches/speed6_*.yaml,
     seed 42, task E2E-S4V, ADR ranges = S4V's carried ranges), exactly as run on 2026-12-02:
       A2 (dash_lane, cap 6.5, 400 it) -> P (cap 6.5, 400) -> stage1 (cap 6.5, 201, model_200 used) -> stage2 (cap 7.0,
       400) -> stage4 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       X2 (stage5 config, cap 7.0, 400 it, warm + anchor 0.3 = stage4 model_399 at every command)
     -> logs/speed6/<NN_stage>/{runs,selected,train.log}
  3. speedmax fine-tuning (fine_tune/pbt, docs/speed6/SPEEDMAX_METHOD.md), REF = X2 model_399:
     coordinator init -> ref -> run (rounds until the stop rule) -> final (864-run acceptance)
     -> logs/speedmax/hub (every decision recomputable: coordinator.py redecide R --check)
  4. std convergence (docs/handover/e2e_live/STD_CONVERGENCE.md 4B, "convergence v2", tested 2026-11-30:
     branch_conv2_smoke, branch_conv2_1k): train/branches/launch_conv2.sh on the speedmax winner (X2 if no member was
     accepted) in its own training env: anchor = the candidate (scale current std), entropy 0, std annealed to 0.25
     over 700 it, 1000 it in total, exploration noise moved into the env (perturb 1.0), seed 42
     -> logs/convergence/{runs,selected,train.log,eval}
     Accepted only if the final mean action std < 0.3 (organisers' guideline) and the screen falls (288 + 288 fresh)
     are not significantly worse than the candidate's (Wilson 95 %, STD_CONVERGENCE.md 4B.5). Otherwise: stop, report.
  5. export: scripts/export_deploy.py (cap 7.0, lateral envelope 2.943, zero-command wheel lock) -> final.pt +
     deploy.yaml at the root and in submission/ (nothing is committed or pushed by this script).
Every step appends to logs/run_all.log. Reproducible = the same procedure from this one command, not bit-identical
(GPU nondeterminism), as the pipeline has always defined it.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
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
CONV = REPO / "logs" / "convergence"
SM_CFG = "fine_tune/speedmax.yaml"
CARRIED = "logs/pipeline/S4V/carried_ranges.json"
CAP = 7.0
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
CONV_ARGS = {"anneal": 700, "iters": 1000, "beta": 0.3, "perturb": 1.0, "run": "branch_conv2_speedmax"}
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", f"{CAP:g}"]


def log(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd: list[str], out: Path | None = None, env: dict | None = None) -> int:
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


def chain_ckpt(tag: str) -> Path | None:
    if tag == "S4V":
        return s4v_selected()
    d, *_, used = next(c[:6] for c in CHAIN if c[0] == tag)
    p = SP6 / tag / "selected" / f"model_{used}.pt"
    return p if p.exists() else None


def collect(run: str, dest: Path, used: int, log_file: Path) -> Path:
    """Copy a finished run (events, params, the checkpoint used next, console log) into its curated log folder."""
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
    if log_file.exists():
        shutil.copy2(log_file, dest / "train.log")
    return dest / "selected" / f"model_{used}.pt"


# --------------------------------------------------------------------------- #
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


def step_chain(dry: bool) -> bool:
    for tag, run, cfg, cap, iters, used, warm, anchor, cmax in CHAIN:
        if chain_ckpt(tag):
            log(f"[2 speed-6] {tag} done: {chain_ckpt(tag).relative_to(REPO)}")
            continue
        w, a = chain_ckpt(warm), chain_ckpt(anchor)
        if dry:
            log(f"[2 speed-6] TODO {tag}: {run} cfg {cfg} cap {cap} {iters} it, warm {warm}, anchor {anchor} <= {cmax or 'all'}")
            continue
        if w is None or a is None:
            raise SystemExit(f"[2 speed-6] {tag}: missing warm start / anchor ({warm}, {anchor})")
        lf = SP6 / f"{run}.train.log"
        lf.parent.mkdir(parents=True, exist_ok=True)
        sh(["bash", "train/branches/launch_speedlane.sh", run, cfg, str(a.relative_to(REPO)), "0.3", cmax, str(iters),
            f"{cap:g}", str(w.relative_to(REPO))], lf)
        if not sorted(TB.glob(f"*_{run}/model_{used}.pt")):
            raise SystemExit(f"[2 speed-6] {tag} FAILED: no model_{used}.pt (see {lf})")
        p = collect(run, SP6 / tag, used, lf)
        log(f"[2 speed-6] {tag} done: {p.relative_to(REPO)} sha {sha(p)[:12]}")
    return all(chain_ckpt(c[0]) for c in CHAIN)


def unit_active(u: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "-q", u]).returncode == 0


def speedmax_cfg(dry: bool) -> str:
    """The live search's config when a hub exists (it was initialised with it); else a copy with REF = this run's X2."""
    import yaml

    C = yaml.safe_load(open(REPO / SM_CFG))
    hub = REPO / C["hub"]["root"]
    if (hub / "state.json").exists():
        return SM_CFG
    x2 = chain_ckpt("13_x2_anchor399")
    out = "fine_tune/speedmax_run.yaml"
    if dry or x2 is None:
        return out
    C["ref"].update({"label": "X2 model_399 (this run)", "ckpt": str(x2.relative_to(REPO)), "sha256": sha(x2)})
    yaml.safe_dump(C, open(REPO / out, "w"), sort_keys=False)
    log(f"[3 speedmax] config {out}: REF = {x2.relative_to(REPO)} sha {sha(x2)[:12]}")
    return out


def step_speedmax(dry: bool) -> dict | None:
    cfg = speedmax_cfg(dry)
    import yaml

    C = yaml.safe_load(open(REPO / (cfg if (REPO / cfg).exists() else SM_CFG)))
    hub = REPO / C["hub"]["root"]
    fin = hub / "final" / "decision.json"
    if fin.exists():
        d = json.load(open(fin))
        log(f"[3 speedmax] done: winner {d.get('winner')}")
        return d
    if dry:
        log(f"[3 speedmax] TODO: coordinator init / ref / run / final with {cfg} (hub {hub.relative_to(REPO)})")
        return None
    co = [PY, "fine_tune/pbt/coordinator.py", "--config", cfg]
    while unit_active(C.get("unit", "xt-speedmax")):   # the search already runs as its unit: wait for it
        time.sleep(300)
    if not (hub / "state.json").exists():
        sh(co + ["init"])
    if not (hub / "ref" / "metrics.json").exists() and sh(co + ["ref"], REPO / "logs" / "run_all_speedmax.log"):
        raise SystemExit("[3 speedmax] REF evaluation failed")
    if not (hub / "STOPPED").exists():
        sh(co + ["run"], REPO / "logs" / "run_all_speedmax.log")
    if not (hub / "STOPPED").exists():
        raise SystemExit("[3 speedmax] the round loop ended without STOPPED (see the hub's PBT_LOG.md)")
    sh(co + ["final"], REPO / "logs" / "run_all_speedmax.log")
    d = json.load(open(fin))
    log(f"[3 speedmax] winner {d.get('winner')}")
    return d


def candidate(C: dict, dec: dict | None) -> dict:
    """The policy the convergence starts from: the speedmax winner, else REF (X2), with its own training env."""
    hub = REPO / C["hub"]["root"]
    w = (dec or {}).get("winner")
    if w:   # SPEEDMAX_METHOD.md: a winner must also be FASTER than REF (coordinator final checks robustness only)
        ref_speed = json.load(open(hub / "ref" / "metrics.json"))["speed"]
        w_speed = (dec.get("verdict") or {}).get(w, {}).get("speed")
        if w_speed is None or w_speed <= ref_speed:
            log(f"[4 convergence] speedmax winner {w} (speed {w_speed}) is not faster than REF ({ref_speed:.3f}): "
                f"the candidate stays REF")
            w = None
    if w:
        r, m = w.split("_")
        M = hub / "rounds" / r / m
        dn = json.load(open(M / "done.json"))
        return {"name": w, "ckpt": hub / dn["path"], "config": M / "work" / "pipeline.yaml", "task": C["task"],
                "metrics": M / "metrics.json", "fresh": M / "fresh.json"}
    return {"name": "REF", "ckpt": hub / "ref" / "model_REF.pt", "config": REPO / C["ref"]["config"],
            "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", "metrics": hub / "ref" / "metrics.json",
            "fresh": hub / "ref" / "fresh" / "r01.json"}


def mean_std_last(run_dir: Path) -> float | None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    vals = []
    for f in sorted(run_dir.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        if "Policy/mean_std" in ea.Tags().get("scalars", []):
            vals += [(e.step, e.value) for e in ea.Scalars("Policy/mean_std")]
    return max(vals)[1] if vals else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def step_convergence(dec: dict | None, dry: bool) -> Path | None:
    import yaml

    C = yaml.safe_load(open(REPO / SM_CFG))
    acc = CONV / "accepted.json"
    if acc.exists():
        a = json.load(open(acc))
        log(f"[4 convergence] done: {a}")
        return REPO / a["ckpt"] if a.get("accepted") else None
    if dry:
        log(f"[4 convergence] TODO: launch_conv2.sh on the speedmax winner ({CONV_ARGS})")
        return None
    c = candidate(C, dec)
    hub = REPO / C["hub"]["root"]
    run, last = CONV_ARGS["run"], CONV_ARGS["iters"] - 1
    if not sorted(TB.glob(f"*_{run}/model_{last}.pt")):
        log(f"[4 convergence] candidate {c['name']} {c['ckpt']} env {c['config']} task {c['task']}")
        sh(["bash", "train/branches/launch_conv2.sh", run, str(Path(c["ckpt"]).relative_to(REPO)),
            str(Path(c["config"]).relative_to(REPO)), c["task"], f"{CAP:g}",
            str((hub / "ref" / "carried_ranges.json").relative_to(REPO)), str(CONV_ARGS["anneal"]),
            str(CONV_ARGS["iters"]), str(CONV_ARGS["beta"]), str(CONV_ARGS["perturb"])], CONV / "train.log.tmp")
    if not sorted(TB.glob(f"*_{run}/model_{last}.pt")):
        raise SystemExit(f"[4 convergence] FAILED: no model_{last}.pt")
    (CONV / "train.log.tmp").replace(CONV / f"{run}.train.log") if (CONV / "train.log.tmp").exists() else None
    ck = collect(run, CONV, last, CONV / f"{run}.train.log")
    std = mean_std_last(sorted(TB.glob(f"*_{run}"))[-1])
    # judge: GPU probes + the speedmax CPU evaluation (288 screen) + the candidate's fresh seeds, vs the candidate
    sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
    import common as K  # noqa: E402
    import worker  # noqa: E402

    Cc = K.load_cfg(REPO / SM_CFG)
    ev = CONV / "eval"
    if not (ev / "gpu.json").exists():
        worker.gpu_probes(Cc, hub, ck, ev)
    if not (CONV / "metrics.json").exists():
        sh([PY, "fine_tune/pbt/eval_speedmax.py", "--ckpt", str(ck), "--out", str(ev), "--metrics",
            str(CONV / "metrics.json"), "--health", "ok", "--gpu", str(ev / "gpu.json"), "--workers",
            str(Cc.get("eval_workers", 8))], CONV / "eval.log")
    fr = json.load(open(c["fresh"])) if Path(c["fresh"]).exists() else None
    if fr and not (CONV / "fresh.json").exists():
        pol = sorted(ev.glob("S4V/gates/*/export/final.pt"))[-1]
        sh([PY, "fine_tune/pbt/eval_speedmax.py", "--fresh", "--policy", str(pol), "--out", str(ev), "--seed0",
            str(fr["seed0"]), "--seeds", str(fr.get("seeds", 96)), "--metrics", str(CONV / "fresh.json"),
            "--workers", str(Cc.get("eval_workers", 8))], CONV / "eval.log")
    m, mc = json.load(open(CONV / "metrics.json")), json.load(open(c["metrics"]))
    k = m["screen"]["falls"] + (json.load(open(CONV / "fresh.json"))["falls"] if fr else 0)
    n = m["screen"]["runs"] + (fr["runs"] if fr else 0)
    kc = mc["screen"]["falls"] + (fr["falls"] if fr else 0)
    lo, _ = wilson(k, n)
    _, hi_c = wilson(kc, n)
    ok = std is not None and std < 0.3 and lo <= hi_c
    res = {"candidate": c["name"], "ckpt": str(ck.relative_to(REPO)), "mean_std_last": std, "falls": f"{k}/{n}",
           "candidate_falls": f"{kc}/{n}", "wilson_lo": lo, "candidate_wilson_hi": hi_c, "speed": m["speed"],
           "candidate_speed": mc["speed"], "accepted": ok}
    json.dump(res, open(acc, "w"), indent=1)
    log(f"[4 convergence] {'ACCEPTED' if ok else 'NOT accepted'}: {res}")
    if not ok:
        raise SystemExit("[4 convergence] not accepted: final.pt NOT replaced; report and decide")
    return ck


def step_export(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[5 export] TODO" if dry else "[5 export] skipped (no accepted converged checkpoint)")
        return
    out = REPO / "logs" / "convergence" / "export"
    flags = subprocess.run([PY, "train/run_pipeline.py", "export-flags"], cwd=REPO, capture_output=True,
                           text=True).stdout.split()
    if sh([PY, "scripts/export_deploy.py", str(ck), "--out", str(out), *EXPORT_FLAGS, *flags]):
        raise SystemExit("[5 export] FAILED")
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(out / f, REPO / f)
        shutil.copy2(out / f, REPO / "submission" / f)
    sh([PY, "runners/policy.py", "final.pt"])
    sh([PY, "scripts/export_final.py", "--check", "final.pt"])
    log(f"[5 export] final.pt = {ck.relative_to(REPO)} (sha {sha(REPO / 'final.pt')[:12]}); commit by hand")


def from_zero() -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = REPO / "logs" / f"_previous_{ts}"
    for p in ("pipeline", "speed6", "speedmax", "convergence", "him_rsl_rl"):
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
    if not step_pipeline(a.dry) and a.dry:
        step_chain(True), step_speedmax(True), step_convergence(None, True), step_export(None, True)
        return 0
    step_chain(a.dry)
    dec = step_speedmax(a.dry)
    ck = step_convergence(dec, a.dry)
    step_export(ck, a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
