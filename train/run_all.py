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
  4. three candidates (user 2026-12-03), picked by rule from the speedmax records: x2 = X2 model_399 (REF),
     fastest = the evaluated member with the highest speed objective, stable = the member with the fewest falls on
     its 288 screen + 288 fresh runs; their speedmax segments are copied to logs/speedmax/segments/
  5. per candidate: std convergence (docs/handover/e2e_live/STD_CONVERGENCE.md 4B, "convergence v2", tested
     2026-11-30: train/branches/launch_conv2.sh in the candidate's own training env, anchor = the candidate (scale
     current std), entropy 0, std annealed to 0.25 over 700 it, 1000 it, exploration noise moved into the env, seed 42)
     -> the same evaluation for all three (GPU probes, 288 screen, speed / torque probes, 864 runs on seeds 600 / 700
     / 1700) -> candidates/<name>/{final.pt, deploy.yaml, agent.yaml, MODEL_CARD.md}, logs/convergence/<name>/,
     one continuous TensorBoard run per candidate (logs/tensorboard/speedmax/cand_<name>)
  6. `run_all.py --choose x2|fastest|stable` ships the chosen candidate as final.pt (root + submission/); nothing is
     committed or pushed by this script.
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
    if not (dest / "selected" / "params").exists():   # the export reads params/deploy.yaml next to the checkpoint
        shutil.copytree(src / "params", dest / "selected" / "params")
    if not (dest / "selected" / "params").exists():   # the exporter reads params/ next to the checkpoint
        shutil.copytree(src / "params", dest / "selected" / "params")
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


# --------------------------------------------------------------------------- #
# Step 4-5: THREE candidates (user 2026-12-03 "prepare for all 3: x2, fastest, most stable ... in different folders
# inside the repo ... finally I can choose one"). Each gets the std convergence, the same evaluation and its own
# export folder candidates/<name>/; nothing is shipped until `run_all.py --choose <name>`.
# Selection rules (deterministic, from the speedmax hub's records; no hand pick):
#   x2      = REF (X2 model_399), the submission until now
#   fastest = the evaluated speedmax member with the highest speed objective (mean flat speed cmd 6.5/7.0, 0/10 kg)
#   stable  = the evaluated member with the fewest falls on its 288 screen + 288 fresh runs (ties: faster first)
# --------------------------------------------------------------------------- #
CAND_DIR = REPO / "candidates"


def members(C: dict) -> list[dict]:
    hub = REPO / C["hub"]["root"]
    out = []
    for mf in sorted(hub.glob("rounds/r[0-9][0-9]/m*/metrics.json")):
        m = json.load(open(mf))
        f = mf.parent / "fresh.json"
        dn = mf.parent / "done.json"
        if m.get("eval_failed") or not f.exists() or not dn.exists():
            continue
        fr = json.load(open(f))
        out.append({"id": f"{mf.parent.parent.name}/{mf.parent.name}", "dir": mf.parent, "speed": m["speed"],
                    "falls": m["screen"]["falls"] + fr["falls"], "runs": m["screen"]["runs"] + fr["runs"]})
    return out


def pick_candidates(C: dict) -> dict:
    hub = REPO / C["hub"]["root"]
    ms = members(C)
    if not ms:
        raise SystemExit("[4 candidates] no evaluated speedmax member")
    fast = max(ms, key=lambda x: (x["speed"], -x["falls"], x["id"]))
    stab = min(ms, key=lambda x: (x["falls"], -x["speed"], x["id"]))
    ref = json.load(open(hub / "ref" / "metrics.json"))

    def spec(name: str, m: dict | None) -> dict:
        if m is None:
            return {"name": name, "source": "REF", "ckpt": str((hub / "ref" / "model_REF.pt").relative_to(REPO)),
                    "config": C["ref"]["config"], "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V",
                    "metrics": str((hub / "ref" / "metrics.json").relative_to(REPO)), "speed": ref["speed"],
                    "segments": []}
        dn = json.load(open(m["dir"] / "done.json"))
        segs, cur = [], m["dir"]
        while True:   # lineage REF -> this member (parent links of the instructions)
            ins = json.load(open(cur / "instruction.json"))
            segs.append(f"{cur.parent.name}/{cur.name}")
            if ins["parent"]["kind"] == "REF":
                break
            cur = hub / "rounds" / f"r{int(ins['parent']['round']):02d}" / ins["parent"]["member"]
        return {"name": name, "source": m["id"], "ckpt": str((hub / dn["path"]).relative_to(REPO)),
                "config": str((m["dir"] / "work" / "pipeline.yaml").relative_to(REPO)), "task": C["task"],
                "metrics": str((m["dir"] / "metrics.json").relative_to(REPO)), "speed": m["speed"],
                "falls_576": f"{m['falls']}/{m['runs']}", "segments": segs[::-1]}
    return {"x2": spec("x2", None), "fastest": spec("fastest", fast), "stable": spec("stable", stab),
            "rules": {"fastest": "max speed objective over every evaluated member",
                      "stable": "min falls on 288 screen + 288 fresh, ties faster first"}}


def collect_segments(C: dict, segs: list[str]) -> None:
    """Copy a member's speedmax segments (events, params, checkpoint) into logs/speedmax/segments/<rRR_mM>/ so the
    continuous logs of a candidate live in the repository."""
    hub = REPO / C["hub"]["root"]
    for sid in segs:
        M = hub / "rounds" / sid
        dst = REPO / "logs" / "speedmax" / "segments" / sid.replace("/", "_")
        if (dst / "selected").exists():
            continue
        dn = json.load(open(M / "done.json"))
        out = M / "out"
        r = dst / "runs" / Path(dn["run_dir"]).name
        r.mkdir(parents=True, exist_ok=True)
        for ev in out.glob("events.out.tfevents.*"):
            shutil.copy2(ev, r / ev.name)
        if (out / "params").exists() and not (r / "params").exists():
            shutil.copytree(out / "params", r / "params")
        (dst / "selected").mkdir(parents=True, exist_ok=True)
        shutil.copy2(hub / dn["path"], dst / "selected" / Path(dn["path"]).name)
        for f in ("instruction.json", "done.json", "metrics.json", "fresh.json"):
            if (M / f).exists():
                shutil.copy2(M / f, dst / f)
        log(f"[4 candidates] segment {sid} -> {dst.relative_to(REPO)}")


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


FINAL_SEEDS = (600, 700, 1700)   # 864 never-used runs, the same for every candidate (speedmax.yaml final.seed0)


def step_candidate(C: dict, c: dict, dry: bool) -> dict | None:
    """std convergence v2 on candidate c in its own training env, then the same evaluation for every candidate
    (GPU probes + eval_speedmax: gate, 288 screen, speed / torque probes + 864 runs on FINAL_SEEDS), then the export
    to candidates/<name>/ with a model card. Returns the candidate's record."""
    name = c["name"]
    D = CONV / name
    rec_f = D / "result.json"
    if rec_f.exists():
        r = json.load(open(rec_f))
        log(f"[5 {name}] done: std {r['mean_std_last']}, falls {r['falls_288']} / {r['falls_864']}, speed {r['speed']:.3f}")
        return r
    if dry:
        log(f"[5 {name}] TODO: convergence v2 on {c['source']} ({c['ckpt']}), evaluation, export to candidates/{name}/")
        return None
    hub = REPO / C["hub"]["root"]
    run, last = f"branch_conv2_{name}", CONV_ARGS["iters"] - 1
    D.mkdir(parents=True, exist_ok=True)
    if not sorted(TB.glob(f"*_{run}/model_{last}.pt")):
        while subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.count("\n") >= 2:   # <= 2 GPU trainings in total
            time.sleep(300)
        log(f"[5 {name}] convergence v2 on {c['source']}: {c['ckpt']} env {c['config']} task {c['task']} {CONV_ARGS}")
        sh(["bash", "train/branches/launch_conv2.sh", run, c["ckpt"], c["config"], c["task"], f"{CAP:g}",
            str((hub / "ref" / "carried_ranges.json").relative_to(REPO)), str(CONV_ARGS["anneal"]),
            str(CONV_ARGS["iters"]), str(CONV_ARGS["beta"]), str(CONV_ARGS["perturb"])], D / f"{run}.train.log")
    if not sorted(TB.glob(f"*_{run}/model_{last}.pt")):
        raise SystemExit(f"[5 {name}] FAILED: no model_{last}.pt (see {D / f'{run}.train.log'})")
    ck = collect(run, D, last, D / f"{run}.train.log")
    std = mean_std_last(sorted(TB.glob(f"*_{run}"))[-1])
    sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
    import common as K  # noqa: E402
    import speedmax as S  # noqa: E402
    import worker  # noqa: E402

    Cc = K.load_cfg(REPO / SM_CFG)
    ev = D / "eval"
    wk = ["--workers", str(Cc.get("eval_workers", 8))]
    if not (ev / "gpu.json").exists():
        worker.gpu_probes(Cc, hub, ck, ev)
    if not (D / "metrics.json").exists():
        sh([PY, "fine_tune/pbt/eval_speedmax.py", "--ckpt", str(ck), "--out", str(ev), "--metrics",
            str(D / "metrics.json"), "--health", "ok", "--gpu", str(ev / "gpu.json"), *wk], D / "eval.log")
    pol = sorted(ev.glob("S4V/gates/*/export/final.pt"))[-1]
    rows = []
    for s0 in FINAL_SEEDS:
        f = ev / f"fresh_{s0}.json"
        if not f.exists():
            sh([PY, "fine_tune/pbt/eval_speedmax.py", "--fresh", "--policy", str(pol), "--out", str(ev), "--seed0",
                str(s0), "--seeds", "96", "--metrics", str(ev / f"final_{s0}.json"), *wk], D / "eval.log")
        rows += json.load(open(f))
    m = json.load(open(D / "metrics.json"))
    st864 = S.stats(rows, FINAL_SEEDS[0])
    pre = json.load(open(REPO / c["metrics"]))
    res = {"name": name, "source": c["source"], "lineage": ["S0..S4V", "speed-6 A2/P/stage1/stage2/stage4", "X2"]
           + c["segments"] + [f"convergence {run}"], "ckpt": str(ck.relative_to(REPO)), "mean_std_last": std,
           "std_ok": std is not None and std < 0.3, "speed": m["speed"], "speed_before_std": pre["speed"],
           "probe": m["probe"], "falls_288": f"{m['screen']['falls']}/{m['screen']['runs']}",
           "falls_288_before_std": f"{pre['screen']['falls']}/{pre['screen']['runs']}",
           "falls_864": f"{st864['falls']}/{st864['runs']}", "stats_864": st864, "torque": m["torque"],
           "audit": f"{m['audit']['audit_pass']}/{m['audit']['audit_total']}", "gap_min": m["audit"]["gap_min"],
           "ww": m["ww"]["ww_events"], "selfcol": sum(m["selfcol"].values()), "slope": m["slope"]}
    json.dump(res, open(rec_f, "w"), indent=1)
    export_candidate(name, ck, res)
    log(f"[5 {name}] std {std}, falls {res['falls_288']} / {res['falls_864']}, speed {m['speed']:.3f}")
    return res


def export_candidate(name: str, ck: Path, res: dict) -> None:
    out = CAND_DIR / name
    flags = subprocess.run([PY, "train/run_pipeline.py", "export-flags"], cwd=REPO, capture_output=True,
                           text=True).stdout.split()
    if sh([PY, "scripts/export_deploy.py", str(ck), "--out", str(out), *EXPORT_FLAGS, *flags], CONV / name / "export.log"):
        raise SystemExit(f"[5 {name}] export FAILED")
    for junk in ("final_unclamped.pt", "params"):
        p = out / junk
        if p.is_dir():
            shutil.rmtree(p)
    P = res["probe"]
    card = [f"# Candidate `{name}` ({res['source']} + std convergence)", "",
            f"Lineage: {' -> '.join(res['lineage'])}.", "",
            "| measure | value |", "|---|---|",
            f"| mean action std at the end of training | {res['mean_std_last']:.3f} ({'< 0.3 OK' if res['std_ok'] else 'NOT < 0.3'}) |",
            f"| speed objective (mean flat speed, cmd 6.5 / 7.0, 0 / 10 kg) | {res['speed']:.3f} m/s (before std step {res['speed_before_std']:.3f}) |",
            f"| flat speed cmd 6.5 / 7.0, 0 kg | {P['6.5@0kg']:.2f} / {P['7@0kg']:.2f} m/s |",
            f"| flat speed cmd 6.5 / 7.0, 10 kg | {P['6.5@10kg']:.2f} / {P['7@10kg']:.2f} m/s |",
            f"| falls, 288-run screen (seeds 200-295) | {res['falls_288']} (before std step {res['falls_288_before_std']}) |",
            f"| falls, 864 runs (seeds 600-695, 700-795, 1700-1795; same for every candidate) | {res['falls_864']} |",
            f"| worst 5 s motor torque | {res['torque']['nm']:.2f} N*m |",
            f"| audit | {res['audit']}, min self-clearance gap {res['gap_min'] * 1000:.1f} mm |",
            f"| same-side wheel contacts / self-contacts (probes) | {res['ww']} / {res['selfcol']} |",
            f"| slopes | {res['slope']['slope_falls']}/{res['slope']['slope_runs']} falls, {res['slope']['slope_targets_met']}/7 targets |",
            "", f"Checkpoint: `{res['ckpt']}`. Ship it with `python train/run_all.py --choose {name}`."]
    (out / "MODEL_CARD.md").write_text("\n".join(card) + "\n")
    log(f"[5 {name}] exported to {out.relative_to(REPO)} (final.pt sha {sha(out / 'final.pt')[:12]})")


def step_candidates(dry: bool) -> None:
    import yaml

    C = yaml.safe_load(open(REPO / SM_CFG))
    cf = CONV / "candidates.json"
    if cf.exists():
        cands = json.load(open(cf))
    elif dry:
        log("[4 candidates] TODO: pick x2 / fastest / stable from the hub's records")
        return
    else:
        cands = pick_candidates(C)
        CONV.mkdir(parents=True, exist_ok=True)
        json.dump(cands, open(cf, "w"), indent=1)
        log(f"[4 candidates] x2 = REF, fastest = {cands['fastest']['source']} ({cands['fastest']['speed']:.3f}), "
            f"stable = {cands['stable']['source']} ({cands['stable'].get('falls_576')})")
    for name in ("x2", "fastest", "stable"):
        if not dry:
            collect_segments(C, cands[name]["segments"])
        step_candidate(C, cands[name], dry)
    if not dry:
        rows = [json.load(open(CONV / n / "result.json")) for n in ("x2", "fastest", "stable")]
        L = ["# Candidates (choose one: `python train/run_all.py --choose <name>`)", "",
             "| name | source | std | speed obj | falls 288 | falls 864 | torque | audit |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['name']} | {r['source']} | {r['mean_std_last']:.3f} | {r['speed']:.3f} | {r['falls_288']} | "
                     f"{r['falls_864']} | {r['torque']['nm']:.2f} | {r['audit']} |")
        (CAND_DIR / "README.md").write_text("\n".join(L) + "\n\nEach folder: final.pt, deploy.yaml, agent.yaml, "
                                            "MODEL_CARD.md. Logs: logs/convergence/<name>/, one continuous "
                                            "TensorBoard run per candidate in logs/tensorboard/<name>/line.\n")
        log("[run_all] three candidates ready in candidates/: choose with --choose x2|fastest|stable")


def choose(name: str) -> None:
    src = CAND_DIR / name
    if not (src / "final.pt").exists():
        raise SystemExit(f"candidates/{name}/final.pt does not exist")
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(src / f, REPO / f)
    for f in ("final.pt", "deploy.yaml", "agent.yaml", "final_weights.pt", "MODEL_CARD.md"):
        if (src / f).exists():
            shutil.copy2(src / f, REPO / "submission" / f)
    json.dump({"chosen": name, "at": time.strftime("%F %T"), "final_pt_sha256": sha(REPO / "final.pt")},
              open(CONV / "chosen.json", "w"), indent=1)
    sh([PY, "runners/policy.py", "final.pt"])
    sh([PY, "scripts/export_final.py", "--check", "final.pt"])
    log(f"[choose] final.pt = candidates/{name} (sha {sha(REPO / 'final.pt')[:12]}); commit by hand")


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
    ap.add_argument("--choose", choices=("x2", "fastest", "stable"), default=None,
                    help="ship candidates/<name> as final.pt (root + submission/)")
    a = ap.parse_args()
    if a.choose:
        choose(a.choose)
        return 0
    if a.from_zero and not a.dry:
        from_zero()
    log(f"[run_all] start (dry {a.dry})")
    if not step_pipeline(a.dry) and a.dry:
        step_chain(True), step_speedmax(True), step_candidates(True)
        return 0
    step_chain(a.dry)
    step_speedmax(a.dry)
    step_candidates(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
