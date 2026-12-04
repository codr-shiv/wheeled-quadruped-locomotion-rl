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
       08 A2 (dash lane, cap 6.5, 400 it) -> 09 P (cap 6.5, 400) -> 10 stage1 (cap 6.5, 201; model_200 used) ->
       11 stage2 (cap 7.0, 400) -> 12 stage4 (cap 7.0, 400); KL anchor 0.3 to S4V's selected, commands <= 5.5 m/s;
       13 X2 (stage5 config, cap 7.0, 400 it, warm start + KL anchor 0.3 = stage4 model_399, every command)
       14 wheel_m4 (Lim_33-35: actual max wheel speed 33-35 rad/s): X2's env + configs/branches/speed6_wheel_m4.yaml
          (mixed damping / v_nl; 35 -> [33, 35] rad/s over 300 it, held 200; gates shifted to 2.924 / 2.45),
          500 it, cap 7.0, warm start + KL anchor 0.2 = X2 model_399, every command; m4_300 (`model_300.pt`) used next.
       15 wheel_m5 (Lim_33-35 speed polish): m4_300's env + configs/branches/speed6_wheel_m5.yaml (held [33, 35] rad/s,
          anneal_iters 0, boosted wide/progress/thigh_drive/stroke_headroom), 400 it, cap 6.5, warm start + KL
          anchor 0.25 = m4_300, every command; m5_300 (`model_300.pt`) used next.
       16 wheel_m5_hi7 (cap extension, docs/speed6/REPRODUCE_X2_TO_HI7.md): m5's config with cap 7.0, 300 it,
          warm start + KL anchor 0.25 = m5_300, every command; hi7_299 (`model_299.pt`) used next.
  3. conv2 action-std reduction on hi7_299 (std -> 0.25 over 1000 it, held to 1200; anchor 0.3, cap 7.0)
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
W40_STEPS = ("08_A2", "09_P", "10_stage1", "11_stage2", "12_stage4", "13_x2_anchor399")


def wheel_env(tag: str) -> dict:
    return {"XT_WHEEL_ERA": "w40" if tag in W40_STEPS or tag == "pipeline" else "w35"}


CHAIN = (
    ("08_A2", "branch_speed6_A2", "configs/branches/speed6_dash_lane.yaml", 6.5, 400, 399, "S4V", "S4V", "5.5", 0.3),
    ("09_P", "branch_speed6_P", "configs/branches/speed6_P.yaml", 6.5, 400, 399, "08_A2", "S4V", "5.5", 0.3),
    ("10_stage1", "branch_speed6_stage1", "configs/branches/speed6_stage1.yaml", 6.5, 201, 200, "09_P", "S4V", "5.5", 0.3),
    ("11_stage2", "branch_speed6_stage2", "configs/branches/speed6_stage2.yaml", 7.0, 400, 399, "10_stage1", "S4V", "5.5", 0.3),
    ("12_stage4", "branch_speed6_stage4", "configs/branches/speed6_stage4.yaml", 7.0, 400, 399, "11_stage2", "S4V", "5.5", 0.3),
    ("13_x2_anchor399", "branch_speed6_x2_anchor399", "configs/branches/speed6_stage5.yaml", 7.0, 400, 399, "12_stage4",
     "12_stage4", "", 0.3),
    ("14_wheel_m4", "branch_speed6_wheel_m4", "configs/branches/speed6_wheel_m4.yaml", 7.0, 500, 300, "13_x2_anchor399",
     "13_x2_anchor399", "", 0.2),
    ("15_wheel_m5", "branch_speed6_wheel_m5", "configs/branches/speed6_wheel_m5.yaml", 6.5, 400, 300, "14_wheel_m4",
     "14_wheel_m4", "", 0.25),
    ("16_wheel_m5_hi7", "branch_speed6_wheel_m5_hi7", "configs/branches/speed6_wheel_m5.yaml", 7.0, 300, 299,
     "15_wheel_m5", "15_wheel_m5", "", 0.25),
)
WHEEL_W = "34.0"
# 17 fine-tune (user 2026-12-04): robustmaxnew CDCL + PBT search on hi7_299 (fine_tune/robustmaxnew.yaml, cap 7.0),
# run ONCE (bash fine_tune/launch_robustmaxnew.sh, then coordinator.py final); its winner's lineage (every segment's
# scales, seed, parent, checkpoint passed on) is recorded in FT["lineage"] and is what this step reproduces: from the
# search's own runs when they are on disk, else by replaying the segments in order (fine_tune/pbt/replay.py).
FT = {"dir": "17_finetune", "tag": "3 fine-tune", "from": "16_wheel_m5_hi7", "suite": "fine_tune",
      "config": "fine_tune/robustmaxnew.yaml", "hub": "logs/robustmaxnew/hub", "lineage": "fine_tune/lineage_hi7.json",
      "replay_hub": "logs/robustmaxnew/replay_hi7", "launcher": "fine_tune/launch_robustmaxnew.sh",
      "ref_config": "configs/branches/speed6_robusthope.yaml"}
# 18 speed fine-tune (user 2026-12-04; docs/speed6/speedmaxnew.md, fine_tune_speed/README.md): the same suite copied
# into fine_tune_speed/ with SPEED as the objective and every robustness bound vs step 17's winner; thigh_legs /
# knee_wall from patch 01 (applied here, after step 17); ref block from fine_tune_speed/prepare_ref.py.
FTS = {"dir": "18_speedtune", "tag": "3b speed fine-tune", "from": "17_finetune", "suite": "fine_tune_speed",
       "config": "fine_tune_speed/speedmaxnew.yaml", "hub": "logs/speedmaxnew/hub",
       "lineage": "fine_tune_speed/lineage_speed.json", "replay_hub": "logs/speedmaxnew/replay",
       "launcher": "fine_tune_speed/launch_speedmaxnew.sh", "ref_config": "configs/branches/speed6_speedmaxnew.yaml",
       "patch": "fine_tune_speed/patches/01_thigh_legs_knee_wall.patch"}
# 18 action-std convergence (plan: docs/handover/e2e_live/STD_CONVERGENCE.md section 7): conv2 (anchor at the current
# std, beta 0.3; exploration noise moved into the env, k 1.0; entropy 0; std set after the update), 1000-it anneal to
# 0.25 + 200 held, in the start model's OWN env (std_env()); the checkpoint = train/branches/select_std.py's choice
# among SELECT_ITS (all std 0.25) vs the start model under the fine-tune's bounds; none passes -> stop, ship nothing.
STD = {"dir": "19_conv2", "run": "branch_conv2_w35_ft", "from": "18_speedtune", "cap": 7.0,
       "anneal": 1000, "iters": 1200, "beta": 0.3, "perturb": 1.0, "select_its": (1000, 1100, 1199)}
HI7_ENV = ("configs/branches/speed6_wheel_m5.yaml", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V")   # hi7's own env
EXPORT_FLAGS = ["--lat-acc", "2.943", "--vx-max", "7.0", "--heading-hold", "2.0"]   # user 2026-12-04: heading hold k 2.0; clamp 7.0 m/s (trained to 7.0)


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


def _ft_record_lineage(spec: dict) -> dict | None:
    """After a search: the final acceptance's winner -> its lineage JSON (spec["lineage"], kept in git). None = no
    decision yet. A winner of None (nothing beat REF) is recorded as an empty lineage: the step passes its start on."""
    dec = REPO / spec["hub"] / "final" / "decision.json"
    if not dec.exists():
        return None
    d = json.load(open(dec))
    out = REPO / spec["lineage"]
    if d.get("winner"):
        rr, m = d["winner"].split("_")
        sh([PY, f"{spec['suite']}/pbt/coordinator.py", "--config", spec["config"], "lineage", m, "--round",
            str(int(rr[1:]))])
        src = REPO / spec["hub"] / ".." / f"lineage_{m}_r{int(rr[1:]):02d}.json"
        L = json.load(open(src))
        L["winner"] = d["winner"]
    else:
        meta = json.load(open(REPO / spec["hub"] / "ref" / "ref_meta.json"))
        L = {"winner": None, "segments": [], "ref": {"path": meta["source"], "sha256": meta["sha256"], "cap": meta["cap"]}}
    L["decision"] = str(dec.relative_to(REPO))
    json.dump(L, open(out, "w"), indent=1)
    log(f"[{spec['tag']}] lineage recorded: {out.relative_to(REPO)} (winner {L['winner']}, {len(L['segments'])} segments)")
    return L


def _ft_replay(spec: dict, L: dict) -> Path:
    """--from-zero: replay the recorded segments on today's start model (not bit-identical: GPU nondeterminism)."""
    H = REPO / spec["replay_hub"]
    start = ckpt_of(spec["from"])
    R = H / "ref"
    if not (R / "ref_meta.json").exists():
        R.mkdir(parents=True, exist_ok=True)
        shutil.copy2(start, R / "model_REF.pt")
        shutil.copytree(start.parent / "params", R / "params", dirs_exist_ok=True)
        shutil.copy2(REPO / CARRIED, R / "carried_ranges.json")
        json.dump({"source": str(start.relative_to(REPO)), "sha256": sha(start), "cap": float(L["ref"]["cap"]),
                   "selected_iter": int(start.stem.split("_")[1]), "config": spec["ref_config"],
                   "label": f"{spec['from']} (replay)"}, open(R / "ref_meta.json", "w"), indent=1)
    Lr = {**L, "ref": {**L["ref"], "sha256": sha(R / "model_REF.pt")}}
    lf = H / "lineage.json"
    json.dump(Lr, open(lf, "w"), indent=1)
    rc = sh([PY, f"{spec['suite']}/pbt/replay.py", lf, "--config", spec["config"], "--hub", H],
            SP6 / f"{spec['dir']}_replay.log", wheel_env(spec["dir"]))
    if rc != 0:
        raise SystemExit(f"[{spec['tag']}] replay FAILED (rc {rc}, see {SP6 / (spec['dir'] + '_replay.log')})")
    return H


def _speed_prereqs(dry: bool) -> bool:
    """Step 18 needs the thigh_legs / knee_wall terms (patch 01, applied only after step 17, so the running
    robustness search never saw a code change) and its ref block filled from step 17 (prepare_ref.py)."""
    terms = REPO / "xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py"
    patched = "\nclass knee_wall:" in terms.read_text()
    if dry:
        log(f"[{FTS['tag']}] patch 01 {'applied' if patched else 'NOT applied yet'}; ref from {FTS['from']}")
        return patched
    if not patched:
        rc = sh(["git", "apply", "-p1", FTS["patch"]])
        if rc != 0:
            raise SystemExit(f"[{FTS['tag']}] {FTS['patch']} does not apply")
        log(f"[{FTS['tag']}] applied {FTS['patch']}")
    rc = sh([PY, "fine_tune_speed/prepare_ref.py"])
    if rc != 0:
        raise SystemExit(f"[{FTS['tag']}] prepare_ref.py failed")
    return True


def step_search(spec: dict, dry: bool) -> Path | None:
    """Steps 17 / 18: collect a fine-tune search's winner into logs/speed6/<dir>/{runs/NN_rRR_mM, selected,
    lineage.json, train_env.yaml, hub.json}: from the search's own runs, or (--from-zero) by replaying its lineage."""
    D, tag = SP6 / spec["dir"], spec["tag"]
    if ckpt_of(spec["dir"]):
        log(f"[{tag}] done: {ckpt_of(spec['dir']).relative_to(REPO)}")
        return ckpt_of(spec["dir"])
    if spec is FTS:
        _speed_prereqs(dry)
    lin = REPO / spec["lineage"]
    L = json.load(open(lin)) if lin.exists() else (None if dry else _ft_record_lineage(spec))
    if L is None:
        msg = (f"[{tag}] TODO: search on {spec['from']} (bash {spec['launcher']}, then "
               f"{spec['suite']}/pbt/coordinator.py --config {spec['config']} final) -> {spec['lineage']}")
        if dry:
            log(msg)
            return None
        raise SystemExit(msg + ": the search has not finished")
    if dry:
        log(f"[{tag}] TODO: collect / replay {spec['lineage']} (winner {L.get('winner')}, {len(L['segments'])} segments)")
        return None
    start = ckpt_of(spec["from"])
    search_hub = REPO / spec["hub"]
    same_ref = (search_hub / "ref" / "ref_meta.json").exists() and \
        json.load(open(search_hub / "ref" / "ref_meta.json"))["sha256"] == sha(start)
    H = search_hub if same_ref else (_ft_replay(spec, L) if L["segments"] else None)
    (D / "selected").mkdir(parents=True, exist_ok=True)
    if not L["segments"]:   # nothing beat the start model: it is passed on
        shutil.copy2(start, D / "selected" / start.name)
        shutil.copytree(start.parent / "params", D / "selected" / "params", dirs_exist_ok=True)
    for i, s in enumerate(L["segments"], 1):
        M = H / "rounds" / f"r{int(s['round']):02d}" / s["member"]
        dn = json.load(open(M / "done.json"))
        r = D / "runs" / f"{i:02d}_r{int(s['round']):02d}_{s['member']}"
        r.mkdir(parents=True, exist_ok=True)
        for ev in (M / "out").glob("events.out.tfevents.*"):
            shutil.copy2(ev, r / ev.name)
        shutil.copytree(M / "out" / "params", r / "params", dirs_exist_ok=True)
        used = int(s["used"]["iter"])
        json.dump({"round": s["round"], "member": s["member"], "scales": s["scales"], "seed": s["seed"],
                   "cut": used, "run_dir": dn.get("run_dir")}, open(r / "segment.json", "w"), indent=1)
        if i == len(L["segments"]):
            src = M / "out" / f"model_{used}.pt"
            src = src if src.exists() else Path(dn["run_dir"]) / f"model_{used}.pt"
            shutil.copy2(src, D / "selected" / src.name)
            shutil.copytree(M / "out" / "params", D / "selected" / "params", dirs_exist_ok=True)
    shutil.copy2(lin, D / "lineage.json")
    if L["segments"]:   # the next step trains in the winner's OWN env: its last segment's config
        last = L["segments"][-1]
        shutil.copy2(H / "rounds" / f"r{int(last['round']):02d}" / last["member"] / "work" / "pipeline.yaml",
                     D / "train_env.yaml")
    json.dump({"hub": str((H or search_hub).relative_to(REPO)), "config": spec["config"]}, open(D / "hub.json", "w"))
    if L["segments"] and H is search_hub:   # the winner's own search evaluation (screen, fresh, audit, speed, torque)
        last = L["segments"][-1]
        Mw = H / "rounds" / f"r{int(last['round']):02d}" / last["member"]
        shutil.copytree(Mw / "eval", D / "eval", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("export", "*.partial.jsonl", "*.pt"))
        for f in ("metrics.json", "fresh.json"):
            if (Mw / f).exists():
                shutil.copy2(Mw / f, D / "eval" / f)
    p = ckpt_of(spec["dir"])
    log(f"[{tag}] done ({'search' if H is search_hub else 'replay' if H else 'no winner'}): "
        f"{p.relative_to(REPO)} sha {sha(p)[:12]}")
    return p


def step_finetune(dry: bool) -> Path | None:
    return step_search(FT, dry)


def step_speedtune(dry: bool) -> Path | None:
    return step_search(FTS, dry)


def std_env() -> tuple[str, str, str]:
    """(config, task, why) the std step trains in = its start model's own training env: the fine-tune winner's
    last-segment config (task E2E-PBT: fine_tune scales, frozen forces, wheel-band bias), else hi7's."""
    for spec in (FTS, FT):   # the latest search with a winner = the start model's own env
        te = SP6 / spec["dir"] / "train_env.yaml"
        if te.exists():
            return str(te.relative_to(REPO)), "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT", f"{spec['dir']} winner's env"
    return HI7_ENV[0], HI7_ENV[1], "hi7's env (no fine-tune winner)"


def step_std(dry: bool) -> Path | None:
    D, last = SP6 / STD["dir"], STD["iters"] - 1
    if ckpt_of(STD["dir"]):
        log(f"[3 std] done: {ckpt_of(STD['dir']).relative_to(REPO)}")
        return ckpt_of(STD["dir"])
    cfg, task, why = std_env()
    if dry:
        log(f"[3 std] TODO: launch_conv2.sh on {STD['from']} in {why} ({task}, {cfg}); {STD}")
        return None
    x2 = ckpt_of(STD["from"])
    lf = SP6 / f"{STD['run']}.train.log"
    if not sorted(TB.glob(f"*_{STD['run']}/model_{last}.pt")):
        sh(["bash", "train/branches/launch_conv2.sh", STD["run"], x2.relative_to(REPO), cfg, task,
            f"{STD['cap']:g}", CARRIED, STD["anneal"], STD["iters"], STD["beta"], STD["perturb"]], lf,
           wheel_env(STD["dir"]))
    if not sorted(TB.glob(f"*_{STD['run']}/model_{last}.pt")):
        raise SystemExit(f"[3 std] FAILED: no model_{last}.pt (see {lf})")
    run_dir = sorted(TB.glob(f"*_{STD['run']}"))[-1]
    src = json.load(open(SP6 / STD["from"] / "hub.json"))   # the start model's search: its REF bundle + bounds
    hub = REPO / src["hub"]
    sel = subprocess.run([PY, "train/branches/select_std.py", "--start", str(x2), "--run-dir", str(run_dir),
                          "--its", *[str(i) for i in STD["select_its"]], "--out", str(D / "eval"), "--hub", str(hub),
                          "--config", src["config"]], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, **wheel_env(STD["dir"])})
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


def write_evaluation(ck: Path, ev: Path, desc: str = "hi7 -> robustness fine-tune -> speed fine-tune -> action-std reduction") -> None:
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
    """--skip-std: evaluate m5_300 at 34 rad/s via eval_wheel_limit.py."""
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_wheel_limit.py --wmax 34.0 --seeds 96 on selected checkpoint")
        return
    ev = SP6 / "eval_wheel" / "wheel_m5_final"
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_wheel_limit.py", ck, "wheel_m5_final", "--wmax", WHEEL_W, "--seeds", "96"],
           SP6 / "eval_wheel" / "wheel_m5_final.log")


def step_eval(ck: Path | None, dry: bool) -> None:
    if dry or ck is None:
        log("[4 eval] TODO: train/branches/eval_speed6.py on the final checkpoint -> logs/eval")
        return
    ev = SP6 / "eval" / "wheel_m5_std"
    if not (ev / "summary.json").exists():
        sh([PY, "train/branches/eval_speed6.py", ck, "wheel_m5_std"], SP6 / "eval" / "wheel_m5_std.log",
           {"XT_EVAL_WHEEL_WMAX": WHEEL_W, "XT_EVAL_WHEEL_MODE": "damping"})
    write_evaluation(ck, ev, "X2 -> m4_300 -> m5_300 -> conv2")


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
    for p in ("pipeline", "speed6", "eval", "tensorboard", "him_rsl_rl", "robustmaxnew", "speedmaxnew"):
        if (REPO / "logs" / p).exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(REPO / "logs" / p), str(dst / p))
    (REPO / "logs" / "pipeline").mkdir(parents=True, exist_ok=True)
    log(f"[from-zero] earlier outputs moved to {dst.relative_to(REPO)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--from-zero", action="store_true")
    ap.add_argument("--stop-after", choices=("chain", "finetune", "speedtune", "std", "eval", "export"), default=None,
                    help="stop after this step (then rebuild TensorBoard); e.g. collect a chain step only")
    ap.add_argument("--ship", choices=("17_finetune", "18_speedtune"), default=None,
                    help="ship that step's selected checkpoint (no later step): its search evaluation -> logs/eval, "
                         "export -> final.pt (user 2026-12-04: final.pt = step 17's r01/m1 model_300, before std)")
    ap.add_argument("--skip-std", action="store_true",
                    help="ship the last chain step's selected checkpoint (wheel34) without the std reduction: "
                         "evaluate it (eval_wheel34.py) and export it (how final.pt of 2026-12-03 was built)")
    a = ap.parse_args()
    if a.from_zero and not a.dry:
        from_zero()
    log(f"[run_all] start (dry {a.dry}, stop after {a.stop_after or '-'}{', ship ' + a.ship if a.ship else ''})")
    step_pipeline(a.dry)
    step_chain(a.dry)
    if a.ship:   # ship a fine-tune step's checkpoint directly (its own search evaluation; no std step)
        ck = step_finetune(a.dry)
        if a.ship == "18_speedtune":
            ck = step_speedtune(a.dry)
        if not a.dry and ck is not None:
            ev = SP6 / a.ship / "eval"
            if not (ev / "terrain288.json").exists():
                raise SystemExit(f"[4 eval] {ev}: no search evaluation of the shipped checkpoint")
            write_evaluation(ck, ev, desc=f"{a.ship} winner ({json.load(open(SP6 / a.ship / 'lineage.json')).get('winner')}"
                                          f"), no action-std reduction yet")
        step_export(ck, a.dry, a.ship)
        step_tensorboard(a.dry)
        log("[run_all] finished")
        return 0
    if a.skip_std and a.stop_after != "chain":
        ck = ckpt_of(CHAIN[-1][0]) if not a.dry else None
        step_eval_wheel34(ck, a.dry)
        if a.stop_after != "eval":
            step_export(ck, a.dry, CHAIN[-1][0])
    elif a.stop_after != "chain":
        ft = step_finetune(a.dry)
        st = step_speedtune(a.dry) if (ft or a.dry) and a.stop_after != "finetune" else None
        ck = step_std(a.dry) if (st or a.dry) and a.stop_after not in ("finetune", "speedtune") else None
        if a.stop_after not in ("std", "finetune", "speedtune"):
            step_eval(ck, a.dry)
            if a.stop_after != "eval":
                step_export(ck, a.dry)
    step_tensorboard(a.dry)
    log("[run_all] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
