"""PBT coordinator on this PC (fine_tune/PBT_PORT_PLAN.md C.2, D.5, D.6, G.6, J): one hub, one training at a time
(user Q1 / Q13), member evaluations on the CPU while the next member trains (user Q16).

usage: coordinator.py [--config fine_tune/pbt.yaml] init
       coordinator.py ref                    # copy REF (S4V selected) into the hub, ww_probe + evaluate it
       coordinator.py run                    # the round loop until round rounds_max, the early-stop rule or <hub>/STOP
       coordinator.py status
       coordinator.py lineage <member> [--round R]
       coordinator.py final                  # Part J: top-2 PBT checkpoints vs the shipped final.pt and REF, fresh seeds

Round r: instructions -> worker.py segment per member (train, health, ww_probe, done.json) -> eval_member.py per
member (metrics.json) -> pbt_core.decide -> decision.json, PBT_LOG.md -> stop rules -> round r+1 instructions.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import pbt_core as pc  # noqa: E402
import pbt_rm_new  # noqa: E402
import pbt_sm  # noqa: E402
import pbt_v2 as v2  # noqa: E402
import archive as A  # noqa: E402
import run_pipeline as rp  # noqa: E402

POLL_S = 30


# --------------------------------------------------------------------------- #
# State and instructions.
# --------------------------------------------------------------------------- #
def load_state(H: Path) -> dict:
    st = K.read_json(H / "state.json")
    if st is None:
        raise SystemExit(f"no {H / 'state.json'}: run `coordinator.py init` first")
    return st


def save_state(H: Path, st: dict) -> None:
    K.write_json(H / "state.json", st)


def cmd_init(C: dict, H: Path) -> int:
    if K.is_sm(C) and not ((C.get("ref") or {}).get("ckpt") and C["ref"].get("sha256")):
        raise SystemExit("speedmax/robustmaxnew: set ref.label / ref.ckpt / ref.sha256 in the config first")
    if (H / "state.json").exists():
        raise SystemExit(f"{H / 'state.json'} exists: this hub is initialised (move it away to start over)")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=K.REPO, capture_output=True, text=True).stdout.strip()
    st = {"config": C["_path"], "code_hash": K.code_hash(C), "git_head": git, "created": K.now(),
          "members": {m: {"scales": dict(C["initial_scales"][m])} for m in C["members"]},
          "round": 1, "phase": "init", "best_F_by_round": {}, "history": [], "eval_attempts": {}}
    save_state(H, st)
    K.log(H, f"[init] hub {H}, members {C['members']}, code {st['code_hash'][:12]} (git {git[:8]})")
    return 0


def ref_ckpt(C: dict) -> tuple[Path, float]:
    st = rp.load_state()
    s = st["stages"][C["ref"]["stage"]]
    return Path(s["selected"]), float(s["cap"])


def cmd_ref_sm(C: dict, H: Path) -> int:
    """speedmax REF (docs/speed6/SPEEDMAX_METHOD.md): the checkpoint named in the config (`ref.ckpt`, chosen by the
    user), its params/, `ref.carried` ranges and `ref.cap`; GPU probes run `ref.gpu_repeats` times (bounds = the max,
    GPU nondeterminism), then the CPU evaluation (eval_speedmax.py) -> ref/metrics.json."""
    load_state(H)
    R = H / "ref"
    R.mkdir(parents=True, exist_ok=True)
    src = Path(C["ref"]["ckpt"])
    src = src if src.is_absolute() else K.REPO / src
    if not (R / "ref_meta.json").exists():
        if K.sha256(src) != C["ref"]["sha256"]:
            raise SystemExit(f"REF {src}: sha256 {K.sha256(src)} != config ref.sha256 {C['ref']['sha256']}")
        shutil.copy2(src, R / "model_REF.pt")
        if (R / "params").exists():
            shutil.rmtree(R / "params")
        if (src.parent / "params").exists():
            shutil.copytree(src.parent / "params", R / "params")
        else:
            (R / "params").mkdir(parents=True, exist_ok=True)
            for fn in ("deploy.yaml", "agent.yaml"):
                if (src.parent / fn).exists():
                    shutil.copy2(src.parent / fn, R / "params" / fn)
        car = Path(C["ref"]["carried"])
        shutil.copy2(car if car.is_absolute() else K.REPO / car, R / "carried_ranges.json")
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=K.REPO, capture_output=True, text=True).stdout.strip()
        tail = src.stem.split("_")[-1]
        sel_iter = int(C["ref"]["iter"]) if C["ref"].get("iter") is not None else (
            int(tail) if tail.isdigit() else 0)
        K.write_json(R / "ref_meta.json", {"source": str(src), "sha256": K.sha256(src), "selected_iter": sel_iter,
                                           "cap": float(C["ref"]["cap"]),
                                           "cap_source": "fine_tune config ref.cap", "config": C["ref"]["config"],
                                           "config_sha256": K.sha256(K.REPO / C["ref"]["config"]),
                                           "label": C["ref"].get("label"), "pipeline_commit": git,
                                           "copied_at": K.now()})
        K.log(H, f"[ref] REF = {C['ref'].get('label')} {src} (sha {K.sha256(src)[:12]}), cap {C['ref']['cap']}, "
                 f"config {C['ref']['config']}")
    import worker

    for i in range(1, int(C["ref"].get("gpu_repeats", 2)) + 1):
        f = R / "gpu_runs" / f"run{i}.json"
        if not f.exists():
            g = worker.gpu_probes(C, H, R / "model_REF.pt", R / "gpu_runs" / f"run{i}")
            K.write_json(f, g)
            K.log(H, f"[ref] GPU probes run {i}: ww {g['ww']['ww_events']} (fall after {g['ww']['ww_fall_after']}), "
                     f"selfcol {g['selfcol']}")
    if not (R / "metrics.json").exists():
        eval_tool = "fine_tune/pbt/eval_robustmaxnew.py" if K.mode(C) == "robustmaxnew" else "fine_tune/pbt/eval_speedmax.py"
        extra = ["--cap", str(float(C["ref"]["cap"]))] if K.mode(C) == "robustmaxnew" else []
        rc = subprocess.call([K.PY, eval_tool, "--ckpt", str(R / "model_REF.pt"), "--out",
                              str(R / "eval"), "--metrics", str(R / "metrics.json"), "--health", "ok", "--gpu",
                              str(R / "gpu_runs" / "run1.json"), "--iter",
                              str(K.read_json(R / "ref_meta.json")["selected_iter"]), *extra, *wk(C)], cwd=K.REPO,
                             stdout=open(R / "eval.log", "a"), stderr=subprocess.STDOUT)
        m = K.read_json(R / "metrics.json")
        if m is None:
            raise SystemExit(f"REF evaluation failed (rc {rc}, see {R / 'eval.log'})")
        sp_txt = (f"10kg {m['probe'].get('6@10kg', 0):.2f}/{m['probe'].get('6.5@10kg', 0):.2f}"
                  if K.mode(C) == "robustmaxnew" else f"speed objective {m['speed']:.3f} m/s")
        K.log(H, f"[ref] REF metrics: screen falls {m['screen']['falls']}/{m['screen']['runs']}, {sp_txt}, "
                 f"torque max {m['torque']['nm']:.2f} N*m, audit {m['audit']['audit_pass']}/{m['audit']['audit_total']}")
    return 0


def cmd_ref(C: dict, H: Path) -> int:
    """Copy REF (checkpoint, params/, the stage's carried_ranges.json, cap) and evaluate it once on the round seeds."""
    load_state(H)
    src, cap = ref_ckpt(C)
    R = H / "ref"
    R.mkdir(parents=True, exist_ok=True)
    if not (R / "ref_meta.json").exists():
        shutil.copy2(src, R / "model_REF.pt")
        if (R / "params").exists():
            shutil.rmtree(R / "params")
        shutil.copytree(src.parent / "params", R / "params")
        shutil.copy2(rp.PIPE / C["ref"]["stage"] / "carried_ranges.json", R / "carried_ranges.json")
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=K.REPO, capture_output=True, text=True).stdout.strip()
        K.write_json(R / "ref_meta.json", {"source": str(src.relative_to(K.REPO)), "sha256": K.sha256(src),
                                           "selected_iter": int(src.stem.split("_")[1]), "cap": cap,
                                           "cap_source": f"logs/pipeline/state.json stages.{C['ref']['stage']}.cap",
                                           "pipeline_commit": git, "copied_at": K.now()})
        K.log(H, f"[ref] REF = {src} (sha {K.sha256(src)[:12]}), cap {cap!r}")
    import worker

    if not (R / "eval" / "ww.json").exists():
        worker.ww_probe(C, H, R / "model_REF.pt", R / "eval" / "ww.json")
    if not (R / "metrics.json").exists():
        import eval_member

        m = eval_member.evaluate(C, H, R / "eval", cap, ckpt=R / "model_REF.pt", seeds=int(C["eval"]["seeds"]),
                                 seed0s=(int(C["eval"]["seed0"]),), speed_cmds=tuple(C["eval"]["speed_cmds"]),
                                 health="ok", ww=R / "eval" / "ww.json", metrics=R / "metrics.json")
        K.log(H, f"[ref] REF metrics: falls {m['falls']}/{m['runs']}, cruise {m.get('v_cruise55', 0):.3f}, "
                 f"top0/top10 {m['top0']:.2f}/{m['top10']:.2f}, audit {m['audit_pass']}/{m['audit_total']}, "
                 f"slope falls {m['slope_falls']}, ww {m['ww_events']}, CoT {m['cot']:.3f}")
    return 0


def parent_entry(H: Path, kind: str, r: int | None = None, m: str | None = None) -> dict:
    if kind == "REF":
        p = H / "ref" / "model_REF.pt"
        return {"kind": "REF", "path": str(p.relative_to(H)), "sha256": K.read_json(H / "ref" / "ref_meta.json")["sha256"]}
    u = K.passed_on(H, r, m)   # the scored checkpoint (user 2026-12-04)
    return {"kind": "member", "round": r, "member": m, "path": u["path"], "sha256": u["sha256"]}


def write_instructions(C: dict, H: Path, st: dict, r: int) -> None:
    """Round r's instruction.json per member (source C.2 step 1 / step 7)."""
    dec = K.read_json(K.rdir(H, r - 1) / "decision.json") if r > 1 else None
    wrote = False
    for m in C["members"]:
        f = K.mdir(H, r, m) / "instruction.json"
        if f.exists():
            continue
        wrote = True
        nudges, why = [], ""
        if dec is None:
            parent, scales, action = parent_entry(H, "REF"), st["members"][m]["scales"], "start"
        elif dec.get("version") == 2:   # search v2: parent = any archive snapshot (REF or rRR/mM)
            a = dec["actions"][m]
            action, scales, nudges, why = a["action"], a["scales"], a.get("nudges", []), a.get("why", "")
            parent = A.parent_entry(H, a["parent"])
        else:
            a = dec["actions"][m]
            action, scales = a["action"], a["scales"]
            if a["action"] == "restart_from_ref" or a["parent"] == "REF":
                parent = parent_entry(H, "REF")
            elif "/" in str(a["parent"]):   # robustmaxnew / speedmaxnew decisions name parents by archive id rRR/mM
                parent = A.parent_entry(H, a["parent"])   # (any earlier round); fixed 2026-12-04 at round 2
            else:
                parent = parent_entry(H, "member", r - 1, a["parent"])
        st["members"][m]["scales"] = dict(scales)
        K.write_json(f, {"round": r, "member": m, "slot": "local1", "iters_arg": int(C["iters_arg"]),
                         "seed": int(C["seed_base"]) * r + K.member_index(m), "scales": dict(scales),
                         "action": action, "why": why, "nudges": nudges, "parent": parent,
                         "env": {"freeze_forces": bool((C.get("v2") or {}).get("freeze_forces", False))},
                         "code_hash": st["code_hash"], "written_at": K.now()})
    if not wrote:
        return
    save_state(H, st)
    K.log(H, f"[round {r}] instructions written: " + ", ".join(
        f"{m} {st['members'][m]['scales'] or '{}'} <- {K.read_json(K.mdir(H, r, m) / 'instruction.json')['parent']['kind']}"
        for m in C["members"]))


# --------------------------------------------------------------------------- #
# Decision, stop rules, report.
# --------------------------------------------------------------------------- #
def best_F(dec: dict) -> float | None:
    if dec.get("version") == 2:
        return dec.get("best_F")
    return max((dec["rows"][k]["F"] for k in dec["rank"]), default=None)


def round_progress(C: dict, r: int) -> float | None:
    """Best penalised score of round r's members (max of F - P_pen over the decision rows), None if unknown."""
    d = K.read_json(K.rdir(K.hub(C), r) / "decision.json")
    if not d:
        return None
    v = [float(x["F"]) - float(x.get("P_pen") or 0.0) for x in (d.get("rows") or {}).values()
         if x.get("F") is not None]
    return max(v) if v else None


def stop_reason(C: dict, st: dict, r: int) -> str | None:
    """Source D.6 without the deadline rule (user Q13: no date bound)."""
    if r >= int(C["rounds_max"]):
        return f"round limit {C['rounds_max']}"
    allv = [h["round"] for h in st.get("history", []) if not h["rank"]]
    if len(allv) >= 2:   # source I.3: everyone vetoed twice -> stop PBT and report ...
        # ... unless the vetoed members are still improving (user 2026-12-05): the best penalised score of the latest
        # all-vetoed round (max over members of F - P_pen; F = R for robustmaxnew, F_speed for speedmaxnew) beats the
        # previous all-vetoed round's by early_stop.min_gain. Without both decision files: stop as before.
        prog = [round_progress(C, rr) for rr in allv[-2:]]
        if None in prog or prog[1] <= prog[0] + float(C["early_stop"]["min_gain"]):
            return (f"every member vetoed in rounds {allv}, no progress (best F - P_pen "
                    f"{prog[0] if prog[0] is None else round(prog[0], 2)} -> "
                    f"{prog[1] if prog[1] is None else round(prog[1], 2)}): stop and report")
    es = C["early_stop"]
    b = st["best_F_by_round"]
    if r >= int(es["from_round"]) and str(r - int(es["window"])) in b:
        now_f, then_f = b[str(r)], b[str(r - int(es["window"]))]
        # None = no eligible member that round: never an improvement; anything beats an earlier None
        improved = now_f is not None and (then_f is None or now_f >= then_f + float(es["min_gain"]))
        if not improved:
            return (f"stalled: best F {now_f} in round {r} not >= {then_f} + {es['min_gain']} "
                    f"(round {r - int(es['window'])})")
    return None


def fmt_row(m: str, row: dict, mt: dict, scales: dict) -> str:
    if row.get("F") is None:
        return f"| {m} | {scales} | - | - | - | - | - | - | {'; '.join(row['vetoes'])} |"
    return (f"| {m} | {scales} | {row['F']:+.2f} | {row['zf']:+.2f} | {row['zs']:+.2f} | {row['zt']:+.2f} | "
            f"{mt['falls']}/{mt['runs']} | {mt['top0']:.2f}/{mt['top10']:.2f} | {'; '.join(row['vetoes']) or '-'} |")


def auto_decision(C: dict, H: Path, r: int, best: str | None = None, inputs_out: Path | None = None) -> dict:
    """Search v2 (Part L): build the complete decision input (archive, rules snapshot, trust, nudges), write it to
    `inputs_out` first when given, then decide from it alone (so `redecide --check` can recompute it)."""
    sm = K.is_sm(C)
    if sm and best is not None:
        raise SystemExit("speedmax/robustmaxnew: selection is automatic (no user pick)")
    inp = A.inputs_sm(C, H, r) if sm else A.inputs(C, H, r, best)
    if inputs_out is not None:   # decide from the file as written: exactly what redecide --check will read
        K.write_json(inputs_out, inp)
        inp = K.read_json(inputs_out)
    else:
        inp = json.loads(json.dumps(inp, default=str))
    if K.mode(C) == "robustmaxnew":
        return pbt_rm_new.decide(inp)
    return pbt_sm.decide(inp) if sm else v2.decide(inp)


def decide_round(C: dict, H: Path, st: dict, r: int, best: str | None = None) -> dict:
    """The round's decision (decision.json): automatic (source rule) or with the user's best member (manual gate)."""
    metrics = {m: K.read_metrics(K.mdir(H, r, m) / "metrics.json") for m in C["members"]}
    scales = {m: K.read_json(K.mdir(H, r, m) / "instruction.json")["scales"] for m in C["members"]}
    d = auto_decision(C, H, r, best=best, inputs_out=K.rdir(H, r) / "decision_inputs.json")
    d["inputs_sha256"] = K.sha256(K.rdir(H, r) / "decision_inputs.json")
    K.write_json(K.rdir(H, r) / "decision.json", d)
    st["history"] = [h for h in st["history"] if h["round"] != r]
    bf = d.get("best_F")
    st["best_F_by_round"][str(r)] = bf
    st["history"].append({"round": r, "rank": d["rank"], "best_F": bf,
                          "actions": {m: (a["action"], a["parent"]) for m, a in d["actions"].items()},
                          "vetoed": [m for m, row in d["rows"].items() if row["vetoes"]]})
    if K.mode(C) == "robustmaxnew":
        lines = [f"\n### Round {r} decision ({K.now()})", "",
                 "| member | scales | R (fall/mgn) | F_speed | P_pen | falls screen / fresh | torque N*m | gap m | vetoes |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for m in C["members"]:
            row = d["rows"][m]
            rR = "-" if row["R"] is None else f"{row['R']:+.2f} ({row['R_fall']:+.1f}/{row['R_margin']:+.1f})"
            fs = "-" if row["F_speed"] is None else f"{row['F_speed']:+.2f}"
            pp = "-" if row["P_pen"] is None else f"{row['P_pen']:.2f}"
            tq = "-" if row["torque"] is None else f"{row['torque']:.2f}"
            gp = "-" if row["gap_min"] is None else f"{row['gap_min']:.4f}"
            lines.append(f"| {m} | {scales[m]} | {rR} | {fs} | {pp} | {row['falls']} / {row['fresh_falls']} | "
                         f"{tq} | {gp} | {'; '.join(row['vetoes']) or '-'} |")
    elif K.mode(C) == "speedmax":
        lines = [f"\n### Round {r} decision ({K.now()})", "",
                 "| member | scales | F (speed z) | speed m/s | falls screen / fresh | torque N*m | vetoes |",
                 "|---|---|---|---|---|---|---|"]
        for m in C["members"]:
            row = d["rows"][m]
            fF = "-" if row["F"] is None else f"{row['F']:+.2f}"
            sp = "-" if row["speed"] is None else f"{row['speed']:.3f}"
            tq = "-" if row["torque"] is None else f"{row['torque']:.2f}"
            lines.append(f"| {m} | {scales[m]} | {fF} | {sp} | {row['falls']} / {row['fresh_falls']} | {tq} | "
                         f"{'; '.join(row['vetoes']) or '-'} |")
    else:
        lines = [f"\n### Round {r} decision ({K.now()})", "",
                 "| member | scales | F | z_f | z_s | z_t | falls | top0/top10 | vetoes |", "|---|---|---|---|---|---|---|---|---|"]
        for m in C["members"]:
            lines.append(fmt_row(m, d["rows"][m], metrics[m], scales[m]))
    lines += ["", f"rank: {d['rank']}; best {d.get('best')} F {bf}" + (f"; BEST CHOSEN BY THE USER: {best}" if best else ""),
              f"rules active: {d.get('rules_active')}; trust {d['trust']['before']} -> {d['trust']['after']} "
              f"(hits model {d['trust']['hit_model']} / random {d['trust']['hit_random']}); model active "
              f"{d['model'].get('active')} on {d['model'].get('n_zf', d['model'].get('n'))} points",
              "actions: " + "; ".join(f"{m} {a['action']} <- {a['parent']} {a['scales']} ({a['why']})"
                                      for m, a in d["actions"].items()), ""]
    with open(H / "PBT_LOG.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return d


# --------------------------------------------------------------------------- #
# The round loop.
# --------------------------------------------------------------------------- #
def spawn(args: list[str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([K.PY, *args], cwd=K.REPO, stdout=open(log, "a"), stderr=subprocess.STDOUT)


def cmd_run(C: dict, H: Path) -> int:
    st = load_state(H)
    if st["code_hash"] != K.code_hash(C):
        raise SystemExit("code / config changed since `init` (code hash differs): every member must run the same code")
    snapshot_code(C, H, st["code_hash"])
    if not (H / "ref" / "metrics.json").exists():
        raise SystemExit("REF is not evaluated yet: run `coordinator.py ref` first")
    if (H / "STOPPED").exists():
        raise SystemExit(f"{H / 'STOPPED'} exists: {(H / 'STOPPED').read_text().strip()}")
    cap = float(K.read_json(H / "ref" / "ref_meta.json")["cap"])
    cfg = ["--config", C["_path"]]
    trainer = evaler = None
    tr_m = ev_m = None
    while True:
        r = int(st["round"])
        write_instructions(C, H, st, r)
        st["phase"] = "round"
        # ---- training: one member at a time, in member order ----
        if trainer is not None and trainer.poll() is not None:
            rc = trainer.returncode
            if rc == 3:
                K.log(H, f"[run] worker for {tr_m} stopped the search (code / REF mismatch, rc 3)")
                return 3
            if not (K.mdir(H, r, tr_m) / "done.json").exists():
                K.write_json(K.mdir(H, r, tr_m) / "done.json", {"round": r, "member": tr_m, "health": f"worker_rc_{rc}",
                                                              "ended": K.now()})
                K.log(H, f"[run] worker for r{r:02d}/{tr_m} exited {rc} without done.json: health worker_rc_{rc}")
            trainer = tr_m = None
        if trainer is None:
            todo = [m for m in C["members"] if not (K.mdir(H, r, m) / "done.json").exists()]
            if todo:
                tr_m = todo[0]
                st["running_train"] = f"r{r:02d}/{tr_m}"
                trainer = spawn(["fine_tune/pbt/worker.py", "segment", str(K.mdir(H, r, tr_m) / "instruction.json"), *cfg],
                                K.mdir(H, r, tr_m) / "worker.log")
            else:
                st["running_train"] = None
        # ---- evaluation: one at a time, on the CPU, overlapping the next training (user Q16) ----
        if evaler is not None and evaler.poll() is not None:
            if ev_m != "__REF__":
                M = K.mdir(H, r, ev_m)
                if not (M / "metrics.json").exists():
                    key = f"r{r:02d}/{ev_m}"
                    st["eval_attempts"][key] = st["eval_attempts"].get(key, 0) + 1
                    K.log(H, f"[run] evaluation of {key} failed (attempt {st['eval_attempts'][key]}, rc {evaler.returncode})")
                    if st["eval_attempts"][key] >= 2:   # source I.3: resubmit once; second failure = V0 this round
                        K.write_json(M / "metrics.json", {"eval_failed": "evaluation failed twice", "health":
                                                          K.read_json(M / "done.json", {}).get("health")})
            elif not A.ref_fresh(H, r).exists():
                K.log(H, f"[run] r{r:02d}/REF fresh screen exited rc {evaler.returncode} cleanly without output; will retry at gate")
            evaler = ev_m = None
        if evaler is None:
            for m in C["members"]:
                M = K.mdir(H, r, m)
                dn = K.read_json(M / "done.json")
                if dn is None or (M / "metrics.json").exists():
                    continue
                if not dn.get("path") or dn.get("ww_events") is None:
                    K.write_json(M / "metrics.json", {"eval_failed": "no checkpoint or no ww_probe "
                                                      f"(health {dn.get('health')})", "health": dn.get("health")})
                    K.log(H, f"[run] r{r:02d}/{m}: nothing to evaluate (health {dn.get('health')}): V0")
                    continue
                ev_m = m
                st["running_eval"] = f"r{r:02d}/{m}"
                if K.mode(C) == "robustmaxnew":
                    ckpts_f = M / "eval" / "ckpts.json"
                    ckpt_args = ["--ckpts-json", str(ckpts_f)] if ckpts_f.exists() else ["--ckpt", str(H / dn["path"])]
                    fr = C.get("fresh") or {}
                    fr_args = (["--fresh-seed0", str(int(fr["seed0_base"]) + 100 * (r - 1)),
                                "--fresh-seeds", str(int(fr["seeds"])), "--fresh-metrics", str(M / "fresh.json")]
                               if fr else [])
                    evaler = spawn(["fine_tune/pbt/eval_robustmaxnew.py", *ckpt_args, "--out", str(M / "eval"),
                                    "--health", str(dn["health"]), "--gpu", str(M / "eval" / "gpu.json"),
                                    "--metrics", str(M / "metrics.json"), "--cap", repr(cap), *fr_args, *wk(C)],
                                   M / "eval.log")
                    break
                if K.mode(C) == "speedmax":
                    evaler = spawn(["fine_tune/pbt/eval_speedmax.py", "--ckpt", str(H / dn["path"]), "--out",
                                    str(M / "eval"), "--health", str(dn["health"]), "--gpu",
                                    str(M / "eval" / "gpu.json"), "--metrics", str(M / "metrics.json"), *wk(C)],
                                   M / "eval.log")
                    break
                evaler = spawn(["fine_tune/pbt/eval_member.py", "--ckpt", str(H / dn["path"]), "--out", str(M / "eval"),
                                "--cap", repr(cap), "--health", str(dn["health"]), "--ww", str(M / "eval" / "ww.json"),
                                "--metrics", str(M / "metrics.json"), *cfg], M / "eval.log")
                break
            else:
                rf = A.ref_fresh(H, r)
                ref_pol = export_of(H / "ref" / "eval")
                fr = C.get("fresh") or {}
                if (K.mode(C) == "robustmaxnew" and fr and ref_pol is not None and not rf.exists()
                        and not st.get("_ref_fresh_tried_" + str(r))):
                    s0 = int(fr["seed0_base"]) + 100 * (r - 1)
                    st["_ref_fresh_tried_" + str(r)] = True
                    ev_m = "__REF__"
                    st["running_eval"] = f"r{r:02d}/REF_fresh"
                    K.log(H, f"[run] overlapping REF fresh-seed screen for round {r} (seeds {s0}+{fr['seeds']})")
                    evaler = spawn(["fine_tune/pbt/eval_robustmaxnew.py", "--fresh", "--policy", str(ref_pol),
                                    "--out", str(H / "ref" / "eval"), "--seed0", str(s0), "--seeds", str(fr["seeds"]),
                                    "--metrics", str(rf), *wk(C)], H / "ref" / "eval" / f"fresh_r{r:02d}.log")
                else:
                    st["running_eval"] = None
        save_state(H, st)
        # ---- decision when every member has metrics ----
        if all((K.mdir(H, r, m) / "metrics.json").exists() for m in C["members"]) and trainer is None \
                and evaler is None:
            if C.get("manual_gate", False):   # user rule 2026-12-01: the user picks each round's best member
                ch = K.rdir(H, r) / "choice.json"
                if not (K.rdir(H, r) / "decision_auto.json").exists():
                    fresh_checks(C, H, r, cap)   # v2 L.4: top members on never-used seeds, shown at the gate
                    K.write_json(K.rdir(H, r) / "decision_auto.json", auto_decision(C, H, r))
                    write_report(C, H, r)
                    K.log(H, f"[gate] round {r} evaluated: report {H / 'reports' / f'round_{r:02d}.md'}; WAITING for "
                             f"the user's choice (coordinator.py choose {r} <m0..m4|auto>)")
                if not ch.exists():
                    st["phase"] = f"awaiting_choice_r{r:02d}"
                    save_state(H, st)
                    time.sleep(POLL_S)
                    continue
                c = K.read_json(ch)
                best = None if c["best"] == "auto" else c["best"]
                K.log(H, f"[gate] round {r}: user's choice {c['best']} ({c.get('note', '')})")
                decide_round(C, H, st, r, best=best)
            else:   # user 2026-12-02: automatic selection after every round (same record as the manual gate)
                fresh_checks(C, H, r, cap)
                d = decide_round(C, H, st, r)
                write_report(C, H, r)
                K.log(H, f"[gate] round {r} decided AUTOMATICALLY: best {d.get('best')} (F {d.get('best_F')}); report "
                         f"{H / 'reports' / f'round_{r:02d}.md'}")
            why = stop_reason(C, st, r)
            if why is None and (H / "STOP").exists():
                why = "user STOP file"
            if why:
                (H / "STOPPED").write_text(f"{K.now()} stopped after round {r}: {why}\n")
                st["phase"] = "stopped"
                save_state(H, st)
                K.log(H, f"[run] STOPPED after round {r}: {why}. Next: `coordinator.py final`")
                return 0
            st["round"] = r + 1
            save_state(H, st)
            continue
        time.sleep(POLL_S)


def fresh_seed0(C: dict, r: int) -> int:
    return int(C["v2"]["fresh"]["seed0_base"]) + 100 * (r - 1)


def fresh_checks(C: dict, H: Path, r: int, cap: float) -> None:
    """Search v2 L.4, pooled (user 2026-12-02 "Yes, apply now"): every evaluated member and REF get 144 broad runs on
    the round's fresh seeds (never used by the search, the final or the pipeline); also backfills earlier rounds
    (from_round on) still missing them. Results: <member>/fresh.json, <hub>/ref/fresh/rRR.json. Blocking; resumes
    after a restart (finished checks are skipped)."""
    if K.is_sm(C):
        return fresh_checks_sm(C, H, r)
    fr = (C.get("v2") or {}).get("fresh")
    if not fr:
        return
    jobs = []
    for rr in range(int(fr.get("from_round", 1)), r + 1):
        if fr.get("ref"):
            jobs.append((rr, "REF", H / "ref" / "eval" / "export" / "final.pt", H / "ref" / "eval", A.ref_fresh(H, rr)))
        for m in C["members"]:
            M = K.mdir(H, rr, m)
            mt = K.read_json(M / "metrics.json")
            if mt is None or mt.get("eval_failed") or not (M / "eval" / "export" / "final.pt").exists():
                continue
            jobs.append((rr, m, M / "eval" / "export" / "final.pt", M / "eval", M / "fresh.json"))
    for rr, m, pol, out, dest in jobs:
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        K.log(H, f"[gate] round {rr}: fresh-seed check {m} (seeds {fresh_seed0(C, rr)}+{fr['seeds']})")
        subprocess.call([K.PY, "fine_tune/pbt/eval_member.py", "--policy", str(pol), "--out", str(out), "--cap",
                         repr(cap), "--fresh", "--seed0", str(fresh_seed0(C, rr)), "--seeds", str(fr["seeds"]),
                         "--metrics", str(dest), "--config", C["_path"]],
                        cwd=K.REPO, stdout=open(out / f"fresh_r{rr:02d}.log", "a"), stderr=subprocess.STDOUT)


def wk(C: dict) -> list[str]:
    """speedmax evaluation workers (config eval_workers; user 2026-12-03 "shift to 14 workers")."""
    return ["--workers", str(int(C["eval_workers"]))] if C.get("eval_workers") else []


def export_of(evaldir: Path) -> Path | None:
    """The wheel-lock export the speedmax evaluation judged (eval/S4V/gates/<n>/export/final.pt)."""
    p = sorted(evaldir.glob("S4V/gates/*/export/final.pt"))
    return p[-1] if p else None


def fresh_checks_sm(C: dict, H: Path, r: int) -> None:
    """speedmax: REF and every evaluated member of round r on the round's fresh seeds (seed0_base + 100 (r-1), 96
    seeds x 3 schedules = 288 runs), the same screen as the 288-run search screen. Blocking; finished checks skipped."""
    fr = C["fresh"]
    s0 = int(fr["seed0_base"]) + 100 * (r - 1)
    jobs = [("REF", export_of(H / "ref" / "eval"), H / "ref" / "eval", A.ref_fresh(H, r))]
    for m in C["members"]:
        M = K.mdir(H, r, m)
        mt = K.read_json(M / "metrics.json")
        if mt is None or mt.get("eval_failed"):
            continue
        jobs.append((m, export_of(M / "eval"), M / "eval", M / "fresh.json"))
    fresh_tool = "fine_tune/pbt/eval_robustmaxnew.py" if K.mode(C) == "robustmaxnew" else "fine_tune/pbt/eval_speedmax.py"
    for m, pol, out, dest in jobs:
        if dest.exists() or pol is None:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        K.log(H, f"[gate] round {r}: fresh-seed screen {m} (seeds {s0}+{fr['seeds']})")
        subprocess.call([K.PY, fresh_tool, "--fresh", "--policy", str(pol), "--out", str(out),
                         "--seed0", str(s0), "--seeds", str(fr["seeds"]), "--metrics", str(dest), *wk(C)],
                        cwd=K.REPO, stdout=open(out / f"fresh_r{r:02d}.log", "a"), stderr=subprocess.STDOUT)


def snapshot_code(C: dict, H: Path, code_hash: str) -> None:
    """Reproducibility: a copy of every file in the code hash (+ config + rules) per hash, <hub>/provenance/<hash>/."""
    d = H / "provenance" / code_hash[:16]
    if (d / "MANIFEST.json").exists():
        return
    files = list(K.CODE_FILES) + [str(Path(C["_path"]).resolve().relative_to(K.REPO)),
                                   (C.get("v2") or {}).get("rules", "fine_tune/pbt_rules.yaml"),
                                   "fine_tune/pbt/report.py", "fine_tune/pbt/replay.py", "scripts/mjlab/train.py",
                                   "fine_tune/pbt/report_sm.py", "fine_tune/pbt/archive.py",
                                   *([C["ref"]["config"]] if (C.get("ref") or {}).get("config") else [])]
    man = {}
    for f in files:
        src = K.REPO / f
        if src.exists():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / f)
            man[f] = K.sha256(src)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=K.REPO, capture_output=True, text=True).stdout.strip()
    K.write_json(d / "MANIFEST.json", {"code_hash": code_hash, "git_head": git, "files": man, "at": K.now()})


def cmd_redecide(C: dict, H: Path, r: int, check: bool) -> int:
    """Recompute round r's decision from its recorded decision_inputs.json alone; --check: must equal decision.json."""
    inp = K.read_json(K.rdir(H, r) / "decision_inputs.json")
    if inp is None:
        raise SystemExit(f"round {r} has no decision_inputs.json")
    if K.mode(C) == "robustmaxnew":
        d = pbt_rm_new.decide(inp)
    elif K.mode(C) == "speedmax":
        d = pbt_sm.decide(inp)
    else:
        d = v2.decide(inp)
    d["inputs_sha256"] = K.sha256(K.rdir(H, r) / "decision_inputs.json")
    if not check:
        print(json.dumps(d, indent=1, default=str))
        return 0
    rec = K.read_json(K.rdir(H, r) / "decision.json")
    same = json.dumps(d, sort_keys=True, default=str) == json.dumps(rec, sort_keys=True, default=str)
    print(f"round {r}: recomputed decision {'MATCHES' if same else 'DIFFERS FROM'} decision.json")
    return 0 if same else 1


def cmd_preview(C: dict, H: Path, r: int, best: str | None) -> int:
    """What round r's decision would be now (nothing written): actions, rules, model, trust."""
    d = auto_decision(C, H, r, best=best)
    for m, a in d["actions"].items():
        row = d["rows"][m]
        print(f"{m} {row['id']} F {row['F'] if row['F'] is None else round(row['F'], 2)} grace {row['grace']} "
              f"vetoes {row['vetoes']} -> {a['action']} <- {a['parent']} {a['scales']}  [{a['why']}]"
              + (f" rejected {[(x['scales'], x['blocked_by']) for x in a['rejected']]}" if a.get("rejected") else "")
              + (f" nudges {[(n['group'], n['dir'], n['src']) for n in a['nudges']]}" if a.get("nudges") else ""))
    print(f"best {d['best']} (F {d['best_F']}); rules active {d['rules_active']}; trust {d['trust']}")
    print(f"model {json.dumps(d['model'])} points {d['model_points']}")
    return 0


def write_report(C: dict, H: Path, r: int) -> None:
    (H / "reports").mkdir(parents=True, exist_ok=True)
    with open(H / "reports" / f"round_{r:02d}.err", "w") as err:
        if K.mode(C) == "robustmaxnew":
            tool = "fine_tune/pbt/report_rm_new.py"
        elif K.mode(C) == "speedmax":
            tool = "fine_tune/pbt/report_sm.py"
        else:
            tool = "fine_tune/pbt/report.py"
        subprocess.call([K.PY, tool, "--config", C["_path"], "--round", str(r)], cwd=K.REPO,
                        stdout=subprocess.DEVNULL, stderr=err)


def cmd_choose(C: dict, H: Path, r: int, best: str, note: str) -> int:
    if best != "auto" and best not in C["members"]:   # v2 L.2: any archive snapshot that may be a parent (rKK/mM)
        arc, _ = A.build(C, H, r)
        if best not in arc or not arc[best]["parent_ok"] or arc[best]["metrics"] is None:
            raise SystemExit(f"choose: {best} is not a member ({C['members']}), 'auto' or an evaluated hub snapshot rKK/mM")
    if not all((K.mdir(H, r, m) / "metrics.json").exists() for m in C["members"]):
        raise SystemExit(f"round {r} is not fully evaluated yet")
    if (K.rdir(H, r) / "decision.json").exists():
        raise SystemExit(f"round {r} is already decided")
    K.write_json(K.rdir(H, r) / "choice.json", {"round": r, "best": best, "by": "user", "note": note, "at": K.now()})
    K.log(H, f"[gate] choice for round {r} recorded: {best} ({note})")
    return 0


# --------------------------------------------------------------------------- #
# Status, lineage.
# --------------------------------------------------------------------------- #
def cmd_status(C: dict, H: Path) -> int:
    st = load_state(H)
    print(f"hub {H}  round {st['round']}  phase {st['phase']}  training {st.get('running_train')}  "
          f"evaluating {st.get('running_eval')}  best F by round {st['best_F_by_round']}")
    if (H / "STOPPED").exists():
        print((H / "STOPPED").read_text().strip())
    r = int(st["round"])
    for m in C["members"]:
        M = K.mdir(H, r, m)
        dn, mt = K.read_json(M / "done.json"), K.read_json(M / "metrics.json")
        print(f"  {m}: scales {st['members'][m]['scales']}  done {dn.get('health') if dn else '-'}"
              f"  s/it {dn.get('s_per_it') if dn else '-'}  metrics {'yes' if mt else '-'}")
    for h in st["history"][-3:]:
        print(f"  round {h['round']}: rank {h['rank']} best F {h['best_F']} vetoed {h['vetoed']} actions {h['actions']}")
    return 0


def lineage(C: dict, H: Path, m: str, r: int) -> dict:
    """Ancestry path from REF to (round r, member m): the piecewise-constant reward schedule (source B16 / J.4)."""
    segs = []
    rr, mm = r, m
    while True:
        ins = K.read_json(K.mdir(H, rr, mm) / "instruction.json")
        dn = K.read_json(K.mdir(H, rr, mm) / "done.json")
        segs.append({"round": rr, "member": mm, "scales": ins["scales"], "seed": ins["seed"],
                     "iters_arg": ins["iters_arg"], "parent_sha256": ins["parent"]["sha256"], "env": ins.get("env") or {},
                     "out_sha256": dn.get("sha256"), "run_dir": dn.get("run_dir"),
                     "used": K.passed_on(H, rr, mm),   # checkpoint passed on (scored one; last segment = the winner)
                     "segment_config": str(K.mdir(H, rr, mm) / "work" / "pipeline.yaml")})
        if ins["parent"]["kind"] == "REF":
            break
        rr, mm = ins["parent"]["round"], ins["parent"]["member"]
    meta = K.read_json(H / "ref" / "ref_meta.json")
    st = load_state(H)
    return {"ref": {"path": meta["source"], "sha256": meta["sha256"], "cap": meta["cap"]}, "segments": segs[::-1],
            "anchor_beta": C["anchor_beta"], "task": C["task"], "code_hash": st["code_hash"],
            "git_head": st["git_head"], "eval": K.read_json(K.mdir(H, r, m) / "metrics.json")}


def cmd_lineage(C: dict, H: Path, m: str, r: int | None) -> int:
    st = load_state(H)
    r = r or max(int(k) for k in st["best_F_by_round"])
    L = lineage(C, H, m, r)
    out = H.parent / f"lineage_{m}_r{r:02d}.json"
    K.write_json(out, L)
    print(f"{out}: {len(L['segments'])} segments: " + " -> ".join(f"r{s['round']:02d}/{s['member']} {s['scales']}"
                                                                  for s in L["segments"]))
    return 0


# --------------------------------------------------------------------------- #
# Final decision (Part J).
# --------------------------------------------------------------------------- #
def top_candidates(C: dict, H: Path, st: dict, k: int) -> list[tuple[int, str, float]]:
    """v2 L.2 / J: every hub snapshot re-scored with the current F; candidates = the best of each decided round (the
    user's pick) + the top k without a veto (deduplicated)."""
    last = max((h["round"] for h in st["history"]), default=0)
    arc, _ = A.build(C, H, last)
    ref = arc["REF"]["metrics"]
    sc = {i: v2.score_entry(e, ref) for i, e in arc.items() if i != "REF" and e["parent_ok"]}
    out = {}
    for h in st["history"]:
        d = K.read_json(K.rdir(H, h["round"]) / "decision.json")
        b = d.get("best") if d.get("version") == 2 else (f"r{h['round']:02d}/{d['rank'][0]}" if d.get("rank") else None)
        if b in sc and sc[b]["F"] is not None:
            out[b] = sc[b]["F"]
    ok = sorted((i for i, e in sc.items() if e["F"] is not None and not e["vetoes"]), key=lambda i: -sc[i]["F"])[:k]
    for i in ok:
        out[i] = sc[i]["F"]
    return [(int(i.split("/")[0][1:]), i.split("/")[1], f) for i, f in sorted(out.items(), key=lambda x: -x[1])]


def cmd_final_sm(C: dict, H: Path) -> int:
    """speedmax final acceptance (docs/speed6/SPEEDMAX_METHOD.md): every round's best (passed every bound) and REF on
    never-used seeds final.seed0 x final.seeds x 3 schedules (864 runs); a candidate is accepted only if its falls
    <= REF's + 1 per 288 runs and <= fall_cap per 288, every other measure on these seeds <= REF's, it passed every
    bound in its round, and it is faster. Writes <hub>/final/decision.json + FINAL.md; ships nothing."""
    st = load_state(H)
    Fd = H / "final"
    Fd.mkdir(parents=True, exist_ok=True)
    F = C["final"]
    import speedmax as S

    cands = {"REF": export_of(H / "ref" / "eval")}
    for h in st["history"]:
        d = K.read_json(K.rdir(H, h["round"]) / "decision.json")
        if d.get("best"):
            rr, m = int(d["best"].split("/")[0][1:]), d["best"].split("/")[1]
            cands[f"r{rr:02d}_{m}"] = export_of(K.mdir(H, rr, m) / "eval")
    res = {}
    fresh_tool = "fine_tune/pbt/eval_robustmaxnew.py" if K.mode(C) == "robustmaxnew" else "fine_tune/pbt/eval_speedmax.py"
    for name, pol in cands.items():
        rows = []
        for s0 in F["seed0"]:
            dest = Fd / name / f"screen_{s0}.json"
            if not dest.exists():
                (Fd / name).mkdir(parents=True, exist_ok=True)
                subprocess.call([K.PY, fresh_tool, "--fresh", "--policy", str(pol), "--out",
                                 str(Fd / name), "--seed0", str(s0), "--seeds", str(F["seeds"]), "--metrics",
                                 str(dest), *wk(C)], cwd=K.REPO, stdout=open(Fd / name / "final.log", "a"),
                                stderr=subprocess.STDOUT)
            rows += K.read_json(Fd / name / f"fresh_{s0}.json")
        res[name] = S.stats(rows, int(F["seed0"][0]))
    base = res["REF"]
    per288 = base["runs"] / 288.0
    cap = int(round(int(C["limits"]["fall_cap"]) * per288))
    extra = int(round(max(0, int(C["limits"]["fall_cap"]) - K.read_json(H / "ref" / "metrics.json")["screen"]["falls"])
                      * per288))
    verdict = {}
    ref_m = K.read_json(H / "ref" / "metrics.json")
    for n, v in res.items():
        if n == "REF":
            continue
        rr, m = int(n.split("_")[0][1:]), n.split("_")[1]
        mt = K.read_json(K.mdir(H, rr, m) / "metrics.json")
        why = []
        if v["falls"] > cap:
            why.append(f"falls {v['falls']}/{v['runs']} > {cap}")
        why += S._falls_family("final", v, base, extra, None)
        why += S._trips("final", v, base)
        if K.mode(C) == "robustmaxnew":
            import robustmaxnew as rm
            sc = rm.R_score({**mt, "fresh": v}, {**ref_m, "fresh": base})
            verdict[n] = {"falls": f"{v['falls']}/{v['runs']}", "R": sc["R"], "speed": sc["F_speed"],
                          "fails": why, "accepted": not why}
        else:
            verdict[n] = {"falls": f"{v['falls']}/{v['runs']}", "speed": mt["speed"], "fails": why, "accepted": not why}
    if K.mode(C) == "robustmaxnew":
        import robustmaxnew as rm
        acc = [n for n in verdict if verdict[n]["accepted"]]
        ok = rm.rank_members(acc, {n: {"R": verdict[n]["R"], "F_speed": verdict[n]["speed"]} for n in acc},
                            eps_R=float(C["limits"].get("tie_band", 2.5)))
    else:
        ok = sorted((n for n in verdict if verdict[n]["accepted"]), key=lambda n: -verdict[n]["speed"])
    K.write_json(Fd / "decision.json", {"candidates": {n: str(p) for n, p in cands.items()}, "stats": res,
                                        "verdict": verdict, "winner": ok[0] if ok else None, "written": K.now()})
    L = [f"# speedmax final ({K.now()})", "", f"Seeds {F['seed0']} x {F['seeds']} x 3 schedules; REF falls "
         f"{base['falls']}/{base['runs']}; cap {cap}, breakdown allowance REF + {extra}.", "",
         "| candidate | speed obj | falls | trips/min | unrecovered | verdict |", "|---|---|---|---|---|---|"]
    for n, v in res.items():
        vd = verdict.get(n)
        L.append(f"| {n} | {vd['speed'] if vd else '-'} | {v['falls']}/{v['runs']} | {v['trips_per_min']:.3f} | "
                 f"{v['unrecovered']} | {('ACCEPTED' if vd['accepted'] else 'fails: ' + '; '.join(vd['fails'])) if vd else 'reference'} |")
    L += ["", f"Winner: {ok[0] if ok else 'none (REF stays the submission)'}. Nothing is exported or replaced here."]
    (Fd / "FINAL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def cmd_final(C: dict, H: Path) -> int:
    """J.1-J.3: PBT top 2 (no veto, any round) vs the shipped final.pt (the pipeline's pick) and REF at its cap, on
    fresh seeds 600-695 / 700-795 (576 runs each). Writes <hub>/final/decision.json and FINAL.md; ships nothing."""
    st = load_state(H)
    Fd = H / "final"
    Fd.mkdir(parents=True, exist_ok=True)
    meta = K.read_json(H / "ref" / "ref_meta.json")
    cap = float(meta["cap"])
    F = C["final"]
    kw = dict(seeds=int(F["seeds"]), seed0s=tuple(int(s) for s in F["seed0"]), speed_cmds=tuple(F["speed_cmds"]))
    import eval_member
    import worker

    ship = Fd / "shipped"
    if not (ship / "final.pt").exists():
        ship.mkdir(parents=True, exist_ok=True)
        for f in ("final.pt", "deploy.yaml"):
            shutil.copy2(K.REPO / f, ship / f)
        K.write_json(ship / "source.json", {"final.pt": str(K.REPO / "final.pt"), "sha256": K.sha256(ship / "final.pt"),
                                            "pipeline_final": K.read_json(rp.PIPE / "state.json")["final"],
                                            "copied_at": K.now()})
    cands = {"shipped": {"policy": ship / "final.pt", "ckpt": H / "ref" / "model_REF.pt"},
             "REF": {"ckpt": H / "ref" / "model_REF.pt"}}
    for rr, m, f in top_candidates(C, H, st, int(F["top_k"])):
        dn = K.read_json(K.mdir(H, rr, m) / "done.json")
        cands[f"r{rr:02d}_{m}"] = {"ckpt": H / dn["path"], "round_F": f}
    res = {}
    for name, c in cands.items():
        out = Fd / name
        if not (out / "ww.json").exists():
            worker.ww_probe(C, H, c["ckpt"], out / "ww.json")
        if not (out / "metrics.json").exists():
            eval_member.evaluate(C, H, out / "eval", cap, ckpt=None if "policy" in c else c["ckpt"],
                                 policy=c.get("policy"), health="ok", ww=out / "ww.json", metrics=out / "metrics.json",
                                 **kw)
        res[name] = K.read_metrics(out / "metrics.json")
    base = res["shipped"]
    lo_hi = {n: pc.wilson(v["falls"], v["runs"]) for n, v in res.items()}
    verdict = {}
    for n, v in res.items():
        if n in ("shipped", "REF"):
            continue
        fz = pc.fitness(v, base)
        vet = pc.vetoes(v, base)
        rules = {"1 falls not significantly worse": lo_hi[n][0] <= lo_hi["shipped"][1],
                 "2 F_fresh >= +2.0": fz["F"] >= 2.0, "3-5 no veto vs the shipped pick": not vet}
        verdict[n] = {"F_vs_shipped": fz, "vetoes": vet, "rules": rules, "passes": all(rules.values()),
                      "falls": f"{v['falls']}/{v['runs']}", "wilson": lo_hi[n]}
    K.write_json(Fd / "decision.json", {"candidates": {n: str(c.get("policy") or c["ckpt"]) for n, c in cands.items()},
                                        "verdict": verdict, "wilson": lo_hi, "written": K.now()})
    lines = [f"# PBT final decision ({K.now()})", "", "Fresh seeds " + ", ".join(f"{s}-{s + int(F['seeds']) - 1}"
             for s in F["seed0"]) + f", law xterra2026, broad screen. Base = the shipped final.pt.", "",
             "| policy | falls | Wilson 95 % | cruise55 | top0 / top10 | CoT | slope falls | ww | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, v in res.items():
        vv = verdict.get(n)
        lines.append(f"| {n} | {v['falls']}/{v['runs']} | {lo_hi[n][0]:.3f}-{lo_hi[n][1]:.3f} | "
                     f"{v.get('v_cruise55', 0):.3f} | {v['top0']:.2f} / {v['top10']:.2f} | {v['cot']:.3f} | "
                     f"{v['slope_falls']} | {v['ww_events']} | "
                     f"{('PASSES rules 1-6' if vv['passes'] else 'fails: ' + '; '.join(k for k, ok in vv['rules'].items() if not ok) + ('; ' + '; '.join(vv['vetoes']) if vv['vetoes'] else '')) if vv else 'reference'} |")
    lines += ["", "Rule 7 (the user's visual check) is manual. Nothing is exported or replaced by this command."]
    (Fd / "FINAL.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("init", "ref", "run", "status", "final"):
        sub.add_parser(c)
    rp_ = sub.add_parser("redecide")
    rp_.add_argument("round", type=int)
    rp_.add_argument("--check", action="store_true")
    pv = sub.add_parser("preview")
    pv.add_argument("round", type=int)
    pv.add_argument("--best", default=None)
    cp = sub.add_parser("choose")
    cp.add_argument("round", type=int)
    cp.add_argument("best")
    cp.add_argument("--note", default="")
    lp = sub.add_parser("lineage")
    lp.add_argument("member")
    lp.add_argument("--round", type=int, default=None)
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    H = K.hub(C)
    if a.cmd == "init":
        return cmd_init(C, H)
    if a.cmd == "ref":
        return cmd_ref_sm(C, H) if K.is_sm(C) else cmd_ref(C, H)
    if a.cmd == "run":
        return cmd_run(C, H)
    if a.cmd == "status":
        return cmd_status(C, H)
    if a.cmd == "choose":
        return cmd_choose(C, H, a.round, a.best, a.note)
    if a.cmd == "redecide":
        return cmd_redecide(C, H, a.round, a.check)
    if a.cmd == "preview":
        return cmd_preview(C, H, a.round, a.best)
    if a.cmd == "lineage":
        return cmd_lineage(C, H, a.member, a.round)
    return cmd_final_sm(C, H) if K.is_sm(C) else cmd_final(C, H)


if __name__ == "__main__":
    sys.exit(main())
