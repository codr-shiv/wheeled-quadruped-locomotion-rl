"""Removed from train/run_all.py on 2026-12-06 (user: fine-tune code in fine_tune/, unused code discarded): the
robustmaxnew PBT fine-tune step 18 (search, lineage, replay, --ship 18_finetune). Step 18 is now r75 (CHAIN).
"""
# 18 fine-tune (user 2026-12-04; was step 17 before s75): robustmaxnew CDCL + PBT search on s70_299 (fine_tune/robustmaxnew.yaml, cap 7.0),
# run ONCE (bash fine_tune/launch_robustmaxnew.sh, then coordinator.py final); its winner's lineage (every segment's
# scales, seed, parent, checkpoint passed on) is recorded in FT["lineage"] and is what this step reproduces: from the
# search's own runs when they are on disk, else by replaying the segments in order (fine_tune/pbt/replay.py).
FT = {"dir": "18_finetune", "tag": "3 fine-tune", "from": "s75", "suite": "fine_tune",
      "config": "fine_tune/robustmaxnew.yaml", "hub": "logs/robustmaxnew/hub", "lineage": "fine_tune/lineage_s75.json",
      "replay_hub": "logs/robustmaxnew/replay_s75", "launcher": "fine_tune/launch_robustmaxnew.sh",
      "ref_config": "configs/branches/speed6_robusthope.yaml"}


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


def step_search(spec: dict, dry: bool) -> Path | None:
    """Steps 17 / 18: collect a fine-tune search's winner into logs/speed6/<dir>/{runs/NN_rRR_mM, selected,
    lineage.json, train_env.yaml, hub.json}: from the search's own runs, or (--from-zero) by replaying its lineage."""
    D, tag = SP6 / spec["dir"], spec["tag"]
    if ckpt_of(spec["dir"]):
        log(f"[{tag}] done: {ckpt_of(spec['dir']).relative_to(REPO)}")
        return ckpt_of(spec["dir"])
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


