"""Apply a config change to a running fine-tune at a round boundary, then resume it (user 2026-12-04: eval workers
8 -> 12 after round 1). Nothing that decides training or judging changes: only config keys listed in SAFE_KEYS.

    python fine_tune/ops/resume_after_round.py --config fine_tune/robustmaxnew.yaml --after-round 1 --set eval_workers=12

1. touches <hub>/STOP: the coordinator stops by itself right after round N is decided (STOPPED, phase "stopped");
2. waits for that (polls 60 s), checks STOPPED names round N and the user STOP file;
3. edits the config line, re-syncs state.json's code_hash to the new hash (old -> new logged in PBT_LOG.md and in
   <hub>/provenance/config_changes.json), sets round N + 1 / phase "round", removes STOP / STOPPED;
4. relaunches with the suite's launcher (xt-robustmaxnew). The next round's instructions are written from round N's
   decision exactly as without the stop.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAFE_KEYS = ("eval_workers",)   # evaluation parallelism only: every Terrain.py / probe run is deterministic per seed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--after-round", type=int, required=True)
    ap.add_argument("--set", required=True, help="key=value, key in SAFE_KEYS")
    a = ap.parse_args()
    key, val = a.set.split("=", 1)
    if key not in SAFE_KEYS:
        raise SystemExit(f"{key}: only {SAFE_KEYS} may change mid-search")
    cfg_path = (REPO / a.config).resolve()
    suite = cfg_path.parent if (cfg_path.parent / "pbt").exists() else REPO / "fine_tune"
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(suite / "pbt"))
    import common as K

    C = K.load_cfg(cfg_path)
    H = K.hub(C)
    (H / "STOP").touch()
    K.log(H, f"[ops] STOP requested: stop after round {a.after_round}, then set {key}={val} and resume "
             f"(fine_tune/ops/resume_after_round.py)")
    while not (H / "STOPPED").exists():
        time.sleep(60)
    txt = (H / "STOPPED").read_text()
    if f"after round {a.after_round}:" not in txt or "user STOP file" not in txt:
        K.log(H, f"[ops] NOT resuming: STOPPED says {txt.strip()!r} (expected round {a.after_round}, user STOP file)")
        return 2
    src = cfg_path.read_text()
    new, n = re.subn(rf"^{key}:\s*\S+", f"{key}: {val}", src, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"{key} not found in {cfg_path}")
    st = json.load(open(H / "state.json"))
    old_hash = st["code_hash"]
    if old_hash != K.code_hash(C):
        K.log(H, "[ops] NOT resuming: the code changed since init (hash differs before the config edit)")
        return 3
    cfg_path.write_text(new)
    new_hash = K.code_hash(K.load_cfg(cfg_path))
    st.update({"code_hash": new_hash, "round": a.after_round + 1, "phase": "round"})
    json.dump(st, open(H / "state.json", "w"), indent=1)
    rec = H / "provenance" / "config_changes.json"
    hist = json.load(open(rec)) if rec.exists() else []
    hist.append({"at": K.now(), "after_round": a.after_round, "change": {key: val}, "old_code_hash": old_hash,
                 "new_code_hash": new_hash, "why": "user 2026-12-04: evaluation workers 8 -> 12 (speed only)"})
    rec.parent.mkdir(parents=True, exist_ok=True)
    json.dump(hist, open(rec, "w"), indent=1)
    for f in ("STOP", "STOPPED"):
        (H / f).unlink(missing_ok=True)
    K.log(H, f"[ops] resumed at round {a.after_round + 1} with {key}={val}; code hash {old_hash[:12]} -> {new_hash[:12]}")
    rc = subprocess.call(["bash", str(REPO / C.get("launcher", "fine_tune/launch_robustmaxnew.sh"))], cwd=REPO)
    return rc


if __name__ == "__main__":
    sys.exit(main())
