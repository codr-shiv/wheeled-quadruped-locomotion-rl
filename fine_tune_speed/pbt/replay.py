"""Replay a PBT winner's lineage on this GPU (fine_tune/PBT_PORT_PLAN.md B16 / J.4): the segments from REF to the
winner, one after another, each warm-started from the previous segment's last checkpoint with that segment's scales
and seed, through the same worker code as the search. Not bit-identical (GPU nondeterminism), like the pipeline.

usage: replay.py <lineage.json> [--config fine_tune/pbt.yaml] [--hub logs/pbt/replay/<name>] [--dry]
The official reproduction path is the pipeline's fine-tune stage (user Q14: adopt); this is the independent check.
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import worker  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lineage", type=Path)
    ap.add_argument("--config", default=None)
    ap.add_argument("--hub", type=Path, default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    L = K.read_json(a.lineage)
    C = copy.deepcopy(K.load_cfg(a.config))
    src_hub = K.hub(C)
    C["run_prefix"] = C["run_prefix"] + "replay"
    H = (a.hub or (src_hub.parent / "replay" / a.lineage.stem)).resolve()
    C["hub"]["root"] = str(H)
    if L["code_hash"] != K.code_hash(K.load_cfg(a.config)):
        print(f"[replay] WARNING: code hash differs from the search's ({L['code_hash'][:12]}): replaying current code")
    if not (H / "ref" / "ref_meta.json").exists():
        shutil.copytree(src_hub / "ref", H / "ref", ignore=shutil.ignore_patterns("eval", "metrics.json"))
    meta = K.read_json(H / "ref" / "ref_meta.json")
    assert meta["sha256"] == L["ref"]["sha256"], "REF of the lineage differs from the hub's REF"
    parent = {"kind": "REF", "path": "ref/model_REF.pt", "sha256": meta["sha256"]}
    for i, s in enumerate(L["segments"], 1):
        M = K.mdir(H, s["round"], s["member"])
        ins = {"round": s["round"], "member": s["member"], "slot": "replay", "iters_arg": s["iters_arg"],
               "seed": s["seed"], "scales": s["scales"], "action": "replay", "parent": parent, "env": s.get("env") or {},
               "code_hash": K.code_hash(C), "written_at": K.now()}
        if not (M / "done.json").exists():
            K.write_json(M / "instruction.json", ins)
            rc = worker.run_segment(C, H, M / "instruction.json", code_check=False, do_ww=False, dry=a.dry)
            if a.dry:
                parent = {"kind": "member", "path": f"<segment {i} output>", "sha256": "-"}
                continue
            if rc != 0:
                return rc
        dn = K.read_json(M / "done.json")
        if dn.get("health") != "ok" or not dn.get("path"):
            print(f"[replay] segment {i} r{s['round']:02d}/{s['member']}: health {dn.get('health')}: stop")
            return 2
        path = dn["path"]
        it = (s.get("used") or {}).get("iter")
        if it is not None and not path.endswith(f"model_{it}.pt"):   # search passed on model_<it> (the scored one)
            src = Path(dn["run_dir"]) / f"model_{it}.pt"
            path = str(Path(path).parent / src.name)
            if not (H / path).exists():
                shutil.copy2(src, H / path)
        parent = {"kind": "member", "round": s["round"], "member": s["member"], "path": path,
                  "sha256": K.sha256(H / path)}
        print(f"[replay] segment {i}/{len(L['segments'])} done: {path} (search used "
              f"{(s.get('used') or {}).get('path', '-')}, replay sha {parent['sha256'][:12]})")
    print(f"[replay] final checkpoint: {H / parent['path']}" if not a.dry else "[replay] dry run done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
