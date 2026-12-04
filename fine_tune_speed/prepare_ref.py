"""Fill fine_tune_speed/speedmaxnew.yaml's ref block from step 17 (the robustness fine-tune's winner).

    python fine_tune_speed/prepare_ref.py [--dry]

REF = logs/speed6/17_finetune/selected/model_*.pt (step 17's collected winner, or hi7 when nothing beat it), its sha256,
iteration and its own reward scales G1..G4 (the last segment of logs/speed6/17_finetune/lineage.json; {} for hi7; its G5 scaled the old
thigh_drive term, replaced here by thigh_legs), so the speed search starts from the winner's env and multiplies it. Rewrites only the ref.label / ckpt / sha256 / iter /
scales lines (the rest of the file and its comments stay). Run BEFORE `coordinator.py init` (the config is hashed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "fine_tune_speed" / "speedmaxnew.yaml"
FT = REPO / "logs" / "speed6" / "17_finetune"


def ref_fields(ft: Path = FT) -> dict:
    ck = sorted((ft / "selected").glob("model_*.pt"))
    if not ck:
        raise SystemExit(f"no {ft / 'selected'}/model_*.pt: run `train/run_all.py --stop-after finetune` first")
    ck = ck[-1]
    lin = json.load(open(ft / "lineage.json")) if (ft / "lineage.json").exists() else {"segments": []}
    scales = dict(lin["segments"][-1]["scales"]) if lin.get("segments") else {}
    scales.pop("G5", None)   # G5 scaled the old thigh_drive term, which the speed base replaces with thigh_legs
    h = hashlib.sha256(ck.read_bytes()).hexdigest()
    return {"label": f"17_finetune {lin.get('winner') or 'hi7 (no winner)'}", "ckpt": str(ck.relative_to(REPO)),
            "sha256": h, "iter": int(ck.stem.split("_")[1]), "scales": {g: float(v) for g, v in sorted(scales.items())}}


def rewrite(text: str, f: dict) -> str:
    def sub(key: str, val: str, s: str) -> str:
        new, n = re.subn(rf"^(  {key}: )[^#\n]*?(\s*#.*)?$", lambda m: f"{m.group(1)}{val}" + (m.group(2) or ""), s,
                         count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"ref.{key} line not found in {CFG}")
        return new
    text = sub("label", json.dumps(f["label"]), text)
    text = sub("ckpt", f["ckpt"], text)
    text = sub("sha256", f["sha256"], text)
    text = sub("iter", str(f["iter"]), text)
    return sub("scales", json.dumps(f["scales"]).replace('"', ""), text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    f = ref_fields()
    new = rewrite(CFG.read_text(), f)
    print(json.dumps(f, indent=1))
    if not a.dry:
        CFG.write_text(new)
        print(f"wrote {CFG.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
