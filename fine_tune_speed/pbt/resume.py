"""Auto-resume of the PBT search after a reboot (user 2026-12-02 "Yes, add auto-resume"). Run at boot by the systemd
user unit xt-pbt-resume.service (fine_tune/xt-pbt-resume.service); safe to run by hand.

Does nothing when: xt-pbt is already running; <hub>/NO_AUTORESUME exists (touch it before ANY deliberate stop);
<hub>/STOPPED exists or the phase is 'stopped' (the search ended); <hub>/STOP exists (user asked for a clean stop).

Otherwise, for reproducibility (the same rule as the manual recovery of 2026-12-02 02:50): every segment of the current
round that started training but has no done.json is archived WHOLE to <hub>/_discarded/rRR_mM_interrupted_<ts>/
(train.log, worker.log, work/ and its run dir(s), plus MOVED.json; never evidence) and re-runs from scratch with its
unchanged instruction.json. Interrupted evaluations need nothing: eval_member reruns, and Terrain.py resumes its
per-seed runs from the .partial.jsonl. Then `running_*` is cleared, a [recovery] line is logged, and
fine_tune/launch.sh starts xt-pbt. A code-hash mismatch is never "fixed" here: the coordinator refuses to start and
the log says so.

usage: resume.py [--config fine_tune/pbt.yaml] [--dry]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402


def unit_active(name: str = "xt-pbt") -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "-q", name]).returncode == 0


def interrupted(C: dict, H: Path, r: int) -> list[str]:
    """Members of round r whose training started (train.log or a run dir) but never wrote done.json."""
    out = []
    for m in C["members"]:
        M = K.mdir(H, r, m)
        if (M / "done.json").exists() or not (M / "instruction.json").exists():
            continue
        if (M / "train.log").exists() or (M / "worker.log").exists() or run_dirs(C, r, m):
            out.append(m)
    return out


def run_dirs(C: dict, r: int, m: str) -> list[Path]:
    import run_pipeline as rp
    name = K.run_name(C, r, m)
    return sorted(p for p in rp.TB_ROOT.rglob(f"*_{name}") if p.is_dir())


def archive(C: dict, H: Path, r: int, m: str, dry: bool) -> Path:
    ts = K.now().replace(" ", "_").replace(":", "-")
    D = H / "_discarded" / f"r{r:02d}_{m}_interrupted_{ts}"
    M = K.mdir(H, r, m)
    moves = [(M / f, D / f"r{r:02d}" / m / f) for f in ("train.log", "worker.log", "work") if (M / f).exists()]
    moves += [(p, D / "runs" / p.name) for p in run_dirs(C, r, m)]
    if dry:
        for a, b in moves:
            print(f"[resume] would move {a} -> {b}")
        return D
    for a, b in moves:
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(a), str(b))
    shutil.copy2(M / "instruction.json", D / f"r{r:02d}" / m / "instruction.json")
    K.write_json(D / "MOVED.json", {"why": "interrupted segment (reboot / crash) archived by fine_tune/pbt/resume.py; "
                                    "the segment re-runs from scratch with the same instruction; NOT evidence",
                                    "moved": [[str(a), str(b)] for a, b in moves], "moved_at": K.now()})
    return D


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-launch", action="store_true", help="recover only (tests)")
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    H = K.hub(C)
    unit = C.get("unit", "xt-pbt")
    if unit_active(unit):
        print(f"[resume] {unit} is running: nothing to do")
        return 0
    for f, why in (("NO_AUTORESUME", "deliberate stop (NO_AUTORESUME)"), ("STOPPED", "search ended (STOPPED)"),
                   ("STOP", "user STOP file")):
        if (H / f).exists():
            print(f"[resume] {why}: not resuming")
            return 0
    st = K.read_json(H / "state.json")
    if st is None or st.get("phase") == "stopped":
        print("[resume] no running search (no state / phase stopped): not resuming")
        return 0
    r = int(st["round"])
    gone = interrupted(C, H, r)
    arch = {m: str(archive(C, H, r, m, a.dry).relative_to(H)) for m in gone}
    if a.dry:
        print(f"[resume] dry: round {r}, interrupted {gone}")
        return 0
    st["running_train"], st["running_eval"] = None, None
    st.setdefault("decisions_log", []).append({"at": K.now(), "what": f"[recovery] auto-resume: round {r}, "
                                               f"interrupted segments archived {arch}; relaunch",
                                               "code_hash_old": st["code_hash"], "code_hash_new": st["code_hash"]})
    K.write_json(H / "state.json", st)
    K.log(H, f"[recovery] auto-resume (fine_tune/pbt/resume.py): round {r}, phase {st.get('phase')}; interrupted "
             f"segments re-run from scratch with their instructions: {arch or 'none'}; relaunching {C.get('unit', 'xt-pbt')}")
    if a.no_launch:
        return 0
    rc = subprocess.call(["bash", str(K.REPO / C.get("launcher", "fine_tune/launch.sh"))], cwd=K.REPO)
    print(f"[resume] launch.sh rc {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
