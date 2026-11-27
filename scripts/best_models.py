"""Best-model folders and the stop rule (CURRICULUM_PLAN 12.2).

Four folders, updated after every goal check (v2's single strict gate never passed, so for hours
nothing was saved):

    best_strict    no fall and no self-contact in every clean scenario, kerbs included   -> mean top speed 0 / 10 kg
    best_no_kerbs  the same without the kerb and obstacle-course scenarios               -> the same
    best_speed     full-stick test with no fall                                          -> slow-ramp top speed (0 kg)
    best_robust    full-stick test, drift battery (same checkpoint), pushes             -> top speed at 10 kg

Each folder holds the checkpoint, its run's ``params/`` folder, the exported ``final.pt`` with its
``deploy.yaml`` / ``agent.yaml``, ``results.json`` (the goal check) and ``best.json`` (folder, iteration,
score). Location: ``<run>/../best/<run_name>/<folder>`` unless ``--best-root`` / ``root`` is given
(CP 12.2 asks for a copy outside ``logs/``: pass a root outside it).

Stop rule (CP 12.2): two checks in a row that improve no folder -> ``flag`` (stop, find out why, resume
from the best stable model). A single bad check is a flag, not a verdict. ``history.json`` in the root
records every check.

    python scripts/best_models.py status <run_dir> [--best-root DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

FOLDERS = ("best_strict", "best_no_kerbs", "best_speed", "best_robust")
STOP_RULE_CHECKS = 2          # CP 12.2: two audits in a row without improvement


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def candidates(summary: dict) -> dict[str, float | None]:
    """Score per folder for this check's summary (``goal_watch`` latest/results ``summary``), or None
    when the check does not qualify. Higher is better."""
    s = summary
    t0, t10 = _num(s.get("top_speed_0kg")), _num(s.get("top_speed_10kg"))
    mean = 0.5 * (t0 + t10) if t0 is not None and t10 is not None else None
    out: dict[str, float | None] = {k: None for k in FOLDERS}
    if s.get("strict_no_fall") and not s.get("self_contact_strict"):
        out["best_strict"] = mean
    if s.get("no_kerbs_no_fall") and not s.get("self_contact_no_kerbs"):
        out["best_no_kerbs"] = mean
    if s.get("fullstick_no_fall"):
        out["best_speed"] = t0
    if s.get("fullstick_no_fall") and s.get("drift_pass_this_checkpoint") and s.get("push_pass"):
        out["best_robust"] = t10
    return out


def best_root(run_dir: Path, override: Path | None = None) -> Path:
    run_dir = Path(run_dir)
    return (Path(override) / run_dir.name) if override else run_dir.parent / "best" / run_dir.name


def read_best(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "best.json").read_text())
    except (OSError, ValueError):
        return None


def _copy_into(tmp: Path, ckpt: Path | None, export_dir: Path | None, results_path: Path | None) -> None:
    tmp.mkdir(parents=True)
    if ckpt is not None and ckpt.exists():
        shutil.copy2(ckpt, tmp / ckpt.name)
        params = ckpt.parent / "params"
        if params.is_dir():
            shutil.copytree(params, tmp / "params")
    if export_dir is not None and export_dir.is_dir():
        for f in export_dir.iterdir():
            if f.is_file() and f.name != "final_weights.pt":   # the checkpoint is already here
                shutil.copy2(f, tmp / f.name)
    if results_path is not None and results_path.exists():
        shutil.copy2(results_path, tmp / "results.json")


def update(run_dir: Path, iteration: int, summary: dict, *, ckpt: Path | None = None,
           export_dir: Path | None = None, results_path: Path | None = None,
           root: Path | None = None, log=print) -> dict:
    """Update the four folders; returns {"improved": [...], "scores": {...}, "stop_rule": {...}}."""
    root_dir = best_root(run_dir, root)
    root_dir.mkdir(parents=True, exist_ok=True)
    scores = candidates(summary)
    improved = []
    for name, score in scores.items():
        if score is None:
            continue
        folder = root_dir / name
        old = read_best(folder)
        if old is not None and _num(old.get("score")) is not None and score <= float(old["score"]):
            continue
        tmp = root_dir / f".{name}.tmp{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        _copy_into(tmp, ckpt, export_dir, results_path)
        (tmp / "best.json").write_text(json.dumps({
            "folder": name, "score": score, "iteration": int(iteration), "checkpoint": str(ckpt) if ckpt else None,
            "run": str(run_dir), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "top_speed_0kg": summary.get("top_speed_0kg"), "top_speed_10kg": summary.get("top_speed_10kg"),
            "summary": summary}, indent=1, default=str))
        old_dir = root_dir / f".{name}.old{os.getpid()}"
        if folder.exists():
            folder.replace(old_dir)
        tmp.replace(folder)
        shutil.rmtree(old_dir, ignore_errors=True)
        improved.append(name)
        log(f"[best] {name}: iteration {iteration} score {score:.3f} (was {old.get('score') if old else None})")
    hist_path = root_dir / "history.json"
    try:
        hist = json.loads(hist_path.read_text())
    except (OSError, ValueError):
        hist = []
    hist = [h for h in hist if h.get("iteration") != int(iteration)]
    hist.append({"iteration": int(iteration), "improved": improved, "scores": scores})
    hist.sort(key=lambda h: h["iteration"])
    tmp = hist_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(hist, indent=1))
    tmp.replace(hist_path)
    return {"improved": improved, "scores": scores, "stop_rule": stop_rule(hist), "root": str(root_dir)}


def stop_rule(history: list[dict], n: int = STOP_RULE_CHECKS) -> dict:
    """CP 12.2: ``n`` checks in a row without improving any folder -> flag. The first check of a run
    always counts as an improvement only if it filled a folder."""
    streak = 0
    for h in reversed(history):
        if h.get("improved"):
            break
        streak += 1
    return {"flag": streak >= n, "checks_without_improvement": streak, "n": n}


def status(run_dir: Path, root: Path | None = None) -> dict:
    r = best_root(run_dir, root)
    out = {name: (lambda b: {k: b.get(k) for k in ("iteration", "score", "top_speed_0kg", "top_speed_10kg")}
                  if b else None)(read_best(r / name)) for name in FOLDERS}
    try:
        out["stop_rule"] = stop_rule(json.loads((r / "history.json").read_text()))
    except (OSError, ValueError):
        out["stop_rule"] = stop_rule([])
    out["root"] = str(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--best-root", type=Path, default=None)
    a = ap.parse_args()
    print(json.dumps(status(a.run_dir, a.best_root), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
