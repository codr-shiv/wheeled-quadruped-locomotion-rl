"""Screen run of a pipeline stage with a few config values changed (SLOPE_PLAN.md 7 / 10.4 / 11.4). Offline: the run
name must start with "branch_" (run_pipeline.run_dirs() never matches it), never in the lineage.

The run is EXACTLY what the orchestrator would launch for the stage (run_pipeline.stage_env + train_cmd: warm start
from the previous stage's selected checkpoint, curriculum carry, KL anchor, cap, carried ADR ranges, seed), except:
  * a per-run copy of configs/pipeline.yaml with the --set overrides (dotted keys, YAML values), written next to the
    log, so nothing leaks through shell variables;
  * --iters iterations.
Screens only choose values: the chosen ones go into configs/pipeline.yaml as a [decision], and the pipeline trains the
stage itself.

usage: launch_screen.py --stage S4S --run branch_s4s_core05 --iters 400 [--set slope.relax_r=0.8 ...] [--dry]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402


def apply_set(P: dict, items: list[str]) -> dict:
    Q = copy.deepcopy(P)
    for it in items:
        key, val = it.split("=", 1)
        d = Q
        parts = key.split(".")
        for k in parts[:-1]:
            if k not in d:
                raise SystemExit(f"--set {key}: no key {k!r}")
            d = d[k]
        if parts[-1] not in d:
            raise SystemExit(f"--set {key}: no key {parts[-1]!r} (screens change existing values only)")
        d[parts[-1]] = yaml.safe_load(val)
    return Q


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--stage-set", nargs="*", default=[],
                    help="overrides of the stage's own entry in `stages` (e.g. anchor_beta=0.1)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if not a.run.startswith("branch_"):
        raise SystemExit("screen run names must start with branch_")
    out = REPO / "logs" / "branches" / "screens" / a.run
    out.mkdir(parents=True, exist_ok=True)
    P = apply_set(rp.load_cfg(), a.set)
    spec_d = next(x for x in P["stages"] if x["name"] == a.stage)
    for it in a.stage_set:
        k, v = it.split("=", 1)
        if k not in spec_d and k != "anchor_beta":
            raise SystemExit(f"--stage-set {k}: not a key of stage {a.stage}")
        spec_d[k] = yaml.safe_load(v)
    cfg = out / "pipeline.yaml"
    yaml.safe_dump(P, open(cfg, "w"), sort_keys=False)
    rp.CONFIG_PATH = cfg
    st = rp.load_state()
    env = rp.stage_env(P, st, a.stage)
    spec = rp.stage_spec(P, a.stage)
    warm = rp.selected_ckpt(st, spec["warm"])
    cmd = rp.train_cmd(P, a.stage, a.iters, a.run, warm=warm)
    rec = {"stage": a.stage, "run": a.run, "iters": a.iters, "set": a.set, "stage_set": a.stage_set, "cmd": cmd,
           "env": {k: v for k, v in env.items() if k.startswith(("XT_", "OMP", "PYTORCH"))}}
    json.dump(rec, open(out / "launch.json", "w"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    if a.dry:
        return 0
    os.chdir(REPO)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    raise SystemExit(main())
