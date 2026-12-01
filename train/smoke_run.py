#!/usr/bin/env python3
"""Smoke run of the WHOLE curriculum-v2 pipeline (every stage, gate, selection and final) at a tiny scale.

The smoke config is derived from configs/pipeline.yaml at run time (so the real config stays the only training config):
512 envs, ~100 iterations per stage, one gate per stage, 1 Terrain.py seed per screen, short critic warm-up / ramp /
std anneal. Everything goes to logs/smoke_pipeline/ (state, gates, final export, evaluation) and run names start with
"smoke_" under logs/him_rsl_rl/ (never matched by the real run's `e2e_*` globs).

    python train/smoke_run.py            # run (resumable: same command again)
    python train/smoke_run.py --clean    # delete logs/smoke_pipeline and the smoke_* run dirs first
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "logs" / "smoke_pipeline"
PREFIX = "smoke"


def smoke_cfg(P: dict, iters: int = 101) -> dict:
    S = copy.deepcopy(P)
    S["num_envs"] = 512
    S["save_interval"] = 50
    for s in S["stages"]:
        s["iterations"], s["min"] = iters, 50
    S["latency"]["steps"].update({"ceilings": [25, 40], "iters": 50})
    S["convergence"]["anneal_iters"] = 50
    S["training"]["critic_warmup"] = {"iters": 10, "max_iters": 20, "value_loss_ratio": 1.5, "ramp_iters": 20}
    S["reward"]["drift"]["unlock"]["hold_iters"] = 20
    S["total_iterations"] = sum(int(s["iterations"]) for s in S["stages"])
    g = S["gates"]
    g.update({"every": 100, "screen_seeds": 1, "stage_seeds": 1, "select_seeds": 1, "final_seeds": 1,
              "latency_seeds": 1, "eval_workers": 6})
    g["latency"]["screen_seeds"] = 1
    g["runup"] = {"angles": [25], "cmds": [4], "payloads": [0]}
    S["final"]["clamps"] = [5.5, 7.0]
    return S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    if a.clean:
        shutil.rmtree(OUT, ignore_errors=True)
        for d in (REPO / "logs" / "him_rsl_rl").rglob(f"*_{PREFIX}_*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    P = yaml.safe_load(open(REPO / "configs" / "pipeline.yaml"))
    cfg = OUT / "pipeline_smoke.yaml"
    yaml.safe_dump(smoke_cfg(P), open(cfg, "w"), sort_keys=False)
    env = {**os.environ, "XT_E2E_CONFIG": str(cfg), "XT_PIPE_DIR": str(OUT), "XT_RUN_PREFIX": PREFIX,
           "XT_EXPORT_DIR": str(OUT / "export"), "XT_EVAL_OUT": str(OUT / "eval")}
    print(f"[smoke] config {cfg}; state / gates / export under {OUT}", flush=True)
    return subprocess.call([sys.executable, str(REPO / "train" / "run_pipeline.py"), "run"], cwd=REPO, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
