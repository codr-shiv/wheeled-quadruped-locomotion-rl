"""Config equivalence check for `run_pipeline.py adopt` (user 2026-11-30 16:15: "adopt the G and I runs").

Run in a subprocess with the environment the orchestrator would give the stage (`stage_env` + the S6 phase's
XT_E2E_PHASE / anchor). It rebuilds the task's environment and agent configs exactly as scripts/mjlab/train.py dumps
them (dataclasses.asdict -> mjlab dump_yaml) and diffs them with the offline run's params/env.yaml and
params/agent.yaml. Lines that train.py fills from its command line (num_envs, run_name, max_iterations) are ignored:
the orchestrator sets those itself (stage iterations, run name). Prints one JSON object
{"env_diff": [...], "agent_diff": [...]} (empty lists = identical).

usage: adopt_check.py <task> <run_dir> <seed> <experiment_name>
"""
from __future__ import annotations

import difflib
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IGNORE = ("num_envs:", "run_name:", "max_iterations:",
          # command fields added 2026-11-30 (SLOPE_ROOT_CAUSE.md F3) at their inert defaults: off in every run before
          "slope_standing: 0.0", "slope_cols: !!python/tuple []", "slope_cols: []")


def _lines(p: Path) -> list[str]:
    return [ln for ln in p.read_text().splitlines() if not ln.strip().startswith(IGNORE)]


def main() -> int:
    task, run, seed, exp = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    sys.path.insert(0, str(REPO))
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the xTerra tasks)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.os import dump_yaml

    env = load_env_cfg(task)
    env.seed = seed
    agent = load_rl_cfg(task)
    agent.seed, agent.experiment_name, agent.logger = seed, exp, "tensorboard"
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for key, cfg, name in (("env_diff", env, "env.yaml"), ("agent_diff", agent, "agent.yaml")):
            mine = Path(d) / name
            dump_yaml(mine, asdict(cfg))
            out[key] = list(difflib.unified_diff(_lines(run / "params" / name), _lines(mine), "run", "stage",
                                                 lineterm="", n=0))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
