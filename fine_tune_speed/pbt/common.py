"""Shared helpers of the PBT reward-group search (fine_tune/PBT_PORT_PLAN.md): config, hub layout, hashes, state.

Hub tree (<hub> = fine_tune/pbt.yaml hub.root, G.6 of the plan):
  ref/      model_REF.pt  params/  carried_ranges.json  ref_meta.json  eval/  metrics.json
  rounds/rRR/mM/  instruction.json  work/pipeline.yaml  train.log  out/{model_<N>.pt,params/,events.*,console.log.gz}
                  done.json  eval/{export/,audit/,speedprobe.json,terrain_*.json,slope/,ww.json}  metrics.json
  rounds/rRR/decision.json
  state.json  PBT_LOG.md  STOP (user)  STOPPED (coordinator)  locks/  final/
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import fcntl
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PY = os.environ.get("PY", sys.executable)
DEFAULT_CONFIG = REPO / "fine_tune_speed" / "speedmaxnew.yaml"
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Files whose content defines what a segment trains / how it is judged: every worker checks this hash against the
# hub's state (source D.1 "code version", here a content hash because the code may be uncommitted).
CODE_FILES = ("fine_tune_speed/pbt/common.py", "fine_tune_speed/pbt/pbt_core.py", "fine_tune_speed/pbt/pbt_v2.py", "fine_tune_speed/pbt/archive.py", "fine_tune_speed/pbt/worker.py", "fine_tune_speed/pbt/eval_member.py",
              "fine_tune_speed/pbt/coordinator.py", "xterra_loco/mjlab/tasks/velocity/config/dhav1w/e2e_env_cfg.py",
              "xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py", "configs/pipeline.yaml",
              # speedmax / robustmaxnew (docs/speed6/{SPEEDMAX_METHOD,robustmaxnew}.md)
              "fine_tune_speed/pbt/speedmax.py", "fine_tune_speed/pbt/eval_speedmax.py", "fine_tune_speed/pbt/pbt_sm.py",
              "fine_tune_speed/pbt/speedmaxnew.py", "fine_tune_speed/pbt/pbt_sm_new.py", "fine_tune_speed/pbt/eval_speedmaxnew.py",
              "fine_tune_speed/pbt/report_sm_new.py",
              "xterra_loco/mjlab/tasks/velocity/config/dhav1w/speed6_cfg.py",
              "xterra_loco/mjlab/tasks/velocity/mdp/speed6_terms.py", "xterra_loco/mjlab/rl/anchored_ppo.py",
              "xterra_loco/mjlab/rl/runner.py", "train/eval/selfcol_probe.py", "train/eval/ww_probe.py",
              "train/eval/torque_rms_probe.py", "train/eval/speed_probe.py")

# Env switches never allowed to leak into a segment from the caller's shell (= run_pipeline.LEGACY_ENV + these).
EXTRA_SCRUB = ("XT_REWARD_SCALES", "XT_PBT_SCALES", "XT_E2E_PHASE", "XT_E2E_LAT_CEIL", "XT_STD_ANNEAL",
               "XT_ANCHOR_SCALE", "XT_STD_TIMING", "XT_ACT_PERTURB", "XT_ANCHOR_BETA", "XT_ANCHOR_CKPT", "XT_E2E_CAP",
               "XT_E2E_CARRIED", "XT_CARRY_CURRICULUM", "XT_E2E_CONFIG", "XT_RUN_PREFIX",
               "XT_ANCHOR_CMD_MAX", "XT_EVAL_WHEEL_WMAX", "XT_EVAL_WHEEL_MODE", "XT_WHEEL_W", "XT_WHEEL_MODE",
               "XT_WHEEL_ERA")   # segments always train on the shipped 35 rad/s wheels (dhav1w_constants default w35)


def load_cfg(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    C = yaml.safe_load(open(p))
    C["_path"] = str(p.resolve())
    return C


def hub(C: dict) -> Path:
    h = Path(C["hub"]["root"])
    return h if h.is_absolute() else REPO / h


def rdir(H: Path, r: int) -> Path:
    return H / "rounds" / f"r{r:02d}"


def mdir(H: Path, r: int, m: str) -> Path:
    return rdir(H, r) / m


def member_index(m: str) -> int:
    return int(m.lstrip("m"))


def run_name(C: dict, r: int, m: str) -> str:
    return f"{C['run_prefix']}_r{r:02d}_{m}"


def sha256(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mode(C: dict) -> str:
    """'v2' (search v2 on S4V), 'speedmax', or 'robustmaxnew'."""
    return str(C.get("mode", "v2"))


def is_sm(C: dict | None) -> bool:
    return C is not None and mode(C) in ("speedmax", "robustmaxnew", "speedmaxnew")


def code_hash(C: dict | None = None) -> str:
    h = hashlib.sha256()
    files = list(CODE_FILES) + ([os.path.relpath(C["_path"], REPO)] if C else [])
    if C and (C.get("ref") or {}).get("config"):   # speedmax: the REF's training config is what every segment copies
        files.append(str(C["ref"]["config"]))
    for f in files:
        h.update(f.encode())
        h.update((REPO / f).read_bytes())
    return h.hexdigest()


def passed_on(H: Path, r: int, m: str) -> dict:
    """The checkpoint (round r, member m) passes on as a parent = the one its evaluation SCORED (metrics.json "ckpt":
    model_300 or the last, robustmaxnew Stage A; user 2026-12-04), so the search only ever continues models it judged.
    Falls back to done.json's last checkpoint when there is no scored checkpoint (other modes / failed evaluation)."""
    M = mdir(H, r, m)
    d = read_json(M / "done.json")
    mt = read_json(M / "metrics.json") or {}
    ck = Path(mt["ckpt"]).resolve() if mt.get("ckpt") else None
    if ck is not None and ck.exists() and (ck.parent / "params" / "deploy.yaml").exists() and ck.is_relative_to(H.resolve()):
        path = str(ck.relative_to(H.resolve()))
        digest = d["sha256"] if path == d["path"] else sha256(H / path)
    else:
        path, digest = d["path"], d["sha256"]
    it = Path(path).stem.split("_")[-1]
    return {"path": path, "sha256": digest, "iter": int(it) if it.isdigit() else None}


def read_json(p: str | Path, default=None):
    p = Path(p)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def read_metrics(p: str | Path) -> dict | None:
    """metrics.json plus "check_values" ({check: [value, threshold]}, for pbt_core's margin tolerance), backfilled
    from the sibling eval/audit/audit.json for evaluations written before 2026-12-01 22:xx (no value field then)."""
    m = read_json(p)
    if m and "check_values" not in m and not m.get("eval_failed"):
        a = read_json(Path(p).parent / "eval" / "audit" / "audit.json")
        if a:
            import pbt_core
            m["check_values"] = pbt_core.check_values(a)
    return m


def write_json(p: str | Path, d) -> None:
    """Atomic write (tmp + fsync + rename): readers never see half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, default=float)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(H: Path, msg: str) -> None:
    line = f"{now()} {msg}"
    print(line, flush=True)
    H.mkdir(parents=True, exist_ok=True)
    with open(H / "PBT_LOG.md", "a") as f:
        f.write(line + "\n")


@contextmanager
def lock(H: Path, name: str):
    """Hub-wide lock (source G.5: audits serialised across all jobs; deploy_audit has a scene-file race)."""
    (H / "locks").mkdir(parents=True, exist_ok=True)
    with open(H / "locks" / f"{name}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def gpu_other_apps() -> int:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return 0
    return len([x for x in out.splitlines() if x.strip()])


def wait_gpu(C: dict, H: Path, who: str) -> None:
    """Source D.1 "GPU free": wait (re-check every 5 min), never stop someone else's job. <= 2 GPU trainings."""
    lim = int(C.get("gpu", {}).get("max_other_apps", 1))
    first = True
    while gpu_other_apps() > lim:
        if first:
            log(H, f"[gpu] {who}: {gpu_other_apps()} other GPU processes (> {lim}); waiting")
            first = False
        time.sleep(300)


def validate_instruction(ins: dict, C: dict) -> str | None:
    """Source D.1 'instruction valid'; returns the reason it is not, else None."""
    import pbt_core as pc

    for k in ("round", "member", "parent", "scales", "seed", "iters_arg", "code_hash"):
        if k not in ins:
            return f"missing {k}"
    if not {"path", "sha256"} <= set(ins["parent"]):
        return "parent needs path and sha256"
    if int(ins["iters_arg"]) != int(C["iters_arg"]):
        return f"iters_arg {ins['iters_arg']} != config {C['iters_arg']}"
    if is_sm(C):
        import speedmaxnew as rm
        import speedmax as S

        groups = rm.GROUPS if mode(C) == "speedmaxnew" else S.GROUPS
        clips = rm.CLIP if mode(C) == "speedmaxnew" else S.CLIP
    else:
        groups, clips = pc.GROUPS, {g: tuple(C["explore"]["clip"]) for g in pc.GROUPS}
    for g, f in ins["scales"].items():
        if g not in groups:
            return f"unknown group {g}"
        lo, hi = clips[g]
        if not (lo <= float(f) <= hi):
            return f"scale {g}={f} outside [{lo}, {hi}]"
    return None


def last_ckpt_name(C: dict) -> str:
    return f"model_{int(C['iters_arg']) - 1}.pt"
