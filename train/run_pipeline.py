#!/usr/bin/env python3
"""End-to-end training pipeline: iteration 0 -> final.pt, one command, reboot-safe (resumes from logs/pipeline/state.json).

    python train/run_pipeline.py plan                 # print every stage's resolved command and environment, no run
    python train/run_pipeline.py run                  # run / resume the whole pipeline (launch via train/launch.sh)
    python train/run_pipeline.py status               # where the pipeline is
    python train/run_pipeline.py gate S2 <ckpt.pt>    # one gate by hand
    python train/run_pipeline.py final                # final fresh-seed decision + export to ./final.pt

Settings: configs/pipeline.yaml. Stages S0..S6 = tasks xTerra-Mjlab-Velocity-Dhav1w-E2E-S0..S6 (e2e_env_cfg.py).
Per stage:
  1. launch scripts/mjlab/train.py (warm start from the previous stage's SELECTED checkpoint, curriculum and terrain
     levels carried, KL anchor to it from S2 on); crash -> resume (5 tries);
  2. every gates.every iterations a gate on CPU while the GPU trains: export (clamp only), deploy audit, speed probe,
     headless Terrain.py (official curve, flipped braking); S4+ force check, S5+ latency check;
  3. the stage ends at the first of: exit criterion held (configs: exit), 2 consecutive gates without improvement
     after the curriculum / ADR finished, the iteration cap; never before ``min``; a hard failure (value-loss blow-up
     with std rising, or reward collapse) ends it at the last good checkpoint;
  4. selection: the top 3 gated checkpoints on 96 Terrain.py seeds (200-295); the winner is copied to
     logs/pipeline/<stage>/selected/, its forward cap and ADR ranges are frozen for the next stages.
Fresh seeds 300-395 / 400-495 are used only by ``final``.

Process rules (README "Training"): <= gates.workers simulation workers; STOP file logs/pipeline/STOP ends the pipeline
cleanly after the current checkpoint; the orchestrator never edits code or configs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY", sys.executable)
# Overridable only for the orchestrator dry run (tiny config, separate output dir and run names).
CONFIG_PATH = Path(os.environ.get("XT_E2E_CONFIG", str(REPO / "configs" / "pipeline.yaml")))
PIPE = Path(os.environ.get("XT_PIPE_DIR", str(REPO / "logs" / "pipeline")))
RUN_PREFIX = os.environ.get("XT_RUN_PREFIX", "e2e")
EXPORT_ROOT = Path(os.environ.get("XT_EXPORT_DIR", str(REPO)))          # where final.pt / submission/ are written
EVAL_OUT = Path(os.environ.get("XT_EVAL_OUT", str(REPO / "logs" / "eval")))
STATE_PATH = PIPE / "state.json"
STOP = PIPE / "STOP"
EVAL = REPO / "train" / "eval"
TB_ROOT = REPO / "logs" / "him_rsl_rl"
LEGACY_ENV = ("XT_WARM_STD_SCALE", "XT_ENTROPY_COEF", "XT_GOV", "XT_TERM_PEN", "XT_HW_ALPHA_PIN", "XT_SOFT_LAW",
              "XT_CORNER_LANE", "XT_STAGE2_RANGES", "XT_STAGE3_RANGES", "XT_ADR_PB", "XT_ADR_M", "XT_DR_TLO",
              "XT_DR_THI", "XT_ADR_PREF", "XT_ADR_TLO", "XT_ADR_THI", "XT_RIDE_WEIGHT", "XTERRA_LOG_BUCKET")


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested in tests/test_pipeline.py).
# --------------------------------------------------------------------------- #
def load_cfg(path: Path | None = None) -> dict:
    return yaml.safe_load(open(path or CONFIG_PATH))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def gate_score(g: dict) -> tuple:
    """Lower is better: (falls, -cruise speed). Falls first (organisers: stability gate before speed)."""
    return (g.get("falls", 1e9), -g.get("cruise_v", 0.0))


def gate_valid(g: dict) -> bool:
    """A gate counts only if its Terrain.py screen actually ran (a broken evaluator gives 0 runs = "0 falls")."""
    return int(g.get("runs", 0)) > 0 and not g.get("invalid")


def improved(new: dict, best: dict | None, speed_tol: float = 0.02) -> bool:
    if not gate_valid(new):
        return False
    if best is None:
        return True
    if new["falls"] < best["falls"]:
        return True
    return new["falls"] == best["falls"] and new.get("cruise_v", 0.0) > best.get("cruise_v", 0.0) * (1 + speed_tol)


def adr_complete(adr_state: dict | None) -> bool:
    """Every ADR-moved dimension at both of its limits."""
    if not adr_state:
        return False
    moving = [d for d in adr_state["dims"].values() if not d.get("fixed")]
    return bool(moving) and all(abs(d["lo"] - d["lim_lo"]) < 1e-9 and abs(d["hi"] - d["lim_hi"]) < 1e-9 for d in moving)


def adr_ranges(adr_state: dict | None) -> dict:
    return {k: [d["lo"], d["hi"]] for k, d in (adr_state or {}).get("dims", {}).items()}


def curriculum_of(ckpt_path: Path) -> dict:
    import torch

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return ck.get("xt_curriculum") or {}


def cmd_ranges(xt: dict) -> dict | None:
    st = xt.get("_xt_speed_deploy_curr") or {}
    return st.get("ranges")


def ranges_at_max(r: dict | None, P: dict, x_max: float,
                  axes: tuple[str, ...] = ("lin_vel_x", "lin_vel_y", "ang_vel_z")) -> bool:
    """The command curriculum's upper ranges reached the targets on ``axes`` (stage config ``exit_axes``)."""
    if not r:
        return False
    c = P["command"]
    target = {"lin_vel_x": x_max, "lin_vel_y": c["max_y"], "ang_vel_z": c["max_yaw"]}
    return all(r[a][1] >= target[a] - 1e-6 for a in axes)


def held_since(history: list[tuple[int, bool]]) -> int | None:
    """First iteration of the current unbroken run of True at the end of [(iter, flag)], else None."""
    start = None
    for it, ok in history:
        start = (start if start is not None else it) if ok else None
    return start


def _med(x: list[float]) -> float:
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def hard_failure(vl: list[float], std: list[float], rew: list[float], P: dict,
                 falls: list[float] | None = None) -> str | None:
    """A training COLLAPSE, as in phase 1b of the earlier run (value loss x13, std 1.58 -> 2.24, reward 112 -> 12,
    falls doubling). Two independent signatures:
      * the critic blows up (recent MEDIAN value loss > k x the stage median, robust to the rare large rewards such as
        the -250 fall penalty, which make the value loss spiky) together with rising action noise AND real degradation
        (falls per window >= 2x AND +0.05 over the stage's early level, or reward < 50 % of the stage peak);
      * the reward collapses on its own (< 50 % of the stage peak after >= 1000 iterations).
    2026-11-29: the first version compared the recent MEAN with the median and needed no degradation; it stopped S1
    twice on the expected value-loss rise when the fall penalty appears, while falls stayed low."""
    h = P["gates"]["hard_failure"]
    if any(not math.isfinite(x) for x in vl[-50:] + rew[-50:]):
        return "non-finite loss / reward"
    peak = max((sum(rew[i:i + 50]) / 50 for i in range(0, max(1, len(rew) - 50), 25)), default=0.0) \
        if len(rew) >= 100 else 0.0
    rew_now = sum(rew[-50:]) / max(1, len(rew[-50:]))
    reward_collapsed = peak > 0 and rew_now < (1 - h["reward_drop"]) * peak
    falls_up = False
    if falls and len(falls) >= 300:
        early = sum(falls[50:250]) / 200
        # relative AND absolute: from a near-zero early rate, a few rare falls must not count as "doubled"
        falls_up = sum(falls[-50:]) / 50 >= max(2.0 * early, early + 0.05)
    if len(vl) >= 300:
        med, recent = _med(vl), _med(vl[-50:])
        s0 = sum(std[:100]) / max(1, len(std[:100]))
        s1 = sum(std[-50:]) / max(1, len(std[-50:]))
        if med > 0 and recent > h["value_loss_x_median"] * med and s1 > s0 * (1 + h["std_rise"]) \
                and (falls_up or reward_collapsed):
            return (f"value loss median {recent:.3g} > {h['value_loss_x_median']}x stage median {med:.3g}, std "
                    f"{s0:.3f} -> {s1:.3f}, and {'falls doubled' if falls_up else 'reward collapsed'}")
    if len(rew) >= 1000 and reward_collapsed:
        return f"mean reward {rew_now:.3g} < {1 - h['reward_drop']:.0%} of the stage peak {peak:.3g}"
    return None


# --------------------------------------------------------------------------- #
# State, logging.
# --------------------------------------------------------------------------- #
def state_path() -> Path:
    return PIPE / "state.json"      # derived at call time, so redirecting PIPE (tests, dry run) redirects the state


def load_state() -> dict:
    for p in (state_path(), state_path().with_suffix(".json.bak")):
        if p.exists() and p.stat().st_size > 0:
            try:
                return json.load(open(p))
            except ValueError:
                print(f"[WARN] {p} is unreadable (crash?); trying the backup", flush=True)
    if state_path().exists():
        raise SystemExit("state.json unreadable and no good backup: rebuild it (see docs/handover) before resuming")
    return {"stages": {}, "events": []}


def save_state(st: dict) -> None:
    PIPE.mkdir(parents=True, exist_ok=True)
    # crash-safe: fsync the new file before the atomic rename (a crash on 2026-11-29 left a zero-filled state.json
    # because the rename reached disk before the data), and keep the previous good copy as state.json.bak
    path = state_path()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    if path.exists() and path.stat().st_size > 0:
        try:
            json.load(open(path))
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except ValueError:
            pass
    tmp.replace(path)
    dfd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def log(st: dict, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    st.setdefault("events", []).append(line)
    with open(PIPE / "pipeline.log", "a") as f:
        f.write(line + "\n")
    save_state(st)


# --------------------------------------------------------------------------- #
# Stage environment and launch.
# --------------------------------------------------------------------------- #
def wheel_roll_limit() -> float:
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT

    return float(WHEEL_ROLL_LIMIT)


def base_stage(tag: str) -> str:
    """Stage name of a run tag: S6 runs its cap steps as tags like 'S6_5.75'."""
    return tag.split("_", 1)[0]


def record_provenance(d: Path) -> None:
    """Exactly what this (re)start of a stage ran with: the pipeline config, the git commit and the uncommitted code
    diff. Every (re)start gets its own timestamped copy, so changes made during the run stay reproducible."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    p = d / "provenance" / stamp
    p.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIG_PATH, p / "pipeline.yaml")
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout  # noqa: E731
    (p / "git_head.txt").write_text(git("rev-parse", "HEAD") + git("status", "--short"))
    import tarfile

    with tarfile.open(p / "code_snapshot.tar.gz", "w:gz") as tf:   # tracked AND new files, exactly as run
        for sub in ("xterra_loco", "scripts", "train", "configs", "runners", "tests"):
            tf.add(REPO / sub, arcname=sub,
                   filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith((".pyc", ".xml")) and
                   "scene_" in ti.name else ti)


def stage_spec(P: dict, name: str) -> dict:
    return next(s for s in P["stages"] if s["name"] == base_stage(name))


def selected_ckpt(st: dict, name: str) -> Path | None:
    s = st["stages"].get(name, {})
    return Path(s["selected"]) if s.get("selected") else None


def stage_env(P: dict, st: dict, name: str, extra_cap: float | None = None, check: bool = True) -> dict:
    spec = stage_spec(P, name)
    env = {k: v for k, v in os.environ.items() if k not in LEGACY_ENV}
    env.update({"OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "8"), "XT_E2E_CONFIG": str(CONFIG_PATH),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    env.pop("XT_ANCHOR_BETA", None)
    env.pop("XT_ANCHOR_CKPT", None)
    warm = selected_ckpt(st, spec["warm"]) if spec.get("warm") else None
    if spec.get("warm"):
        if check:
            assert warm is not None and warm.exists(), f"{name}: warm-start stage {spec['warm']} has no selected checkpoint"
        env["XT_CARRY_CURRICULUM"] = "1"
    if spec.get("anchor"):
        env["XT_ANCHOR_BETA"] = str(P["anchor_beta"])
        env["XT_ANCHOR_CKPT"] = str(warm)
    k = [s["name"] for s in P["stages"]].index(name)
    if k >= 2:   # forward cap frozen at what S1 reached (S6 steps raise it explicitly)
        cap = extra_cap if extra_cap is not None else st["stages"].get("S1", {}).get("cap")
        if cap is None:
            assert not check, f"{name}: S1 has no reached forward cap recorded"
            cap = P["command"]["speed_cap"]
        env["XT_E2E_CAP"] = str(cap)
    if k >= 4:   # ADR ranges reached by the earlier stages, frozen
        env["XT_E2E_CARRIED"] = str(PIPE / spec["warm"] / "carried_ranges.json")
    return env


def train_cmd(P: dict, name: str, max_iter: int, run_name: str, warm: Path | None = None,
              resume: tuple[str, str] | None = None) -> list[str]:
    spec = stage_spec(P, name)
    cmd = [PY, "scripts/mjlab/train.py", "--task", spec["task"], "--num_envs", str(P["num_envs"]),
           "--device", os.environ.get("XT_DEVICE", "cuda:0"), "--max_iterations", str(max_iter),
           "--experiment_name", P["experiment"], "--run_name", run_name, "--logger", "tensorboard", "--headless",
           "--seed", str(P["seed"])]
    if resume:
        cmd += ["--resume", "true", "--load_run", resume[0], "--checkpoint", resume[1]]
    elif warm is not None:
        cmd += ["--warm_start", str(warm)]
    return cmd


def run_dirs(run_name: str) -> list[Path]:
    return sorted((p for p in TB_ROOT.rglob(f"*_{run_name}*") if p.is_dir() and (p / "params").exists()),
                  key=lambda p: p.stat().st_mtime)


def checkpoints(dirs: list[Path]) -> dict[int, Path]:
    out = {}
    for d in dirs:
        for f in d.glob("model_*.pt"):
            out[int(f.stem.split("_")[1])] = f
    return dict(sorted(out.items()))


def tb_series(dirs: list[Path], tag: str) -> list[float]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    vals = {}
    for d in dirs:
        for f in d.glob("events.out.tfevents.*"):
            ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
            ea.Reload()
            if tag in ea.Tags().get("scalars", []):
                for e in ea.Scalars(tag):
                    vals[e.step] = e.value
    return [vals[k] for k in sorted(vals)]


# --------------------------------------------------------------------------- #
# Gates and selection.
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], out: Path, env: dict | None = None) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        return subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)


def terrain(models: list[Path], out: Path, seeds: int, seed0: int, P: dict, law: str = "xterra2026",
            extra_env: dict | None = None, sweep: bool = False) -> list[dict]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_ACT_LAW": law, "XT_ULTIMATE_TEST": str(terrain_ref_dir(P)),
           **(extra_env or {})}
    tool = EVAL / ("terrain_headless_sweep.py" if sweep else "terrain_headless.py")
    _run([PY, str(tool), "--models", *map(str, models), "--scen", *P["gates"]["scenarios"], "--seeds", str(seeds),
          "--seed0", str(seed0), "--workers", str(P["gates"]["workers"]), "--out", str(out)],
         out.with_suffix(".log"), env)
    return json.load(open(out)) if out.exists() else []


def terrain_ref_dir(P: dict) -> Path:
    """The organisers' Terrain.py repo pinned at gates.terrain_ref, extracted read-only from this repo's git objects
    (`git archive`, nothing checked out). The shared ~/interiit/xterra_ultimate_test worktree can be switched to
    another branch at any time (2026-11-29 19:11 it was, and every gate after that found no Terrain.py)."""
    ref = str(P["gates"].get("terrain_ref", "")).strip()
    if not ref:
        return Path(os.environ.get("XT_ULTIMATE_TEST", str(Path.home() / "interiit" / "xterra_ultimate_test")))
    sha = subprocess.check_output(["git", "rev-parse", "--short=12", ref + "^{commit}"], cwd=REPO, text=True).strip()
    d = REPO / ".cache" / "terrain_ref" / sha
    if not (d / "scripts" / "Terrain.py").exists():
        tmp = d.with_name(sha + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        arc = subprocess.run(["git", "archive", sha], cwd=REPO, check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=arc, check=True)
        tmp.rename(d)
    return d


def summarize_terrain(rows: list[dict], model: str | None = None) -> dict:
    sys.path.insert(0, str(EVAL))
    from gate_report import terrain_stats

    t = terrain_stats(rows, model)
    falls = sum(v["falls"] for v in t.values())
    n = sum(v["n"] for v in t.values())
    return {"falls": falls, "runs": n, "falls_ci": wilson(falls, n),
            "cruise_v": t.get("cruise55", {}).get("v_mean", 0.0), "per_scen": t}


def export(ckpt: Path, out: Path, vx_max: float | None = None) -> Path:
    cmd = [PY, "scripts/export_deploy.py", str(ckpt), "--out", str(out), "--lat-acc", "2.943"]
    if vx_max is not None:
        cmd += ["--vx-max", str(vx_max)]
    _run(cmd, out.parent / f"{out.name}.export.log", {**os.environ, "OMP_NUM_THREADS": "1"})
    if not (out / "final.pt").exists():
        raise RuntimeError(f"export of {ckpt} produced no final.pt (see {out.parent / (out.name + '.export.log')})")
    return out / "final.pt"


def gate(P: dict, stage: str, ckpt: Path, n: int, seeds: int) -> dict:
    G = PIPE / stage / "gates" / str(n)
    if (G / "gate.json").exists():
        g = json.load(open(G / "gate.json"))
        if gate_valid(g):
            return g
        (G / "gate.json").rename(G / f"gate.invalid.{int(time.time())}.json")   # kept, re-run below
    pol = export(ckpt, G / "export")
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers", "3", "--actuator-model", "xterra2026",
          "--out", str(G / "audit")], G / "audit.log", env1)
    _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", "4.0", "5.0", "5.5", "--payloads", "0", "10",
          "--workers", "3", "--actuator-model", "xterra2026", "--out", str(G / "speedprobe.json")], G / "probe.log", env1)
    g = summarize_terrain(terrain([pol], G / "terrain.json", seeds, P["gates"]["select_seed0"], P))
    if g["runs"] == 0:
        raise RuntimeError(f"gate {stage}/{n}: Terrain.py screen produced 0 runs (see {G / 'terrain.log'})")
    g.update({"stage": stage, "iter": n, "ckpt": str(ckpt), "seeds": seeds})
    try:
        a = json.load(open(G / "audit" / "audit.json"))
        g["audit_pass"] = sum(c["pass"] for c in a["checks"])
        g["audit_total"] = len(a["checks"])
        g["audit_failed"] = sorted(f"{c['scenario']}|{c['rule']}" for c in a["checks"] if not c["pass"])
        g["audit_self_contact"] = sum(1 for r in a["results"].values() if r.get("self_contact_ticks"))
        g["audit_falls"] = sum(1 for r in a["results"].values() if r.get("fell"))
        turn = [c["value"] for c in a["checks"] if c["rule"] == "tracks wz" and c["scenario"].startswith("turn")]
        g["turn_yaw_err"] = float(turn[0]) if turn else None
    except Exception as e:  # noqa: BLE001
        g["audit_error"] = str(e)
    k = [s["name"] for s in P["stages"]].index(base_stage(stage))
    if k >= 5:   # latency: 40 ms total as actuator delay, and as 20 ms sensor + 20 ms actuator
        lat = summarize_terrain(terrain([pol], G / "lat40.json", max(8, seeds // 3), P["gates"]["select_seed0"], P,
                                        extra_env={"XT_ACT_DELAY_MS": "40"}, sweep=True))
        lat2 = summarize_terrain(terrain([pol], G / "lat20_20.json", max(8, seeds // 3), P["gates"]["select_seed0"], P,
                                         extra_env={"XT_ACT_DELAY_MS": "20", "XT_OBS_DELAY_TICKS": "1"}, sweep=True))
        g["lat40_falls"], g["lat40_runs"] = lat["falls"], lat["runs"]
        g["lat20_20_falls"], g["lat20_20_runs"] = lat2["falls"], lat2["runs"]
    json.dump(g, open(G / "gate.json", "w"), indent=1)
    return g


def audit_flags(g: dict) -> tuple[int, int]:
    """(scenarios with self-contact, scenarios with a fall) in the gate's deployability audit (organisers' gate:
    no self-collision, no fall). Older gate records are read back from their audit.json."""
    if "audit_self_contact" in g and "audit_falls" in g:
        return int(g["audit_self_contact"]), int(g["audit_falls"])
    try:
        r = json.load(open(PIPE / g["stage"] / "gates" / str(g["iter"]) / "audit" / "audit.json"))["results"]
    except Exception:  # noqa: BLE001
        return 0, 0
    return (sum(1 for v in r.values() if v.get("self_contact_ticks")), sum(1 for v in r.values() if v.get("fell")))


def select(P: dict, st: dict, stage: str, gates: list[dict]) -> dict:
    """Top 3 gated checkpoints -> 96 seeds (200-295) -> fewest falls, then faster cruise. Checkpoints whose audit
    shows self-contact or a fall are used only if no clean checkpoint exists (organisers' deployability gate)."""
    gates = [g for g in {g["iter"]: g for g in gates}.values() if gate_valid(g)]   # one valid record per checkpoint
    clean = [g for g in gates if audit_flags(g) == (0, 0)]
    pool = clean or gates
    if len(clean) < len(gates):
        log(st, f"[{stage}] selection: {len(gates) - len(clean)} gate(s) excluded for audit self-contact / falls"
                + ("" if clean else " -- none clean, using all"))
    top = sorted(pool, key=gate_score)[:3]
    out = PIPE / stage / "selection"
    pols = [export(Path(g["ckpt"]), out / f"exp_{g['iter']}") for g in top]
    rows = terrain(pols, out / "terrain96.json", P["gates"]["select_seeds"], P["gates"]["select_seed0"], P)
    res = []
    for g, pol in zip(top, pols):
        s = summarize_terrain(rows, str(pol.resolve()))
        res.append({**g, "sel_falls": s["falls"], "sel_runs": s["runs"], "sel_ci": s["falls_ci"], "sel_cruise_v": s["cruise_v"]})
    best = min(res, key=lambda r: (r["sel_falls"], -r["sel_cruise_v"]))
    json.dump({"candidates": res, "winner": best}, open(out / "selection.json", "w"), indent=1)
    return best


def freeze(P: dict, st: dict, stage: str, ckpt: Path) -> None:
    """Copy the winner, record its cap and ADR ranges (carried into later stages), and the stage's curated logs."""
    sdir = PIPE / stage
    (sdir / "selected").mkdir(parents=True, exist_ok=True)
    dst = sdir / "selected" / ckpt.name
    shutil.copy2(ckpt, dst)
    # the export reads <checkpoint dir>/params/deploy.yaml (+ agent.yaml): keep the run's params with the copy
    if (ckpt.parent / "params").is_dir():
        shutil.copytree(ckpt.parent / "params", sdir / "selected" / "params", dirs_exist_ok=True)
    xt = curriculum_of(ckpt)
    r = cmd_ranges(xt)
    cap = float(r["lin_vel_x"][1]) if r else None
    prev = {}
    spec = stage_spec(P, stage)
    if spec.get("warm") and (PIPE / spec["warm"] / "carried_ranges.json").exists():
        prev = json.load(open(PIPE / spec["warm"] / "carried_ranges.json"))
    carried = {**prev, **adr_ranges(xt.get("_xt_speed_adr"))}
    json.dump(carried, open(sdir / "carried_ranges.json", "w"), indent=1)
    s = st["stages"].setdefault(stage, {})
    s.update({"selected": str(dst), "selected_iter": int(ckpt.stem.split("_")[1]), "cap": cap if cap else s.get("cap")})
    # curated training logs (guidelines: training logs, configs, seeds)
    for d in s.get("run_dirs", []):
        d = Path(d)
        tgt = sdir / "runs" / d.name
        if (d / "params").exists():
            shutil.copytree(d / "params", tgt / "params", dirs_exist_ok=True)
        for f in d.glob("events.out.tfevents.*"):
            tgt.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, tgt / f.name)
        so = d.parent / f"{d.name}.stdout.log"
        for cand in (so, sdir / f"train_{d.name}.log"):
            if cand.exists():
                with open(cand, "rb") as fi, gzip.open(tgt / "console.log.gz", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
    save_state(st)


# --------------------------------------------------------------------------- #
# One stage.
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(self, cmd: list[str], env: dict, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(log_path, "ab")
        self.p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=self.f, stderr=subprocess.STDOUT, start_new_session=True)

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self) -> None:
        if self.alive():
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(120)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
        self.f.close()


def run_stage(P: dict, st: dict, name: str, cap_override: float | None = None, iters: int | None = None,
              tag: str | None = None) -> dict:
    spec = stage_spec(P, name)
    tag = tag or name
    s = st["stages"].setdefault(tag, {})
    if s.get("status") == "done":
        return s
    max_iter = int(iters or spec["iterations"])
    min_iter = min(int(spec["min"]), max_iter)
    run_name = f"{RUN_PREFIX}_{tag}"
    env = stage_env(P, st, name, cap_override)
    (PIPE / tag).mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in env.items() if k.startswith(("XT_", "PYTORCH", "OMP"))} | {"seed": P["seed"]}
    json.dump(rec, open(PIPE / tag / "stage_env.json", "w"), indent=1)
    record_provenance(PIPE / tag)
    warm = selected_ckpt(st, spec["warm"]) if spec.get("warm") else None
    s.update({"status": "running", "run_name": run_name, "max_iter": max_iter})
    log(st, f"[{tag}] start: task {spec['task']}, {max_iter} iterations (min {min_iter}), warm {warm}, "
            f"anchor {'on' if spec.get('anchor') else 'off'}, cap {env.get('XT_E2E_CAP', '-')}")
    dirs = run_dirs(run_name)
    ck = checkpoints(dirs)
    resumes = 0
    if ck:   # pipeline restarted mid-stage (reboot): resume from the last checkpoint
        last = max(ck)
        tr = Trainer(train_cmd(P, name, max_iter, f"{run_name}_r{len(dirs)}", resume=(ck[last].parent.name, ck[last].name)),
                     env, PIPE / tag / "train.log")
    else:
        tr = Trainer(train_cmd(P, name, max_iter, run_name, warm=warm), env, PIPE / tag / "train.log")
    gates: list[dict] = [g for g in {g["iter"]: g for g in s.get("gates", [])}.values() if gate_valid(g)]
    s["gates"] = gates   # dedupe old records; invalid ones (0 Terrain runs) are dropped and re-gated
    gate_fail: dict[int, int] = {}
    hist: list[tuple[int, bool]] = []
    flat = 0
    best_gate = min(gates, key=gate_score) if gates else None
    every = int(P["gates"]["every"])
    gate_thread: threading.Thread | None = None
    pending: list[tuple[int, Path]] = []
    end_reason = None
    polls = 0
    while True:
        time.sleep(60)
        if STOP.exists():
            end_reason = "STOP file"
            break
        dirs = run_dirs(run_name)
        s["run_dirs"] = [str(d) for d in dirs]
        ck = checkpoints(dirs)
        it = max(ck) if ck else 0
        # ---- curriculum / ADR state of the newest checkpoint -> exit criterion ----
        if ck:
            xt = curriculum_of(ck[it])
            ex = spec["exit"]
            if ex.startswith("command_ranges_at_max"):
                ok = ranges_at_max(cmd_ranges(xt), P, wheel_roll_limit(),
                                   tuple(spec.get("exit_axes", ("lin_vel_x", "lin_vel_y", "ang_vel_z"))))
            elif ex.startswith("cap_at_max"):
                ok = ranges_at_max(cmd_ranges(xt), P, float(P["command"]["speed_cap"]),
                                   tuple(spec.get("exit_axes", ("lin_vel_x", "lin_vel_y", "ang_vel_z"))))
            elif ex.startswith("adr_complete"):
                ok = adr_complete(xt.get("_xt_speed_adr"))
            else:
                ok = True
            if not hist or hist[-1][0] != it:
                hist.append((it, ok))
            s["curriculum_done"] = ok
        # ---- gates (CPU, one at a time, while training continues) ----
        for n in sorted(ck):
            running = getattr(gate_thread, "_iter", None) if gate_thread is not None and gate_thread.is_alive() else None
            if n % every == 0 and n > 0 and n not in [g["iter"] for g in gates] and n not in [p[0] for p in pending] \
                    and n != running:
                pending.append((n, ck[n]))
        # collect a finished gate BEFORE starting the next one (else its result is dropped); never record twice
        done_g = None
        if gate_thread is not None and not gate_thread.is_alive() and getattr(gate_thread, "_res", {}).get("g"):
            done_g = gate_thread._res.pop("g")   # type: ignore[attr-defined]
            if done_g["iter"] in [x["iter"] for x in gates]:
                done_g = None
        if gate_thread is not None and not gate_thread.is_alive() and getattr(gate_thread, "_res", {}).get("err"):
            fn, msg = gate_thread._res.pop("err")   # type: ignore[attr-defined]
            gate_fail[fn] = gate_fail.get(fn, 0) + 1
            log(st, f"[{tag}] gate {fn} FAILED ({gate_fail[fn]}/3): {msg}")
            if gate_fail[fn] >= 3:   # give up on this checkpoint: recorded invalid, never selected, never "improved"
                gates.append({"iter": fn, "stage": tag, "invalid": True, "falls": 0, "runs": 0, "cruise_v": 0.0,
                              "error": msg})
                s["gates"] = gates
        if done_g is not None:
            g = done_g
            gates.append(g)
            s["gates"] = gates
            imp = improved(g, best_gate)
            best_gate = g if imp else best_gate
            flat = 0 if imp else flat + (1 if s.get("curriculum_done") else 0)
            log(st, f"[{tag}] gate {g['iter']}: falls {g['falls']}/{g['runs']} cruise {g['cruise_v']:.2f} "
                    f"audit {g.get('audit_pass', '?')}/{g.get('audit_total', '?')} -> {'IMPROVED' if imp else 'no gain'} (flat {flat})")
        if (gate_thread is None or not gate_thread.is_alive()) and pending:
            n, path = pending.pop(0)
            res = {}

            def _g(n=n, path=path, res=res):
                try:
                    res["g"] = gate(P, tag, path, n, P["gates"]["screen_seeds"])
                except Exception as e:  # noqa: BLE001
                    res["err"] = (n, str(e))
            gate_thread = threading.Thread(target=_g, daemon=True)
            gate_thread.start()
            gate_thread._res = res   # type: ignore[attr-defined]  (same dict the thread fills)
            gate_thread._iter = n    # type: ignore[attr-defined]  (not re-queued while it runs)
        # ---- hard failure (tensorboard read every 5 min) ----
        polls += 1
        why = hard_failure(tb_series(dirs, "Loss/value"), tb_series(dirs, "Policy/mean_std"),
                           tb_series(dirs, "Train/mean_reward"), P,
                           [a + b for a, b in zip(tb_series(dirs, "Episode_Termination/fell_over"),
                                                  tb_series(dirs, "Episode_Termination/base_contact"))]) \
            if it >= 300 and polls % 5 == 0 else None
        if why:
            end_reason = f"HARD FAILURE: {why}"
            break
        # ---- S0 pilot checks ----
        if name == "S0" and it >= 1000 and not s.get("pilot_ok"):
            r = cmd_ranges(curriculum_of(ck[it])) if ck else None
            el = tb_series(dirs, "Train/mean_episode_length")
            if r is None or (r["lin_vel_x"][1] <= P["command"]["start"]["lin_vel_x"][1] + 1e-6
                             and r["ang_vel_z"][1] <= P["command"]["start"]["ang_vel_z"][1] + 1e-6) \
                    or (len(el) > 200 and sum(el[-50:]) / 50 <= sum(el[:50]) / 50):
                end_reason = "PILOT FAILED at 1000 (command ranges not widening or episode length not rising)"
                s["pilot_failed"] = True
                break
            s["pilot_ok"] = True
        # ---- end of stage ----
        since = held_since(hist)
        need = int(spec["exit"].rsplit("_", 1)[-1]) if spec["exit"].rsplit("_", 1)[-1].isdigit() else 0
        if it >= min_iter and since is not None and it - since >= need and spec["exit"] != "gates_flat_2" \
                and not spec["exit"].startswith("cap_steps"):
            end_reason = f"exit criterion {spec['exit']} held since {since}"
        elif it >= min_iter and flat >= 2:
            end_reason = "2 consecutive gates without improvement after the curriculum finished"
        elif it >= max_iter - 1:
            end_reason = "iteration cap"
        if end_reason:
            break
        if not tr.alive():   # crashed or finished
            if ck and max(ck) >= max_iter - 1:
                end_reason = "iteration cap"
                break
            resumes += 1
            if resumes > 5 or not ck:
                end_reason = "training process died; no more resumes"
                break
            last = max(ck)
            log(st, f"[{tag}] trainer exited at {last}; resume {resumes}")
            tr = Trainer(train_cmd(P, name, max_iter, f"{run_name}_r{resumes}", resume=(ck[last].parent.name, ck[last].name)),
                         env, PIPE / tag / "train.log")
        save_state(st)
    tr.stop()
    if gate_thread is not None:
        gate_thread.join()
        if getattr(gate_thread, "_res", {}).get("g"):
            gates.append(gate_thread._res.pop("g"))   # type: ignore[attr-defined]
    ck = checkpoints(run_dirs(run_name))
    for n in sorted(ck):   # the stage's last gated multiple
        if n % every == 0 and n > 0 and n not in [g["iter"] for g in gates] and not end_reason.startswith("HARD"):
            gates.append(gate(P, tag, ck[n], n, P["gates"]["screen_seeds"]))
    s["gates"] = gates
    s["end_reason"] = end_reason
    log(st, f"[{tag}] end: {end_reason}")
    if end_reason.startswith(("STOP", "PILOT")) or not gates:
        s["status"] = "stopped"
        save_state(st)
        raise SystemExit(f"[{tag}] {end_reason}: pipeline paused for diagnosis (resume with `run` after a decision)")
    if end_reason.startswith("HARD"):
        fail_at = max(ck) if ck else 0
        gates = [g for g in gates if g["iter"] < fail_at - 500] or gates[:1]
    win = select(P, st, tag, gates)
    freeze(P, st, tag, Path(win["ckpt"]))
    s["status"] = "done"
    s["winner"] = {k: win[k] for k in ("iter", "sel_falls", "sel_runs", "sel_cruise_v") if k in win}
    log(st, f"[{tag}] SELECTED iteration {win['iter']}: {win['sel_falls']}/{win['sel_runs']} falls on 96 seeds, "
            f"cruise {win['sel_cruise_v']:.2f} m/s; cap {s.get('cap')}")
    return s


def s4_guard(ref: dict, new: dict, tol_yaw: float = 0.03, tol_speed: float = 0.05) -> tuple[bool, str]:
    """Forces stage guard (the earlier forces stage made the policy defensive): turn-while-moving yaw error no more
    than S3 + 0.03, obstacle cruise no less than S3 - 5 %, falls not significantly worse (Wilson)."""
    if ref.get("turn_yaw_err") is not None and new.get("turn_yaw_err") is not None \
            and new["turn_yaw_err"] > ref["turn_yaw_err"] + tol_yaw:
        return False, f"turn yaw {new['turn_yaw_err']:.3f} > S3 {ref['turn_yaw_err']:.3f} + {tol_yaw}"
    if new.get("cruise_v", 0.0) < ref.get("cruise_v", 0.0) * (1 - tol_speed):
        return False, f"cruise {new.get('cruise_v', 0):.2f} < S3 {ref.get('cruise_v', 0):.2f} - {tol_speed:.0%}"
    if wilson(new["falls"], new["runs"])[0] > wilson(ref["falls"], ref["runs"])[1]:
        return False, "falls significantly worse"
    return True, "ok"


def apply_s4_guard(P: dict, st: dict) -> None:
    """After S4's selection: keep the winner if it passes the guard, else the passing S4 gate with the widest force
    ranges, else fall back to S3 with the extra forces at nominal (base push only), and say so."""
    s3, s4 = st["stages"]["S3"], st["stages"]["S4"]
    ref = json.load(open(PIPE / "S3" / "gates" / str(s3["selected_iter"]) / "gate.json"))
    win = json.load(open(PIPE / "S4" / "gates" / str(s4["selected_iter"]) / "gate.json"))
    ok, why = s4_guard(ref, win)
    if ok:
        log(st, f"[S4] guard passed ({why})")
        return
    passing = [g for g in s4.get("gates", []) if gate_valid(g) and s4_guard(ref, g)[0]]
    if passing:
        def width(g):
            r = adr_ranges(curriculum_of(Path(g["ckpt"])).get("_xt_speed_adr"))
            return sum(r.get(k, [0, 0])[1] / float(P["force_dims"][k]["lim_hi"]) for k in P["force_dims"])
        g = max(passing, key=width)
        log(st, f"[S4] guard FAILED for the winner ({why}); using S4 iteration {g['iter']} (widest passing forces)")
        freeze(P, st, "S4", Path(g["ckpt"]))
        return
    log(st, f"[S4] guard FAILED ({why}) and no S4 gate passes: S5 continues from S3 with forces at nominal")
    shutil.copytree(PIPE / "S3" / "selected", PIPE / "S4" / "selected", dirs_exist_ok=True)
    carried = json.load(open(PIPE / "S3" / "carried_ranges.json"))
    carried.update({k: [v["nominal"], v["nominal"]] for k, v in P["force_dims"].items()})
    json.dump(carried, open(PIPE / "S4" / "carried_ranges.json", "w"), indent=1)
    s4.update({"selected": s3["selected"], "selected_iter": s3["selected_iter"], "fallback": "S3, forces nominal"})
    save_state(st)


# --------------------------------------------------------------------------- #
# S6 cap steps, final decision, export.
# --------------------------------------------------------------------------- #
def s6_accepts(P: dict, ref: dict, new: dict) -> tuple[bool, str]:
    """S6 step accepted only if no smoothness / clearance audit check is lost vs S5, falls not significantly worse,
    latency at 40 ms not worse."""
    lost = [c for c in new.get("audit_failed", []) if c not in ref.get("audit_failed", [])
            and any(k in c for k in ("smooth", "clearance", "quiet", "self"))]
    if lost:
        return False, f"lost audit checks {lost}"
    lo_new, _ = wilson(new["falls"], new["runs"])
    _, hi_ref = wilson(ref["falls"], ref["runs"])
    if lo_new > hi_ref:
        return False, "falls significantly worse"
    if new.get("lat40_falls", 0) > ref.get("lat40_falls", 0):
        return False, "more falls at 40 ms latency"
    return True, "ok"


def run_s6(P: dict, st: dict) -> None:
    spec = stage_spec(P, "S6")
    caps = P["command"]["s6_caps"]
    per = int(spec["iterations"]) // max(1, len(caps))
    ref = st["stages"]["S5"]["winner_gate"] if "winner_gate" in st["stages"]["S5"] else None
    prev = "S5"
    for i, cap in enumerate(caps):
        tag = f"S6_{cap}"
        st["stages"].setdefault("S6", {})
        spec["warm"] = prev
        s = run_stage(P, st, "S6", cap_override=float(cap), iters=per, tag=tag)
        new = json.load(open(PIPE / tag / "gates" / str(s["selected_iter"]) / "gate.json")) \
            if (PIPE / tag / "gates" / str(s["selected_iter"]) / "gate.json").exists() else None
        ok, why = s6_accepts(P, ref or {}, new or {}) if new and ref else (False, "no gate to compare")
        log(st, f"[{tag}] {'ACCEPTED' if ok else 'REJECTED'}: {why}")
        s["accepted"] = ok
        save_state(st)
        if not ok:
            break
        st["stages"]["S6"].update({"selected": s["selected"], "cap": float(cap), "accepted_tag": tag})
        prev = tag
        st["stages"][tag] = s
    save_state(st)


def final(P: dict, st: dict) -> None:
    """Fresh-seed decision (300-395 and 400-495) between the S5 winner and the accepted S6 step, with best_s2 (raw
    and governed) as the bar; export the choice to ./final.pt, ./deploy.yaml and submission/."""
    cands = {"S5": Path(st["stages"]["S5"]["selected"])}
    if st["stages"].get("S6", {}).get("accepted_tag"):
        cands["S6"] = Path(st["stages"]["S6"]["selected"])
    out = PIPE / "final"
    pols = {k: export(v, out / f"exp_{k}", st["stages"][k].get("cap")) for k, v in cands.items()}
    base = REPO / "baselines" / "best_s2"
    pols["best_s2_gov"] = base / "final.pt"
    pols["best_s2_nogov"] = base / "final_nogov.pt"
    res = {}
    for seed0 in P["gates"]["fresh_seed0"]:
        rows = terrain(list(pols.values()), out / f"fresh_{seed0}.json", int(P["gates"].get("final_seeds", 96)), seed0, P)
        for k, p in pols.items():
            s = summarize_terrain(rows, str(p.resolve()))
            r = res.setdefault(k, {"falls": 0, "runs": 0, "cruise": []})
            r["falls"] += s["falls"]; r["runs"] += s["runs"]; r["cruise"].append(s["cruise_v"])
    for r in res.values():
        r["ci"] = wilson(r["falls"], r["runs"])
        r["cruise_v"] = sum(r["cruise"]) / len(r["cruise"])
    pick = "S5"
    if "S6" in res and wilson(res["S6"]["falls"], res["S6"]["runs"])[0] <= res["S5"]["ci"][1]:
        pick = "S6"
    json.dump({"results": res, "pick": pick}, open(out / "decision.json", "w"), indent=1)
    src = out / f"exp_{pick}"
    sub = EXPORT_ROOT / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(src / f, EXPORT_ROOT / f)
        shutil.copy2(src / f, sub / f)
    shutil.copy2(cands[pick], sub / "final_weights.pt")
    tag = "S5" if pick == "S5" else st["stages"]["S6"]["accepted_tag"]
    for d in st["stages"][tag].get("run_dirs", [])[:1]:
        if (Path(d) / "params" / "agent.yaml").exists():
            shutil.copy2(Path(d) / "params" / "agent.yaml", sub / "agent.yaml")
    st["final"] = {"pick": pick, "tag": tag, "results": res, "ckpt": str(cands[pick])}
    save_state(st)
    evaluate_final(P, st, EXPORT_ROOT / "final.pt", res)
    log(st, f"[final] picked {pick}: {res[pick]} vs best_s2 raw {res['best_s2_nogov']} / governed {res['best_s2_gov']}; "
            f"exported to ./final.pt and submission/")


def evaluate_final(P: dict, st: dict, pol: Path, fresh: dict) -> None:
    """Endterm guidelines section 2: logs/ holds the team's sim evaluation for speed, CoT, push recovery and payload.
    Deployability audit (22 scenarios incl. 250 N pushes while driving, kicks, 10 kg corner payload, top speed, CoT)
    under the training law and under the organisers' DC default; speed probe at 0 / 10 kg; actuator-latency sweep;
    the organisers' starter evaluation; fresh-seed Terrain.py results. Writes EVALUATION.md and MODEL_CARD.md."""
    E = EVAL_OUT
    E.mkdir(parents=True, exist_ok=True)
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    for law in ("xterra2026", "auto"):
        _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers", str(P["gates"].get("eval_workers", 6)),
              "--actuator-model", law,
              "--out", str(E / f"audit_{law}")], E / f"audit_{law}.log", env1)
    cap = float(st["stages"].get("S6", {}).get("cap") or st["stages"]["S1"].get("cap") or P["command"]["speed_cap"]) \
        if st["final"]["pick"] == "S6" else float(st["stages"]["S1"].get("cap") or P["command"]["speed_cap"])
    _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", "3.0", "4.0", "5.0", str(cap), "--payloads", "0", "10",
          "--workers", str(P["gates"].get("eval_workers", 6)), "--actuator-model", "xterra2026",
          "--out", str(E / "speed_probe.json")], E / "speed_probe.log", env1)
    lat = {}
    for ms in (0, 20, 40, 60):
        rows = terrain([pol], E / f"latency_act{ms}ms.json", int(P["gates"].get("latency_seeds", 48)), 300, P,
                       extra_env={"XT_ACT_DELAY_MS": str(ms)}, sweep=True)
        lat[ms] = summarize_terrain(rows)
    _run(["bash", "scripts/eval_hs_dhav1w.sh", str(pol)], E / "starter_eval.log",
         {**env1, "PY": PY, "OUT": str(E / "starter_eval")})
    json.dump(fresh, open(E / "terrain_fresh.json", "w"), indent=1)
    write_reports(P, st, pol, fresh, lat)


def _audit_rows(path: Path) -> tuple[dict, int, int]:
    try:
        a = json.load(open(path))
    except Exception:  # noqa: BLE001
        return {}, 0, 0
    per = a.get("results") or a.get("scenarios") or {}
    return per, sum(c["pass"] for c in a["checks"]), len(a["checks"])


def write_reports(P: dict, st: dict, pol: Path, fresh: dict, lat: dict) -> None:
    E = EVAL_OUT
    per, npass, ntot = _audit_rows(E / "audit_xterra2026" / "audit.json")
    _, npass_dc, ntot_dc = _audit_rows(E / "audit_auto" / "audit.json")
    L = ["# Evaluation of final.pt", "", f"Policy: `{pol.name}` = stage {st['final']['tag']} "
         f"(`{Path(st['final']['ckpt']).name}`), official leg curve with flipped braking unless stated.", ""]
    L += ["## Terrain.py gamma 1, fresh seeds 300-395 and 400-495 (cruise 5.5 / stop-go / steer 4)", "",
          "| policy | falls / runs | 95 % CI | mean cruise speed (m/s) |", "|---|---|---|---|"]
    for k, r in fresh.items():
        L.append(f"| {k} | {r['falls']} / {r['runs']} | {r['ci'][0]:.3f}-{r['ci'][1]:.3f} | {r['cruise_v']:.2f} |")
    L += ["", f"## Deployability audit: {npass}/{ntot} checks (training law), {npass_dc}/{ntot_dc} (organisers' DC default)",
          "", "Per-scenario values (speed, CoT, push recovery, payload) are in `audit_xterra2026/audit.md`.", "",
          "| scenario | fell | vx (m/s) | CoT (mech) |", "|---|---|---|---|"]
    for name, m in (per.items() if isinstance(per, dict) else []):
        if isinstance(m, dict) and any(k in name for k in ("top_speed", "fwd", "push", "kick", "stand", "corner")):
            cot = m.get("cot_mech")
            L.append(f"| {name} | {m.get('fell', '')} | {m.get('vx_mean', float('nan')):.2f} | "
                     f"{'' if cot is None else f'{cot:.2f}'} |")
    L += ["", "## Actuator latency (Terrain.py, 48 seeds x 3 schedules)", "", "| delay | falls / runs | cruise (m/s) |",
          "|---|---|---|"]
    for ms, r in lat.items():
        L.append(f"| {ms} ms | {r['falls']} / {r['runs']} | {r['cruise_v']:.2f} |")
    L += ["", "Files: `speed_probe.json` (flat speed and joint use, 0 / 10 kg), `starter_eval/` (organisers' starter "
          "evaluation), `latency_act*ms.json`, `terrain_fresh.json`."]
    (E / "EVALUATION.md").write_text("\n".join(L) + "\n")
    sub = EXPORT_ROOT / "submission"
    card = ["# Model card", "", f"- Policy: stage {st['final']['tag']} of the end-to-end pipeline "
            f"(`train/run_pipeline.py`, `configs/pipeline.yaml`), trained from iteration 0, seed {P['seed']}.",
            "- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, "
            "term-major, oldest first.",
            "- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + actor. "
            "Stateless, no governor.",
            "- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).",
            "- Stages and every per-stage decision: `logs/pipeline/pipeline.log`; evaluation: `logs/eval/EVALUATION.md`.",
            f"- Deployability audit: {npass}/{ntot} checks (training law), {npass_dc}/{ntot_dc} (DC default).",
            "- Not hardware-validated (simulation only)."]
    (sub / "MODEL_CARD.md").write_text("\n".join(card) + "\n")
    log(st, f"[final] evaluation written to {E}/EVALUATION.md and {sub}/MODEL_CARD.md")


# --------------------------------------------------------------------------- #
def cmd_plan(P: dict) -> None:
    st = {"stages": {s["name"]: {"selected": f"<{s['name']} selected>", "cap": P["command"]["speed_cap"]}
                     for s in P["stages"]}}
    tot = 0
    for s in P["stages"]:
        tot += int(s["iterations"])
        env = {k: v for k, v in stage_env(P, st, s["name"], check=False).items()
               if k.startswith("XT_")} if s["name"] != "S0" else {}
        print(f"\n== {s['name']} ({s['task']}): <= {s['iterations']} iterations, min {s['min']}, exit {s['exit']}")
        print("   env:", json.dumps(env))
        print("   cmd:", " ".join(train_cmd(P, s["name"], int(s["iterations"]), f"e2e_{s['name']}",
                                            warm=Path(f"<{s['warm']} selected>") if s.get("warm") else None)))
    print(f"\ntotal iteration budget {tot} (configs: {P['total_iterations']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "run", "status", "gate", "final"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    P = load_cfg()
    if a.cmd == "plan":
        cmd_plan(P)
        return 0
    PIPE.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if a.cmd == "status":
        for k, v in st["stages"].items():
            print(k, {kk: vv for kk, vv in v.items() if kk not in ("gates", "run_dirs", "_res")})
        print("\n".join(st.get("events", [])[-15:]))
        return 0
    if a.cmd == "gate":
        g = gate(P, a.args[0], Path(a.args[1]), int(Path(a.args[1]).stem.split("_")[1]), P["gates"]["stage_seeds"])
        print(json.dumps(g, indent=1))
        return 0
    if a.cmd == "final":
        final(P, st)
        return 0
    if st.get("final"):   # the boot-time service re-enters `run`: nothing left to do once final.pt is exported
        print(f"[run] pipeline already finished ({st['final'].get('pick')}); nothing to do", flush=True)
        return 0
    for s in P["stages"]:
        if s["name"] == "S6":
            run_s6(P, st)
        else:
            res = run_stage(P, st, s["name"])
            if s["name"] == "S4" and not res.get("guard_checked"):
                apply_s4_guard(P, st)
                res["guard_checked"] = True
                save_state(st)
            if s["name"] == "S5":
                g = PIPE / "S5" / "gates" / str(res["selected_iter"]) / "gate.json"
                if g.exists():
                    res["winner_gate"] = json.load(open(g))
                    save_state(st)
    final(P, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
