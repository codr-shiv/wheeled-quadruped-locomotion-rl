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
import hashlib
import json
import math
import os
import re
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
# Stages whose policies trained total loop latency (gates add the 40 ms checks). By name, not by position: any
# (vertical CG bound, 2026-11-30) sits at index 5 of the stage list and never trained latency.
LATENCY_STAGES = ("S5", "S6")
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


def gate_screen(g: dict) -> str:
    """Which Terrain.py screen produced a gate record (gates.screen); records before 2026-11-29 23:45 are 'pinned'."""
    return str(g.get("screen", "pinned"))


def gate_score(g: dict) -> tuple:
    """Lower is better: (falls, -cruise speed). Falls first (organisers: stability gate before speed). In slope stages
    (gates.slope_stages) the slope battery's falls count too (absent elsewhere: 0)."""
    return (g.get("falls", 1e9) + g.get("slope_falls", 0), -g.get("cruise_v", 0.0))


def gate_valid(g: dict) -> bool:
    """A gate counts only if its Terrain.py screen actually ran (a broken evaluator gives 0 runs = "0 falls")."""
    return int(g.get("runs", 0)) > 0 and not g.get("invalid")


def improved(new: dict, best: dict | None, speed_tol: float = 0.02) -> bool:
    if not gate_valid(new):
        return False
    if best is None:
        return True
    fn, fb = new["falls"] + new.get("slope_falls", 0), best["falls"] + best.get("slope_falls", 0)
    if fn < fb:
        return True
    return fn == fb and new.get("cruise_v", 0.0) > best.get("cruise_v", 0.0) * (1 + speed_tol)


def speed_at(g: dict, cmd: float) -> float | None:
    """Flat speed at command `cmd`, mean over the probed payloads, from the gate's speedprobe.json (None if absent)."""
    try:
        rows = json.load(open(PIPE / g["stage"] / "gates" / str(g["iter"]) / "speedprobe.json"))
    except Exception:  # noqa: BLE001
        return None
    v = [float(r["vx_mean"]) for r in rows if abs(float(r["v_cmd"]) - cmd) < 1e-6]
    return sum(v) / len(v) if v else None


def gate_speed_progress(P: dict, stage: str, new: dict, best: dict | None) -> bool:
    """`gates.speed_progress` stages (user 2026-12-01: "if it reaches 5.5 we increase the bar to 6, and we don't
    compromise on stability"): a gate is also progress when it is faster at the target command (mean of 0 / 10 kg,
    + min_gain) while stability holds: broad falls not significantly worse than the best gate (Wilson) and slope
    falls not higher."""
    sp = P["gates"].get("speed_progress") or {}
    if base_stage(stage) not in sp.get("stages", []) or best is None or not gate_valid(new):
        return False
    cmd, gain = float(sp["cmd"]), float(sp.get("min_gain", 0.1))
    vn, vb = speed_at(new, cmd), speed_at(best, cmd)
    if vn is None or vb is None or vn < vb + gain:
        return False
    stable = wilson(new["falls"], new["runs"])[0] <= wilson(best["falls"], best["runs"])[1]
    return stable and new.get("slope_falls", 0) <= best.get("slope_falls", 0)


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
    def git(*a: str) -> str:   # clusters without git (or a copy without .git) still run; the snapshot below keeps the code
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout
        except OSError:
            return f"(git unavailable: git {' '.join(a)})\n"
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


def stage_env(P: dict, st: dict, name: str, extra_cap: float | None = None, check: bool = True,
              lat_ceil: float | None = None, env_extra: dict | None = None) -> dict:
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
        env["XT_ANCHOR_BETA"] = str(spec.get("anchor_beta", P["anchor_beta"]))
        env["XT_ANCHOR_CKPT"] = str(warm)
    k = [s["name"] for s in P["stages"]].index(name)
    if k >= 2:   # forward cap frozen at what S1 reached (S6 steps raise it explicitly; S4V: `cap_from`)
        cap = extra_cap if extra_cap is not None else st["stages"].get("S1", {}).get("cap")
        if extra_cap is None and spec.get("cap_from"):
            sec, key = spec["cap_from"].split(".")
            cap = float(P[sec][key])
        if cap is None:
            assert not check, f"{name}: S1 has no reached forward cap recorded"
            cap = P["command"]["speed_cap"]
        env["XT_E2E_CAP"] = str(cap)
    if k >= 4:   # ADR ranges reached by the earlier stages, frozen
        env["XT_E2E_CARRIED"] = str(PIPE / spec["warm"] / "carried_ranges.json")
    if lat_ceil is not None:   # P3: one S5 latency step (e2e_env_cfg reads it only in S5)
        env["XT_E2E_LAT_CEIL"] = f"{float(lat_ceil):g}"
    if env_extra:   # S6 fixed-cap phases: XT_E2E_PHASE (config overlay) and the phase's own anchor
        env.update({k: str(v) for k, v in env_extra.items()})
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
    """Run dirs of one stage tag. Archived dirs (name contains ABORTED) never count: 2026-11-30 05:04 an archived
    S6_4.44 dir (`..._e2e_S6_4.44_ABORTED-cap4.19`) still matched the glob and the re-run resumed from it."""
    return sorted((p for p in TB_ROOT.rglob(f"*_{run_name}*")
                   if p.is_dir() and (p / "params").exists() and "ABORTED" not in p.name),
                  key=lambda p: p.stat().st_mtime)


def end_gate_points(ck: dict[int, Path], every: int, max_iter: int, step: bool) -> list[int]:
    """Checkpoints gated at a stage's end: every multiple of `every`; for a step stage (S5 latency / S6 cap steps,
    `iters` given) also the last checkpoint once the cap is reached. A fresh 500-iteration run saves model_499.pt, not
    model_500.pt (INCIDENTS 9), so without this a 500-iteration step had no gate and paused the pipeline (found
    2026-11-30 02:35 while building P3; S6 would have hit it)."""
    pts = [n for n in sorted(ck) if n % every == 0 and n > 0]
    if step and ck and max(ck) >= max_iter - 1 and max(ck) not in pts:
        pts.append(max(ck))
    return pts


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
            extra_env: dict | None = None, sweep: bool = False, stage: str = "final") -> list[dict]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_ACT_LAW": law, "XT_ULTIMATE_TEST": str(terrain_ref_dir(P)),
           **(extra_env or {})}
    tool, extra = screen_tool(P, sweep, stage)
    _run([PY, str(tool), "--models", *map(str, models), "--scen", *P["gates"]["scenarios"], "--seeds", str(seeds),
          "--seed0", str(seed0), "--workers", str(P["gates"]["workers"]), "--out", str(out), *extra],
         out.with_suffix(".log"), env)
    return json.load(open(out)) if out.exists() else []


def screen_of(P: dict, stage: str) -> str:
    """Screen that chooses checkpoints in `stage` ('S0'..'S6', S6 cap-step tags, or 'final'). gates.screen is one value
    for the whole run, or a map {stage: screen, default: screen} (user 2026-11-30 00:20: if an earlier stage's winner
    differs under the broad screen, the config records which screen chose each stage, so one command still reproduces
    the run as it happened)."""
    v = P["gates"].get("screen", "pinned")
    if isinstance(v, dict):
        b = stage if stage == "final" else base_stage(stage)
        v = v.get(b, v.get("default", "pinned"))
    return str(v)


def screen_tool(P: dict, sweep: bool = False, stage: str = "final") -> tuple[Path, list[str]]:
    """The one Terrain.py screen used by every gate, selection and the final decision (gates.screen):
    'pinned' = train/eval/terrain_headless.py (Terrain.py as vendored: 10 kg always at the +x/+y corner, fixed
    friction pattern); 'broad' = train/eval/terrain_broad.py (same Terrain.py, payload corner cycling through all four
    +-x/+-y corners by seed, per-wheel friction ~ U(mu_lo, mu_hi); spec in gates.broad, deterministic per seed).
    `sweep` = the latency variant (env XT_ACT_DELAY_MS / XT_OBS_DELAY_TICKS), available for both screens."""
    kind = screen_of(P, stage)
    if kind == "pinned":
        return EVAL / ("terrain_headless_sweep.py" if sweep else "terrain_headless.py"), []
    if kind != "broad":
        raise SystemExit(f"gates.screen must be 'pinned' or 'broad', not {kind!r}")
    b = P["gates"]["broad"]
    extra = ["--base", "sweep" if sweep else "headless"]
    for k in ("payload_kg", "corner_xy", "payload_dz", "mu_lo", "mu_hi"):
        extra += ["--" + k.replace("_", "-"), str(float(b[k]))]
    return EVAL / "terrain_broad.py", extra


def terrain_ref_dir(P: dict) -> Path:
    """the team's Terrain.py (our own stress test, not an organiser script), vendored in this repository at gates.terrain_dir (an unmodified copy of commit
    gates.terrain_ref, see third_party/xterra_ultimate_test/README.md). Nothing outside the repository is read: the
    shared ~/interiit/xterra_ultimate_test worktree was switched to another branch at 2026-11-29 19:11 and lost
    Terrain.py, and the later git-archive extract lived in the git-ignored .cache/."""
    d = REPO / str(P["gates"]["terrain_dir"])
    if not (d / "scripts" / "Terrain.py").exists():
        raise SystemExit(f"vendored evaluator missing: {d}/scripts/Terrain.py (gates.terrain_dir)")
    return d


def summarize_terrain(rows: list[dict], model: str | None = None) -> dict:
    sys.path.insert(0, str(EVAL))
    from gate_report import terrain_stats

    t = terrain_stats(rows, model)
    falls = sum(v["falls"] for v in t.values())
    n = sum(v["n"] for v in t.values())
    return {"falls": falls, "runs": n, "falls_ci": wilson(falls, n),
            "cruise_v": t.get("cruise55", {}).get("v_mean", 0.0), "per_scen": t}


def export_flags(P: dict) -> list[str]:
    """Extra export_deploy.py flags from the config: the zero-command wheel lock (user decision 2026-12-01,
    SLOPE_ROOT_CAUSE.md 16) is part of every export the pipeline judges, so gates / selection judge what ships."""
    w = (P.get("export") or {}).get("wheel_lock") or {}
    if not w.get("enabled", False):
        return []
    return ["--wheel-lock", "--lock-cmd-eps", str(float(w["cmd_eps"])), "--lock-w-eps", str(float(w["w_eps"])),
            *(["--lock-brake-k", str(float(w["brake_k"]))] if float(w.get("brake_k", 0.0)) > 0 else [])]


def slope_only(P: dict) -> list[str]:
    """`--only slope15 slope20 ...` from gates.slope_angles (user scope <= 25 deg); [] = the full battery."""
    ang = P["gates"].get("slope_angles")
    return ["--only", *[f"slope{float(a):g}" for a in ang]] if ang else []


def export(ckpt: Path, out: Path, vx_max: float | None = None, P: dict | None = None) -> Path:
    cmd = [PY, "scripts/export_deploy.py", str(ckpt), "--out", str(out), "--lat-acc", "2.943"]
    if vx_max is not None:
        cmd += ["--vx-max", str(vx_max)]
    cmd += export_flags(P if P is not None else load_cfg())
    _run(cmd, out.parent / f"{out.name}.export.log", {**os.environ, "OMP_NUM_THREADS": "1"})
    if not (out / "final.pt").exists():
        raise RuntimeError(f"export of {ckpt} produced no final.pt (see {out.parent / (out.name + '.export.log')})")
    return out / "final.pt"


def slope_gate(P: dict, pol: Path, G: Path) -> dict:
    """Slope battery (scripts/deploy_audit.py --slopes: 15-33 deg, 0 / 10 kg; tilted gravity, deterministic) on a
    gate's export, summarised by train/eval/slope_summary.py: falls, self-contact scenarios, 7.1 targets met,
    hold roll-back at 25 / 30 deg (0 kg)."""
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--slopes", *slope_only(P), "--workers", str(P["gates"]["workers"]),
          "--actuator-model", "xterra2026", "--out", str(G / "slope")], G / "slope.log", env1)
    sys.path.insert(0, str(EVAL))
    import slope_summary
    rows, tot = slope_summary.summarize(str(G / "slope" / "audit.json"))
    hold = {f"slope_hold_{d:g}": rows.get((d, "0kg"), {}).get("hold") for d in (25.0, 30.0)}
    return {"slope_falls": tot["falls"], "slope_runs": tot["scenarios"], "slope_selfc": tot["selfc"],
            "slope_targets_met": tot["targets_met"], "slope_targets": tot["targets"], **hold}


def summarize_turn_hold(results: dict) -> dict:
    """Summary of deploy_audit --slope-yaw (spin / 3 m/s turn / zero-command hold on 0-25 deg, 0 / 10 kg):
    falls, mean yaw-rate ratio of the turns on flat (0 deg) and on slopes, mean spin ratio, and the worst zero-command
    hold speed (any movement; the old roll-back metric missed uphill creep, SLOPE_ROOT_CAUSE.md 17)."""
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None
    turn = lambda flat: mean([abs(r.get("wz_ratio") or 0) for k, r in results.items()   # noqa: E731
                              if "_turn" in k and (k.startswith("syaw0_") == flat)])
    holds = [r.get("hold_speed_mps") for k, r in results.items() if "_hold_" in k and r.get("hold_speed_mps") is not None]
    return {"yaw_falls": sum(1 for r in results.values() if r.get("fell")),
            "yaw_selfc": sum(1 for r in results.values() if r.get("self_contact_ticks", 0) > 0),
            "turn_ratio_flat": turn(True), "turn_ratio_slope": turn(False),
            "spin_ratio": mean([abs(r.get("wz_ratio") or 0) for k, r in results.items() if "_spin_" in k]),
            "hold_max_mps": max(holds) if holds else None}


def turn_hold_gate(P: dict, pol: Path, G: Path) -> dict:
    """`gates.turn_hold` stages (user 2026-12-01, branch curriculum_till_speed J3): the turning and slope-hold battery
    on every gate's export, so creep or lost turning is visible at the gate and breaks ties in selection."""
    _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--slope-yaw", "--workers", str(P["gates"]["workers"]),
          "--actuator-model", "xterra2026", "--out", str(G / "turn_hold")], G / "turn_hold.log",
         {**os.environ, "OMP_NUM_THREADS": "1"})
    return summarize_turn_hold(json.load(open(G / "turn_hold" / "audit.json"))["results"])


def selection_key(r: dict) -> tuple:
    """Slope stages: fewest falls (96-seed broad + slope battery + turning/hold battery), then the slowest worst-case
    zero-command hold (0.05 m/s steps), then the best turning on slopes (0.05 steps), then the faster cruise."""
    q = lambda x, d: round(x / 0.05) if x is not None else d   # noqa: E731
    return (r["sel_falls"] + r.get("slope_falls", 0) + r.get("yaw_falls", 0),
            q(r.get("hold_max_mps"), 0), -q(r.get("turn_ratio_slope"), 0), -r["sel_cruise_v"])


def same_side_gap(audit: dict) -> float:
    """Minimum same-side front-rear clearance (FL-RL / FR-RR collision geoms, mj_geomDistance; capped at 5 cm) over
    the audit's scenarios (SLOPE_PLAN.md 10.3: >= 4 cm required in S4V)."""
    vals = [float(r["min_same_side_clear_m"]) for r in audit.get("results", {}).values()
            if r.get("min_same_side_clear_m") is not None]
    return min(vals) if vals else float("nan")


def apply_accept(P: dict, st: dict, name: str, ref_name: str) -> None:
    """Record whether stage `name`'s winner is accepted over `ref_name`'s (s4v_accepts); `final` uses the accepted one."""
    def info(stage):
        s = st["stages"][stage]
        g = json.load(open(PIPE / stage / "gates" / str(s["selected_iter"]) / "gate.json"))
        return {**g, **(s.get("winner") or {})}, top_speed_0kg(g)
    new, new_top = info(name)
    ref, ref_top = info(ref_name)
    if P["gates"].get("s4v_ww", True):   # same-side wheel contacts, both winners in the S4V env at its cap (GPU)
        for d, stg in ((new, name), (ref, ref_name)):
            d["ww_events"] = ww_count(P, st, name, Path(st["stages"][stg]["selected"]),
                                      PIPE / name / "accept" / f"ww_{stg}.json")
    ok, why = s4v_accepts(P, ref, new, ref_top, new_top)
    ov = stage_spec(P, name).get("accept_override")   # a user decision recorded in the config (reproducible)
    if not ok and ov:
        st["stages"][name].update({"accepted": True, "accept_rule_failed": why, "accept_override": ov})
        log(st, f"[{name}] ACCEPTED vs {ref_name} BY USER OVERRIDE ({ov}); the rule failed: {why}")
        save_state(st)
        return
    st["stages"][name]["accepted"] = ok
    log(st, f"[{name}] {'ACCEPTED' if ok else 'REJECTED'} vs {ref_name}: {why}")
    save_state(st)


def ww_count(P: dict, st: dict, stage: str, ckpt: Path, out: Path) -> int:
    """Same-side front-rear wheel-wheel contacts of `ckpt` in `stage`'s environment at its cap (train/eval/ww_probe.py,
    1024 robots x 1500 steps, seed 7; GPU, run only with no trainer). Cached in `out`."""
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        _run([PY, str(EVAL / "ww_probe.py"), "--task", stage_spec(P, stage)["task"], "--ckpt", str(ckpt),
              "--out", str(out)], out.with_suffix(".log"), stage_env(P, st, stage))
    return len(json.load(open(out))["events"])


def s4v_accepts(P: dict, ref: dict, new: dict, ref_top: float | None, new_top: float | None) -> tuple[bool, str]:
    """S4V vs S4S's winner (SLOPE_PLAN.md 10.3): 96-seed falls not significantly worse (Wilson), slope-battery falls
    not higher than the reference + 2, same-side gap lower bound >= the floor, flat top speed (0 kg) higher by
    >= 0.1 m/s."""
    lo_new, _ = wilson(new["sel_falls"], new["sel_runs"])
    _, hi_ref = wilson(ref["sel_falls"], ref["sel_runs"])
    if lo_new > hi_ref:
        return False, f"falls significantly worse: {new['sel_falls']}/{new['sel_runs']} vs {ref['sel_falls']}/{ref['sel_runs']}"
    if new.get("slope_falls", 0) > ref.get("slope_falls", 0) + 2:
        return False, f"slope falls {new.get('slope_falls')} vs {ref.get('slope_falls')}"
    floor = float(P["speed"]["same_side"]["floor"])
    if not (new.get("same_side_gap_min", 1.0) >= floor):
        return False, f"same-side gap {new.get('same_side_gap_min')} < {floor}"
    if "ww_events" in new and "ww_events" in ref and ww_worse(ref["ww_events"], new["ww_events"]):
        # user 2026-12-01: "0 wheel-wheel contacts" cannot hold (S4T's winner already has 27 in ww_probe at cap 6.5);
        # not more than the reference beyond Poisson noise (S6's ww_worse rule)
        return False, f"same-side wheel contacts {new['ww_events']} vs {ref['ww_events']} (beyond Poisson noise)"
    if ref_top is not None and (new_top is None or new_top < ref_top + 0.1):
        return False, f"top speed {new_top} not above {ref_top} + 0.1"
    return True, "ok"


def gate(P: dict, stage: str, ckpt: Path, n: int, seeds: int) -> dict:
    G = PIPE / stage / "gates" / str(n)
    screen = screen_of(P, stage)
    reuse = False
    if (G / "gate.json").exists():
        g = json.load(open(G / "gate.json"))
        if gate_valid(g) and gate_screen(g) == screen:
            return g
        if gate_valid(g):   # other screen (gates.screen switched): keep it, re-run only the Terrain.py screen
            (G / "gate.json").rename(G / f"gate.{gate_screen(g)}.json")
            for f in ("terrain.json", "terrain.log", "lat40.json", "lat40.log", "lat20_20.json", "lat20_20.log"):
                if (G / f).exists():
                    (G / f).rename(G / f"{gate_screen(g)}.{f}")
            reuse = (G / "audit" / "audit.json").exists() and (G / "speedprobe.json").exists()
        else:
            (G / "gate.json").rename(G / f"gate.invalid.{int(time.time())}.json")   # kept, re-run below
    pol = export(ckpt, G / "export")
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    if not reuse:   # audit and speed probe do not depend on the Terrain.py screen
        _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers", "3", "--actuator-model", "xterra2026",
              "--out", str(G / "audit")], G / "audit.log", env1)
        cmds = [f"{c:g}" for c in (P["gates"].get("speed_cmds") or {}).get(base_stage(stage), [4.0, 5.0, 5.5])]
        _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", *cmds, "--payloads", "0", "10",
              "--workers", "3", "--actuator-model", "xterra2026", "--out", str(G / "speedprobe.json")], G / "probe.log", env1)
    g = summarize_terrain(terrain([pol], G / "terrain.json", seeds, P["gates"]["select_seed0"], P, stage=stage))
    if base_stage(stage) in P["gates"].get("slope_stages", []):   # SLOPE_PLAN.md 7.1: slope battery on the export
        g.update(slope_gate(P, pol, G))
    if base_stage(stage) in (P["gates"].get("turn_hold") or {}).get("stages", []):
        g.update(turn_hold_gate(P, pol, G))
    if g["runs"] == 0:
        raise RuntimeError(f"gate {stage}/{n}: Terrain.py screen produced 0 runs (see {G / 'terrain.log'})")
    g.update({"stage": stage, "iter": n, "ckpt": str(ckpt), "seeds": seeds, "screen": screen})
    try:
        a = json.load(open(G / "audit" / "audit.json"))
        g["audit_pass"] = sum(c["pass"] for c in a["checks"])
        g["audit_total"] = len(a["checks"])
        g["audit_failed"] = sorted(f"{c['scenario']}|{c['rule']}" for c in a["checks"] if not c["pass"])
        g["audit_self_contact"] = sum(1 for r in a["results"].values() if r.get("self_contact_ticks"))
        g["audit_falls"] = sum(1 for r in a["results"].values() if r.get("fell"))
        g["same_side_gap_min"] = same_side_gap(a)
        turn = [c["value"] for c in a["checks"] if c["rule"] == "tracks wz" and c["scenario"].startswith("turn")]
        g["turn_yaw_err"] = float(turn[0]) if turn else None
    except Exception as e:  # noqa: BLE001
        g["audit_error"] = str(e)
    if base_stage(stage) in LATENCY_STAGES:   # latency: 40 ms total as actuator delay, and as 20 ms sensor + 20 ms actuator
        ls = lat_screen_seeds(P, seeds)
        lat = summarize_terrain(terrain([pol], G / "lat40.json", ls, P["gates"]["select_seed0"], P,
                                        extra_env={"XT_ACT_DELAY_MS": "40"}, sweep=True, stage=stage))
        lat2 = summarize_terrain(terrain([pol], G / "lat20_20.json", ls, P["gates"]["select_seed0"], P,
                                         extra_env={"XT_ACT_DELAY_MS": "20", "XT_OBS_DELAY_TICKS": "1"}, sweep=True,
                                         stage=stage))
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


def top_speed_0kg(g: dict) -> float | None:
    """Flat speed at the highest probed command with no payload, from the gate's speedprobe.json (None if absent)."""
    try:
        rows = json.load(open(PIPE / g["stage"] / "gates" / str(g["iter"]) / "speedprobe.json"))
    except Exception:  # noqa: BLE001
        return None
    z = [r for r in rows if float(r.get("kg", -1)) == 0.0]
    if not z:
        return None
    return float(max(z, key=lambda r: float(r["v_cmd"]))["vx_mean"])


def gave_up_speed(P: dict, stage: str, g: dict) -> bool:
    """True if a checkpoint stopped stroking at the top command with no payload: flat 0 kg speed below
    gates.min_top_speed_0kg (default: the wheel rolling limit, dhav1w_constants.WHEEL_ROLL_LIMIT). Only from S1 on, where the cap is above that limit.
    Seen 2026-11-29 at S2 model_1000 (3.06 m/s, no strides) while 900 / 1100 reached 4.36 / 4.18; Terrain.py always
    carries 10 kg, so its falls cannot see it."""
    if [s["name"] for s in P["stages"]].index(base_stage(stage)) < 1:
        return False
    v = top_speed_0kg(g)
    floor = float(P["gates"].get("min_top_speed_0kg") or wheel_roll_limit())
    return v is not None and v < floor


def select(P: dict, st: dict, stage: str, gates: list[dict], lat_ref: str | None = None) -> dict:
    """Top 3 gated checkpoints -> 96 seeds (200-295) -> fewest falls, then faster cruise. Checkpoints whose audit
    shows self-contact or a fall are used only if no clean checkpoint exists (organisers' deployability gate);
    checkpoints that gave up stroking at 0 kg (`gave_up_speed`) likewise."""
    gates = [g for g in {g["iter"]: g for g in gates}.values() if gate_valid(g)]   # one valid record per checkpoint
    fast = [g for g in gates if not gave_up_speed(P, stage, g)]
    if len(fast) < len(gates):
        log(st, f"[{stage}] selection: {len(gates) - len(fast)} gate(s) excluded for 0 kg top speed below "
                f"{P['gates'].get('min_top_speed_0kg') or wheel_roll_limit():.2f} m/s" + ("" if fast else " -- none left, using all"))
    gates = fast or gates
    clean = [g for g in gates if audit_flags(g) == (0, 0)]
    pool = clean or gates
    if len(clean) < len(gates):
        log(st, f"[{stage}] selection: {len(gates) - len(clean)} gate(s) excluded for audit self-contact / falls"
                + ("" if clean else " -- none clean, using all"))
    sp = P["gates"].get("speed_progress") or {}
    spd = base_stage(stage) in sp.get("stages", [])
    if spd:   # speed stages: the 3 fastest gates (target command) among those as stable as the most stable one
        m = min(pool, key=gate_score)
        hi = wilson(m["falls"] + m.get("slope_falls", 0), m["runs"])[1]
        stable = [g for g in pool if wilson(g["falls"] + g.get("slope_falls", 0), g["runs"])[0] <= hi]
        top = sorted(stable, key=lambda g: -(speed_at(g, float(sp["cmd"])) or 0.0))[:3]
    else:
        top = sorted(pool, key=gate_score)[:3]
    out = PIPE / stage / "selection"
    pols = [export(Path(g["ckpt"]), out / f"exp_{g['iter']}") for g in top]
    rows = terrain(pols, out / "terrain96.json", P["gates"]["select_seeds"], P["gates"]["select_seed0"], P, stage=stage)
    res = []
    for g, pol in zip(top, pols):
        s = summarize_terrain(rows, str(pol.resolve()))
        res.append({**g, "sel_falls": s["falls"], "sel_runs": s["runs"], "sel_ci": s["falls_ci"], "sel_cruise_v": s["cruise_v"]})
    lat_ref = None
    if base_stage(stage) in (P["gates"].get("latency") or {}).get("select_stages", []):
        res, lat_ref = latency_selection(P, st, stage, res, pols, out, ref_tag=lat_ref)
        pool = [r for r in res if not r["lat_worse"]]
        if len(pool) < len(res):
            log(st, f"[{stage}] selection: {len(res) - len(pool)} candidate(s) excluded, significantly more falls at "
                    f"{lat_ref['ms']} ms than the {lat_ref['stage']} winner" + ("" if pool else " -- none left, using all"))
        best = min(pool or res, key=lambda r: (r["sel_falls"] + r["sel_lat_falls"], -r["sel_cruise_v"]))
        log(st, f"[{stage}] selection (P2): " + "; ".join(
            f"{r['iter']}: {r['sel_falls']}/{r['sel_runs']} at 0 ms + {r['sel_lat_falls']}/{r['sel_lat_runs']} at "
            f"{lat_ref['ms']} ms" for r in res) + f"; {lat_ref['stage']} winner at {lat_ref['ms']} ms: "
            f"{lat_ref['falls']}/{lat_ref['runs']}")
    elif spd:   # fastest at the target command among candidates as stable as the most stable one (288 runs)
        m = min(res, key=selection_key)
        hi = wilson(m["sel_falls"], m["sel_runs"])[1]
        ok = [r for r in res if wilson(r["sel_falls"], r["sel_runs"])[0] <= hi
              and r.get("slope_falls", 0) <= m.get("slope_falls", 0)
              and r.get("yaw_falls", 0) <= m.get("yaw_falls", 0)]   # J3: no more falls in the turning / hold battery
        best = max(ok or [m], key=lambda r: (speed_at(r, float(sp["cmd"])) or 0.0, -r["sel_falls"]))
        log(st, f"[{stage}] selection (speed): " + "; ".join(
            f"{r['iter']}: {r['sel_falls']}/{r['sel_runs']}, {speed_at(r, float(sp['cmd'])) or 0:.2f} m/s at cmd {sp['cmd']}"
            for r in res) + f" -> {best['iter']}")
    else:   # slope stages: + the gate's slope-battery falls (deterministic, the same scenarios for every candidate)
        best = min(res, key=selection_key)
    json.dump({"candidates": res, "winner": best, "latency_reference": lat_ref}, open(out / "selection.json", "w"), indent=1)
    return best


def lat_screen_seeds(P: dict, seeds: int) -> int:
    """Seeds of a gate's latency screens (S5+). P2 (user 2026-11-30 01:30): gates.latency.screen_seeds (24 = 72 runs);
    before P2 it was max(8, seeds // 3) = 8 (24 runs, too few to tell 15 % from 25 %)."""
    return int((P["gates"].get("latency") or {}).get("screen_seeds") or max(8, seeds // 3))


def latency_selection(P: dict, st: dict, stage: str, res: list[dict], pols: list[Path], out: Path,
                      ref_tag: str | None = None) -> tuple[list[dict], dict]:
    """P2 (user 2026-11-30 01:30): in a latency stage the selection also runs every candidate AND the previous stage's
    winner (reference, e.g. S4 for S5) at gates.latency.select_ms total actuator delay on the same 96 seeds (288
    runs). A candidate whose falls at that delay are significantly worse than the reference's (Wilson intervals do not
    overlap) is excluded; the winner has the fewest falls at 0 ms + at the delay, then the faster cruise. The earlier
    lineage's latency stage was never accepted (40 ms: 15-24 % falls in Terrain.py while training showed ~0)."""
    L = P["gates"]["latency"]
    ms = int(L.get("select_ms", 40))
    names = [s_["name"] for s_ in P["stages"]]
    prev = ref_tag or names[names.index(base_stage(stage)) - 1]
    ref_pol = export(selected_ckpt(st, prev), out / f"exp_ref_{prev}")
    rows = terrain(pols + [ref_pol], out / f"lat{ms}_96.json", P["gates"]["select_seeds"], P["gates"]["select_seed0"], P,
                   extra_env={"XT_ACT_DELAY_MS": str(ms)}, sweep=True, stage=stage)
    r0 = summarize_terrain(rows, str(ref_pol.resolve()))
    # the reference at 0 ms on the same seeds / screen (P3 compares a latency step with it)
    z = summarize_terrain(terrain([ref_pol], out / "ref0_96.json", P["gates"]["select_seeds"], P["gates"]["select_seed0"],
                                  P, stage=stage), str(ref_pol.resolve()))
    _, hi_ref = wilson(r0["falls"], r0["runs"])
    for r, pol in zip(res, pols):
        s_ = summarize_terrain(rows, str(pol.resolve()))
        lo, _ = wilson(s_["falls"], s_["runs"])
        r.update({"sel_lat_falls": s_["falls"], "sel_lat_runs": s_["runs"], "sel_lat_ms": ms,
                  "lat_worse": bool(s_["runs"] > 0 and lo > hi_ref)})
    return res, {"stage": prev, "ms": ms, "falls": r0["falls"], "runs": r0["runs"], "ckpt": str(selected_ckpt(st, prev)),
                 "falls0": z["falls"], "runs0": z["runs"], "cruise0": z["cruise_v"]}


def truncate_events(src: Path, dst: Path, upto: int) -> int:
    """Copy a TensorBoard event file keeping only the records with step <= upto (adopted runs that trained past the
    checkpoint the stage uses). Returns the number of records written."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto import event_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    n = 0
    with open(dst, "wb") as f:
        w = RecordWriter(f)
        for raw in RawEventFileLoader(str(src)).Load():   # raw records: written back byte for byte (no migration)
            if event_pb2.Event.FromString(raw).step <= upto:
                w.write(raw)
                n += 1
    return n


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
            if s.get("adopted"):   # only the iterations the stage used (G was stopped after model_600 at 656)
                truncate_events(f, tgt / f.name, int(s["adopted"]["upto"]))
            else:
                shutil.copy2(f, tgt / f.name)
        so = d.parent / f"{d.name}.stdout.log"
        for cand in (so, sdir / f"train_{d.name}.log", Path(s.get("adopted", {}).get("train_log", "/nonexistent"))):
            if cand.exists():
                with open(cand, "rb") as fi, gzip.open(tgt / "console.log.gz", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
    save_state(st)


# --------------------------------------------------------------------------- #
# One stage.
# --------------------------------------------------------------------------- #
class _Done:
    """Stand-in trainer of an adopted stage: the training already happened (offline run, adopt())."""

    def alive(self) -> bool:
        return False

    def stop(self) -> None:
        pass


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
              tag: str | None = None, lat_ceil: float | None = None, lat_ref: str | None = None,
              env_extra: dict | None = None, take_last: bool = False) -> dict:
    spec = stage_spec(P, name)
    tag = tag or name
    s = st["stages"].setdefault(tag, {})
    if s.get("status") == "done":
        return s
    max_iter = int(iters or spec["iterations"])
    min_iter = min(int(spec["min"]), max_iter)
    run_name = f"{RUN_PREFIX}_{tag}"
    env = stage_env(P, st, name, cap_override, lat_ceil=lat_ceil, env_extra=env_extra)
    (PIPE / tag).mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in env.items() if k.startswith(("XT_", "PYTORCH", "OMP"))} | {"seed": P["seed"]}
    json.dump(rec, open(PIPE / tag / "stage_env.json", "w"), indent=1)
    record_provenance(PIPE / tag)
    warm = selected_ckpt(st, spec["warm"]) if spec.get("warm") else None
    s.update({"status": "running", "run_name": run_name, "max_iter": max_iter})
    log(st, f"[{tag}] start: task {spec['task']}, {max_iter} iterations (min {min_iter}), warm {warm}, "
            f"anchor {'on' if spec.get('anchor') else 'off'}, cap {env.get('XT_E2E_CAP', '-')}")
    ad = s.get("adopted")   # `adopt`: an offline run proven identical to this stage (adopt()), judged, not re-trained

    def stage_dirs() -> list[Path]:
        return [Path(ad["run_dir"])] if ad else run_dirs(run_name)

    def stage_ck(ds: list[Path]) -> dict[int, Path]:
        c = checkpoints(ds)
        return {n: q for n, q in c.items() if n <= int(ad["upto"])} if ad else c

    dirs = stage_dirs()
    ck = stage_ck(dirs)
    resumes = 0
    if ad:
        assert ck and max(ck) >= max_iter - 1, f"{tag}: adopted run ends at {max(ck) if ck else None} < {max_iter - 1}"
        tr = _Done()
        log(st, f"[{tag}] ADOPTED offline run {ad['run_dir']} up to model_{ad['upto']} (config checks: {ad['checks']}); "
                f"no training, the stage's gates / selection / acceptance run as for a trained stage")
    elif ck and max(ck) >= max_iter - 1:   # training already finished (restart at the stage end): gates + selection only
        tr = _Done()
        log(st, f"[{tag}] training already complete (model_{max(ck)}); no trainer, stage-end gates and selection only")
    elif ck:   # pipeline restarted mid-stage (reboot): resume from the last checkpoint
        last = max(ck)
        tr = Trainer(train_cmd(P, name, max_iter, f"{run_name}_r{len(dirs)}", resume=(ck[last].parent.name, ck[last].name)),
                     env, PIPE / tag / "train.log")
    else:
        tr = Trainer(train_cmd(P, name, max_iter, run_name, warm=warm), env, PIPE / tag / "train.log")
    scr = screen_of(P, tag)
    gates: list[dict] = [g for g in {g["iter"]: g for g in s.get("gates", [])}.values()
                         if gate_valid(g) and gate_screen(g) == scr]
    s["gates"] = gates   # dedupe old records; invalid ones (0 Terrain runs) and other-screen ones are re-gated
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
        dirs = stage_dirs()
        s["run_dirs"] = [str(d) for d in dirs]
        ck = stage_ck(dirs)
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
            imp = improved(g, best_gate) or gate_speed_progress(P, tag, g, best_gate)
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
    ck = stage_ck(stage_dirs())
    last_too = iters is not None or tag in (P["gates"].get("gate_last") or [])   # gates.gate_last (2026-12-01)
    for n in end_gate_points(ck, every, max_iter, step=last_too):   # the stage's last gated checkpoint(s)
        if n not in [g["iter"] for g in gates] and not end_reason.startswith("HARD"):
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
    if take_last:   # S6 fixed-cap phase that only prepares the next one: its last checkpoint carries on (no selection)
        last = max(ck)
        freeze(P, st, tag, ck[last])
        s["status"] = "done"
        s["winner"] = {"iter": last, "take_last": True}
        log(st, f"[{tag}] TOOK LAST iteration {last} (take_last phase); cap {s.get('cap')}")
        return s
    win = select(P, st, tag, gates, lat_ref=lat_ref)
    freeze(P, st, tag, Path(win["ckpt"]))
    s["status"] = "done"
    s["winner"] = {k: win[k] for k in ("iter", "sel_falls", "sel_runs", "sel_cruise_v", "sel_lat_falls", "sel_lat_runs")
                   if k in win}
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
def s5_accepts(P: dict, prev: dict, new: dict) -> tuple[bool, str]:
    """P3 (user 2026-11-30 02:20): a latency step is kept only if, against the last accepted step (the S4 winner for
    the first), on the same 288 selection runs (broad screen): falls at 0 ms are not significantly worse (Wilson),
    obstacle cruise at 0 ms drops by at most latency.steps.max_cruise_drop, and falls at select_ms (40 ms) are not higher.
    `prev` / `new`: falls0, runs0, cruise0, lat_falls, lat_runs."""
    lo_new, _ = wilson(new["falls0"], new["runs0"])
    _, hi_prev = wilson(prev["falls0"], prev["runs0"])
    if lo_new > hi_prev:
        return False, f"falls at 0 ms significantly worse: {new['falls0']}/{new['runs0']} vs {prev['falls0']}/{prev['runs0']}"
    drop = float(P["latency"]["steps"].get("max_cruise_drop", 0.03))
    if new["cruise0"] < prev["cruise0"] * (1.0 - drop):
        return False, f"cruise at 0 ms {new['cruise0']:.2f} vs {prev['cruise0']:.2f} m/s (> {drop:.0%} slower)"
    if new["lat_falls"] > prev["lat_falls"]:
        return False, f"more falls at {P['gates']['latency'].get('select_ms', 40)} ms: {new['lat_falls']} vs {prev['lat_falls']}"
    return True, "ok"


def run_s5(P: dict, st: dict) -> None:
    """P3 (user 2026-11-30 02:20): S5 trains total loop latency in fixed steps (latency.steps.ceilings, e.g. 25 / 30 /
    35 / 40 ms; robots draw U(lim_lo, ceiling), ~30 % kept in the nominal band), `iters` iterations each, each warm-
    started from the last accepted step and judged by `s5_accepts`; the first rejected step ends S5 and the last
    accepted step is S5's winner (the S4 winner if none). Reproducible from the config: no manual stop. Without
    latency.steps, S5 is the single ADR stage (20 -> 40 ms)."""
    L = (P.get("latency") or {}).get("steps")
    s5 = st["stages"].setdefault("S5", {})
    if not L:
        res = run_stage(P, st, "S5")
        g = PIPE / "S5" / "gates" / str(res["selected_iter"]) / "gate.json"
        if g.exists():
            res["winner_gate"] = json.load(open(g))
            save_state(st)
        return
    if s5.get("status") == "done":
        return
    spec = stage_spec(P, "S5")
    ceils, per = [float(c) for c in L["ceilings"]], int(L["iters"])
    if per * len(ceils) > int(spec["iterations"]):
        raise SystemExit(f"S5: {len(ceils)} steps x {per} iterations exceed the stage budget {spec['iterations']}")
    if not s5.get("steps_logged"):
        log(st, f"[S5] latency steps {ceils} ms, {per} iterations each, stop at the first rejected step (P3)")
        s5["steps_logged"] = True
        save_state(st)
    prev_tag, prev = "S4", None
    for c in ceils:
        tag = f"S5_{c:g}"
        spec["warm"] = prev_tag
        s = run_stage(P, st, "S5", iters=per, tag=tag, lat_ceil=c, lat_ref=prev_tag)
        sel = json.load(open(PIPE / tag / "selection" / "selection.json"))
        w, ref = sel["winner"], sel.get("latency_reference") or {}
        if prev is None:   # the S4 winner, measured on the same seeds inside this step's selection
            prev = {"falls0": ref["falls0"], "runs0": ref["runs0"], "cruise0": ref["cruise0"],
                    "lat_falls": ref["falls"], "lat_runs": ref["runs"]}
        new = {"falls0": w["sel_falls"], "runs0": w["sel_runs"], "cruise0": w["sel_cruise_v"],
               "lat_falls": w["sel_lat_falls"], "lat_runs": w["sel_lat_runs"]}
        ok, why = s5_accepts(P, prev, new)
        log(st, f"[{tag}] {'ACCEPTED' if ok else 'REJECTED'}: {why} (0 ms {new['falls0']}/{new['runs0']} cruise "
                f"{new['cruise0']:.2f}; {P['gates']['latency'].get('select_ms', 40)} ms {new['lat_falls']}/{new['lat_runs']} | "
                f"previous {prev['falls0']}/{prev['runs0']}, {prev['cruise0']:.2f}, {prev['lat_falls']}/{prev['lat_runs']})")
        s["accepted"] = ok
        save_state(st)
        if not ok:
            break
        prev_tag, prev = tag, new
    spec["warm"] = "S4"
    acc = prev_tag
    ceil = float(acc.split("_", 1)[1]) if acc != "S4" else float(P["latency"]["dim"]["lim_lo"])
    (PIPE / "S5").mkdir(parents=True, exist_ok=True)
    carried = json.load(open(PIPE / acc / "carried_ranges.json")) if (PIPE / acc / "carried_ranges.json").exists() else {}
    carried["loop_latency_ms"] = [float(P["latency"]["dim"]["lim_lo"]), ceil]   # S6 trains at the accepted range
    json.dump(carried, open(PIPE / "S5" / "carried_ranges.json", "w"), indent=1)
    src = st["stages"][acc]
    s5.update({"status": "done", "selected": src["selected"], "selected_iter": src.get("selected_iter"),
               "cap": st["stages"]["S1"]["cap"], "accepted_tag": acc, "lat_ceil_ms": ceil})
    g = PIPE / acc / "gates" / str(src.get("selected_iter")) / "gate.json"
    if acc != "S4" and g.exists():
        s5["winner_gate"] = json.load(open(g))
    elif "winner_gate" in src:
        s5["winner_gate"] = src["winner_gate"]
    log(st, f"[S5] done: accepted {acc} (latency up to {ceil:g} ms), selected {src['selected']}")
    save_state(st)


def s6_accepts(P: dict, ref: dict, new: dict, prev_top: dict | None = None) -> tuple[bool, str]:
    """S6 step accepted only if no smoothness / clearance audit check is lost vs S5, falls not significantly worse,
    latency at 40 ms not worse, front-rear wheel contacts not up, and (P1, when `prev_top` is given) its flat top
    speed beats the previous accepted step's (`speed_progress`)."""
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
    if "ww_events" in new and "ww_events" in ref and ww_worse(ref["ww_events"], new["ww_events"]):
        return False, f"front-rear wheel self-contacts up: {new['ww_events']} vs {ref['ww_events']} (selfcol probe)"
    if prev_top is not None:
        ok, why = speed_progress(P, prev_top, new.get("top_speed"))
        if not ok:
            return False, why
    return True, "ok"


def speed_progress(P: dict, prev: dict, new: dict | None) -> tuple[bool, str]:
    """P1 (user 2026-11-29 23:20): the step's flat top speed at its cap must beat the previous accepted step's by more
    than gates.s6_speed_progress.min_gain at every probed payload. A missing probe rejects (fail-closed: without it
    the step would be accepted on stability alone, which is what P1 rules out). Keys are payload kg as strings."""
    sp = P["gates"].get("s6_speed_progress") or {}
    gain = float(sp.get("min_gain", 0.0))
    if not new or "error" in new:
        return False, f"no top-speed probe for the step ({(new or {}).get('error', 'missing')})"
    for kg in (str(int(k)) for k in sp.get("payloads", [0, 10])):
        if kg not in new or kg not in prev:
            return False, f"top-speed probe lacks {kg} kg"
        if not new[kg] > prev[kg] + gain:
            return False, f"no speed gain at {kg} kg: {new[kg]:.2f} vs previous step {prev[kg]:.2f} m/s (min gain {gain})"
    return True, "ok"


def top_speed(P: dict, ckpt: Path, cap: float, out: Path) -> dict:
    """Flat top speed of `ckpt` exported with its forward clamp at `cap`, commanded at `cap`, per payload
    (gates.s6_speed_progress.payloads), training law. CPU, 3 workers, run between S6 sub-stages. Cached in `out`.
    Returns {"0": v, "10": v} or {"error": ...}."""
    res = out / "top_speed.json"
    if not res.exists():
        pol = export(ckpt, out / "export", float(cap))
        kgs = [str(k) for k in (P["gates"].get("s6_speed_progress") or {}).get("payloads", [0, 10])]
        _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", f"{float(cap):.2f}", "--payloads", *kgs,
              "--workers", "3", "--actuator-model", "xterra2026", "--out", str(res)], out / "probe.log",
             {**os.environ, "OMP_NUM_THREADS": "1"})
    try:
        rows = json.load(open(res))
        return {str(int(float(r["kg"]))): float(r.get("vx_mean", 0.0)) for r in rows}   # fell = 0 m/s
    except Exception as e:  # noqa: BLE001
        return {"error": f"top-speed probe failed ({e}); see {out / 'probe.log'}"}


def ww_worse(ref_n: int, new_n: int) -> bool:
    """Same-side front-rear wheel self-contacts in the selfcol probe (same robot-steps, same seed): worse only if the
    rise is beyond Poisson noise, new > ref + 2 sqrt(ref + 1) + 2 (user decision 2026-11-29 22:40: S6 raises the
    stroke speed, and this contact grew with speed in the earlier lineage; SELFCOL_DIAGNOSIS.md)."""
    return new_n > ref_n + 2.0 * math.sqrt(ref_n + 1.0) + 2.0


def selfcol(P: dict, st: dict, ckpt: Path, cap: float, out: Path) -> dict:
    """Self-collision probe (train/eval/selfcol_probe.py) of one checkpoint in the S6 environment with commands up to
    `cap`; GPU, run only between S6 sub-stages (no trainer running). Cached in `out`."""
    if not out.exists():
        env = stage_env(P, st, "S6", extra_cap=cap)
        sc = P["gates"].get("selfcol", {})
        _run([PY, str(EVAL / "selfcol_probe.py"), "--task", stage_spec(P, "S6")["task"], "--ckpt", str(ckpt),
              "--num-envs", str(sc.get("num_envs", 1024)), "--steps", str(sc.get("steps", 1000)),
              "--seed", str(sc.get("seed", 7)), "--out", str(out)], out.with_suffix(".log"), env)
    try:
        r = json.load(open(out))
        return next(iter(r.values()))["summary"]
    except Exception as e:  # noqa: BLE001  fail-open: a probe failure must not stop S6; the step is judged without it
        return {"error": f"selfcol probe failed ({e}); see {out.with_suffix('.log')}"}


def s6_cap_steps(P: dict, cap0: float) -> list[float]:
    """S6 forward-cap steps: from the cap S1 reached, +step each, up to max (user decision 2026-11-29: 0.25 m/s steps
    instead of jumping 4.44 -> 5.75 -> 6.0). Every step is gated against S5; the first rejected step ends S6."""
    c = P["command"]["s6_steps"]
    step, top = float(c["step"]), float(c["max"])
    out, k = [], 1
    while round(cap0 + k * step, 2) <= top + 1e-9:
        out.append(round(cap0 + k * step, 2))
        k += 1
    return out


def s6_reference(P: dict, st: dict) -> dict | None:
    """The gate every S6 step is judged against: the S5 winner's, with its latency screens (lat40 / lat20_20). When S5
    kept no latency step (P3; winner = the S4 checkpoint, whose S4 gate has no latency screens), that checkpoint is gated
    once more as an S5 gate (S5/gates/<iter>/, current screen, latency screens included). Found 2026-11-30 04:20: S5
    had no winner_gate, so every S6 step would have been REJECTED as 'no gate to compare' and S6 would gain nothing."""
    s5 = st["stages"].get("S5", {})
    g = s5.get("winner_gate")
    if (g is None or "lat40_falls" not in g) and s5.get("selected"):
        g = gate(P, "S5", Path(s5["selected"]), int(s5["selected_iter"]), P["gates"]["screen_seeds"])
        s5["winner_gate"] = g
        log(st, f"[S6] reference gate of the S5 winner ({s5.get('accepted_tag', 'S5')}, iteration {s5['selected_iter']}): "
                f"falls {g['falls']}/{g['runs']}, 40 ms {g.get('lat40_falls')}/{g.get('lat40_runs')}, "
                f"20+20 ms {g.get('lat20_20_falls')}/{g.get('lat20_20_runs')}, cruise {g['cruise_v']:.2f}")
        save_state(st)
    return g


def s6_fixed_phases(P: dict) -> list[dict]:
    """S6 fixed-cap mode (`s6_mode: fixed`, speed push 2026-11-30, docs/handover/e2e_live/SPEED_RESEARCH.md): S6 trains at
    one fixed forward cap in consecutive phases, each warm-started from the previous one's frozen checkpoint, with its
    own config overlay (XT_E2E_PHASE -> e2e_env_cfg merges `s6_fixed.phases[tag].overlay`) and its own KL anchor."""
    F = P["s6_fixed"]
    ph = list(F["phases"])
    for p in ph:
        assert base_stage(p["tag"]) == "S6" and "_" in p["tag"], f"S6 fixed phase tag must look like S6_<x>: {p['tag']}"
    assert len({p["tag"] for p in ph}) == len(ph), "duplicate S6 phase tags"
    return ph


def s6_phase_env(P: dict, st: dict, phase: dict) -> dict:
    e = {"XT_E2E_PHASE": phase["tag"]}
    if phase.get("anchor_beta") is not None:
        ref = selected_ckpt(st, phase.get("anchor", "S5"))
        assert ref is not None and ref.exists(), f"{phase['tag']}: anchor stage {phase.get('anchor', 'S5')} has no checkpoint"
        e.update({"XT_ANCHOR_BETA": f"{float(phase['anchor_beta']):g}", "XT_ANCHOR_CKPT": str(ref)})
    return e


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ANCHOR_LINE = re.compile(r"AnchoredPPO: beta=([0-9.eE+-]+) reference=(\S+)")
WARM_LINE = re.compile(r"warm start from (\S+)")


def adopt(P: dict, st: dict, tag: str, run_dir: Path, train_log: Path) -> dict:
    """Adopt an offline run as an S6 fixed-mode phase instead of re-training it (user 2026-11-30 16:15: G's first 600
    iterations then I, directly after S5). Allowed only when the run is provably the phase the orchestrator would
    have launched:
      * params/env.yaml and params/agent.yaml identical to the configs rebuilt with the phase's own stage environment
        (train/adopt_check.py; only num_envs / run_name / max_iterations, set by the launcher, are ignored);
      * warm start (train log) byte-identical (sha256) to the checkpoint the phase warm-starts from: the S5 winner for
        the first phase, the previous adopted phase's last checkpoint after that;
      * KL anchor (train log) with the phase's beta and a reference byte-identical to the anchor stage's checkpoint;
      * a checkpoint at iteration iters-1 (the phase's last); later iterations are ignored (gates, selection, curves).
    The stage then runs through run_stage like a trained one (gates every 500 + last, take_last / selection, freeze,
    s6_accepts, final), with no training."""
    if P.get("s6_mode") != "fixed":
        raise SystemExit("adopt: only S6 fixed-mode phases can be adopted (s6_mode: fixed)")
    phases = s6_fixed_phases(P)
    tags = [p["tag"] for p in phases]
    if tag not in tags:
        raise SystemExit(f"adopt: {tag} is not an s6_fixed phase {tags}")
    i, ph = tags.index(tag), phases[tags.index(tag)]
    if st["stages"].get(tag, {}).get("status") == "done":
        raise SystemExit(f"adopt: {tag} is already done")
    for t in tags[:i]:
        if not (st["stages"].get(t, {}).get("adopted") or st["stages"].get(t, {}).get("status") == "done"):
            raise SystemExit(f"adopt: earlier phase {t} is neither done nor adopted")
    run_dir, train_log = run_dir.resolve(), train_log.resolve()
    upto = int(ph["iters"]) - 1
    ck = checkpoints([run_dir])
    if upto not in ck:
        raise SystemExit(f"adopt: {run_dir} has no model_{upto}.pt (phase {tag}: {ph['iters']} iterations)")
    cap = float(P["s6_fixed"]["cap"])
    spec = stage_spec(P, "S6")
    old_warm = spec.get("warm")
    if i == 0:
        spec["warm"], warm_ck = "S5", selected_ckpt(st, "S5")
    else:
        prev = st["stages"][tags[i - 1]]
        spec["warm"] = tags[i - 1]
        warm_ck = Path(prev["selected"]) if prev.get("status") == "done" else \
            checkpoints([Path(prev["adopted"]["run_dir"])])[int(prev["adopted"]["upto"])]
    try:
        env = stage_env(P, st, "S6", cap, check=False, env_extra=s6_phase_env(P, st, ph))
        carried = Path(env["XT_E2E_CARRIED"])
        tmp = None
        if not carried.exists():   # previous phase not frozen yet: the ranges freeze() will carry (same formula)
            prev_c = json.load(open(PIPE / "S5" / "carried_ranges.json"))   # the first phase warm-starts from S5
            for t in tags[:i]:
                pa = st["stages"][t]["adopted"]
                xt = curriculum_of(checkpoints([Path(pa["run_dir"])])[int(pa["upto"])])
                prev_c = {**prev_c, **adr_ranges(xt.get("_xt_speed_adr"))}
            tmp = PIPE / tag / "adopt_carried_ranges.json"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            json.dump(prev_c, open(tmp, "w"), indent=1)
            env["XT_E2E_CARRIED"] = str(tmp)
        env["OMP_NUM_THREADS"] = "1"
        r = subprocess.run([PY, str(REPO / "train" / "adopt_check.py"), spec["task"], str(run_dir), str(P["seed"]),
                            P["experiment"]], cwd=REPO, env=env, capture_output=True, text=True)
    finally:
        spec["warm"] = old_warm
    if r.returncode != 0:
        raise SystemExit(f"adopt: config check crashed:\n{r.stderr[-3000:]}")
    diff = json.loads(r.stdout.strip().splitlines()[-1])
    if diff["env_diff"] or diff["agent_diff"]:
        raise SystemExit("adopt: configs differ from the phase:\n" + "\n".join(diff["env_diff"] + diff["agent_diff"])[:5000])
    text = train_log.read_text(errors="replace")
    a = ANCHOR_LINE.findall(text)
    w = WARM_LINE.findall(text)
    if not w or sha256(Path(w[0])) != sha256(warm_ck):
        raise SystemExit(f"adopt: warm start {w[:1]} is not byte-identical to the phase's warm start {warm_ck}")
    ref = selected_ckpt(st, ph.get("anchor", "S5"))
    if ph.get("anchor_beta") is not None:
        if not a or abs(float(a[0][0]) - float(ph["anchor_beta"])) > 1e-9 or sha256(Path(a[0][1])) != sha256(ref):
            raise SystemExit(f"adopt: anchor {a[:1]} != beta {ph['anchor_beta']} to {ref}")
    elif a:
        raise SystemExit(f"adopt: the run has an anchor {a[0]} but phase {tag} has none")
    checks = (f"env.yaml + agent.yaml identical; warm start sha256 = {warm_ck.name}"
              + (f"; anchor beta {ph['anchor_beta']} sha256 = {ref}" if ph.get("anchor_beta") is not None else ""))
    s = st["stages"].setdefault(tag, {})
    s.update({"adopted": {"run_dir": str(run_dir), "train_log": str(train_log), "upto": upto, "checks": checks,
                          "last_ckpt_in_run": max(ck)}})
    log(st, f"[decision] user 2026-11-30 16:15: adopt offline run {run_dir.name} as {tag} (iterations 0-{upto}); "
            f"{checks}")
    save_state(st)
    return s


def run_s6_fixed(P: dict, st: dict) -> None:
    spec = stage_spec(P, "S6")
    cap = float(P["s6_fixed"]["cap"])
    phases = s6_fixed_phases(P)
    total = sum(int(p["iters"]) for p in phases)
    if total > int(spec["iterations"]):
        raise SystemExit(f"S6 fixed: phases total {total} iterations exceed the stage budget {spec['iterations']}")
    log(st, f"[S6] fixed cap {cap}, phases {[(p['tag'], p['iters']) for p in phases]}")
    ref = s6_reference(P, st)
    s5 = Path(st["stages"]["S5"]["selected"])
    if ref is not None:   # like for like (route A): the S5 winner probed at the same cap as the S6 result
        rs = selfcol(P, st, s5, cap, PIPE / "S6" / f"selfcol_S5_winner_{cap}.json")
        if "error" not in rs:
            ref = {**ref, "ww_events": int(rs.get("wheel_wheel_same_side", 0))}
        log(st, f"[S6] selfcol reference (S5 winner at {cap}): {rs}")
    prev_top = top_speed(P, s5, float(st["stages"]["S1"]["cap"]), PIPE / "S6" / "topspeed_S5_winner") if ref else None
    if prev_top is not None and "error" in prev_top:
        prev_top = None
    prev, s = "S5", None
    for ph in phases:
        tag = ph["tag"]
        spec["warm"] = prev
        s = run_stage(P, st, "S6", cap_override=cap, iters=int(ph["iters"]), tag=tag,
                      env_extra=s6_phase_env(P, st, ph), take_last=bool(ph.get("take_last")))
        st["stages"][tag] = s
        prev = tag
        save_state(st)
    tag = prev
    gj = PIPE / tag / "gates" / str(s["selected_iter"]) / "gate.json"
    new = json.load(open(gj)) if gj.exists() else None
    if new is not None and ref is not None:
        ns = selfcol(P, st, Path(s["selected"]), cap, PIPE / tag / "selfcol.json")
        if "error" not in ns:
            new = {**new, "ww_events": int(ns.get("wheel_wheel_same_side", 0))}
        log(st, f"[{tag}] selfcol: {ns}")
        new["top_speed"] = top_speed(P, Path(s["selected"]), cap, PIPE / tag / "topspeed")
        log(st, f"[{tag}] top speed at cap {cap}: {new['top_speed']} vs S5 winner {prev_top}")
    ok, why = s6_accepts(P, ref or {}, new or {}, prev_top) if new and ref else (False, "no gate to compare")
    log(st, f"[{tag}] {'ACCEPTED' if ok else 'REJECTED'}: {why}")
    s["accepted"] = ok
    if ok:
        st["stages"].setdefault("S6", {}).update({"selected": s["selected"], "cap": cap, "accepted_tag": tag})
    save_state(st)


def run_s6(P: dict, st: dict) -> None:
    if P.get("s6_mode", "steps") == "fixed":
        return run_s6_fixed(P, st)
    spec = stage_spec(P, "S6")
    caps = s6_cap_steps(P, float(st["stages"]["S1"]["cap"]))
    per = int(P["command"]["s6_steps"]["iters"])
    if per * len(caps) > int(spec["iterations"]):
        raise SystemExit(f"S6: {len(caps)} steps x {per} iterations exceed the stage budget {spec['iterations']}")
    log(st, f"[S6] cap steps {caps}, {per} iterations each, stop at the first rejected step")
    ref = s6_reference(P, st)
    if ref is not None:
        rs = selfcol(P, st, Path(st["stages"]["S5"]["selected"]), float(st["stages"]["S1"]["cap"]),
                     PIPE / "S6" / "selfcol_S5_winner.json")
        if "error" not in rs:
            ref = {**ref, "ww_events": int(rs.get("wheel_wheel_same_side", 0))}
        log(st, f"[S6] selfcol reference (S5 winner): {rs}")
    prev = "S5"
    prev_top = None
    if ref is not None:   # P1: the first step must beat the S5 winner at S1's cap
        prev_top = top_speed(P, Path(st["stages"]["S5"]["selected"]), float(st["stages"]["S1"]["cap"]),
                             PIPE / "S6" / "topspeed_S5_winner")
        log(st, f"[S6] top-speed reference (S5 winner at cap {float(st['stages']['S1']['cap']):.2f}): {prev_top}")
        if "error" in prev_top:
            prev_top = None   # no reference: P1 cannot be judged; S6 falls back to the stability checks only
    for i, cap in enumerate(caps):
        tag = f"S6_{cap}"
        st["stages"].setdefault("S6", {})
        spec["warm"] = prev
        s = run_stage(P, st, "S6", cap_override=float(cap), iters=per, tag=tag)
        new = json.load(open(PIPE / tag / "gates" / str(s["selected_iter"]) / "gate.json")) \
            if (PIPE / tag / "gates" / str(s["selected_iter"]) / "gate.json").exists() else None
        if new is not None and ref is not None:
            ns = selfcol(P, st, Path(s["selected"]), float(cap), PIPE / tag / "selfcol.json")
            if "error" not in ns:
                new = {**new, "ww_events": int(ns.get("wheel_wheel_same_side", 0))}
            log(st, f"[{tag}] selfcol: {ns}")
            new["top_speed"] = top_speed(P, Path(s["selected"]), float(cap), PIPE / tag / "topspeed")
            log(st, f"[{tag}] top speed at cap {cap}: {new['top_speed']} vs previous {prev_top}")
        ok, why = s6_accepts(P, ref or {}, new or {}, prev_top) if new and ref else (False, "no gate to compare")
        log(st, f"[{tag}] {'ACCEPTED' if ok else 'REJECTED'}: {why}")
        s["accepted"] = ok
        save_state(st)
        if not ok:
            break
        st["stages"]["S6"].update({"selected": s["selected"], "cap": float(cap), "accepted_tag": tag})
        if prev_top is not None:
            prev_top = new["top_speed"]
        prev = tag
        st["stages"][tag] = s
    save_state(st)


def final_variants(P: dict, caps: dict[str, float | None]) -> dict[str, tuple[str, float | None]]:
    """Every (candidate, forward clamp) pair `final` evaluates. Each candidate is exported at its own trained cap and
    at every lower clamp in `final.vx_clamps` and every lower cap of another candidate (S1 diagnosis 2026-11-29: the
    falls rise with the cruise speed, not with policy quality, so the shipped clamp is chosen on fresh seeds).
    Keys: '<stage>@<clamp>'."""
    extra = [float(c) for c in (P.get("final") or {}).get("vx_clamps", [])]
    out = {}
    for k, cap in caps.items():
        if cap is None:
            out[f"{k}@cap"] = (k, None)
            continue
        others = [float(c) for j, c in caps.items() if j != k and c is not None]
        for c in sorted({round(float(cap), 2), *(round(x, 2) for x in extra + others if x < float(cap) - 1e-6)}):
            out[f"{k}@{c:.2f}"] = (k, c)
    return out


def final_pick(res: dict, variants: dict, bar_key: str = "best_s2_nogov") -> tuple[str, str]:
    """Fastest variant (cruise55 mean speed) whose fresh-seed fall rate is <= the bar's on the same seeds; ties go to
    fewer falls. If none meets the bar, the variant with the fewest falls (then fastest) is shipped and flagged."""
    rate = lambda r: r["falls"] / max(1, r["runs"])  # noqa: E731
    bar = rate(res[bar_key])
    ok = [k for k in variants if k in res and res[k]["runs"] > 0 and rate(res[k]) <= bar + 1e-12]
    if ok:
        return max(ok, key=lambda k: (round(res[k]["cruise_v"], 3), -rate(res[k]))), "meets the bar"
    pool = [k for k in variants if k in res and res[k]["runs"] > 0]
    return min(pool, key=lambda k: (rate(res[k]), -res[k]["cruise_v"])), "BAR NOT MET: fewest falls shipped"


def final(P: dict, st: dict) -> None:
    """Fresh-seed decision (300-395 and 400-495) over the S5 winner and the accepted S6 step, each at its trained cap
    and at lower forward clamps (`final_variants`), with best_s2 (raw and governed) as the bar: the fastest variant
    that falls no more often than best_s2 raw ships (`final_pick`). Exports to ./final.pt, ./deploy.yaml and
    submission/."""
    F = P.get("final") or {}
    if F.get("candidates"):   # chain from 2026-12-01: config-listed stages; a rejected stage falls back to its ref
        cands = {}
        for name in F["candidates"]:
            s_ = st["stages"][name]
            if s_.get("accepted") is False and F.get("fallback", {}).get(name):
                name = F["fallback"][name]; s_ = st["stages"][name]
            cands[name] = Path(s_["selected"])
    else:   # the S5 / S6 chain of 2026-11-30
        cands = {"S5": Path(st["stages"]["S5"]["selected"])}
        if st["stages"].get("S6", {}).get("accepted_tag"):
            cands["S6"] = Path(st["stages"]["S6"]["selected"])
    caps = {k: (lambda c: None if c is None else float(c))(st["stages"][k].get("cap")) for k in cands}
    variants = final_variants(P, caps)
    out = PIPE / "final"
    pols = {v: export(cands[k], out / f"exp_{v.replace('@', '_')}", c) for v, (k, c) in variants.items()}
    log(st, f"[final] variants {list(variants)} on fresh seeds {P['gates']['fresh_seed0']}")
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
    var, why = final_pick(res, variants)
    pick, clamp = variants[var]
    json.dump({"results": res, "variants": variants, "pick_variant": var, "pick": pick, "clamp": clamp, "why": why},
              open(out / "decision.json", "w"), indent=1)
    log(st, f"[final] {var}: {why}")
    src = out / f"exp_{var.replace('@', '_')}"
    sub = EXPORT_ROOT / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(src / f, EXPORT_ROOT / f)
        shutil.copy2(src / f, sub / f)
    shutil.copy2(cands[pick], sub / "final_weights.pt")
    tag = pick if F.get("candidates") else ("S5" if pick == "S5" else st["stages"]["S6"]["accepted_tag"])
    for d in st["stages"][tag].get("run_dirs", [])[:1]:
        if (Path(d) / "params" / "agent.yaml").exists():
            shutil.copy2(Path(d) / "params" / "agent.yaml", sub / "agent.yaml")
    st["final"] = {"pick": pick, "tag": tag, "variant": var, "clamp": clamp, "why": why, "results": res,
                   "ckpt": str(cands[pick])}
    save_state(st)
    evaluate_final(P, st, EXPORT_ROOT / "final.pt", res)
    log(st, f"[final] picked {var}: {res[var]} vs best_s2 raw {res['best_s2_nogov']} / governed {res['best_s2_gov']}; "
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
    cap = st["final"].get("clamp")
    if cap is None:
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
         f"(`{Path(st['final']['ckpt']).name}`), forward clamp {st['final'].get('clamp')} m/s "
         f"({st['final'].get('why', '')}), official leg curve with flipped braking unless stated.", ""]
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
            f"- Forward command clamp: {st['final'].get('clamp')} m/s, picked on fresh Terrain.py seeds: the fastest "
            f"clamp whose fall rate is no worse than best_s2 raw ({st['final'].get('why', '')}; "
            "`logs/pipeline/final/decision.json`).",
            "- Architecture: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU), `runners/policy.py`; 50 Hz; 6 x 60 history, "
            "term-major, oldest first (symcritic ablation: symmetric critic receives identical 360-d actor obs).",
            "- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + actor"
            + (" + zero-command wheel lock (newest command all < cmd_eps and every wheel slower than w_eps -> wheel "
               "targets 0; `export.wheel_lock`, user decision 2026-12-01)" if (P.get("export") or {}).get("wheel_lock", {}).get("enabled") else "")
            + ". Stateless, no governor.",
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
        if s["name"] == "S6" and P.get("s6_mode") == "fixed":   # what `run` actually launches for S6
            cap, prev = float(P["s6_fixed"]["cap"]), "S5"
            for ph in s6_fixed_phases(P):
                e = {**env, "XT_E2E_CAP": f"{cap:g}", "XT_E2E_PHASE": ph["tag"]}
                if ph.get("anchor_beta") is not None:
                    e.update({"XT_ANCHOR_BETA": f"{float(ph['anchor_beta']):g}",
                              "XT_ANCHOR_CKPT": f"<{ph.get('anchor', 'S5')} selected>"})
                e["XT_E2E_CARRIED"] = str(PIPE / prev / "carried_ranges.json")
                print(f"   -- phase {ph['tag']}: {ph['iters']} iterations, warm <{prev} selected>"
                      f"{', take last' if ph.get('take_last') else ', gates + selection'}, overlay {ph.get('overlay', {})}")
                print("      env:", json.dumps({k: v for k, v in e.items() if k.startswith("XT_")}))
                print("      cmd:", " ".join(train_cmd(P, "S6", int(ph["iters"]), f"e2e_{ph['tag']}",
                                                       warm=Path(f"<{prev} selected>"))))
                prev = ph["tag"]
    print(f"\ntotal iteration budget {tot} (configs: {P['total_iterations']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "run", "status", "gate", "final", "adopt", "export-flags"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    P = load_cfg()
    if a.cmd == "plan":
        cmd_plan(P)
        return 0
    if a.cmd == "export-flags":   # for shell screens: `export-flags` = export lock flags, `export-flags slope` = --only
        print(" ".join(slope_only(P) if a.args[:1] == ["slope"] else export_flags(P)))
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
    if a.cmd == "adopt":   # adopt <S6 phase tag> <run_dir> <train log>
        print(json.dumps(adopt(P, st, a.args[0], Path(a.args[1]), Path(a.args[2])), indent=1))
        return 0
    if st.get("final"):   # the boot-time service re-enters `run`: nothing left to do once final.pt is exported
        print(f"[run] pipeline already finished ({st['final'].get('pick')}); nothing to do", flush=True)
        return 0
    for s in P["stages"]:
        if s.get("hold"):   # a stage whose values are not chosen yet (its screen runs first): stop cleanly before it
            log(st, f"[run] stopping before {s['name']}: hold is set in configs/pipeline.yaml (values not chosen yet)")
            save_state(st)
            return 0
        if s["name"] == "S6":
            run_s6(P, st)
        elif s["name"] == "S5":
            run_s5(P, st)
        else:
            res = run_stage(P, st, s["name"])
            if s.get("accept_vs") and "accepted" not in res:
                apply_accept(P, st, s["name"], s["accept_vs"])
            if s["name"] == "S4" and not res.get("guard_checked"):
                apply_s4_guard(P, st)
                res["guard_checked"] = True
                save_state(st)
    if not (P.get("final") or {}).get("enabled", True):   # user 2026-11-30: no final until the speed stages exist
        log(st, f"[run] all stages done ({P['stages'][-1]['name']} last); final not run: final.enabled is false")
        save_state(st)
        return 0
    final(P, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
