#!/usr/bin/env python3
"""End-to-end training pipeline: iteration 0 -> final.pt, one command, reboot-safe (resumes from logs/pipeline/state.json).

    python train/run_pipeline.py plan                 # print every stage's resolved command and environment, no run
    python train/run_pipeline.py run                  # run / resume the whole pipeline (launch via train/launch.sh)
    python train/run_pipeline.py status               # where the pipeline is
    python train/run_pipeline.py gate S2 <ckpt.pt>    # one gate by hand
    python train/run_pipeline.py final                # final fresh-seed decision + export to ./final.pt

Curriculum v2 (branch lstm_scratch, docs/handover/e2e_live/CURRICULUM_V2_PLAN.md; how to run: docs/RUN_GUIDE.md).
Settings: configs/pipeline.yaml. Stages S0..S5, S7 = tasks xTerra-Mjlab-Velocity-Dhav1w-E2E-<stage> (e2e_env_cfg.py),
a stateful LSTM policy (rl_cfg.dhav1w_e2e_lstm_runner_cfg). S7 is the std convergence (organisers: mean action std
< 0.3), always the LAST training step. Per stage:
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
LATENCY_STAGES = ("S5", "S7")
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


def _mean(x: list[float]) -> float:
    return sum(x) / len(x) if x else float("nan")


def reward_trend(rew: list[float], win: int) -> float | None:
    """Relative change of the mean training reward: last `win` iterations vs the `win` before them (None if short)."""
    if len(rew) < 2 * win:
        return None
    a, b = _mean(rew[-2 * win:-win]), _mean(rew[-win:])
    return (b - a) / max(abs(a), 1e-6)


def plateau(gates: list[dict], rew: list[float], cfg: dict, speed: bool) -> tuple[bool, str]:
    """User 2026-12-01: a stage that has stopped improving is promoted. Plateau = none of the last `window` valid gates
    improved on the best earlier gate (falls first, then cruise; improved()), the training reward moved less than
    `reward_tol` (relative) between the last two `reward_win`-iteration windows, and (speed stages) the flat top speed
    of those gates is not above the earlier best by more than `speed_tol` m/s."""
    w = int(cfg.get("window", 3))
    gs = sorted((g for g in gates if gate_valid(g)), key=lambda g: g["iter"])
    if len(gs) < w + 1:
        return False, f"{len(gs)} valid gates (< {w + 1})"
    old, new = gs[:-w], gs[-w:]
    best = min(old, key=gate_score)
    for g in new:
        if improved(g, best):
            return False, f"gate {g['iter']} improved on {best['iter']}"
        best = g if gate_score(g) < gate_score(best) else best
    if speed:
        t_old = max(float(g.get("top_speed") or 0.0) for g in old)
        t_new = max(float(g.get("top_speed") or 0.0) for g in new)
        if t_new > t_old + float(cfg.get("speed_tol", 0.1)):
            return False, f"top speed rising {t_old:.2f} -> {t_new:.2f}"
    tr = reward_trend(rew, int(cfg.get("reward_win", 500)))
    if tr is None:
        return False, "reward history too short"
    if abs(tr) > float(cfg.get("reward_tol", 0.03)):
        return False, f"reward still moving ({tr:+.1%})"
    return True, (f"no gate improved in {[g['iter'] for g in new]} (best {min(gs, key=gate_score)['iter']}), "
                  f"reward {tr:+.1%}")


def strong_progress(gates: list[dict], rew: list[float], cfg: dict, speed: bool) -> tuple[bool, str]:
    """User 2026-12-01: a stage at its cap gets more iterations only if it is still improving strongly: the last two
    valid gates each improved on everything before them (improved()), or (speed stages) the flat top speed rose by
    >= `speed_gain` m/s over the last two gates; AND the training reward rose by >= `reward_gain` (relative) between
    the last two `reward_win` windows."""
    gs = sorted((g for g in gates if gate_valid(g)), key=lambda g: g["iter"])
    if len(gs) < 3:
        return False, f"{len(gs)} valid gates (< 3)"
    a, b, c = gs[-3], gs[-2], gs[-1]
    best_a = min(gs[:-2], key=gate_score)
    gates_up = improved(b, best_a) and improved(c, min(gs[:-1], key=gate_score))
    speed_up = speed and float(c.get("top_speed") or 0.0) >= float(a.get("top_speed") or 0.0) + \
        float(cfg.get("speed_gain", 0.2))
    tr = reward_trend(rew, int(cfg.get("reward_win", 250)))
    rew_up = tr is not None and tr >= float(cfg.get("reward_gain", 0.03))
    why = f"gates {b['iter']},{c['iter']} improved {gates_up}, top speed up {speed_up}, reward {tr if tr is None else f'{tr:+.1%}'}"
    return (gates_up or speed_up) and rew_up, why


STAGE_LOG = REPO / "configs" / "stage_log.yaml"


def stage_log(tag: str, **kw) -> None:
    """User 2026-12-01: where each stage ended (and every plateau / cap-extension decision) is written to
    configs/stage_log.yaml (written by the run; not an input). Redirected with the pipeline dir in smoke / tests."""
    path = STAGE_LOG if PIPE == REPO / "logs" / "pipeline" else PIPE / "stage_log.yaml"
    try:
        d = yaml.safe_load(open(path)) if path.exists() else None
    except Exception:  # noqa: BLE001
        d = None
    d = d or {"note": "written by train/run_pipeline.py: stage end iterations and plateau / cap-extension decisions",
              "stages": {}}
    e = d["stages"].setdefault(tag, {})
    ev = kw.pop("event", None)
    e.update({k: v for k, v in kw.items() if v is not None})
    if ev:
        e.setdefault("events", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **ev})
    tmp = path.with_suffix(".tmp")
    yaml.safe_dump(d, open(tmp, "w"), sort_keys=False)
    os.replace(tmp, path)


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


def top_band_ok(xt: dict, P: dict) -> bool:
    """S1 exit: the pooled top-band forward tracking error (commands >= 0.75 x the forward cap, command_levels state)
    is within command.band.promote_err."""
    e = (xt.get("_xt_speed_deploy_curr") or {}).get("band_x_rel_err")
    try:
        return e is not None and math.isfinite(float(e)) and float(e) <= float(P["command"]["band"]["promote_err"])
    except (TypeError, ValueError):
        return False


def speed_stage(P: dict, stage: str) -> bool:
    """True from command.speed_from (S1) on: the forward range reaches speed_cap and the speed target applies."""
    names = [s_["name"] for s_ in P["stages"]]
    b = base_stage(stage)
    return b in names and names.index(b) >= names.index(P["command"].get("speed_from", "S1"))


def top_speeds(rows: list[dict], top_cmd: float) -> dict[float, float]:
    """Flat speed at the highest probed command <= top_cmd, per payload, from speed_probe rows."""
    out: dict[float, float] = {}
    for kg in sorted({float(r.get("kg", 0.0)) for r in rows}):
        rr = [r for r in rows if float(r.get("kg", -1)) == kg and float(r["v_cmd"]) <= top_cmd + 1e-6]
        if rr:
            out[kg] = float(max(rr, key=lambda r: float(r["v_cmd"])).get("vx_mean", 0.0))   # a fall ("error") = 0
    return out


def meets_target(P: dict, speeds: dict[float, float]) -> bool:
    """User 2026-11-30: at least gates.target_speed (5.5 m/s) delivered at every payload in gates.target_payloads."""
    t = float(P["gates"].get("target_speed", 0.0))
    kgs = [float(k) for k in P["gates"].get("target_payloads", [0])]
    return all(speeds.get(k) is not None and speeds[k] >= t for k in kgs)


def ckpt_mean_std(ckpt: Path) -> float | None:
    """Mean action std of a checkpoint's actor (organisers: must end < 0.3)."""
    import torch

    try:
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["actor_state_dict"]
        return float(sd["distribution.std_param"].float().mean())
    except Exception:  # noqa: BLE001
        return None


def pick_candidate(P: dict, stage: str, res: list[dict], lat: bool = False) -> dict:
    """Selection order (plan 8; organisers' gate first): no self-contact (filtered before), falls not significantly
    worse than the best candidate's (Wilson, 288 runs; + the latency runs in a latency stage), then from S1 on the
    speed target (>= gates.target_speed at every target payload), fewer slope falls, higher flat top speed; then fewer
    falls, faster cruise. S0: fewest falls, then cruise."""
    f = (lambda r: r["sel_falls"] + r.get("sel_lat_falls", 0)) if lat else (lambda r: r["sel_falls"])
    n = (lambda r: r["sel_runs"] + r.get("sel_lat_runs", 0)) if lat else (lambda r: r["sel_runs"])
    if not speed_stage(P, stage):
        return min(res, key=lambda r: (f(r), -r["sel_cruise_v"]))
    best = min(res, key=f)
    hi = wilson(f(best), n(best))[1]
    safe = [r for r in res if wilson(f(r), n(r))[0] <= hi] or res
    return min(safe, key=lambda r: (not r.get("meets_target", False), r.get("slope_falls", 0),
                                    -round(float(r.get("top_speed") or 0.0), 1), f(r), -r["sel_cruise_v"]))


def _med(x: list[float]) -> float:
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def hard_failure(vl: list[float], std: list[float], rew: list[float], P: dict,
                 falls: list[float] | None = None, ep_len: list[float] | None = None) -> str | None:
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
    # 2026-12-01: a reward decline alone is not a collapse (S0 it 1000: terrain levels 0 -> 5.4 and std growth halved the
    # reward while episodes stayed ~800 steps and falls went down); it also needs episodes to shorten or falls to rise.
    el = ep_len or []
    ep_drop = len(el) >= 300 and _mean(el[-50:]) < 0.8 * max(_mean(el[i:i + 50]) for i in range(0, len(el) - 50, 25))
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
    if len(rew) >= 1000 and reward_collapsed and (falls_up or ep_drop):
        return (f"mean reward {rew_now:.3g} < {1 - h['reward_drop']:.0%} of the stage peak {peak:.3g} and "
                f"{'falls doubled' if falls_up else 'episode length fell'}")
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
    """Stage name of a run tag: S5 runs its latency steps as tags like 'S5_25'."""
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
    # v2: no forward-cap freeze (the -1.5 .. speed_cap range is kept from S1 on, configs command.speed_cap)
    if k >= 4:   # ADR ranges reached by the earlier stages, frozen
        env["XT_E2E_CARRIED"] = str(PIPE / spec["warm"] / "carried_ranges.json")
    if lat_ceil is not None:   # one S5 latency step (e2e_env_cfg reads it only in S5)
        env["XT_E2E_LAT_CEIL"] = f"{float(lat_ceil):g}"
    if base_stage(name) == "S7":   # std convergence v2 (STD_CONVERGENCE.md), the LAST training step
        cv = P["convergence"]
        env.update({"XT_STD_ANNEAL": f"{float(cv['std_target']):g},{int(cv['anneal_iters'])}",
                    "XT_ENTROPY_COEF": f"{float(cv['entropy_coef']):g}", "XT_ANCHOR_SCALE": str(cv["anchor_scale"]),
                    "XT_STD_TIMING": str(cv["std_timing"]), "XT_ACT_PERTURB": f"{float(cv['act_perturb']):g}"})
        if spec.get("anchor"):
            env["XT_ANCHOR_BETA"] = f"{float(cv['anchor_beta']):g}"
    force_at = ((P["reward"].get("drift") or {}).get("force_at"))
    if force_at and base_stage(name) == force_at and warm is not None and warm.exists():
        if int(curriculum_of(warm).get("_xt_speed_drift_unlock", -1)) < 0:
            env["XT_FORCE_DRIFT_UNLOCK"] = "1"   # plan 4.8; run_stage logs it as a [decision]
    if env_extra:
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


def export(ckpt: Path, out: Path, vx_max: float | None = None) -> Path:
    cmd = [PY, "scripts/export_deploy.py", str(ckpt), "--out", str(out), "--lat-acc", "2.943"]
    if vx_max is not None:
        cmd += ["--vx-max", str(vx_max)]
    _run(cmd, out.parent / f"{out.name}.export.log", {**os.environ, "OMP_NUM_THREADS": "1"})
    if not (out / "final.pt").exists():
        raise RuntimeError(f"export of {ckpt} produced no final.pt (see {out.parent / (out.name + '.export.log')})")
    return out / "final.pt"


def same_side_gap(audit: dict) -> float:
    """Minimum same-side front-rear clearance (FL-RL / FR-RR collision geoms, mj_geomDistance; capped at 5 cm) over
    the audit's scenarios (SLOPE_PLAN.md 10.3: >= 4 cm required in S4V)."""
    vals = [float(r["min_same_side_clear_m"]) for r in audit.get("results", {}).values()
            if r.get("min_same_side_clear_m") is not None]
    return min(vals) if vals else float("nan")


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
    if not reuse:   # audit and probes do not depend on the Terrain.py screen
        gate_probes(P, stage, ckpt, pol, G)
    g = summarize_terrain(terrain([pol], G / "terrain.json", seeds, P["gates"]["select_seed0"], P, stage=stage))
    if g["runs"] == 0:
        raise RuntimeError(f"gate {stage}/{n}: Terrain.py screen produced 0 runs (see {G / 'terrain.log'})")
    g.update({"stage": stage, "iter": n, "ckpt": str(ckpt), "seeds": seeds, "screen": screen})
    g.update(probe_summary(P, G))
    g["mean_std"] = ckpt_mean_std(ckpt)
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


def gate_probes(P: dict, stage: str, ckpt: Path, pol: Path, G: Path) -> None:
    """Plan section 8, every gate: deploy audit (official law), flat speed probe up to the top command (0 / 10 kg),
    slope screen (15 / 25 deg x vx, standstill, vy, yaw), sustained thigh torque at 5.5 m/s, and (GPU, small fleet)
    the COM-height probe in the stage's own environment. Each output is kept; a failed probe is logged, not fatal."""
    w = str(P["gates"]["workers"])
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    top = float(P["gates"].get("top_cmd", P["command"]["speed_cap"]))
    cmds = sorted({4.0, *map(float, P["gates"].get("speed_cmds", [5.5, 6.0, 6.5])), top})
    _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--workers", "3", "--actuator-model", "xterra2026",
          "--out", str(G / "audit")], G / "audit.log", env1)
    _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", *map(str, cmds), "--payloads", "0", "10",
          "--workers", "3", "--actuator-model", "xterra2026", "--out", str(G / "speedprobe.json")], G / "probe.log", env1)
    # plan 8: slope battery (tilted gravity, from rest: 15-33 deg, 0 / 10 kg, hold / up / down / traverse / sideways)
    _run([PY, "scripts/deploy_audit.py", "--policy", str(pol), "--slopes", "--workers", w,
          "--actuator-model", "xterra2026", "--out", str(G / "slope")], G / "slope.log", env1)
    ru = P["gates"].get("runup") or {}   # plan 8: a real ramp with a run-up
    _run([PY, str(EVAL / "ramp_runup_probe.py"), str(pol), "--angles", *map(str, ru.get("angles", [15, 25, 30])),
          "--cmds", *map(str, ru.get("cmds", [2, 4, "cap"])), "--payloads", *map(str, ru.get("payloads", [0])),
          "--workers", w, "--out", str(G / "runup.json")], G / "runup.log", env1)
    _run([PY, str(EVAL / "torque_rms_probe.py"), f"gate={pol}", "--cmds", "5.5", "--payloads", "0", "10",
          "--workers", "3", "--out", str(G / "torque.json")], G / "torque.log", env1)
    if os.environ.get("XT_GATE_GPU_PROBES", "1") == "1":
        # fleet of the GPU probes: small enough to fit beside the 4096-env training (A4000: ~1.4 GB free)
        gpu_n = str(int(P["gates"].get("gpu_probe_envs", 128)))
        spec = stage_spec(P, stage)
        env_g = {**os.environ, "OMP_NUM_THREADS": "1", "XT_E2E_CONFIG": str(CONFIG_PATH)}
        names = [s_["name"] for s_ in P["stages"]]
        if names.index(base_stage(stage)) >= 4 and spec.get("warm"):
            env_g["XT_E2E_CARRIED"] = str(PIPE / spec["warm"] / "carried_ranges.json")
        _run([PY, str(EVAL / "com_height_probe.py"), "--task", spec["task"], "--ckpt", str(ckpt), "--num-envs", gpu_n,
              "--steps", "600", "--out", str(G / "com_height.json")], G / "com_height.log", env_g)
        # plan 8: in-training slope replay (exposure and uphill achievement by angle, the checkpoint's own terrain)
        _run([PY, str(EVAL / "slope_train_probe.py"), "--task", spec["task"], "--ckpt", str(ckpt), "--num-envs", gpu_n,
              "--steps", "500", "--out", str(G / "slope_train.json")], G / "slope_train.log", env_g)


def probe_summary(P: dict, G: Path) -> dict:
    out: dict = {}
    try:
        sp = top_speeds(json.load(open(G / "speedprobe.json")), float(P["gates"].get("top_cmd", 7.0)))
        out["top_speeds"] = {f"{k:g}": v for k, v in sp.items()}
        out["top_speed"] = min(sp.values()) if sp else None
        out["meets_target"] = meets_target(P, sp)
    except Exception as e:  # noqa: BLE001
        out["speedprobe_error"] = str(e)
    try:   # slope battery + ramp run-up: their falls count in gate_score / improved / selection
        sys.path.insert(0, str(EVAL))
        import slope_summary
        rows, tot = slope_summary.summarize(str(G / "slope" / "audit.json"))
        ru = json.load(open(G / "runup.json"))
        out["slope_falls"] = int(tot["falls"]) + int(ru["falls"])
        out["slope_runs"] = int(tot["scenarios"]) + int(ru["runs"])
        out["slope_selfcol"] = int(tot["selfc"])
        out["slope_targets_met"], out["slope_targets"] = int(tot["targets_met"]), int(tot["targets"])
        out["runup_reached"], out["runup_runs"] = int(ru["reached"]), int(ru["runs"])
        out.update({f"slope_hold_{d:g}": rows.get((d, "0kg"), {}).get("hold") for d in (25.0, 30.0)})
    except Exception as e:  # noqa: BLE001
        out["slope_error"] = str(e)
    return out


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
    return float(max(z, key=lambda r: float(r["v_cmd"])).get("vx_mean", 0.0))   # a fall ("error" row) = 0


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
    clean = [g for g in gates if audit_flags(g) == (0, 0) and not g.get("slope_selfcol")]
    pool = clean or gates
    if len(clean) < len(gates):
        log(st, f"[{stage}] selection: {len(gates) - len(clean)} gate(s) excluded for audit self-contact / falls"
                + ("" if clean else " -- none clean, using all"))
    if base_stage(stage) == "S7":   # convergence: only checkpoints whose mean action std is already below the bound
        mx = float(P["convergence"]["max_std"])
        low = [g for g in pool if g.get("mean_std") is not None and g["mean_std"] < mx]
        if len(low) < len(pool):
            log(st, f"[{stage}] selection: {len(pool) - len(low)} gate(s) excluded for mean action std >= {mx}"
                    + ("" if low else " -- none left, using all"))
        pool = low or pool
    sp = speed_stage(P, stage)
    top = sorted(pool, key=lambda g: ((not g.get("meets_target", False)) if sp else False, gate_score(g)))[:3]
    out = PIPE / stage / "selection"
    pols = [export(Path(g["ckpt"]), out / f"exp_{g['iter']}") for g in top]
    rows = terrain(pols, out / "terrain96.json", P["gates"]["select_seeds"], P["gates"]["select_seed0"], P, stage=stage)
    res = []
    for g, pol in zip(top, pols):
        s = summarize_terrain(rows, str(pol.resolve()))
        res.append({**g, "sel_falls": s["falls"], "sel_runs": s["runs"], "sel_ci": s["falls_ci"], "sel_cruise_v": s["cruise_v"]})
    no_sc = [r for r in res if audit_flags(r)[0] == 0 and not r.get("slope_selfcol")]
    res_pool = no_sc or res
    lat_ref = None
    if base_stage(stage) in (P["gates"].get("latency") or {}).get("select_stages", []):
        res, lat_ref = latency_selection(P, st, stage, res, pols, out, ref_tag=lat_ref)
        pool = [r for r in res if not r["lat_worse"]]
        if len(pool) < len(res):
            log(st, f"[{stage}] selection: {len(res) - len(pool)} candidate(s) excluded, significantly more falls at "
                    f"{lat_ref['ms']} ms than the {lat_ref['stage']} winner" + ("" if pool else " -- none left, using all"))
        best = pick_candidate(P, stage, [r for r in (pool or res) if r in res_pool] or (pool or res), lat=True)
        log(st, f"[{stage}] selection (P2): " + "; ".join(
            f"{r['iter']}: {r['sel_falls']}/{r['sel_runs']} at 0 ms + {r['sel_lat_falls']}/{r['sel_lat_runs']} at "
            f"{lat_ref['ms']} ms" for r in res) + f"; {lat_ref['stage']} winner at {lat_ref['ms']} ms: "
            f"{lat_ref['falls']}/{lat_ref['runs']}")
    else:
        best = pick_candidate(P, stage, res_pool)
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
              tag: str | None = None, lat_ceil: float | None = None, lat_ref: str | None = None,
              env_extra: dict | None = None) -> dict:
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
    cap0 = max_iter
    max_iter = max(max_iter, int(s.get("max_iter", max_iter)))   # a cap already extended before a restart is kept
    s.update({"status": "running", "run_name": run_name, "max_iter": max_iter, "cap0": cap0})
    PL = P.get("plateau") or {}
    adaptive = iters is None and spec["exit"] not in ("convergence", "latency_steps") and bool(PL.get("enabled", True))
    is_speed = speed_stage(P, name)
    log(st, f"[{tag}] start: task {spec['task']}, {max_iter} iterations (min {min_iter}), warm {warm}, "
            f"anchor {env.get('XT_ANCHOR_BETA', 'off')}, forward range up to {P['command']['speed_cap']} m/s from "
            f"{P['command'].get('speed_from', 'S1')}")
    if env.get("XT_FORCE_DRIFT_UNLOCK") == "1" and not s.get("drift_forced_logged"):
        log(st, f"[decision] {tag}: drift terms not unlocked by the end of the previous stage -> forced on at this "
                "stage's start (plan 4.8, reward.drift.force_at), with critic warm-up and weight ramp")
        s["drift_forced_logged"] = True

    def stage_dirs() -> list[Path]:
        return run_dirs(run_name)

    def stage_ck(ds: list[Path]) -> dict[int, Path]:
        return checkpoints(ds)

    dirs = stage_dirs()
    ck = stage_ck(dirs)
    resumes = 0
    target = max_iter   # the iteration the current trainer process ends at
    seg_start = max(ck) if ck else 0   # iteration the current trainer process started at (resume transient guard)
    if ck:   # pipeline restarted mid-stage (reboot): resume from the last checkpoint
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
            elif ex.startswith("top_speed_held"):   # S1: top-band forward tracking within the promote error
                ok = top_band_ok(xt, P)
            elif ex == "convergence":            # S7: the std anneal has finished
                ok = it >= int(P["convergence"]["anneal_iters"])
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
                                                  tb_series(dirs, "Episode_Termination/base_contact"))],
                           tb_series(dirs, "Train/mean_episode_length")) \
            if it - seg_start >= 300 and polls % 5 == 0 else None   # never in the first 300 its after a (re)start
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
        if it >= min_iter and since is not None and it - since >= need and spec["exit"] not in ("gates_flat_2",
                                                                                                 "latency_steps"):
            end_reason = f"exit criterion {spec['exit']} held since {since}"
        elif it >= min_iter and flat >= 2:
            end_reason = "2 consecutive gates without improvement after the curriculum finished"
        elif adaptive and it >= int(float(PL.get("min_frac", 0.5)) * cap0) and done_g is not None:
            ok_p, why_p = plateau(gates, tb_series(dirs, "Train/mean_reward"), PL, is_speed)
            if ok_p:
                end_reason = f"plateau at {it}: {why_p}"
                log(st, f"[decision] {tag}: promoted on plateau at iteration {it} ({why_p})")
                stage_log(tag, event={"plateau_promotion": it, "why": why_p})
        if not end_reason and it >= max_iter - 1:
            ext = PL.get("extend") or {}
            room = int(float(ext.get("max_frac", 0.5)) * cap0) - (max_iter - cap0)
            ok_e, why_e = (strong_progress(gates, tb_series(dirs, "Train/mean_reward"), ext, is_speed)
                           if adaptive and room > 0 else (False, "no extension room" if adaptive else "fixed stage"))
            if ok_e and gates and max(g["iter"] for g in gates) >= max_iter - int(P["gates"]["every"]) - 1:
                step_ = min(int(ext.get("step", 500)), room)
                log(st, f"[decision] {tag}: cap {max_iter} -> {max_iter + step_}: still improving strongly ({why_e})")
                stage_log(tag, event={"cap_extended": [max_iter, max_iter + step_], "why": why_e})
                max_iter += step_
                s["max_iter"] = max_iter
            elif ok_e:
                pass   # wait for the cap's gate before deciding
            else:
                end_reason = "iteration cap" + (f" (not extended: {why_e})" if adaptive else "")
        if end_reason:
            break
        if not tr.alive():   # crashed or finished
            if ck and max(ck) >= target - 1 and max_iter > target:   # planned continuation after a cap extension
                last = max(ck)
                target = max_iter
                seg_start = last
                log(st, f"[{tag}] continuing from {last} to the extended cap {max_iter}")
                tr = Trainer(train_cmd(P, name, max_iter - last, f"{run_name}_x{max_iter}",
                                       resume=(ck[last].parent.name, ck[last].name)), env, PIPE / tag / "train.log")
                save_state(st)
                continue
            if ck and max(ck) >= max_iter - 1:
                save_state(st)
                continue   # at the cap: the end-of-stage check above decides (gate of the cap first)
            resumes += 1
            if resumes > 5 or not ck:
                end_reason = "training process died; no more resumes"
                break
            last = max(ck)
            seg_start = last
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
    for n in end_gate_points(ck, every, max_iter, step=iters is not None):   # the stage's last gated checkpoint(s)
        if n not in [g["iter"] for g in gates] and not end_reason.startswith("HARD"):
            gates.append(gate(P, tag, ck[n], n, P["gates"]["screen_seeds"]))
    s["gates"] = gates
    s["end_reason"] = end_reason
    log(st, f"[{tag}] end: {end_reason}")
    stage_log(tag, end_iter=max(ck) if ck else 0, cap=cap0, final_cap=max_iter, end_reason=end_reason)
    if end_reason.startswith(("STOP", "PILOT")) or not gates:
        s["status"] = "stopped"
        save_state(st)
        raise SystemExit(f"[{tag}] {end_reason}: pipeline paused for diagnosis (resume with `run` after a decision)")
    if end_reason.startswith("HARD"):
        fail_at = max(ck) if ck else 0
        gates = [g for g in gates if g["iter"] < fail_at - 500] or gates[:1]
    win = select(P, st, tag, gates, lat_ref=lat_ref)
    freeze(P, st, tag, Path(win["ckpt"]))
    stage_log(tag, selected_iter=int(win["iter"]))
    s["status"] = "done"
    s["winner"] = {k: win[k] for k in ("iter", "sel_falls", "sel_runs", "sel_cruise_v", "sel_lat_falls", "sel_lat_runs",
                                       "top_speed", "meets_target", "slope_falls", "mean_std") if k in win}
    log(st, f"[{tag}] SELECTED iteration {win['iter']}: {win['sel_falls']}/{win['sel_runs']} falls on {P['gates']['select_seeds']} seeds, "
            f"cruise {win['sel_cruise_v']:.2f} m/s, flat top speed {win.get('top_speed')} "
            f"(target {P['gates'].get('target_speed')}: {'met' if win.get('meets_target') else 'NOT met'}), "
            f"slope falls {win.get('slope_falls')}")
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
# S5 latency steps, final decision, export.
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
    carried["loop_latency_ms"] = [float(P["latency"]["dim"]["lim_lo"]), ceil]   # S7 trains at the accepted range
    json.dump(carried, open(PIPE / "S5" / "carried_ranges.json", "w"), indent=1)
    src = st["stages"][acc]
    s5.update({"status": "done", "selected": src["selected"], "selected_iter": src.get("selected_iter"),
               "cap": float(P["command"]["speed_cap"]), "accepted_tag": acc, "lat_ceil_ms": ceil})
    g = PIPE / acc / "gates" / str(src.get("selected_iter")) / "gate.json"
    if acc != "S4" and g.exists():
        s5["winner_gate"] = json.load(open(g))
    elif "winner_gate" in src:
        s5["winner_gate"] = src["winner_gate"]
    log(st, f"[S5] done: accepted {acc} (latency up to {ceil:g} ms), selected {src['selected']}")
    save_state(st)


def final_accepts(P: dict, ref: dict, new: dict) -> tuple[bool, str]:
    """S7 (the converged policy) ships if its mean action std is below convergence.max_std and, on the same fresh seeds,
    its broad falls, slope falls and 40 ms falls are not significantly worse than the S5 winner's (Wilson)."""
    mx = float(P["convergence"]["max_std"])
    if new.get("mean_std") is None or new["mean_std"] >= mx:
        return False, f"mean action std {new.get('mean_std')} not below {mx}"
    for key, runs in (("falls", "runs"), ("slope_falls", "slope_runs"), ("lat40_falls", "lat40_runs")):
        if new.get(runs) and ref.get(runs) and wilson(new[key], new[runs])[0] > wilson(ref[key], ref[runs])[1]:
            return False, f"{key} significantly worse: {new[key]}/{new[runs]} vs S5 {ref[key]}/{ref[runs]}"
    return True, "ok"


def choose_clamp(P: dict, out: Path, pick: str, ckpt: Path, ref: dict, cap: float) -> tuple[float, str]:
    """Plan 5: the shipped forward clamp is the fastest of final.clamps (<= the trained cap) whose export does not fall
    in the flat speed probe at that command (0 / 10 kg) and whose fresh-seed broad falls are not significantly worse
    (Wilson) than the full-cap export's (`ref`). Falls back to the smallest clamp. The chosen export is left in
    out / exp_<pick>_c<clamp> (the full cap: out / exp_<pick>)."""
    clamps = sorted({float(c) for c in (P.get("final") or {}).get("clamps", [cap]) if float(c) <= cap + 1e-9},
                    reverse=True) or [cap]
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    seed0 = int(P["gates"]["fresh_seed0"][-1])
    notes = []
    for i, c in enumerate(clamps):
        d = out / (f"exp_{pick}" if c == cap else f"exp_{pick}_c{c:g}")
        pol = d / "final.pt" if c == cap else export(ckpt, d, c)
        _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", f"{c:g}", "--payloads", "0", "10", "--workers", "3",
              "--actuator-model", "xterra2026", "--out", str(d / "clamp_speed.json")], d / "clamp_speed.log", env1)
        try:
            fell = any("error" in r for r in json.load(open(d / "clamp_speed.json")))
        except Exception:  # noqa: BLE001
            fell = True
        br = ({"falls": ref["falls"], "runs": ref["runs"]} if c == cap else
              summarize_terrain(terrain([pol], d / "fresh.json", int(P["gates"].get("final_seeds", 96)), seed0, P)))
        worse = wilson(br["falls"], br["runs"])[0] > wilson(ref["falls"], ref["runs"])[1]
        notes.append(f"{c:g}: speed-probe fall {fell}, broad {br['falls']}/{br['runs']}")
        if (not fell and not worse) or i == len(clamps) - 1:
            return c, "; ".join(notes) + ("" if not (fell or worse) else " -> none passed, smallest clamp")
    return clamps[-1], "; ".join(notes)


def final(P: dict, st: dict) -> None:
    """Fresh-seed decision (seeds 300-395 and 400-495, never used before) between the S5 winner and the S7 winner, each
    exported at the trained forward range: broad Terrain.py screen, slope screen, 40 ms latency, mean action std. The
    S7 winner ships if `final_accepts`; otherwise the pipeline stops for a user decision (S5 cannot ship: its std is
    above the organisers' 0.3). Exports ./final.pt, ./deploy.yaml and submission/, then the evaluation reports."""
    cfg = P.get("final") or {}
    names = list(cfg.get("compare", ["S5", "S7"]))
    cands = {k: Path(st["stages"][k]["selected"]) for k in names}
    cap = float(P["command"]["speed_cap"])
    out = PIPE / "final"
    pols = {k: export(c, out / f"exp_{k}", cap) for k, c in cands.items()}
    log(st, f"[final] {names} at forward clamp {cap} on fresh seeds {P['gates']['fresh_seed0']}")
    res = {k: {"falls": 0, "runs": 0, "cruise": [], "mean_std": ckpt_mean_std(c)} for k, c in cands.items()}
    for seed0 in P["gates"]["fresh_seed0"]:
        rows = terrain(list(pols.values()), out / f"fresh_{seed0}.json", int(P["gates"].get("final_seeds", 96)), seed0, P)
        for k, pth in pols.items():
            sm = summarize_terrain(rows, str(pth.resolve()))
            r = res[k]
            r["falls"] += sm["falls"]; r["runs"] += sm["runs"]; r["cruise"].append(sm["cruise_v"])
    seed0 = int(P["gates"]["fresh_seed0"][0])
    lat = terrain(list(pols.values()), out / "fresh_lat40.json", int(P["gates"].get("final_seeds", 96)), seed0, P,
                  extra_env={"XT_ACT_DELAY_MS": "40"}, sweep=True)
    sl = P["gates"].get("slope") or {}
    env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
    for k, pth in pols.items():
        r = res[k]
        r["ci"] = wilson(r["falls"], r["runs"])
        r["cruise_v"] = sum(r["cruise"]) / max(1, len(r["cruise"]))
        lm = summarize_terrain(lat, str(pth.resolve()))
        r["lat40_falls"], r["lat40_runs"] = lm["falls"], lm["runs"]
        Gk = out / f"slope_{k}"   # plan 8: slope battery + ramp run-up (deterministic scenarios)
        Gk.mkdir(parents=True, exist_ok=True)
        w = str(P["gates"]["workers"])
        _run([PY, "scripts/deploy_audit.py", "--policy", str(pth), "--slopes", "--workers", w,
              "--actuator-model", "xterra2026", "--out", str(Gk / "slope")], Gk / "slope.log", env1)
        ru = P["gates"].get("runup") or {}
        _run([PY, str(EVAL / "ramp_runup_probe.py"), str(pth), "--angles", *map(str, ru.get("angles", [15, 25, 30])),
              "--cmds", *map(str, ru.get("cmds", [2, 4, "cap"])), "--payloads", "0", "10", "--cap", f"{cap:g}",
              "--workers", w, "--out", str(Gk / "runup.json")], Gk / "runup.log", env1)
        sm = probe_summary(P, Gk)
        r["slope_falls"], r["slope_runs"] = int(sm.get("slope_falls", 0)), int(sm.get("slope_runs", 0))
        _run([PY, str(EVAL / "speed_probe.py"), str(pth), "--cmds", "5.5", f"{cap:g}", "--payloads", "0", "10",
              "--workers", "3", "--actuator-model", "xterra2026", "--out", str(out / f"speed_{k}.json")],
             out / f"speed_{k}.log", env1)
        try:
            sp = top_speeds(json.load(open(out / f"speed_{k}.json")), cap)
            r["top_speeds"] = {f"{kk:g}": v for kk, v in sp.items()}
            r["meets_target"] = meets_target(P, sp)
        except Exception:  # noqa: BLE001
            r["meets_target"] = False
    pick = names[-1]
    ok, why = final_accepts(P, res[names[0]], res[pick])
    json.dump({"results": res, "pick": pick if ok else None, "why": why, "clamp": cap}, open(out / "decision.json", "w"),
              indent=1)
    log(st, f"[final] {pick} {'ACCEPTED' if ok else 'REJECTED'}: {why}; " + "; ".join(
        f"{k}: falls {r['falls']}/{r['runs']}, slope {r.get('slope_falls')}/{r.get('slope_runs')}, 40 ms "
        f"{r['lat40_falls']}/{r['lat40_runs']}, std {r['mean_std']}, top {r.get('top_speeds')}" for k, r in res.items()))
    if not ok:
        save_state(st)
        raise SystemExit(f"[final] {pick} rejected ({why}): nothing exported; see {out / 'decision.json'} (user decision)")
    if not res[pick].get("meets_target"):
        log(st, f"[final] WARNING: {pick} misses the speed target {P['gates'].get('target_speed')} m/s at "
                f"{P['gates'].get('target_payloads')} kg: {res[pick].get('top_speeds')}")
    clamp, clamp_log = choose_clamp(P, out, pick, cands[pick], res[pick], cap)
    log(st, f"[final] shipped forward clamp {clamp} m/s ({clamp_log})")
    cap = clamp
    src = out / (f"exp_{pick}" if clamp == float(P["command"]["speed_cap"]) else f"exp_{pick}_c{clamp:g}")
    sub = EXPORT_ROOT / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "deploy.yaml"):
        shutil.copy2(src / f, EXPORT_ROOT / f)
        shutil.copy2(src / f, sub / f)
    shutil.copy2(cands[pick], sub / "final_weights.pt")
    if (src / "agent.yaml").exists():
        shutil.copy2(src / "agent.yaml", sub / "agent.yaml")
    st["final"] = {"pick": pick, "tag": pick, "clamp": cap, "why": why, "results": res, "ckpt": str(cands[pick])}
    save_state(st)
    evaluate_final(P, st, EXPORT_ROOT / "final.pt", res)
    log(st, f"[final] shipped {pick}: {res[pick]}; exported to ./final.pt and submission/")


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
    cap = float(st["final"].get("clamp") or P["command"]["speed_cap"])
    _run([PY, str(EVAL / "speed_probe.py"), str(pol), "--cmds", "3.0", "4.0", "5.0", "5.5", "6.0", str(cap),
          "--payloads", "0", "10",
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
          "| policy | falls / runs | 95 % CI | cruise (m/s) | slope falls | 40 ms falls | mean std | flat top speed |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in fresh.items():
        L.append(f"| {k} | {r['falls']} / {r['runs']} | {r['ci'][0]:.3f}-{r['ci'][1]:.3f} | {r['cruise_v']:.2f} | "
                 f"{r.get('slope_falls')} / {r.get('slope_runs')} | {r.get('lat40_falls')} / {r.get('lat40_runs')} | "
                 f"{r.get('mean_std')} | {r.get('top_speeds')} |")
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
            f"- Forward command clamp: {st['final'].get('clamp')} m/s (the trained range); decision on fresh seeds in "
            "`logs/pipeline/final/decision.json`.",
            "- Architecture: stateful LSTM, `runners/policy.py`: one 60-d frame per 50 Hz step -> LSTM 256 (1 layer) "
            "-> MLP 512 -> 256 -> 128 -> 16 (ELU).",
            "- `final.pt`: TorchScript, command clamp to the trained range + lateral-acceleration envelope + LSTM actor. "
            "Stateful: h = c = 0 at load (power-on), never reset during operation; `reset_state(B)`, `step(obs, h, c)`. "
            "No governor.",
            "- Leg motor model: official XTerra curve, braking = the curve flipped; wheels DC law (dhav1w_constants.py).",
            "- Stages and every per-stage decision: `logs/pipeline/pipeline.log`; evaluation: `logs/eval/EVALUATION.md`.",
            f"- Deployability audit: {npass}/{ntot} checks (training law), {npass_dc}/{ntot_dc} (DC default).",
            "- Not hardware-validated (simulation only)."]
    (sub / "MODEL_CARD.md").write_text("\n".join(card) + "\n")
    log(st, f"[final] evaluation written to {E}/EVALUATION.md and {sub}/MODEL_CARD.md")


# --------------------------------------------------------------------------- #
def cmd_plan(P: dict) -> None:
    st = {"stages": {s_["name"]: {"selected": f"<{s_['name']} selected>"} for s_ in P["stages"]}}
    tot = 0
    for s_ in P["stages"]:
        tot += int(s_["iterations"])
        env = {k: v for k, v in stage_env(P, st, s_["name"], check=False).items()
               if k.startswith("XT_")} if s_["name"] != "S0" else {}
        print(f"\n== {s_['name']} ({s_['task']}): <= {s_['iterations']} iterations, min {s_['min']}, exit {s_['exit']}")
        print("   env:", json.dumps(env))
        print("   cmd:", " ".join(train_cmd(P, s_["name"], int(s_["iterations"]), f"{RUN_PREFIX}_{s_['name']}",
                                            warm=Path(f"<{s_['warm']} selected>") if s_.get("warm") else None)))
        if s_["name"] == "S5" and (P.get("latency") or {}).get("steps"):
            L = P["latency"]["steps"]
            print(f"   -- latency steps {L['ceilings']} ms, {L['iters']} iterations each (XT_E2E_LAT_CEIL), "
                  "first rejected step ends S5")
    print(f"\ntotal iteration budget {tot} (configs: {P['total_iterations']}); final: "
          f"{'on' if (P.get('final') or {}).get('enabled') else 'off'}")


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
        if s.get("hold"):   # a stage whose values are not chosen yet: stop cleanly before it
            log(st, f"[run] stopping before {s['name']}: hold is set in configs/pipeline.yaml")
            save_state(st)
            return 0
        if s["name"] == "S5":
            run_s5(P, st)
        else:
            res = run_stage(P, st, s["name"])
            if s["name"] == "S4" and not res.get("guard_checked"):
                apply_s4_guard(P, st)
                res["guard_checked"] = True
                save_state(st)
    if not (P.get("final") or {}).get("enabled", True):
        log(st, f"[run] all stages done ({P['stages'][-1]['name']} last); final not run: final.enabled is false")
        save_state(st)
        return 0
    final(P, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
