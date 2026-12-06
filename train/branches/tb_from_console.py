"""TensorBoard event file of a training run rebuilt from its console log (rsl_rl's per-iteration block), for runs whose
event files were not kept (FT1: trained on GPU3, only train.log came back; docs/finetune/FT1.md).

Every scalar the console prints is written under the tag the training logger uses (Loss/*, Policy/*, Perf/*,
Train/*, Episode_Reward/*, Episode_Termination/*, Episode_Metrics/*, Curriculum/*, Metrics/*) at the same step
(the iteration number), at the console's printed precision. Not printed, hence not rebuilt: Policy/std/dim_*,
Policy/std_spread and Curriculum/xt_adr/* (the ADR is off in a frozen-force fine-tune). `--check <events>` compares a
run's real event file with the rebuild of its own console log (tests/test_finetune_stage.py does this on S75).

usage: tb_from_console.py <train.log> <out_run_dir>            -> <out_run_dir>/events.out.tfevents.*
       tb_from_console.py <train.log> --check <events file>     -> max relative error per tag
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SECTIONS = {"Episode Reward": "Episode_Reward", "Episode Termination": "Episode_Termination",
            "Episode Metrics": "Episode_Metrics", "Curriculum": "Curriculum", "Metrics": "Metrics"}
PPO = {"mean value loss": "Loss/value", "mean surrogate loss": "Loss/surrogate", "mean entropy loss": "Loss/entropy",
       "mean symmetry loss": "Loss/symmetry", "mean anchor loss": "Loss/anchor", "learning rate": "Loss/learning_rate",
       "mean action std": "Policy/mean_std", "mean reward": "Train/mean_reward",
       "mean episode length": "Train/mean_episode_length", "Steps per second": "Perf/total_fps"}
_ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
_KV = re.compile(r"^\s*([^:]+?):\s+(.+?)\s*$")
_SEC = re.compile(r"^-+\s*(.+?)\s*-+$")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _num(s: str) -> float:
    return float(s.replace(",", "").rstrip("s"))


def _secs(s: str) -> int:
    h, m, sec = (int(x) for x in s.split(":"))
    return h * 3600 + m * 60 + sec


def parse(log: Path) -> dict[int, dict[str, float]]:
    """{iteration: {tag: value}} for every complete iteration block of the console log."""
    out: dict[int, dict[str, float]] = {}
    it, sec, cur = None, None, {}
    for raw in open(log, errors="replace"):
        line = _ANSI.sub("", raw.rstrip("\n"))
        m = _ITER.search(line)
        if m:
            it, sec, cur = int(m.group(1)), None, {}
            out[it] = cur
            continue
        if it is None:
            continue
        m = _SEC.match(line.strip())
        if m and m.group(1) in ("PPO", *SECTIONS):
            sec = m.group(1)
            continue
        if line.startswith("#"):
            it = None
            continue
        m = _KV.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        try:
            if sec in SECTIONS:
                cur[f"{SECTIONS[sec]}/{k}"] = _num(v)
            elif k in PPO:
                cur[PPO[k]] = _num(v)
            elif k == "action std min/med/max":
                lo, med, hi = (_num(x) for x in v.split("/"))
                cur.update({"Policy/std_min": lo, "Policy/std_p50": med, "Policy/std_max": hi})
            elif k == "Collection / learning time":
                c, l = (_num(x) for x in v.split("/"))
                cur.update({"Perf/collection_time": c, "Perf/learning_time": l})
            elif k == "Time elapsed":
                cur["_elapsed"] = float(_secs(v))
        except ValueError:
            continue
    return {i: d for i, d in out.items() if "Train/mean_reward" in d}


def write(log: Path, run_dir: Path) -> Path:
    from torch.utils.tensorboard import SummaryWriter
    rows = parse(log)
    run_dir.mkdir(parents=True, exist_ok=True)
    w = SummaryWriter(log_dir=str(run_dir), flush_secs=3600)
    for it in sorted(rows):
        d = rows[it]
        for tag, v in d.items():
            if not tag.startswith("_"):
                w.add_scalar(tag, v, it)
        if "_elapsed" in d:   # the training logger's wall-time curves (step = seconds since the start)
            w.add_scalar("Train/mean_reward/time", d["Train/mean_reward"], int(d["_elapsed"]))
            w.add_scalar("Train/mean_episode_length/time", d["Train/mean_episode_length"], int(d["_elapsed"]))
    w.close()
    return sorted(run_dir.glob("events.out.tfevents.*"))[-1]


def check(log: Path, events: Path) -> dict[str, float]:
    """Max |rebuilt - real| / max(|real|, 1e-3) per tag over the iterations both have (printed precision bounds it)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(events), size_guidance={"scalars": 0})
    ea.Reload()
    real = {t: {e.step: e.value for e in ea.Scalars(t)} for t in ea.Tags()["scalars"]}
    err: dict[str, float] = {}
    for it, d in parse(log).items():
        for tag, v in d.items():
            r = real.get(tag, {}).get(it)
            if r is None or r != r:
                continue
            err[tag] = max(err.get(tag, 0.0), abs(v - r) / max(abs(r), 1e-3))
    return err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--check", type=Path)
    a = ap.parse_args()
    if a.check:
        e = check(a.log, a.check)
        for t, v in sorted(e.items(), key=lambda x: -x[1])[:15]:
            print(f"{v:.2e}  {t}")
        print(f"{len(e)} tags compared")
        return 0
    if a.out is None:
        ap.error("out_run_dir is required without --check")
    print(write(a.log, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
