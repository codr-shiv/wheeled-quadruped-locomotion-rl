#!/usr/bin/env python3
"""Live CG-band updates during training (CG_IMPLEMENTATION_PLAN.md section 5.5).

Watches a run folder. For every new ``model_N.pt`` with N a multiple of ``--every``
(fine-tune stage only: the checkpoint's ``cg_state.phase`` must be 2), it re-measures the
speed-vs-CG curve of THAT checkpoint with short turning and obstacle sweeps
(``scripts/cg_turn_obstacle_sweep.py``, fewer envs, alongside training on the same GPU),
then applies the safe update rule and writes the table the training reads:

    table_new = 0.5 * table_old + 0.5 * measured, per speed point
    change limited to +-max_step (1.5 cm) per update; points without a fit keep their value
    a drop of more than 3 cm over the last 2 updates is NOT applied (flagged as a regression)
    then non-increasing in speed, h_limit >= h_safe + 1 cm, h_safe >= h_lo + 3 cm

Files: ``--band`` (current.json, written atomically; the env and CgPPO reload it when it
changes), ``<run>/cg_band/table_<N>.json`` (history), ``<run>/cg_band/sweeps/<N>/`` (raw),
TensorBoard scalars ``Band/*`` in ``<run>/cg_band/tb``.

    python scripts/cg_band_watch.py <run_dir> --band <current.json> [--every 1000] [--task ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-TwoFold-CG"


def _sweep_mod():
    spec = importlib.util.spec_from_file_location("cgto", REPO / "scripts/cg_turn_obstacle_sweep.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def phase_of(ckpt: Path) -> int:
    import torch

    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    return int((d.get("cg_state") or {}).get("phase", -1))


def run_sweep(mode: str, ckpt: Path, out: Path, task: str, envs: int, batches: int, py: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [py, str(REPO / "scripts/cg_turn_obstacle_sweep.py"), "run", "--mode", mode, "--batches", str(batches),
           "--num-envs", str(envs), "--ckpt", str(ckpt), "--task", task, "--out", str(out), "--seed", "7"]
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1")
    env.pop("XTERRA_CG_BAND", None)
    subprocess.run(cmd, check=True, env=env, cwd=REPO, stdout=open(out / f"{mode}.log", "w"), stderr=subprocess.STDOUT)
    stamps = sorted(p for p in out.iterdir() if p.is_dir())
    return stamps[-1] / "runs.csv"


def update_rule(old: dict, meas: dict, hist: list[dict], max_step: float = 0.015, guard: float = 0.03) -> tuple[dict, bool]:
    v = old["v"]
    lo = float(old.get("h_lo", 0.24))
    ms = {round(x, 3): y for x, y in zip(meas["v"], meas["measured_safe"])}
    ml = {round(x, 3): y for x, y in zip(meas["v"], meas["h_limit"])}
    new_s, new_l, regression = [], [], False
    prev2 = hist[-2]["h_safe"] if len(hist) >= 2 else old["h_safe"]
    for i, x in enumerate(v):
        m = ms.get(round(x, 3))
        s_old, l_old = old["h_safe"][i], old["h_limit"][i]
        if m is None:
            new_s.append(s_old)
            new_l.append(l_old)
            continue
        target = 0.5 * s_old + 0.5 * m
        s = s_old + max(-max_step, min(max_step, target - s_old))
        if prev2[i] - s > guard:  # more than 3 cm lower than two updates ago: the policy got worse here
            regression = True
            s = s_old
        tl = 0.5 * l_old + 0.5 * ml.get(round(x, 3), l_old)
        new_s.append(s)
        new_l.append(l_old + max(-max_step, min(max_step, tl - l_old)))
    for i in range(1, len(new_s)):  # non-increasing
        new_s[i] = min(new_s[i], new_s[i - 1])
        new_l[i] = min(new_l[i], new_l[i - 1])
    new_s = [max(s, lo + 0.03) for s in new_s]
    new_l = [max(l_, s + 0.01) for l_, s in zip(new_l, new_s)]
    out = dict(old, h_safe=[round(x, 4) for x in new_s], h_limit=[round(x, 4) for x in new_l],
               version=int(old.get("version", 0)) + 1)
    return out, regression


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--band", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--envs", type=int, default=1536)
    ap.add_argument("--turn-batches", type=int, default=3)
    ap.add_argument("--obst-batches", type=int, default=2)
    ap.add_argument("--poll", type=float, default=120.0)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter

    wd = a.run_dir / "cg_band"
    wd.mkdir(parents=True, exist_ok=True)
    done_file = wd / "done.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    hist: list[dict] = []
    tb = SummaryWriter(str(wd / "tb"))
    print(f"[band-watch] {a.run_dir}, every {a.every} iterations, band file {a.band}", flush=True)
    while True:
        cks = []
        for p in a.run_dir.glob("model_*.pt"):
            mt = re.match(r"model_(\d+)\.pt", p.name)
            if mt and int(mt.group(1)) % a.every == 0 and int(mt.group(1)) not in done:
                cks.append((int(mt.group(1)), p))
        for it, ck in sorted(cks):
            time.sleep(20)  # let the checkpoint finish writing
            try:
                if phase_of(ck) != 2:
                    done.add(it)
                    continue
                sw = wd / "sweeps" / str(it)
                t_csv = run_sweep("turn", ck, sw / "turn", a.task, a.envs, a.turn_batches, a.python)
                o_csv = run_sweep("obstacle", ck, sw / "obstacle", a.task, a.envs, a.obst_batches, a.python)
                meas = _sweep_mod().band_from_runs(t_csv, o_csv)
                old = json.loads(a.band.read_text())
                new, reg = update_rule(old, meas, hist)
                new.update(iteration=it, measured=meas)
                (wd / f"table_{it}.json").write_text(json.dumps(new, indent=1))
                if reg:
                    print(f"[band-watch] {it}: REGRESSION (h_safe would drop > 3 cm over 2 updates); "
                          "large drops not applied", flush=True)
                tmp = a.band.with_suffix(".tmp")
                tmp.write_text(json.dumps(new, indent=1))
                os.replace(tmp, a.band)
                hist.append(new)
                vv = new["v"]
                for name, sp in (("2ms", 2.0), ("4ms", 4.0), ("6ms", 6.0)):
                    i = min(range(len(vv)), key=lambda j: abs(vv[j] - sp))
                    tb.add_scalar(f"Band/h_safe_{name}", new["h_safe"][i], it)
                    tb.add_scalar(f"Band/h_limit_{name}", new["h_limit"][i], it)
                tb.add_scalar("Band/version", new["version"], it)
                tb.add_scalar("Band/regression", 1.0 if reg else 0.0, it)
                tb.add_scalar("Band/max_change_cm", 100 * max(abs(x - y) for x, y in zip(new["h_safe"], old["h_safe"])), it)
                tb.flush()
                print(f"[band-watch] {it}: band version {new['version']}, h_safe {new['h_safe']}", flush=True)
            except Exception as e:  # noqa: BLE001  (never kill the watcher; training goes on)
                print(f"[band-watch] {it}: failed: {e}", flush=True)
            done.add(it)
            done_file.write_text(json.dumps(sorted(done)))
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
