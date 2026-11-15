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

    python scripts/cg_band_watch.py <run_dir> --band <current.json> [--every 500] [--task ...]
    python scripts/cg_band_watch.py restore <checkpoint.pt> --band <current.json>

Plan section 5.5, as built (15 Nov update):
* every 500 iterations, turn 3 + obstacle 3 batches of 2,304 envs (the plan's numbers);
* probe guard: before measuring, the checkpoint is exported (``scripts/export_cg.py``) and run
  through the flat cases of ``scripts/skate10_probe.py``'s battery in xTerra's MuJoCo on the CPU; a
  checkpoint with any fall is NOT measured (``Band/probe_falls``), so a bad checkpoint cannot drag
  the band down;
* the regression guard's history is rebuilt from this run's ``table_*.json`` after a restart;
* speed bins are measured up to 10 m/s; a bin beyond the table's last speed that has a fit is
  appended, so the table grows with the policy's top speed (held flat beyond it until then);
* ``restore``: writes the band a checkpoint TRAINED WITH (its actor buffers ``derived.band.*``)
  to the band file. ``train_model.sh`` runs it at every launch, so a rollback to an earlier
  checkpoint also rolls the band back (15 Nov: a restart from 16,000 kept the table measured on
  the abandoned 20,000 branch). A checkpoint without a band (the 11,400 seed) gets the measured
  11,400 table, ``config/dhav1w/cg_band_11400.json``.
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


SEED_TABLE = REPO / "xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_band_11400.json"


def band_of_checkpoint(ckpt: Path) -> dict | None:
    """The band table a checkpoint trained with (its actor's ``derived.band.*`` buffers), or None."""
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False).get("actor_state_dict", {})
    if "derived.band.v" not in sd:
        return None
    lo = sd.get("derived.band.h_lo")
    return {"v": [round(float(x), 3) for x in sd["derived.band.v"]],
            "h_safe": [round(float(x), 4) for x in sd["derived.band.h_safe"]],
            "h_limit": [round(float(x), 4) for x in sd["derived.band.h_limit"]],
            "h_lo": round(float(lo), 4) if lo is not None else 0.24}


def restore(ckpt: Path, band: Path) -> dict:
    """Write the band ``ckpt`` trained with (or the 11,400 seed table) to ``band``, atomically."""
    t = band_of_checkpoint(ckpt)
    src = f"restored from {ckpt}"
    if t is None:
        t = {k: v for k, v in json.loads(SEED_TABLE.read_text()).items() if k in ("v", "h_safe", "h_limit", "h_lo")}
        src = f"seed table {SEED_TABLE.name} ({ckpt.name} has no band buffers)"
    ver = 0
    if band.exists():
        try:
            ver = int(json.loads(band.read_text()).get("version", 0)) + 1
        except (ValueError, OSError):
            ver = 0
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    t.update(version=ver, iteration=int(m.group(1)) if m else None, source=src)
    band.parent.mkdir(parents=True, exist_ok=True)
    tmp = band.with_suffix(".tmp")
    tmp.write_text(json.dumps(t, indent=1))
    os.replace(tmp, band)
    print(f"[band-watch] {src} -> {band} (version {ver}): h_safe {t['h_safe']}", flush=True)
    return t


# Flat-ground cases of the MuJoCo probe battery (the rough scene is not generated on every machine).
def run_lat_accel(run_dir: Path, default: float = 3.0) -> float:
    """The turn limit (lateral acceleration, m/s^2) the run trains and deploys with: the band is
    measured only on turns within it (plan 5.4: the turn cap is part of the band's definition)."""
    p = run_dir / "params" / "env.yaml"
    if p.exists():
        m = re.search(r"\n\s*yaw_lat_accel:\s*([0-9.]+)", p.read_text())
        if m:
            return float(m.group(1))
    return default


def probe_falls(ckpt: Path, out: Path, workers: int, py: str) -> int:
    """Export ``ckpt`` like a submission and count falls / knee contacts in xTerra's MuJoCo (CPU)."""
    import concurrent.futures as cf

    sys.path.insert(0, str(REPO / "scripts"))
    import skate10_probe as sp

    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([py, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(out)], cwd=REPO,
                       capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO)))
    if r.returncode != 0:
        raise RuntimeError("export failed: " + (r.stdout + r.stderr)[-400:])
    jobs = [(n, str(REPO), str(out / "final.pt"), vx, wz, kg, yo, sc, d)
            for n, vx, wz, kg, yo, sc, d in sp.BATTERY if sc == "scene_flat.xml"]
    bad = 0
    with cf.ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        for _, res in ex.map(sp._run, jobs):
            bad += int(res.get("fell") is not None or res.get("knee_hits", 0) > 0)
    return bad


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
        if i < len(prev2) and prev2[i] - s > guard:  # more than 3 cm lower than two updates ago: the policy got worse here
            regression = True
            s = s_old
        tl = 0.5 * l_old + 0.5 * ml.get(round(x, 3), l_old)
        new_s.append(s)
        new_l.append(l_old + max(-max_step, min(max_step, tl - l_old)))
    # The table grows with the policy: measured bins beyond its last speed are appended.
    v = list(v)
    for x, m in sorted(ms.items()):
        if x > v[-1] + 1e-6 and m is not None:
            v.append(x)
            new_s.append(m)
            new_l.append(ml.get(x) if ml.get(x) is not None else m + 0.01)
    for i in range(1, len(new_s)):  # non-increasing
        new_s[i] = min(new_s[i], new_s[i - 1])
        new_l[i] = min(new_l[i], new_l[i - 1])
    new_s = [max(s, lo + 0.03) for s in new_s]
    new_l = [max(l_, s + 0.01) for l_, s in zip(new_l, new_s)]
    out = dict(old, v=[round(x, 3) for x in v], h_safe=[round(x, 4) for x in new_s], h_limit=[round(x, 4) for x in new_l],
               version=int(old.get("version", 0)) + 1)
    return out, regression


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "restore":
        rp = argparse.ArgumentParser()
        rp.add_argument("cmd")
        rp.add_argument("checkpoint", type=Path)
        rp.add_argument("--band", type=Path, required=True)
        r = rp.parse_args()
        restore(r.checkpoint, r.band)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--band", type=Path, required=True)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--envs", type=int, default=2304)
    ap.add_argument("--turn-batches", type=int, default=3)
    ap.add_argument("--obst-batches", type=int, default=3)
    ap.add_argument("--probe-workers", type=int, default=8, help="CPU workers for the probe guard; 0 = no guard")
    ap.add_argument("--poll", type=float, default=120.0)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter

    wd = a.run_dir / "cg_band"
    wd.mkdir(parents=True, exist_ok=True)
    done_file = wd / "done.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    # Regression-guard history survives a watcher restart: this run's tables, oldest first.
    def _it(p):
        return int(re.search(r"table_(\d+)", p.name).group(1))

    hist: list[dict] = [json.loads(p.read_text()) for p in sorted(wd.glob("table_*.json"), key=_it)]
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
                if a.probe_workers > 0:
                    nbad = probe_falls(ck, wd / "probe" / str(it), a.probe_workers, a.python)
                    tb.add_scalar("Band/probe_falls", float(nbad), it)
                    tb.flush()
                    if nbad:
                        print(f"[band-watch] {it}: {nbad} probe run(s) fell or touched a knee; not measured", flush=True)
                        done.add(it)
                        done_file.write_text(json.dumps(sorted(done)))
                        continue
                sw = wd / "sweeps" / str(it)
                t_csv = run_sweep("turn", ck, sw / "turn", a.task, a.envs, a.turn_batches, a.python)
                o_csv = run_sweep("obstacle", ck, sw / "obstacle", a.task, a.envs, a.obst_batches, a.python)
                import numpy as np

                meas = _sweep_mod().band_from_runs(t_csv, o_csv, a_cap=run_lat_accel(a.run_dir),
                                                   v_edges=np.arange(0.5, 10.01, 0.5))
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
