"""Check the overnight run at a checkpoint and append a row to analysis/overnight_log.md.

python overnight_check.py <iteration>
"""
import glob
import os
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import re
import subprocess
import sys
import time

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_NAME = os.environ.get("XT_RUN", "skate_v22_robust")
PY = "/home/robotics/miniconda3/envs/dhav/bin/python"
HC = os.path.join(REPO, "scripts/health_check.py")
LOG = os.path.join(REPO, f"logs/him_rsl_rl/mjlab/overnight/{RUN_NAME}.stdout.log")
OUT = os.path.join(REPO, "analysis/overnight_log.md")
it = int(sys.argv[1])
run = sorted(glob.glob(os.path.join(REPO, f"logs/him_rsl_rl/mjlab/overnight/highspeed/*{RUN_NAME}")))[-1]

# Probes use a TorchScript export: main's evaluator helpers cannot load LSTM model_N.pt.
import tempfile as _tf
_x = _tf.mkdtemp(prefix="ckpt_ts_")
_ex = subprocess.run([PY, "scripts/export_final.py", os.path.join(run, f"model_{it}.pt"), "--out", os.path.join(_x, "final.pt"), "--keep-deploy-range"],
                     capture_output=True, text=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
EVAL_CK = os.path.join(_x, "final.pt")
if not os.path.exists(EVAL_CK):
    print("EXPORT FAILED", (_ex.stdout + _ex.stderr)[-400:])
r = subprocess.run([PY, HC, run, LOG, str(it)], capture_output=True, text=True, cwd=REPO)
# "evaluator load" only says main's helpers cannot load the raw LSTM checkpoint; probes use an export.
fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL") and "evaluator load" not in l]
health = "PASS" if not fails else "FAIL"

ev = sorted(glob.glob(os.path.join(run, "events.out*")))[-1]
ea = EventAccumulator(ev, size_guidance={"scalars": 0})
ea.Reload()
have = set(ea.Tags()["scalars"])


def last(tag, n=20):
    if tag not in have:
        return float("nan")
    v = [s.value for s in ea.Scalars(tag)][-n:]
    return float(np.nanmean(v)) if v else float("nan")


def final(tag):
    if tag not in have:
        return float("nan")
    return float(ea.Scalars(tag)[-1].value)


fell = [s.value for s in ea.Scalars("Episode_Termination/fell_over")][-20:] if "Episode_Termination/fell_over" in have else []
tout = [s.value for s in ea.Scalars("Episode_Termination/time_out")][-20:] if "Episode_Termination/time_out" in have else []
fall_frac = sum(fell) / max(sum(fell) + sum(tout), 1e-9) if fell else float("nan")

best = os.path.join(run, "best", "best_info.yaml")
best_txt = "none yet"
if os.path.exists(best):
    d = dict(l.split(": ", 1) for l in open(best).read().splitlines() if ": " in l)
    best_txt = f"{d['checkpoint']} @ {float(d['cap_x']):.1f} m/s"

sp = subprocess.run([PY, "scripts/speed_probe.py", EVAL_CK, str(it),
                     run], capture_output=True, text=True, cwd=REPO)
msp = re.search(r"SPEED top (\S+) median (\S+) wheel_peak (\S+)", sp.stdout)
top, med, wpk = (msp.group(1), msp.group(2), msp.group(3)) if msp else ("err", "err", "err")

# ---- motor usage at 6 m/s (run 8) ----
_mp = subprocess.run([PY, "scripts/motor_probe.py", EVAL_CK, str(it), run],
                     capture_output=True, text=True, cwd=REPO)
_mm = [l for l in _mp.stdout.splitlines() if l.startswith("MOTORS")]
print(_mm[-1] if _mm else "MOTORS err " + (_mp.stdout + _mp.stderr)[-300:])

# ---- lateral / yaw probe (run 5 goal) ----
import csv, tempfile
_tmp = tempfile.mkdtemp(prefix="latyaw_")
_r = subprocess.run([PY, "scripts/eval_policy_dhav1w.py", "--policy", EVAL_CK,
                     "--terrain", "flat", "--axes", "lateral", "yaw", "--vy", "0.5", "--wz", "0.5",
                     "--duration", "6", "--transient", "2", "--out", _tmp],
                    capture_output=True, text=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
lat_v = yaw_v = "err"
try:
    for _row in csv.DictReader(open(os.path.join(_tmp, "runs.csv"))):
        if _row["axis"] == "lateral" and abs(float(_row["cmd_vy"]) - 0.5) < 1e-6:
            lat_v = f"{float(_row['vy_mean']):.2f}"
        if _row["axis"] == "yaw" and abs(float(_row["cmd_wz"]) - 0.5) < 1e-6:
            yaw_v = f"{float(_row['yaw_mean']):.2f}"
except Exception:
    pass

# ---- Plan B: best by MEASURED speed (outside training) ----
import shutil
mpc = re.search(r"per_cmd (.*)$", sp.stdout.strip().splitlines()[-1]) if msp else None
mean_v = float("nan")
if mpc:
    vals = [float(x.split(":")[1]) for x in mpc.group(1).split()]
    mean_v = sum(vals) / len(vals)
falls_now = final("Curriculum/twofold/hi_falls")
bm_dir = os.path.join(run, "best_measured")
bm_info = os.path.join(bm_dir, "best_info.yaml")
bm_txt = "none yet"
try:
    top_f = float(top)
except ValueError:
    top_f = float("nan")
prev = {}
if os.path.exists(bm_info):
    prev = dict(l.split(": ", 1) for l in open(bm_info).read().splitlines() if ": " in l)
better = (top_f == top_f and falls_now <= 0.08 and
          (not prev or (top_f, mean_v) > (float(prev["top_speed"]), float(prev["mean_speed"]))))
if better:
    os.makedirs(os.path.join(bm_dir, "params"), exist_ok=True)
    shutil.copy2(os.path.join(run, f"model_{it}.pt"), os.path.join(bm_dir, "model_best.pt"))
    for src, dst in ((f"deploy_model_{it}.yaml", "deploy.yaml"), ("agent.yaml", "agent.yaml")):
        sp_ = os.path.join(run, "params", src)
        if os.path.exists(sp_):
            shutil.copy2(sp_, os.path.join(bm_dir, "params", dst))
    with open(bm_info, "w") as f:
        f.write(f"checkpoint: model_{it}\ntop_speed: {top_f}\nmean_speed: {mean_v}\n"
                f"median_speed: {med}\ntraining_top_speed_falls: {falls_now}\n")
    prev = {"checkpoint": f"model_{it}", "top_speed": str(top_f)}
if prev:
    bm_txt = f"{prev['checkpoint']} @ {float(prev['top_speed']):.2f} m/s"

# ---- randomised high-speed and 10 cm kerb tests (run 16), every 400 iterations ----
robust_ok = False
if it % int(os.environ.get("XT_ROBUST_EVERY", "400")) == 0:
    _rp = subprocess.run([PY, "scripts/robust_probe.py", EVAL_CK, str(it), run], capture_output=True, text=True, cwd=REPO)
    _rl = [l for l in _rp.stdout.splitlines() if l.startswith("ROBUST")]
    print(_rl[-1] if _rl else "ROBUST err " + (_rp.stdout + _rp.stderr)[-300:])
    if _rl:
        with open(OUT, "a") as f:
            f.write(f"\n> {it}: {_rl[-1]}\n")
        _m = re.search(r"highspeed (\d+)/\d+ kerb (\d+)/\d+", _rl[-1])
        robust_ok = bool(_m) and int(_m.group(1)) == 0 and int(_m.group(2)) == 0
# ---- top-speed gait (run 18): cruise speed, landing position, left-right stance, motor limits ----
if it % int(os.environ.get("XT_GAIT_EVERY", "400")) == 0:
    _gp = subprocess.run([PY, "scripts/gait_probe.py", EVAL_CK, str(it), run], capture_output=True, text=True, cwd=REPO)
    _gl = [l for l in _gp.stdout.splitlines() if l.startswith("GAIT")]
    print(_gl[-1] if _gl else "GAIT err " + (_gp.stdout + _gp.stderr)[-300:])
    if _gl:
        with open(OUT, "a") as f:
            f.write(f"\n> {it}: {_gl[-1]}\n")

# ---- real-run suite (run 20): drift, stopping, launches; the full set every XT_SUITE_FULL_EVERY ----
import json as _json

suite = None
if it % int(os.environ.get("XT_SUITE_EVERY", "0") or 1000000) == 0:
    _args = [] if it % int(os.environ.get("XT_SUITE_FULL_EVERY", "400")) == 0 else ["--quick"]
    if os.environ.get("XT_SUITE_MARGIN"):
        _args.append("--margin")
    _sp = subprocess.run([PY, "scripts/robust_suite.py", EVAL_CK, str(it), run, *_args], capture_output=True, text=True, cwd=REPO)
    _sl = [l for l in _sp.stdout.splitlines() if l.startswith("SUITE")]
    print("\n".join(_sl) if _sl else "SUITE err " + (_sp.stdout + _sp.stderr)[-400:])
    if _sl:
        with open(OUT, "a") as f:
            f.write("\n> " + f"{it}: " + "\n> ".join(_sl) + "\n")
    _sj = os.path.join(run, f"suite_{it}.json")
    if os.path.exists(_sj):
        suite = _json.load(open(_sj))

# ---- best_robust (run 20): keeps top speed, no falls in the suite, least drift ----
if suite is not None:
    _cruise = suite.get("drift_0kg", {}).get("cruise", float("nan"))
    _falls = sum(1 for r in suite.values() if r.get("fell") or "error" in r)
    _dr = [abs(r["y_100m"]) for t, r in suite.items() if t.startswith("drift_") and "y_100m" in r]
    _drift = sum(_dr) / len(_dr) if _dr else float("inf")
    if _cruise == _cruise and _cruise < 5.75:
        print(f"SPEED GUARD: cruise {_cruise:.2f} m/s is below 5.75 (10,100 cruises at 5.92)")
    _d = os.path.join(run, "best_robust")
    _i = os.path.join(_d, "best_info.yaml")
    _p = dict(l.split(": ", 1) for l in open(_i).read().splitlines() if ": " in l) if os.path.exists(_i) else {}
    if _falls == 0 and _cruise >= 5.8 and (not _p or _drift < float(_p["mean_drift_m"])):
        os.makedirs(os.path.join(_d, "params"), exist_ok=True)
        shutil.copy2(os.path.join(run, f"model_{it}.pt"), os.path.join(_d, "model_best.pt"))
        for src, dst in ((f"deploy_model_{it}.yaml", "deploy.yaml"), ("agent.yaml", "agent.yaml")):
            sp_ = os.path.join(run, "params", src)
            if os.path.exists(sp_):
                shutil.copy2(sp_, os.path.join(_d, "params", dst))
        with open(_i, "w") as f:
            f.write(f"checkpoint: model_{it}\ncruise_0kg: {_cruise}\nmean_drift_m: {_drift}\nsuite_falls: {_falls}\n")
        print(f"BEST ROBUST model_{it}: cruise {_cruise:.2f} m/s, mean drift {_drift:.1f} m at 100 m")

# ---- best_balanced: speed, accuracy, sideways, turning together (run 12) ----
bal_txt = "none yet"
try:
    _pc = dict((float(x.split(":")[0]), float(x.split(":")[1])) for x in mpc.group(1).split())
    _acc = 1.0 - sum(abs(c - _pc[c]) / c for c in (1.0, 2.0, 3.0, 4.0, 5.0)) / 5.0
    _lat = min(abs(float(lat_v)) / 0.5, 1.0)
    _yaw = min(abs(float(yaw_v)) / 0.5, 1.0)
    _score = min(top_f, 7.0) / 6.0 + _acc + 0.5 * _lat + 0.5 * _yaw
    _d = os.path.join(run, "best_balanced")
    _i = os.path.join(_d, "best_info.yaml")
    _p = dict(l.split(": ", 1) for l in open(_i).read().splitlines() if ": " in l) if os.path.exists(_i) else {}
    if robust_ok and falls_now <= 0.08 and (not _p or _score > float(_p["score"])):
        os.makedirs(os.path.join(_d, "params"), exist_ok=True)
        shutil.copy2(os.path.join(run, f"model_{it}.pt"), os.path.join(_d, "model_best.pt"))
        for src, dst in ((f"deploy_model_{it}.yaml", "deploy.yaml"), ("agent.yaml", "agent.yaml")):
            sp_ = os.path.join(run, "params", src)
            if os.path.exists(sp_):
                shutil.copy2(sp_, os.path.join(_d, "params", dst))
        _p = {"checkpoint": f"model_{it}", "score": str(_score)}
        with open(_i, "w") as f:
            f.write(f"checkpoint: model_{it}\nscore: {_score}\ntop_speed: {top_f}\naccuracy: {_acc}\nlateral: {lat_v}\nyaw: {yaw_v}\ntraining_top_speed_falls: {falls_now}\n")
    if _p:
        bal_txt = f"{_p['checkpoint']} score {float(_p['score']):.3f}"
    print(f"BALANCED now {_score:.3f} (top {top_f:.2f} acc {_acc:.3f} lat {lat_v} yaw {yaw_v}) | best {bal_txt}")
except Exception as _e:
    print("BALANCED err", _e)

eta = ""
txt = open(LOG, errors="ignore").read()
m = re.findall(r"ETA:\s*([\d:]+)", txt)
if m:
    eta = m[-1]

row = (f"| {it} | {time.strftime('%H:%M')} | {health} | **{top}** | {med} | {wpk} | {lat_v} | {yaw_v} | {last('Train/mean_reward'):.1f} | "
       f"{final('Curriculum/twofold/cap_x'):.1f} | {final('Curriculum/twofold/rho'):.2f} | "
       f"{'yes' if final('Curriculum/twofold/speed_unlocked') > 0.5 else 'no'} | "
       f"{final('Curriculum/twofold/hi_falls'):.3f} | {fall_frac:.3f} | {final('Curriculum/twofold/hi_err'):.2f} | "
       f"{last('Curriculum/twofold/skate_vx'):.2f} | {last('Episode_Reward/stance_leg_push'):.3f} | "
       f"{last('Policy/mean_std'):.2f} | {best_txt} | {bm_txt} | {eta} |")

HDR = f"## {RUN_NAME}"
if HDR not in (open(OUT).read() if os.path.exists(OUT) else ""):
    with open(OUT, "a") as f:
        f.write(f"\n{HDR}\n\nRun folder: `{os.path.relpath(run, REPO)}`\n\n"
                "| Iter | Time | Health | Top speed (m/s) | Median speed | Wheel peak (rad/s) | Lateral vy @0.5 | Yaw wz @0.5 | Reward | Cap (m/s) | rho | Speed unlocked | Top-speed falls | All falls | Top-speed err | Skate-lane vx | Stance push | Action std | Best policy (runner) | Best by measured speed | ETA |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
if not os.path.exists(OUT):
    with open(OUT, "w") as f:
        f.write("# Overnight run: skate_overnight\n\n"
                f"Run folder: `{os.path.relpath(run, REPO)}`  \n"
                "Task TwoFold-Skate, LSTM actor, 4096 envs, 10,000 iterations. Started 23:37.\n\n"
                "| Iter | Time | Health | Top speed (m/s) | Median speed | Wheel peak (rad/s) | Lateral vy @0.5 | Yaw wz @0.5 | Reward | Cap (m/s) | rho | Speed unlocked | Top-speed falls | All falls | Top-speed err | Skate-lane vx | Stance push | Action std | Best policy (runner) | Best by measured speed | ETA |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
with open(OUT, "a") as f:
    f.write(row + "\n")
    for l in fails:
        f.write(f"\n> {it}: {l}\n")
print(row)
print("PERCMD", mpc.group(1) if mpc else "err")
try:
    if float(top) < 4.8:
        print(f"RETENTION WARNING: measured max speed {top} m/s < 4.8 (run 8 reached 4.99)")
        with open(OUT, "a") as f:
            f.write(f"\n> {it}: RETENTION WARNING: measured max speed {top} m/s below 4.8 m/s\n")
except ValueError:
    pass
for l in fails:
    print(l)
