"""Health check for a TwoFold-Gait training run at one checkpoint.

    python scripts/health_check.py <run_dir> <stdout_log> <iteration> <out_dir>

Checks, printing PASS / FAIL lines (exit 1 on any FAIL):
  * the training log: tracebacks, CUDA OOM, NaN-guard events;
  * the latest iteration block: value loss, action std (legs and wheels separately),
    and that the speed lock holds (cap_x <= 2.0 m/s until speed_unlocked);
  * the checkpoint: finite weights, the stock MLP actor (360 -> ... -> 16), a pinned
    params/deploy_model_N.yaml;
  * two exports into <out_dir>: net/final.pt (the network alone) and hh/final.pt
    (with the heading hold), each with --check, and that the official evaluator loads
    the checkpoint and net/final.pt with identical actions.
CPU only.
"""

import glob
import os
import re
import subprocess
import sys

import numpy as np
import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
run_dir, log, it, out_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL", msg)


txt = open(log, errors="ignore").read() if os.path.exists(log) else ""
for pat in ("Traceback", "CUDA out of memory"):
    n = txt.count(pat)
    if n:
        fail(f"log contains {pat!r} x{n}")
# The NaN guard zeroes the value and resets that robot as a time-out. In gait_v1 and gait_v2 every
# event was the critic's wheel contact force on the stairs column, with the robot itself in an
# ordinary state (a sensor value, not a physics blow-up), about one robot per 80 iterations.
# Those are reported; any other term is a failure. The guard prints its first 20 events only.
guard = re.findall(r"\[NAN-GUARD\] step \d+ term (\S+):", txt)
if guard:
    print(f"nan-guard resets x{len(guard)} (first 20 printed): " + ", ".join(sorted(set(guard))))
other = sorted({g for g in guard if g != "critic/foot_contact_forces"})
if other:
    fail(f"NaN guard fired on {other}")

blocks = txt.split("Learning iteration ")
last = blocks[-1] if len(blocks) > 1 else ""


def metric(name):
    m = re.search(rf"{re.escape(name)}:\s*(-?[\d.]+(?:e-?\d+)?)", last, re.IGNORECASE)
    return float(m.group(1)) if m else float("nan")


vals = {k: metric(k) for k in ("Mean value loss", "Mean action std", "twofold/cap_x", "twofold/speed_unlocked")}
if vals["Mean value loss"] > 1e3:
    fail(f"value loss exploding: {vals['Mean value loss']}")
sys.path.insert(0, REPO)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT  # noqa: E402

if GAIT.curriculum.rho_first and vals["twofold/speed_unlocked"] < 0.5 and vals["twofold/cap_x"] > 2.0 + 1e-6:
    fail(f"speed lock broken: cap_x {vals['twofold/cap_x']} while speed_unlocked is 0")

ck = os.path.join(run_dir, f"model_{it}.pt")
if not os.path.exists(ck):
    fail(f"no checkpoint model_{it}.pt")
    print("RESULT FAIL")
    sys.exit(1)
sd = torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]
bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v).all()]
if bad:
    fail(f"non-finite actor weights: {bad[:4]}")
if any(k.startswith("rnn.") for k in sd):
    fail("checkpoint has rnn.* weights: this task uses the stock MLP actor")
w = [v for k, v in sd.items() if k.endswith("weight") and v.dim() == 2]
# README 8: the 60-d frame and the 16-d action are fixed, the history length is ours (deploy.yaml).
_dep = os.path.join(run_dir, "params", f"deploy_model_{it}.yaml")
_hist = int((yaml.safe_load(open(_dep)) or {}).get("history_size", 6)) if os.path.exists(_dep) else 6
if not w or w[0].shape[1] != 60 * _hist or w[-1].shape[0] != 16:
    fail(f"actor is not {60 * _hist} -> 16 ({_hist} frames per deploy.yaml): {[tuple(x.shape) for x in w]}")
std = sd.get("distribution.std_param")
if std is not None:
    legs, wheels = std[[i for i in range(16) if i % 4 != 3]].mean().item(), std[[3, 7, 11, 15]].mean().item()
    print(f"action std legs {legs:.3f} wheels {wheels:.3f}")
    if legs > 1.5 or wheels > 1.9:
        fail(f"action std near the cap: legs {legs:.2f} wheels {wheels:.2f}")
if not os.path.exists(os.path.join(run_dir, "params", f"deploy_model_{it}.yaml")):
    fail("no pinned deploy yaml for this checkpoint")

# hh/: the deployed form. gait_v2 policies get DriftHold (heading error in the wheel slots, plus the
# PI hold and the deploy-only extras the config names); older ones get the PI heading hold alone.
for kind, extra in (("net", []), ("hh", ["--drift-hold"] if GAIT.drift.heading_obs else ["--heading-hold"])):
    out = os.path.join(out_dir, kind, "final.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run([PY, "scripts/export_final.py", ck, "--out", out, "--keep-deploy-range", *extra],
                       cwd=REPO, capture_output=True, text=True, env=ENV)
    if r.returncode != 0 or not os.path.exists(out):
        fail(f"export {kind} failed: " + (r.stdout + r.stderr)[-400:])
        continue
    r = subprocess.run([PY, "scripts/export_final.py", "--check", out], cwd=REPO, capture_output=True, text=True, env=ENV)
    if "[OK]" not in r.stdout or "(1, 16)" not in r.stdout:
        fail(f"export --check {kind} failed: " + (r.stdout + r.stderr)[-300:])

net = os.path.join(out_dir, "net", "final.pt")
if os.path.exists(net):
    code = f"""
import sys, torch, yaml
sys.path.insert(0, 'scripts')
import sim2sim_mujoco_dhav1w as drv
cfg = yaml.safe_load(open({os.path.join(run_dir, 'params', f'deploy_model_{it}.yaml')!r}))
k1, p1, n1, h1 = drv._build_torch_policy({ck!r}, deploy_cfg=cfg)
k2, p2, n2, h2 = drv._build_torch_policy({net!r}, deploy_cfg=cfg)
x = torch.randn(8, 60 * h1)
with torch.no_grad():
    d = (p1.act_inference(x) - p2(x)).abs().max().item()
print('EVALDIFF', d, n1, h1)
"""
    r = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True, env=ENV)
    m = re.search(r"EVALDIFF (\S+) (\d+) (\d+)", r.stdout)
    if not m or float(m.group(1)) > 1e-5 or m.group(2) != "60" or m.group(3) != str(_hist):
        fail("evaluator load mismatch: " + (r.stdout + r.stderr)[-400:])
    else:
        print(f"export net + hh, --check and evaluator load OK, model_{it}")

print("RESULT", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
