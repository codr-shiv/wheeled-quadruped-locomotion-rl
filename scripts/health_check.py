"""Health check for a training run at a given iteration.

python health_check.py <run_dir> <stdout_log> <iteration>

Checks: log errors / NaN-guard events, curriculum + reward metrics, the
checkpoint for that iteration (finite weights, LSTM present), export_final.py
+ --check, and that the evaluator loads it with actions equal to final.pt.
Prints PASS/FAIL lines; exit code 1 on any FAIL.
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/home/robotics/miniconda3/envs/dhav/bin/python"
run_dir, log, it = sys.argv[1], sys.argv[2], int(sys.argv[3])
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL", msg)


txt = open(log, errors="ignore").read()
for pat in ("Traceback", "CUDA out of memory", "Error:", "NAN-GUARD", "nan"):
    n = len(re.findall(pat, txt)) if pat != "nan" else len(re.findall(r"\bnan\b", txt))
    if n:
        (fail if pat != "nan" else print)(f"log contains {pat!r} x{n}" + ("" if pat != "nan" else " (info: nan in logged means)"))

# latest iteration block metrics
blocks = txt.split("Learning iteration ")
last = blocks[-1] if len(blocks) > 1 else ""
def metric(name):
    m = re.search(rf"{re.escape(name)}:\s*(-?[\d.]+(?:e-?\d+)?)", last)
    return float(m.group(1)) if m else float("nan")
keys = ["mean reward", "mean episode length", "mean value loss", "mean surrogate loss", "mean action std", "twofold/cap_x", "twofold/rho", "twofold/hi_falls",
        "twofold/hi_err", "Iteration time", "touchdown_slip", "position_progress",
        "cost_of_transport"]
vals = {k: metric(k) for k in keys}
print("iter block:", last.split("/")[0].strip()[:6], {k: v for k, v in vals.items() if not np.isnan(v)})
for k, v in vals.items():
    if not np.isfinite(v) and k in last:
        fail(f"metric {k} not finite")
if vals["mean value loss"] > 1e3:
    fail(f"value loss exploding: {vals['mean value loss']}")
if vals["mean action std"] > 3.0:
    fail(f"action std runaway: {vals['mean action std']}")
if metric("twofold/speed_unlocked") < 0.5 and vals["twofold/cap_x"] > 2.0 + 1e-6:
    fail(f"speed lock broken: cap_x {vals['twofold/cap_x']} while speed_unlocked is 0")

# checkpoint
ck = os.path.join(run_dir, f"model_{it}.pt")
if not os.path.exists(ck):
    cands = sorted(glob.glob(os.path.join(run_dir, "model_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    ck = cands[-1] if cands else None
if ck is None:
    fail("no checkpoint")
else:
    sd = torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]
    bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v).all()]
    if bad:
        fail(f"non-finite actor weights: {bad[:4]}")
    if not any(k.startswith("rnn.") for k in sd):
        fail("checkpoint has no rnn.* weights (not an LSTM actor)")
    std = sd.get("distribution.std_param")
    if std is not None:
        print(f"action std legs {std[[i for i in range(16) if i % 4 != 3]].mean():.3f} wheels {std[[3,7,11,15]].mean():.3f}")
    if not os.path.exists(os.path.join(run_dir, "params", f"deploy_{os.path.basename(ck)[:-3]}.yaml")):
        fail("no pinned deploy yaml for checkpoint")
    out = f"/tmp/claude-1000/-home-robotics-xterra-high-speed-challenge/98fa7bcd-7f6f-42e7-be22-70dcbbbe8df1/scratchpad/hc_export/final_{it}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run([PY, "scripts/export_final.py", "--out", out, ck, "--keep-deploy-range"], cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0 or "matches eager" not in r.stdout:
        fail("export failed: " + (r.stdout + r.stderr)[-400:])
    r = subprocess.run([PY, "scripts/export_final.py", "--check", out, "--keep-deploy-range"], cwd=REPO, capture_output=True, text=True)
    if "[OK]" not in r.stdout or "(1, 16)" not in r.stdout:
        fail("export --check failed: " + r.stdout[-300:])
    code = f"""
import sys, torch, yaml
sys.path.insert(0, 'scripts')
import sim2sim_mujoco_dhav1w as drv
cfg = yaml.safe_load(open('{run_dir}/params/deploy.yaml'))
k1, p1, n1, h1 = drv._build_torch_policy('{ck}', deploy_cfg=cfg)
k2, p2, n2, h2 = drv._build_torch_policy('{out}', deploy_cfg=cfg)
x = torch.randn(8, 360)
with torch.no_grad():
    d = (p1.act_inference(x) - p2(x)).abs().max().item()
print('EVALDIFF', d, n1, h1)
"""
    r = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"EVALDIFF (\S+) (\d+) (\d+)", r.stdout)
    if not m or float(m.group(1)) > 1e-5 or m.group(2) != "60" or m.group(3) != "6":
        fail("evaluator load mismatch: " + (r.stdout + r.stderr)[-400:])
    else:
        print("export + check + evaluator load OK, ckpt", os.path.basename(ck))

print("RESULT", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
