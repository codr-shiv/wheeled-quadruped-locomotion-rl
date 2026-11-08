#!/usr/bin/env python3
"""Measure how hard each motor type works at top speed and log it to TensorBoard.

    python scripts/motor_probe.py <checkpoint.pt> <iteration> <tb_logdir> [--vx 6.0]

Runs one CPU MuJoCo rollout (scripts/sim2sim_mujoco_dhav1w.py --analyze) on flat
ground at a straight forward command (default 6 m/s) for 10 s, discards the
first 3 s (acceleration), and writes to <tb_logdir>/_motorprobe at step
<iteration>, for each motor type (hip, thigh, calf, wheel; averaged over the
four legs):

  Motors/<type>/speed_pct_of_no_load   95th-percentile |joint speed| as % of the
                                       motor's no-load speed (100 % = no torque left)
  Motors/<type>/torque_rms_pct         RMS torque as % of the motor's torque limit
  Motors/<type>/time_at_limit_pct      % of time the requested torque is beyond what
                                       the motor's torque-speed curve allows
  Motors/<type>/power_share_pct        share of the robot's total |mechanical power|
                                       (who does the work)

plus

  Motors/calf/near_stop_pct            % of time a calf is within 0.1 rad of a hard stop
  Motors/test/forward_speed            mean forward speed (body frame) in the window
  Motors/test/sideways_drift_m         |world sideways displacement| after the run

CPU only, so it does not slow a training run on the GPU. Limits are read from
the rollout's own metrics (deploy.yaml / the actuator model), never set here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ("hip", "thigh", "calf", "wheel")
LEGS = ("FL", "FR", "RL", "RR")


def _deploy_for(ckpt: str) -> str:
    folder = os.path.dirname(ckpt)
    m = re.search(r"model_(\d+)\.pt$", ckpt)
    pinned = os.path.join(folder, "params", f"deploy_model_{m.group(1)}.yaml") if m else ""
    if pinned and os.path.exists(pinned):
        return pinned
    params = os.path.join(folder, "params", "deploy.yaml")
    return params if os.path.exists(params) else os.path.join(folder, "deploy.yaml")  # next to an export


def probe(ckpt: str, vx: float, duration: float = 10.0, transient: float = 3.0) -> dict:
    out = tempfile.mkdtemp(prefix="motorprobe_")
    r = subprocess.run(
        [sys.executable, "scripts/sim2sim_mujoco_dhav1w.py",
         "-m", "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml",
         "-p", ckpt, "--deploy-cfg", _deploy_for(ckpt), "--cmd-vel", str(vx), "0", "0",
         "--duration", str(duration), "--analyze", "--analyze-dir", out],
        cwd=REPO, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    ts, mj = os.path.join(out, "timeseries_sim.csv"), os.path.join(out, "metrics.json")
    if r.returncode != 0 or not os.path.exists(ts):
        raise RuntimeError((r.stdout + r.stderr)[-800:])
    pj = json.load(open(mj))["per_joint"]
    d = np.genfromtxt(ts, delimiter=",", names=True)
    w = d[d["t"] > transient]

    def col(name):
        return w[name]

    power = {t: 0.0 for t in TYPES}
    res = {}
    for t in TYPES:
        sp, tq, sat = [], [], []
        for leg in LEGS:
            j = f"{leg}_{t}_joint"
            dq, tau = col(f"dq_{j}"), col(f"tau_app_{j}")
            des, lo, hi = col(f"tau_des_{j}"), col(f"tau_min_{j}"), col(f"tau_max_{j}")
            sp.append(np.percentile(np.abs(dq), 95) / pj[j]["no_load_speed"])
            tq.append(np.sqrt(np.mean(tau ** 2)) / pj[j]["tau_limit"])
            sat.append(np.mean((des > hi + 1e-6) | (des < lo - 1e-6)))
            power[t] += float(np.mean(np.abs(tau * dq)))
        res[f"Motors/{t}/speed_pct_of_no_load"] = 100.0 * float(np.mean(sp))
        res[f"Motors/{t}/torque_rms_pct"] = 100.0 * float(np.mean(tq))
        res[f"Motors/{t}/time_at_limit_pct"] = 100.0 * float(np.mean(sat))
    total = sum(power.values()) or 1.0
    for t in TYPES:
        res[f"Motors/{t}/power_share_pct"] = 100.0 * power[t] / total
    near = []
    for leg in LEGS:
        j = f"{leg}_calf_joint"
        lo, hi = pj[j]["joint_range"]
        q = col(f"q_{j}")
        near.append(np.mean(np.minimum(q - lo, hi - q) < 0.1))
    res["Motors/calf/near_stop_pct"] = 100.0 * float(np.mean(near))
    m = re.search(r"displacement=\(([-\d.]+), ([-\d.]+)\)m", r.stdout + r.stderr)
    res["Motors/test/sideways_drift_m"] = abs(float(m.group(2))) if m else float("nan")
    vcols = [n for n in d.dtype.names if n in ("vx_b", "base_vx", "lin_vel_b_x", "v_x")]
    if vcols:
        res["Motors/test/forward_speed"] = float(np.mean(col(vcols[0])))
    else:
        vs = re.findall(r"t=([\d.]+) h=[\d.]+ vel=\[([-\d.]+),", r.stdout + r.stderr)
        v = [float(x) for tt, x in vs if float(tt) > transient]
        res["Motors/test/forward_speed"] = float(np.mean(v)) if v else float("nan")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("iteration", type=int)
    ap.add_argument("logdir")
    ap.add_argument("--vx", type=float, default=6.0)
    a = ap.parse_args()
    res = probe(os.path.abspath(a.ckpt), a.vx)
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(os.path.join(a.logdir, "_motorprobe"))
    for k, v in res.items():
        w.add_scalar(k, v, a.iteration)
    w.close()
    print("MOTORS " + " ".join(
        f"{t}: speed {res[f'Motors/{t}/speed_pct_of_no_load']:.0f}% torque {res[f'Motors/{t}/torque_rms_pct']:.0f}% "
        f"limit {res[f'Motors/{t}/time_at_limit_pct']:.0f}% power {res[f'Motors/{t}/power_share_pct']:.0f}% |"
        for t in TYPES)
        + f" calf near stop {res['Motors/calf/near_stop_pct']:.0f}% | v {res['Motors/test/forward_speed']:.2f}"
        + f" drift {res['Motors/test/sideways_drift_m']:.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
