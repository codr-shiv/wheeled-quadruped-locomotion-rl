#!/usr/bin/env python3
"""Measure a checkpoint's top-speed gait and log it to TensorBoard.

    python scripts/gait_probe.py <checkpoint.pt> <iteration> <tb_logdir>

Runs the official simulator (scripts/sim2sim_mujoco_dhav1w.py, unmodified) at a
7 m/s command for 14 s on flat ground, once with no payload and once with 10 kg
(COM +10 cm), and discards the first 6 s. Writes to <tb_logdir>/_gaitprobe at step
<iteration>:

  Gait/cruise_speed_0kg, Gait/cruise_speed_10kg   mean forward speed (m/s)
  Gait/landing_ahead_of_hip_cm_front, _rear       where the wheel lands, in the base frame
  Gait/stance_ms_FL, _FR, _RL, _RR                ground time per stride
  Gait/left_right_stance_diff_ms_front, _rear     |FL-FR| and |RL-RR|
  Gait/no_wheel_down_pct                          time with all four wheels in the air
  Gait/torque_limited_pct_front_thigh, _rear_thigh, _front_calf, _rear_calf
                                                  % of stance the motor was on its torque-speed limit

Landing, stance and limit figures come from the no-payload run. CPU only, so it
does not slow a training run on the GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
LEGS = ("FL", "FR", "RL", "RR")
L_THIGH, L_CALF = 0.25, 0.221
SCENE = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
T_START = 6.0
MAX_GAP_S, MIN_STANCE_S = 0.012, 0.03


def _child(out: str, sim_args: list[str]) -> int:
    """Run the official simulator, recording forward speed and wheel loads at the physics rate."""
    os.chdir(REPO)
    import _contacts
    import mujoco

    log: list[list[float]] = []
    base: list[int] = []
    orig = _contacts.ContactProbe.read

    def read(self, model, data):
        n, t, w = orig(self, model, data)
        if not base:
            base.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base"))
        fwd = data.xmat[base[0]].reshape(3, 3)[:, 0].copy()
        fwd[2] = 0.0
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        log.append([data.time, float(np.dot(data.qvel[:3], fwd)), *n.tolist()])
        return n, t, w

    _contacts.ContactProbe.read = read
    sys.argv = ["sim2sim_mujoco_dhav1w.py", *sim_args]
    import sim2sim_mujoco_dhav1w as sim

    try:
        sim.main()
    finally:
        np.save(out, np.asarray(log))
    return 0


def stances(contact: np.ndarray, dt: float) -> list[np.ndarray]:
    """Index arrays of real stances: gaps under MAX_GAP_S closed, stances under MIN_STANCE_S dropped."""
    c = contact.copy()
    cuts = np.where(np.diff(c.astype(int)) != 0)[0] + 1
    for seg in np.split(np.arange(len(c)), cuts):
        if not c[seg[0]] and len(seg) * dt < MAX_GAP_S and seg[0] > 0 and seg[-1] < len(c) - 1:
            c[seg] = True
    cuts = np.where(np.diff(c.astype(int)) != 0)[0] + 1
    return [s for s in np.split(np.arange(len(c)), cuts)
            if c[s[0]] and len(s) * dt >= MIN_STANCE_S and s[0] > 0 and s[-1] < len(c) - 1]


def analyse(log_path: str, csv_path: str) -> dict[str, float]:
    log = np.load(log_path)
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    n = min(len(log), len(d))
    log, d = log[:n], d[:n]
    keep = log[:, 0] > T_START
    log, d = log[keep], d[keep]
    dt = float(log[1, 0] - log[0, 0])
    res = {"speed": float(log[:, 1].mean())}
    on = log[:, 2:6] > 1.0
    res["no_wheel_pct"] = 100.0 * float((on.sum(axis=1) == 0).mean())
    limited = {k: [] for k in ("thigh", "calf")}
    for i, leg in enumerate(LEGS):
        th, ca = d[f"q_{leg}_thigh_joint"], d[f"q_{leg}_calf_joint"]
        x = -L_THIGH * np.sin(th) - L_CALF * np.sin(th + ca)
        segs = stances(on[:, i], dt)
        res[f"stance_ms_{leg}"] = 1000.0 * dt * float(np.mean([len(s) for s in segs])) if segs else 0.0
        res[f"land_{leg}"] = 100.0 * float(np.mean([x[s[0]] for s in segs])) if segs else float("nan")
        for kind in limited:
            j = f"{leg}_{kind}_joint"
            des, lo, hi = d[f"tau_des_{j}"], d[f"tau_min_{j}"], d[f"tau_max_{j}"]
            sat = (des > hi + 1e-6) | (des < lo - 1e-6)
            limited[kind].append(100.0 * float(sat[on[:, i]].mean()) if on[:, i].any() else 0.0)
    for kind, v in limited.items():
        res[f"limit_front_{kind}"] = float(np.mean(v[:2]))
        res[f"limit_rear_{kind}"] = float(np.mean(v[2:]))
    return res


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return _child(sys.argv[2], sys.argv[3:])
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    ckpt, iteration, logdir = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    from motor_probe import _deploy_for

    tmp = tempfile.mkdtemp(prefix="gaitprobe_")
    base = ["-m", SCENE, "-p", ckpt, "--deploy-cfg", _deploy_for(ckpt), "--cmd-vel", "7", "0", "0",
            "--duration", "14", "--analyze"]
    cases = {"0kg": [], "10kg": ["--payload-kg", "10", "--payload-com-z", "0.10"]}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    procs = {}
    for name, extra in cases.items():
        out = os.path.join(tmp, name)
        procs[name] = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--child", out + ".npy", *base, "--analyze-dir", out, *extra],
            cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = {}
    for name, p in procs.items():
        text, _ = p.communicate()
        out = os.path.join(tmp, name)
        if p.returncode != 0 or not os.path.exists(out + ".npy"):
            print(f"GAIT err {name}: {text[-400:]}")
            return 1
        res[name] = analyse(out + ".npy", os.path.join(out, "timeseries_sim.csv"))
    a, b = res["0kg"], res["10kg"]
    front, rear = np.nanmean([a["land_FL"], a["land_FR"]]), np.nanmean([a["land_RL"], a["land_RR"]])
    tags = {
        "Gait/cruise_speed_0kg": a["speed"], "Gait/cruise_speed_10kg": b["speed"],
        "Gait/landing_ahead_of_hip_cm_front": front, "Gait/landing_ahead_of_hip_cm_rear": rear,
        "Gait/left_right_stance_diff_ms_front": abs(a["stance_ms_FL"] - a["stance_ms_FR"]),
        "Gait/left_right_stance_diff_ms_rear": abs(a["stance_ms_RL"] - a["stance_ms_RR"]),
        "Gait/no_wheel_down_pct": a["no_wheel_pct"],
        "Gait/torque_limited_pct_front_thigh": a["limit_front_thigh"],
        "Gait/torque_limited_pct_rear_thigh": a["limit_rear_thigh"],
        "Gait/torque_limited_pct_front_calf": a["limit_front_calf"],
        "Gait/torque_limited_pct_rear_calf": a["limit_rear_calf"],
        **{f"Gait/stance_ms_{leg}": a[f"stance_ms_{leg}"] for leg in LEGS},
    }
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(os.path.join(logdir, "_gaitprobe"))
    for k, v in tags.items():
        w.add_scalar(k, v, iteration)
    w.close()
    print(f"GAIT cruise {a['speed']:.2f} m/s (10 kg {b['speed']:.2f}) | land ahead of hip front {front:+.1f} rear {rear:+.1f} cm | "
          f"stance FL/FR/RL/RR {a['stance_ms_FL']:.0f}/{a['stance_ms_FR']:.0f}/{a['stance_ms_RL']:.0f}/{a['stance_ms_RR']:.0f} ms | "
          f"no wheel down {a['no_wheel_pct']:.0f}% | torque-limited in stance: front thigh {a['limit_front_thigh']:.0f}%, "
          f"rear thigh {a['limit_rear_thigh']:.0f}%, rear calf {a['limit_rear_calf']:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
