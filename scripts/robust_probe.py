#!/usr/bin/env python3
"""Test a policy at high speed under randomisation and on 10 cm kerbs; log to TensorBoard.

    python scripts/robust_probe.py <policy.pt> <iteration> <tb_logdir>

The worlds are fixed, so results from different checkpoints can be compared:

  * High speed, randomised (flat ground, 12 s): commands 5.5 and 6.5 m/s, each
    with six worlds (payload 10-12 kg, COM offset up to +-7 cm in xy and +14 cm
    in z, friction 0.3-1.2, one 250 N push for 0.1 s).
  * 10 cm kerbs (14 s): a kerb every 6 m across the path, at 2, 4 and 5.5 m/s,
    with the worst-case payload (12 kg, COM +7/-7/+14 cm, friction 0.6).

Writes to <tb_logdir>/_robustprobe at step <iteration>:

  Robust/falls_highspeed   falls in the high-speed randomised worlds (out of 12)
  Robust/falls_kerb        falls on the kerbs (out of 3)
  Robust/speed_highspeed   mean forward speed in those worlds (m/s)
  Robust/drift_highspeed   mean |sideways displacement| over 12 s (m)
  Robust/max_tilt_deg      worst roll or pitch in any run (a fall is 70 deg)

Prints a line starting with ROBUST. CPU only. Uses the simulator copy in
scripts/dev/, so the official evaluation scripts are not involved.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
XMLS = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls"
SIM = REPO / "scripts/dev/sim2sim_dr.py"
WORKERS = 8

# payload kg, com z, com x, com y, friction, push direction, push time
WORLDS = (
    (10.0, 0.05, 0.03, -0.03, 1.00, (0, 1, 0), 4.0),
    (12.0, 0.14, 0.07, -0.07, 0.50, (0, 1, 0), 6.0),
    (10.0, 0.05, -0.07, 0.07, 1.00, (0, -1, 0), 8.0),
    (12.0, 0.14, -0.07, 0.07, 0.50, (0, -1, 0), 4.0),
    (11.0, 0.10, 0.05, 0.05, 0.30, (1, 0, 0), 5.0),
    (11.0, 0.02, -0.05, -0.05, 1.20, (-1, 0, 0), 7.0),
)
KERB_WORLD = ("--payload-kg", "12", "--payload-com-z", "0.14", "--payload-com-xy", "0.07", "-0.07",
              "--wheel-friction", "0.6")


def _deploy_for(ckpt: str) -> str:
    folder = os.path.dirname(ckpt)
    m = re.search(r"model_(\d+)\.pt$", ckpt)
    pinned = os.path.join(folder, "params", f"deploy_model_{m.group(1)}.yaml") if m else ""
    if pinned and os.path.exists(pinned):
        return pinned
    params = os.path.join(folder, "params", "deploy.yaml")
    return params if os.path.exists(params) else os.path.join(folder, "deploy.yaml")


def _kerb_scene(path: Path) -> None:
    text = (XMLS / "scene_flat.xml").read_text()
    h = float(os.environ.get("XT_KERB_H", "0.10"))  # margin runs use 0.12
    boxes = "".join(
        f'    <geom name="curb{i}" type="box" pos="{4 + 6 * i} 0 {h / 2}" size="0.25 4 {h / 2}" rgba="0.6 0.3 0.3 1"/>\n'
        for i in range(12)
    )
    path.write_text(text.replace("</worldbody>", boxes + "  </worldbody>"))


def _run(job: tuple) -> dict:
    tag, scene, ckpt, deploy, vx, duration, extra, out = job
    d = os.path.join(out, tag)
    cmd = [sys.executable, str(SIM), "-m", str(scene), "-p", ckpt, "--deploy-cfg", deploy,
           "--cmd-vel", str(vx), "0", "0", "--duration", str(duration),
           "--analyze", "--analyze-dir", d, *extra]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": str(REPO / "scripts")}
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    metrics = os.path.join(d, "metrics.json")
    if not os.path.exists(metrics):
        raise RuntimeError(f"{tag}: {(r.stdout + r.stderr)[-500:]}")
    st = json.load(open(metrics))["stability"]
    m = re.search(r"displacement=\(([-\d.]+), ([-\d.]+)\)m", r.stdout + r.stderr)
    return {"tag": tag, "fell": bool(st["fell"]), "tilt": max(st["roll_abs_max"], st["pitch_abs_max"]),
            "x": float(m.group(1)) if m else float("nan"), "y": float(m.group(2)) if m else float("nan"),
            "duration": duration}


def probe(ckpt: str) -> dict:
    deploy = _deploy_for(ckpt)
    out = tempfile.mkdtemp(prefix="robustprobe_")
    fd, scene_tmp = tempfile.mkstemp(prefix="scene_kerb_", suffix=".xml", dir=XMLS)
    os.close(fd)
    scene = Path(scene_tmp)
    try:
        _kerb_scene(scene)
        flat = XMLS / "scene_flat.xml"
        jobs = []
        for vx in (5.5, 6.5):
            for i, (kg, z, x, y, mu, push, t) in enumerate(WORLDS):
                extra = ["--payload-kg", str(kg), "--payload-com-z", str(z), "--payload-com-xy", str(x), str(y),
                         "--wheel-friction", str(mu), "--push-force-n", "250", "--push-dir", *map(str, push),
                         "--push-start-s", str(t), "--push-dur-s", "0.1"]
                jobs.append((f"hs_{vx}_{i}", flat, ckpt, deploy, vx, 12, extra, out))
        for vx in (2.0, 4.0, 5.5):
            jobs.append((f"kerb_{vx}", scene, ckpt, deploy, vx, 14, list(KERB_WORLD), out))
        with ThreadPoolExecutor(WORKERS) as ex:
            rows = list(ex.map(_run, jobs))
    finally:
        scene.unlink(missing_ok=True)
    hs = [r for r in rows if r["tag"].startswith("hs_")]
    kerb = [r for r in rows if r["tag"].startswith("kerb_")]
    alive = [r for r in hs if not r["fell"]]
    return {
        "Robust/falls_highspeed": float(sum(r["fell"] for r in hs)),
        "Robust/falls_kerb": float(sum(r["fell"] for r in kerb)),
        "Robust/speed_highspeed": (sum(r["x"] / r["duration"] for r in alive) / len(alive)) if alive else float("nan"),
        "Robust/drift_highspeed": (sum(abs(r["y"]) for r in alive) / len(alive)) if alive else float("nan"),
        "Robust/max_tilt_deg": math.degrees(max(r["tilt"] for r in rows if not r["fell"])) if any(not r["fell"] for r in rows) else float("nan"),
        "n_highspeed": float(len(hs)),
        "n_kerb": float(len(kerb)),
    }


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    ckpt, it, logdir = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    res = probe(ckpt)
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(os.path.join(logdir, "_robustprobe"))
    for k, v in res.items():
        if k.startswith("Robust/"):
            w.add_scalar(k, v, it)
    w.close()
    print(f"ROBUST falls highspeed {res['Robust/falls_highspeed']:.0f}/{res['n_highspeed']:.0f} "
          f"kerb {res['Robust/falls_kerb']:.0f}/{res['n_kerb']:.0f} | "
          f"speed {res['Robust/speed_highspeed']:.2f} drift {res['Robust/drift_highspeed']:.1f} m "
          f"max tilt {res['Robust/max_tilt_deg']:.0f} deg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
