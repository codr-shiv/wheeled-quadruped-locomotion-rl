"""Record MuJoCo videos of a checkpoint in the situations that matter, to see what the policy does.

    python scripts/record_videos.py <run>/model_N.pt [--out DIR] [--only sprint_flat_0kg,spot_turn_05]

Exports the checkpoint like a submission (``scripts/export_cg.py``, forward clamp 7 m/s, turn clamp
2 rad/s, lateral 0.5 m/s), then runs xTerra's MuJoCo driver (``scripts/sim2sim_mujoco_dhav1w.py``,
raw MJCF: legs can collide) with a chase camera for every scenario below, in parallel on the CPU.
Every run starts from the default stance at rest. Writes ``<out>/<scenario>.mp4`` plus the analysis
folder (metrics.json, plots) and ``<out>/README.md`` with a one-line result per video.
Default ``<out>`` = ``<run>/_videos/<N>``.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import cg_goal_probe as probe  # noqa: E402  (scene builders, export args)

PY = sys.executable
# name: (scene, (vx, vy, wz), seconds, payload kg, push (N, start s) or None, what it shows)
SCEN = {
    "stand_rest": ("flat", (0, 0, 0), 6, 0, None, "zero command from the default stance: does it hold still?"),
    "stand_push_10kg": ("flat", (0, 0, 0), 7, 10, (150, 3), "standing with 10 kg, 150 N side push at 3 s"),
    "walk_1ms": ("flat", (1, 0, 0), 8, 0, None, "slow forward 1 m/s from rest"),
    "cruise_3ms": ("flat", (3, 0, 0), 10, 0, None, "3 m/s from rest (rolling limit is 3.4 m/s)"),
    "sprint_flat_0kg": ("flat", (10, 0, 0), 12, 0, None, "full stick (clamped to 7 m/s) from rest, no payload"),
    "sprint_flat_10kg": ("flat", (10, 0, 0), 12, 10, None, "full stick from rest with 10 kg, COM +14 cm"),
    "sprint_uneven": ("uneven", (10, 0, 0), 12, 0, None, "full stick over 6 cm random bumps"),
    "sprint_kerbs_10kg": ("kerbs", (10, 0, 0), 12, 10, None, "full stick over 10 cm kerbs every 4 m, 10 kg"),
    "kerbs_2ms_10kg": ("kerbs", (2, 0, 0), 12, 10, None, "2 m/s over 10 cm kerbs, 10 kg"),
    "spot_turn_05": ("flat", (0, 0, 0.5), 8, 0, None, "spot turn 0.5 rad/s (inside the trained range)"),
    "spot_turn_2": ("flat", (0, 0, 2.0), 8, 0, None, "spot turn 2 rad/s"),
    "turn_3ms_05": ("flat", (3, 0, 0.5), 10, 0, None, "3 m/s with a 0.5 rad/s turn"),
    "sideways_04": ("flat", (0, 0.4, 0), 8, 0, None, "sideways 0.4 m/s"),
    "push_side_3ms_10kg": ("flat", (3, 0, 0), 8, 10, (250, 4), "3 m/s with 10 kg, 250 N side push at 4 s"),
}


def run_one(name: str, final: Path, dep: Path, out: Path, width: int, height: int) -> dict:
    scene, cmd, dur, kg, push, _ = SCEN[name]
    d = out / f"{name}_analysis"
    argv = [PY, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"), "-m", str(probe.scene_path(scene)), "-p", str(final),
            "--deploy-cfg", str(dep), "--cmd-vel", *map(str, cmd), "--duration", str(dur),
            "--video-out", str(out / f"{name}.mp4"), "--video-width", str(width), "--video-height", str(height),
            "--cam-distance", "3.0", "--analyze", "--analyze-dir", str(d), "--no-csv"]
    if kg:
        argv += ["--payload-kg", str(kg), "--payload-com-z", "0.14"]
    if push:
        argv += ["--push-force-n", str(push[0]), "--push-dir", "0", "1", "0", "--push-start-s", str(push[1]),
                 "--push-dur-s", "0.1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MUJOCO_GL="egl", PYTHONPATH=str(REPO))
    r = subprocess.run(argv, cwd=REPO, env=env, capture_output=True, text=True, timeout=3600)
    try:
        m = json.load(open(d / "metrics.json"))
    except (OSError, ValueError):
        return {"error": (r.stderr or r.stdout)[-300:]}
    st, tr = m.get("stability", {}), m.get("tracking", {})
    return {"fell": bool(st.get("fell")), "fell_at_s": st.get("fell_at_s"),
            "vx_mean": round(float(tr.get("achieved_vx_mean", 0.0)), 2),
            "vy_mean": round(float(tr.get("achieved_vy_mean", 0.0)), 2),
            "wz_mean": round(float(tr.get("achieved_wz_mean", 0.0)), 2),
            "roll_max_deg": round(57.3 * float(st.get("roll_abs_max", 0.0)), 1),
            "pitch_max_deg": round(57.3 * float(st.get("pitch_abs_max", 0.0)), 1),
            "self_contact_frac": (m.get("self_collision") or {}).get("steps_frac")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default=None, help="comma-separated scenario names")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=450)
    a = ap.parse_args()
    n = int(re.search(r"model_(\d+)\.pt$", a.ckpt.name).group(1))
    out = a.out or a.ckpt.parent / "_videos" / str(n)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONPATH=str(REPO))
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(a.ckpt), "--out", str(out / "export"),
                    *probe.EXPORT_ARGS], cwd=REPO, env=env, check=True, capture_output=True)
    names = a.only.split(",") if a.only else list(SCEN)
    for k in {SCEN[x][0] for x in names}:
        probe.scene_path(k)
    final, dep = out / "export/final.pt", out / "export/deploy.yaml"
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {x: ex.submit(run_one, x, final, dep, out, a.width, a.height) for x in names}
        res = {x: f.result() for x, f in futs.items()}
    lines = [f"# Videos of {a.ckpt} (iteration {n})", "",
             "Exported like a submission (forward clamp 7 m/s, turn clamp 2 rad/s, lateral 0.5 m/s); xTerra's MuJoCo "
             "driver, raw MJCF. Every run starts at rest in the default stance.", "",
             "| Video | What it shows | Result |", "|---|---|---|"]
    for x in names:
        r = res[x]
        if "error" in r:
            txt = f"ERROR: {r['error']}"
        else:
            txt = (("**FELL** at %.1f s; " % r["fell_at_s"]) if r["fell"] and r["fell_at_s"] is not None
                   else ("**FELL**; " if r["fell"] else "")) + \
                  f"vx {r['vx_mean']} m/s, vy {r['vy_mean']}, yaw rate {r['wz_mean']} rad/s, " \
                  f"max roll {r['roll_max_deg']} deg, max pitch {r['pitch_max_deg']} deg"
        lines.append(f"| [{x}.mp4]({x}.mp4) | {SCEN[x][5]} | {txt} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
