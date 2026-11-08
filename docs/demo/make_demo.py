#!/usr/bin/env python3
"""Record a captioned demo video of a trained DHAV-Hy policy, plus a metrics table.

    python docs/demo/make_demo.py <run>/model_N.pt [--out docs/demo] [--quick] [--workers 3]

Every clip goes through xTerra's own sim2sim driver (``scripts/sim2sim_mujoco_dhav1w.py``):
the same MuJoCo model, actuator model and ``deploy.yaml`` contract as the official evaluator.
MuJoCo physics runs on the CPU; frames are rendered on the NVIDIA GPU (GLFW + PRIME offload, needs a
desktop session) or, with ``--render cpu``, with OSMesa software GL.

Writes, in ``--out``:
  demo_<run>_<ckpt>.mp4      all scenarios, captioned with command and measured values
  metrics_<run>_<ckpt>.csv   one row per scenario
  metrics_<run>_<ckpt>.md    the same, as a readable table, plus the dash summary
Each scenario's metrics come from the driver's per-step trace (forward speed, height, pitch)
and its analytics (cost of transport, self-collisions, roll), after a start-up settle window.

``deploy.yaml``: the driver reads ``params/deploy.yaml`` next to the checkpoint. Pass
``--deploy-cfg`` to use another one (e.g. the per-checkpoint ``params/deploy_model_N.yaml``).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
DRIVER = REPO / "scripts" / "sim2sim_mujoco_dhav1w.py"

# name, caption, scene token, (vx, vy, wz), duration s, settle s, extra driver args
SCENARIOS = [
    ("01_stand", "Stand still (zero command)", "flat", (0.0, 0.0, 0.0), 4, 1.0, []),
    ("02_dash", "Dash from standing: step command 5.0 m/s", "flat", (5.0, 0.0, 0.0), 10, 4.0, []),
    ("03_fwd_1", "Forward 1.0 m/s", "flat", (1.0, 0.0, 0.0), 6, 2.5, []),
    ("04_fwd_2", "Forward 2.0 m/s", "flat", (2.0, 0.0, 0.0), 7, 3.0, []),
    ("05_back_1", "Backward 1.0 m/s", "flat", (-1.0, 0.0, 0.0), 6, 2.5, []),
    ("06_turn", "Turn in place 0.5 rad/s", "flat", (0.0, 0.0, 0.5), 6, 2.0, []),
    ("07_turn_at_speed", "Drive 2.0 m/s while turning 0.5 rad/s", "flat", (2.0, 0.0, 0.5), 8, 3.0, []),
    ("08_lateral", "Sideways 0.5 m/s", "flat", (0.0, 0.5, 0.0), 6, 2.0, []),
    ("09_push", "2.0 m/s + 250 N side push for 0.1 s at t=4 s", "flat", (2.0, 0.0, 0.0), 8, 3.0,
     ["--push-force-n", "250", "--push-dir", "0", "1", "0", "--push-start-s", "4", "--push-dur-s", "0.1"]),
    ("10_payload", "2.0 m/s carrying 10 kg (COM +0.14 m)", "flat", (2.0, 0.0, 0.0), 8, 3.0,
     ["--payload-kg", "10", "--payload-com-z", "0.14"]),
    ("11_uneven", "Uneven ground (10 cm bumps) at 1.5 m/s", "uneven:0.10", (1.5, 0.0, 0.0), 8, 3.0, []),
]
QUICK = {"01_stand", "02_dash", "07_turn_at_speed", "09_push"}
STEP_RE = re.compile(
    r"ps=\d+ t=([\d.]+) h=([\d.]+) vel=\[([-\d.]+),([-\d.]+)\] yaw_rate=([-\d.]+)")


def _scene_path(token: str) -> Path:
    import _scene_builder as sb
    return sb.resolve_scene(token)


def render_env(render: str) -> dict:
    """Subprocess env for the renderer. Physics and policy inference stay on the CPU either way.

    gpu: GLFW on the X display with NVIDIA PRIME offload (renders on the discrete GPU; without the
         two __NV/__GLX variables a hybrid laptop renders on the integrated GPU instead).
    cpu: OSMesa software rendering (no display or GPU needed, much slower).
    """
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if render == "gpu":
        env.update(MUJOCO_GL="glfw", PYGLFW_LIBRARY_VARIANT="x11",
                   __NV_PRIME_RENDER_OFFLOAD="1", __GLX_VENDOR_LIBRARY_NAME="nvidia")
        env.pop("WAYLAND_DISPLAY", None)  # force the X11 (XWayland) path
        env.pop("PYOPENGL_PLATFORM", None)
    else:
        env.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    return env


def record(policy: Path, deploy: Path | None, sc, clip_dir: Path, width: int, height: int,
           render: str = "gpu") -> dict:
    name, caption, scene, (vx, vy, wz), dur, settle, extra = sc
    out = clip_dir / f"{name}.mp4"
    res = {"scenario": name, "caption": caption, "scene": scene,
           "cmd_vx": vx, "cmd_vy": vy, "cmd_wz": wz, "duration_s": dur}
    with tempfile.TemporaryDirectory(prefix="demo_") as tmp:
        trace = Path(tmp) / "trace.csv"
        adir = Path(tmp) / "analysis"
        cmd = [sys.executable, str(DRIVER), "--model", str(_scene_path(scene)), "--policy", str(policy),
               "--cmd-vel", str(vx), str(vy), str(wz), "--duration", str(dur),
               "--video-out", str(out), "--video-width", str(width), "--video-height", str(height),
               "--trace-out", str(trace),
               # --analyze builds the contact probes a standalone rollout needs; keep it light.
               "--analyze", "--analyze-dir", str(adir), "--analyze-settle", str(settle),
               "--no-csv", "--plot-format", "none", "--no-analyze-rewards", *extra]
        if deploy is not None:
            cmd += ["--deploy-cfg", str(deploy)]
        env = render_env(render)
        r = subprocess.run(["nice", "-n", "10", *cmd], cwd=REPO, capture_output=True, text=True, env=env)
        res["ok"] = r.returncode == 0 and out.exists()
        if not res["ok"]:
            res["error"] = (r.stderr or r.stdout)[-600:]
            return res
        _trace_metrics(trace, settle, res)
        _stdout_metrics(r.stdout, settle, res)
        mfile = next(adir.rglob("metrics.json"), None) if adir.exists() else None
        if mfile is not None:
            _analytics_metrics(json.loads(mfile.read_text()), res)
    return res


def _trace_metrics(trace: Path, settle: float, res: dict) -> None:
    with open(trace) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["base_x"]) for r in rows])
    z = np.array([float(r["base_z"]) for r in rows])
    v = np.array([float(r["vfwd_body"]) for r in rows])
    pitch = np.array([float(r["pitch_deg"]) for r in rows])
    wheel = np.array([float(r["mean_wheel_speed"]) for r in rows])  # mean |wheel joint speed|
    late = t >= settle
    res["wheel_rim_mean"] = float(wheel[late].mean() * 0.086)  # wheel ground speed if not slipping
    res["vx_mean"] = float(v[late].mean())
    res["height_min"] = float(z.min())
    res["height_mean"] = float(z[late].mean())
    res["pitch_max_deg"] = float(np.abs(pitch).max())
    res["fell"] = bool(z.min() < 0.2 or np.abs(pitch).max() > 70.0)
    # Peak speed sustained over 1 s, distance, and time to reach 90% of it (the dash).
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    k = max(1, int(round(1.0 / dt)))
    if len(v) >= k:
        roll = np.convolve(v, np.ones(k) / k, mode="valid")
        res["vx_peak_1s"] = float(roll.max())
        # First time the 1 s average reaches 90% of the peak, counted at the window's end.
        hit = np.nonzero(roll >= 0.9 * res["vx_peak_1s"])[0]
        res["t_to_90pct_s"] = float(t[hit[0] + k - 1] - t[0]) if len(hit) else float("nan")
    res["distance_m"] = float(x[-1] - x[0])


def _stdout_metrics(stdout: str, settle: float, res: dict) -> None:
    rows = [tuple(map(float, m.groups())) for m in STEP_RE.finditer(stdout)]
    if not rows:
        return
    a = np.array(rows)  # t, h, vx, vy, yaw_rate
    late = a[a[:, 0] >= settle]
    if len(late):
        res["vy_mean"] = float(late[:, 3].mean())
        res["yaw_rate_mean"] = float(late[:, 4].mean())


def _find(d, *keys):
    """First value of any key, searched recursively through nested dicts."""
    if isinstance(d, dict):
        for k in keys:
            if k in d and not isinstance(d[k], dict):
                return d[k]
        for v in d.values():
            hit = _find(v, *keys)
            if hit is not None:
                return hit
    return None


def _analytics_metrics(m: dict, res: dict) -> None:
    cot = _find(m, "mech_cot", "cot")
    if cot is not None:
        res["cot"] = float(cot)
    sc = m.get("self_collision") if isinstance(m, dict) else None
    res["self_collision_frac"] = float(sc.get("steps_frac", 0.0)) if isinstance(sc, dict) else 0.0
    roll = _find(m, "roll_abs_max")  # radians, after the settle window
    if roll is not None:
        res["roll_max_deg"] = float(math.degrees(roll))


def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def caption(frames, lines, bad):
    from PIL import Image, ImageDraw, ImageFont
    try:
        big, small = ImageFont.load_default(size=20), ImageFont.load_default(size=16)
    except TypeError:
        big = small = ImageFont.load_default()
    out = []
    for f in frames:
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([0, 0, im.width, 64], fill=(0, 0, 0, 160))
        d.text((12, 6), lines[0], font=big, fill=(255, 255, 255))
        d.text((12, 36), lines[1], font=small, fill=(255, 120, 120) if bad else (170, 230, 170))
        out.append(np.asarray(im))
    return out


def measured_line(r: dict) -> str:
    parts = [f"vx {_fmt(r.get('vx_mean'))} m/s"]
    if r["cmd_vy"]:
        parts.append(f"vy {_fmt(r.get('vy_mean'))} m/s")
    if r["cmd_wz"]:
        parts.append(f"yaw {_fmt(r.get('yaw_rate_mean'))} rad/s")
    if r["scenario"] == "02_dash":
        parts.append(f"peak(1 s) {_fmt(r.get('vx_peak_1s'))} m/s, {_fmt(r.get('distance_m'), 1)} m in {r['duration_s']} s")
    parts.append(f"min height {_fmt(r.get('height_min'))} m")
    if r.get("fell"):
        parts.append("FELL")
    return "measured: " + "   ".join(parts)


def write_tables(results, out_csv: Path, out_md: Path, title: str) -> None:
    keys = ["scenario", "caption", "scene", "cmd_vx", "cmd_vy", "cmd_wz", "vx_mean", "vy_mean",
            "yaw_rate_mean", "vx_peak_1s", "t_to_90pct_s", "distance_m", "height_min", "height_mean",
            "pitch_max_deg", "roll_max_deg", "cot", "self_collision_frac", "fell", "ok"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    lines = [f"# Demo metrics: {title}", "",
             "Recorded with xTerra's sim2sim driver (MuJoCo, same actuator model and deploy.yaml as the "
             "official evaluator). Means exclude each scenario's start-up settle window.", "",
             "| Scenario | Command (vx, vy, wz) | Measured vx | vy | yaw rate | Min height | Max roll | CoT | Self-coll. | Fell |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if not r.get("ok"):
            lines.append(f"| {r['caption']} | - | FAILED | | | | | | | |")
            continue
        lines.append(
            f"| {r['caption']} | ({r['cmd_vx']}, {r['cmd_vy']}, {r['cmd_wz']}) | {_fmt(r.get('vx_mean'))} | "
            f"{_fmt(r.get('vy_mean'))} | {_fmt(r.get('yaw_rate_mean'))} | {_fmt(r.get('height_min'))} m | "
            f"{_fmt(r.get('roll_max_deg'), 1)} deg | "
            f"{_fmt(r.get('cot'))} | {_fmt(r.get('self_collision_frac'))} | {'yes' if r.get('fell') else 'no'} |")
    dash = next((r for r in results if r["scenario"] == "02_dash" and r.get("ok")), None)
    if dash:
        lines += ["", "## Dash from standing (step command 5.0 m/s)", "",
                  f"- peak speed sustained over 1 s: **{_fmt(dash.get('vx_peak_1s'))} m/s**",
                  f"- time to reach 90% of that: {_fmt(dash.get('t_to_90pct_s'))} s",
                  f"- distance covered in {dash['duration_s']} s: {_fmt(dash.get('distance_m'), 1)} m",
                  f"- max pitch {_fmt(dash.get('pitch_max_deg'), 1)} deg, fell: {'yes' if dash.get('fell') else 'no'}"]
    out_md.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="model_N.pt (or a TorchScript final.pt with its deploy.yaml)")
    ap.add_argument("--deploy-cfg", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "demo")
    ap.add_argument("--quick", action="store_true", help=f"only {sorted(QUICK)}")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--render", choices=("gpu", "cpu"), default="gpu",
                    help="gpu: GLFW + NVIDIA PRIME offload (needs a desktop session, DISPLAY set); "
                         "cpu: OSMesa software rendering")
    a = ap.parse_args()

    policy = a.checkpoint.resolve()
    if not policy.is_file():
        raise SystemExit(f"no such checkpoint: {policy}")
    tag = f"{policy.parent.name}_{policy.stem}"
    a.out.mkdir(parents=True, exist_ok=True)
    clips = Path(tempfile.mkdtemp(prefix="demo_clips_"))
    scs = [s for s in SCENARIOS if not a.quick or s[0] in QUICK]
    for s in scs:  # build terrain scenes once, before the parallel workers
        _scene_path(s[2])

    t0 = time.time()
    print(f"[demo] {len(scs)} scenarios, {a.workers} workers, {a.width}x{a.height}, render={a.render} -> {a.out}")
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(
            lambda s: record(policy, a.deploy_cfg, s, clips, a.width, a.height, a.render), scs))
    print(f"[demo] rollouts done in {time.time() - t0:.0f} s")

    import imageio.v2 as iio2
    import imageio.v3 as iio3
    video = a.out / f"demo_{tag}.mp4"
    writer = iio2.get_writer(video, fps=25, codec="libx264", quality=6, macro_block_size=16)
    for r in results:
        if not r.get("ok"):
            print(f"  {r['scenario']}: FAILED\n{r.get('error', '')}")
            continue
        l1 = f"{tag}  |  {r['caption']}"
        l2 = measured_line(r)
        for fr in caption(iio3.imread(clips / f"{r['scenario']}.mp4"), [l1, l2], bool(r.get("fell"))):
            writer.append_data(fr)
        print(f"  {r['scenario']:<17} {l2}")
    writer.close()
    write_tables(results, a.out / f"metrics_{tag}.csv", a.out / f"metrics_{tag}.md", tag)
    print(f"[demo] wrote {video} ({video.stat().st_size / 1e6:.1f} MB) and metrics_{tag}.csv/.md "
          f"in {time.time() - t0:.0f} s total")
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
