#!/usr/bin/env python3
"""High-speed demo video of a trained DHAV-Hy policy (stride-roll), rendered on the GPU.

    python docs/demo/make_highspeed_video.py <run>/model_N.pt [--out docs/demo] [--workers 3]

Same recording path as ``make_demo.py`` (xTerra's sim2sim driver: the official evaluator's MuJoCo
model, actuator model and deploy.yaml contract), with high-speed scenarios and camera angles that
show the legs. Each caption gives the body speed AND the wheels' rim speed (wheel speed x 0.086 m):
the difference is what the leg strokes add, since rolling alone tops out at 3.44 m/s.

Scenarios:
  dash from standing (5.0 m/s step command), side view;
  steady 4.0 / 5.0 / 5.5 m/s from side, three-quarter and rear-chase views;
  a 1/3-speed slow-motion replay of the 5.0 m/s stride (a 4-5 Hz stride is ~5 frames at 25 fps).

Writes ``highspeed_<run>_<ckpt>.mp4`` and ``highspeed_metrics_<run>_<ckpt>.md`` in ``--out``.
Rendering: ``--render gpu`` (default; GLFW + NVIDIA PRIME offload, needs the desktop session) or
``--render cpu`` (OSMesa, slow).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_demo as md  # noqa: E402

SIDE = ["--cam-azimuth", "90", "--cam-distance", "2.6", "--cam-elevation", "-8"]
SIDE_CLOSE = ["--cam-azimuth", "90", "--cam-distance", "1.9", "--cam-elevation", "-5"]
THREE_Q = ["--cam-azimuth", "135", "--cam-distance", "2.8", "--cam-elevation", "-15"]
CHASE = ["--cam-azimuth", "20", "--cam-distance", "3.0", "--cam-elevation", "-15"]

# name, caption, scene, (vx, vy, wz), duration s, settle s, extra driver args (camera)
SCENARIOS = [
    ("01_dash", "Dash from standing: step command 5.0 m/s (side view)", "flat", (5.0, 0.0, 0.0), 12, 4.0, SIDE),
    ("02_v4", "Steady 4.0 m/s command (side view, close)", "flat", (4.0, 0.0, 0.0), 8, 3.0, SIDE_CLOSE),
    ("03_v5", "Steady 5.0 m/s command (three-quarter view)", "flat", (5.0, 0.0, 0.0), 8, 3.0, THREE_Q),
    ("04_v55", "Steady 5.5 m/s command (rear chase view)", "flat", (5.5, 0.0, 0.0), 8, 3.0, CHASE),
]
SLOWMO = ("03_v5", 4.0, 6.0, 3)  # scenario, from t, to t, slow-down factor (the clearest stride)


def line(r: dict) -> str:
    vx, rim = r.get("vx_mean"), r.get("wheel_rim_mean")
    parts = [f"body {md._fmt(vx)} m/s (peak 1 s {md._fmt(r.get('vx_peak_1s'))})",
             f"wheel rim {md._fmt(rim)} m/s"]
    if vx is not None and rim is not None:
        parts.append(f"legs add ~{vx - rim:+.2f} m/s")
    if r["scenario"] == "01_dash":
        parts.append(f"{md._fmt(r.get('distance_m'), 1)} m in {r['duration_s']} s")
    if r.get("fell"):
        parts.append("FELL")
    return "   ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--deploy-cfg", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=md.REPO / "docs" / "demo")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--render", choices=("gpu", "cpu"), default="gpu")
    a = ap.parse_args()

    policy = a.checkpoint.resolve()
    if not policy.is_file():
        raise SystemExit(f"no such checkpoint: {policy}")
    tag = f"{policy.parent.name}_{policy.stem}"
    a.out.mkdir(parents=True, exist_ok=True)
    clips = Path(tempfile.mkdtemp(prefix="hs_clips_"))
    md._scene_path("flat")

    t0 = time.time()
    print(f"[hs-video] {len(SCENARIOS)} scenarios, {a.workers} workers, {a.width}x{a.height}, render={a.render}")
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(
            lambda s: md.record(policy, a.deploy_cfg, s, clips, a.width, a.height, a.render), SCENARIOS))
    print(f"[hs-video] rollouts done in {time.time() - t0:.0f} s")

    import imageio.v2 as iio2
    import imageio.v3 as iio3
    video = a.out / f"highspeed_{tag}.mp4"
    writer = iio2.get_writer(video, fps=25, codec="libx264", quality=7, macro_block_size=16)
    by_name = {}
    for r in results:
        if not r.get("ok"):
            print(f"  {r['scenario']}: FAILED\n{r.get('error', '')}")
            continue
        frames = iio3.imread(clips / f"{r['scenario']}.mp4")
        by_name[r["scenario"]] = (r, frames)
        for fr in md.caption(frames, [f"{tag}  |  {r['caption']}", line(r)], bool(r.get("fell"))):
            writer.append_data(fr)
        print(f"  {r['scenario']:<8} {line(r)}")
    name, t_a, t_b, k = SLOWMO
    if name in by_name:
        r, frames = by_name[name]
        seg = frames[int(t_a * 25):int(t_b * 25)]
        cap = [f"{tag}  |  SLOW MOTION x1/{k}: {r['caption']}",
               "diagonal pairs (FL+RR, FR+RL) sweep back in stance while the wheels keep rolling"]
        for fr in md.caption(seg, cap, False):
            for _ in range(k):
                writer.append_data(fr)
    writer.close()

    md_lines = [f"# High-speed demo: {tag}", "",
                "Recorded with xTerra's sim2sim driver (the official evaluator's MuJoCo path). "
                "Rim speed = mean wheel speed x 0.086 m; body minus rim is what the legs add "
                "(rolling alone tops out at 3.44 m/s).", "",
                "| Scenario | Command | Body vx (mean) | Peak 1 s | Wheel rim | Legs add | Min height | Fell |",
                "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if not r.get("ok"):
            continue
        add = (r["vx_mean"] - r["wheel_rim_mean"]) if r.get("vx_mean") is not None else None
        md_lines.append(
            f"| {r['caption']} | {r['cmd_vx']} m/s | {md._fmt(r.get('vx_mean'))} | {md._fmt(r.get('vx_peak_1s'))} | "
            f"{md._fmt(r.get('wheel_rim_mean'))} | {md._fmt(add)} | {md._fmt(r.get('height_min'))} m | "
            f"{'yes' if r.get('fell') else 'no'} |")
    (a.out / f"highspeed_metrics_{tag}.md").write_text("\n".join(md_lines) + "\n")
    print(f"[hs-video] wrote {video} ({video.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
