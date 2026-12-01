"""TensorBoard view of the end-to-end pipeline: ONE continuous run, ONE chart per curve.

Every 2 minutes (``--loop 120``):
  * training scalars of every stage run (logs/pipeline/state.json -> run_dirs) are copied into
    logs/tensorboard/pipeline with a CONTINUOUS x axis: stage k starts where stage k-1 ended (warm starts reset the
    iteration counter, so the raw runs would overlap). A ``Pipeline/stage`` curve marks the stage (0..6);
  * every gate (logs/pipeline/<stage>/gates/<N>/) becomes ``Gate/...`` curves at the same x: Terrain.py falls and mean
    speed per schedule, flat top speed at 0 / 10 kg (speed probe and audit), yaw / turn tracking, audit pass count,
    CoT, CG offset, latency falls (S5+);
  * a custom-scalars layout with exactly one chart per curve (CUSTOM SCALARS tab), grouped by category, each title
    saying which direction is good.

    python train/eval/tb_sync.py [--loop 120]
    tensorboard --logdir logs/tensorboard --port 6006
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PIPE = REPO / "logs" / "pipeline"
OUT = REPO / "logs" / "tensorboard" / "pipeline"
CURSOR = OUT / "_cursor.json"
STAGES = ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V", "S4F", "S4C", "S5", "S6")   # pipeline order; S4S..S4C (slopes, speed, fine-tune, std; 2026-11-30) follow S4, S5 / S6 are archived
SKIP = ("/std/dim_", "/time", "Perf/collection_time", "Perf/learning_time")

HINT = {
    "Train/mean_reward": "UP", "Train/mean_episode_length": "UP toward 1000 (20 s)",
    "Loss/value": "stable (jump at S1 start = fall penalty appears)", "Loss/surrogate": "near 0",
    "Loss/entropy": "slowly DOWN", "Loss/symmetry": "DOWN", "Loss/anchor": "small (S2+)",
    "Loss/learning_rate": "stable", "Policy/mean_std": "slowly DOWN, no blow-up",
    "Curriculum/command_levels/lin_vel_x_max": "UP: commanded speed cap (3.44 S0, 5.5 S1+)",
    "Curriculum/command_levels/lin_vel_y_max": "UP to 1.0", "Curriculum/command_levels/ang_vel_z_max": "UP to 1.5",
    "Curriculum/command_levels/band_x_rel_err": "DOWN, < 0.20 to promote the cap",
    "Curriculum/command_levels/band_x_level_err": "DOWN, < 0.20", "Curriculum/command_levels/x_demotions": "FLAT",
    "Curriculum/terrain_levels/mean": "UP then plateau", "Curriculum/terrain_levels/max": "UP",
    "Metrics/twist/error_vel_xy": "DOWN", "Metrics/twist/error_vel_yaw": "DOWN",
    "Pipeline/stage": "stage index (S0..S4 = 0..4, S4S 5, S4T 6, S4V 7, S4F 8, S4C 9)", "Perf/total_fps": "flat",
    "Gate/terrain_falls_total": "DOWN (best_s2 raw flipped-braking bar: 31/288 = 10.8 %)",
    "Gate/terrain_fall_rate": "DOWN", "Gate/audit_pass": "UP (best_s2: 283/307)",
    "Gate/turn_3mps_yaw_err": "DOWN (best_s2 0.243)",
}


# Only these curves are written (user: "only the important graphs"). Gate curves appear after each gate; ADR and
# latency curves only in the stages that have them.
IMPORTANT = (
    # speed
    "Curriculum/command_levels/lin_vel_x_max",
    "Gate/max_speed_mps/top_speed_0kg", "Gate/max_speed_mps/top_speed_10kg",
    "Gate/flat_speed_mps/cmd5.5_0kg", "Gate/flat_speed_mps/cmd5.5_10kg",
    "Gate/terrain_mean_speed_mps/cruise55", "Gate/terrain_mean_speed_mps/stopgo", "Gate/terrain_mean_speed_mps/steer4",
    # stability / safety
    "Gate/terrain_falls_total", "Gate/terrain_fall_rate", "Gate/min_self_clearance_m", "Gate/latency/lat40_falls",
    "Episode_Termination/fell_over", "Episode_Termination/base_contact", "Episode_Termination/self_collision",
    "Episode_Termination/time_out",
    # tracking / deployability
    "Gate/turn_3mps_yaw_err", "Gate/yaw_rate_radps/yaw_+1_mu1.6", "Gate/audit_pass", "Gate/cot/top_speed_0kg",
    "Metrics/twist/error_vel_xy", "Metrics/twist/error_vel_yaw",
    # learning progress
    "Train/mean_reward", "Train/mean_episode_length", "Curriculum/terrain_levels/mean",
    "Curriculum/command_levels/lin_vel_y_max", "Curriculum/command_levels/ang_vel_z_max",
    "Curriculum/command_levels/band_x_rel_err", "Curriculum/xt_adr/entropy", "Curriculum/loop_latency/total_ms_mean",
    "Episode_Reward/fall_penalty",
    # training health
    "Loss/value", "Policy/mean_std", "Pipeline/stage",
)


def hint(tag: str, vals: list[float]) -> str:
    if tag in HINT:
        return HINT[tag]
    if tag.startswith("Episode_Termination/"):
        return "UP (good end)" if "time_out" in tag else "DOWN"
    if tag.startswith("Episode_Reward/"):
        m = sum(vals) / max(len(vals), 1)
        return "UP toward 0 (penalty)" if m < 0 else "UP"
    if tag.startswith("Curriculum/xt_adr/") and tag.endswith("_hi"):
        return "UP to its limit"
    if tag.startswith("Curriculum/xt_adr/") and tag.endswith("_lo"):
        return "DOWN to its limit"
    name = tag.lower().replace("terrain", "")           # "terrain" contains "err": never match it as an error tag
    if "/cot/" in name or name.startswith("cot") or "_cot" in name:   # cost of transport, before "speed" (cot/top_speed_*)
        return "DOWN"
    if "fall" in name or "err" in name or "cg_off" in name:
        return "DOWN"
    if "speed" in name or "cruise" in name or "vx" in name:
        return "UP"
    return "info"


def _scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out: dict[str, list[tuple[int, float]]] = {}
    for f in sorted(run_dir.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags().get("scalars", []):
            if t not in IMPORTANT:
                continue
            # NaN = "not available yet" (e.g. the top-band error before the cap reaches 3.44): leave a gap
            out.setdefault(t, []).extend((e.step, e.value) for e in ea.Scalars(t) if math.isfinite(e.value))
    return out


def _gate_scalars(gdir: Path) -> dict[str, float]:
    s: dict[str, float] = {}
    try:
        g = json.load(open(gdir / "gate.json"))
    except Exception:  # noqa: BLE001
        return s
    if not g.get("runs") or g.get("invalid"):   # broken evaluator (0 Terrain runs): not a measurement
        return s
    s["Gate/terrain_falls_total"] = g.get("falls", math.nan)
    if g.get("runs"):
        s["Gate/terrain_fall_rate"] = g["falls"] / g["runs"]
    for sc, v in (g.get("per_scen") or {}).items():
        s[f"Gate/terrain_falls/{sc}"] = v.get("falls", math.nan)
        s[f"Gate/terrain_mean_speed_mps/{sc}"] = v.get("v_mean", math.nan)
        s[f"Gate/terrain_trips_per_min/{sc}"] = v.get("trips_per_min", math.nan)
    if "audit_pass" in g:
        s["Gate/audit_pass"] = g["audit_pass"]
    if g.get("turn_yaw_err") is not None:
        s["Gate/turn_3mps_yaw_err"] = g["turn_yaw_err"]
    for k in ("lat40_falls", "lat20_20_falls"):
        if k in g:
            s[f"Gate/latency/{k}"] = g[k]
    try:
        for r in json.load(open(gdir / "speedprobe.json")):
            s[f"Gate/flat_speed_mps/cmd{r['v_cmd']:g}_{int(r['kg'])}kg"] = r["vx_mean"]
    except Exception:  # noqa: BLE001
        pass
    try:
        res = json.load(open(gdir / "audit" / "audit.json"))["results"]
        for sc in ("top_speed_0kg", "top_speed_10kg", "fwd_5mps", "fwd_4mps"):
            if sc in res:
                s[f"Gate/max_speed_mps/{sc}"] = res[sc]["vx_mean"]
                if res[sc].get("cot_mech") is not None:
                    s[f"Gate/cot/{sc}"] = res[sc]["cot_mech"]
                if res[sc].get("cg_off_p95_m") is not None:
                    s[f"Gate/cg_offset_p95_m/{sc}"] = res[sc]["cg_off_p95_m"]
        for sc in ("yaw_+1_mu0.4", "yaw_+1_mu1", "yaw_+1_mu1.6", "yaw_-1_mu1.6", "turn_3mps_0.8"):
            if sc in res:
                s[f"Gate/yaw_rate_radps/{sc}"] = abs(res[sc]["wz_mean"])
        for sc in ("push_moving_1mps", "push_moving_3mps", "push_moving_5mps", "stand_push_corner10kg"):
            if sc in res:
                s[f"Gate/push_fell/{sc}"] = float(bool(res[sc].get("fell")))
        s["Gate/audit_scenarios_fell"] = float(sum(bool(r.get("fell")) for r in res.values()))
        s["Gate/min_self_clearance_m"] = min(r.get("min_self_clear_m", 1.0) for r in res.values())
    except Exception:  # noqa: BLE001
        pass
    return {k: v for k, v in s.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def _stage_runs() -> list[tuple[str, list[Path], int | None]]:
    try:
        st = json.load(open(PIPE / "state.json"))["stages"]
    except Exception:  # noqa: BLE001
        return []
    out = []
    order = [t for s in STAGES for t in st if t == s or t.startswith(s + "_")]
    for tag in order:
        dirs = [Path(d) for d in st[tag].get("run_dirs", []) if Path(d).exists()]
        # an adopted offline run (run_pipeline.adopt) counts only up to the checkpoint the stage used
        cut = int(st[tag]["adopted"]["upto"]) if st[tag].get("adopted") else None
        if dirs:
            out.append((tag, dirs, cut))
    return out


# Every (re)start resets all environments, so the per-episode statistics of a run segment start from very short
# episodes and need ~40-50 iterations to recover (2026-11-29: episode length 13.7, 37, 60 ... 736 at +40 after EVERY
# resume and stage start; reward 1.8 ... 112). Those windows drew vertical lines to the axis. They are skipped for
# episode statistics only; the previous segment holds the real values for the same iterations. The very first segment
# of S0 (true learning from scratch) is kept.
SEGMENT_WARMUP = 50
_NOT_EPISODE = ("Loss/", "Policy/", "Perf/", "Curriculum/", "Pipeline/", "Gate/")


def _episode_stat(tag: str) -> bool:
    return not tag.startswith(_NOT_EPISODE)


def sync() -> int:
    from torch.utils.tensorboard import SummaryWriter

    OUT.mkdir(parents=True, exist_ok=True)
    cur = json.load(open(CURSOR)) if CURSOR.exists() else {"written": {}, "gates": [], "tags": []}
    # TensorBoard points cannot be replaced: if any synced gate.json changed or vanished (a re-run gate), rebuild all
    sig = cur.get("gate_sig", {})
    for gid, m in sig.items():
        f = PIPE / gid.split("/")[0] / "gates" / gid.split("/")[1] / "gate.json"
        if not f.exists() or f.stat().st_mtime != m:
            shutil.rmtree(OUT, ignore_errors=True)
            OUT.mkdir(parents=True)
            cur = {"written": {}, "gates": [], "tags": []}
            sig = {}
            break
    w = SummaryWriter(str(OUT))
    offset, n_new, tags = 0, 0, set(cur["tags"])
    for tag, dirs, cut in _stage_runs():
        sk = STAGES.index(tag.split("_", 1)[0])
        merged: dict[str, dict[int, float]] = {}
        for k, d in enumerate(dirs):         # resumed runs continue the iteration count
            sc = _scalars(d)
            if cut is not None:
                sc = {t: [(it, v) for it, v in pts if it <= cut] for t, pts in sc.items()}
            start = min((it for pts in sc.values() for it, _ in pts), default=0)
            for t, pts in sc.items():
                if not (sk == 0 and k == 0) and _episode_stat(t):
                    pts = [(it, v) for it, v in pts if it >= start + SEGMENT_WARMUP]
                merged.setdefault(t, {}).update(dict(pts))
        last_it = max((max(v) for v in merged.values() if v), default=0)
        for t, pts in merged.items():
            key = f"{tag}|{t}"
            done = cur["written"].get(key, -1)
            for it in sorted(pts):
                if it > done:
                    w.add_scalar(t, pts[it], offset + it)
                    n_new += 1
            if pts:
                cur["written"][key] = max(pts)
            tags.add(t)
        done = cur["written"].get(f"{tag}|Pipeline/stage", -1)
        for it in range(done + 1, last_it + 1, 10):
            w.add_scalar("Pipeline/stage", sk, offset + it)
        cur["written"][f"{tag}|Pipeline/stage"] = last_it
        tags.add("Pipeline/stage")
        for g in sorted((PIPE / tag / "gates").glob("*"), key=lambda p: int(p.name) if p.name.isdigit() else -1):
            gid = f"{tag}/{g.name}"
            if not g.name.isdigit() or gid in cur["gates"] or not (g / "gate.json").exists():
                continue
            for t, v in ((t, v) for t, v in _gate_scalars(g).items() if t in IMPORTANT):
                w.add_scalar(t, v, offset + int(g.name))
                tags.add(t)
                n_new += 1
            cur["gates"].append(gid)
            sig[gid] = (g / "gate.json").stat().st_mtime
        offset += last_it + 1
    w.flush()
    w.close()
    if set(cur["tags"]) != tags:
        _write_layout(sorted(tags))
    cur["tags"] = sorted(tags)
    cur["gate_sig"] = sig
    json.dump(cur, open(CURSOR, "w"))
    return n_new


ORDER = ("Gate", "Curriculum", "Episode_Termination", "Train", "Metrics", "Episode_Reward", "Loss", "Policy",
         "Episode_Metrics", "Pipeline", "Perf")


def _write_layout(tags: list[str]) -> None:
    """Custom-scalars layout: one category per prefix (speed categories first), one chart per tag."""
    import re
    import shutil

    from torch.utils.tensorboard import SummaryWriter

    def cat_of(t):
        p = t.split("/")
        if p[0] in ("Gate", "Curriculum") and len(p) > 2:
            return f"{p[0]}: {p[1]}"
        return p[0]

    def rank(c):
        head = c.split(":")[0]
        pri = 0 if c.startswith(("Gate: max_speed", "Gate: flat_speed", "Gate: terrain_mean_speed")) else 1
        return (pri, ORDER.index(head) if head in ORDER else 99, c)

    cats: dict[str, list[str]] = {}
    for t in tags:
        cats.setdefault(cat_of(t), []).append(t)
    layout = {c: {f"{t}  [{hint(t, [])}]": ["Multiline", [f"^{re.escape(t)}$"]] for t in sorted(cats[c])}
              for c in sorted(cats, key=rank)}
    d = OUT.parent / "_layout"
    shutil.rmtree(d, ignore_errors=True)     # one layout file, rewritten when tags change
    lw = SummaryWriter(str(d))
    lw.add_custom_scalars(layout)
    lw.close()


def _re(t: str) -> str:
    import re

    return re.escape(t)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0, help="seconds between syncs (0 = once)")
    a = ap.parse_args()
    while True:
        try:
            n = sync()
            print(f"{time.strftime('%H:%M:%S')} synced {n} new points", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{time.strftime('%H:%M:%S')} sync error: {e!r}", flush=True)
        if not a.loop:
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    raise SystemExit(main())
