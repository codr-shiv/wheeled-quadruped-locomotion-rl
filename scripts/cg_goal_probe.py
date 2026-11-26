"""MuJoCo goal checks for the one-shot CG run (CPU, alongside training).

Every ``--every`` iterations each new checkpoint is exported exactly like a submission
(``scripts/export_cg.py``, forward clamp ``VX_MAX``) and run in xTerra's MuJoCo driver
(``scripts/sim2sim_mujoco_dhav1w.py``; the raw MJCF, so legs DO collide here) on:

    flat_0kg      10 m/s command (clamped to VX_MAX), flat, no payload       -> top speed, CoT
    flat_10kg     same with 10 kg, COM +14 cm                                  -> top speed with payload
    uneven_0kg    same on 6 cm random bumps (60 m x 60 m)                      -> top speed on rough ground
    kerbs_10kg    same over full-width 10 cm kerbs every 4 m, 10 kg            -> top speed over obstacles
    turn_spot     2 rad/s spot turn                                            -> yaw ratio
    turn_fast     5 m/s + 0.5 rad/s                                            -> yaw ratio at speed
    push_side     3 m/s, 10 kg, 250 N x 0.1 s sideways at 4 s                  -> push survival
    stand_push    standing, 10 kg, 150 N x 0.1 s sideways at 3 s               -> requirement 5 (stable stance)

xTerra deployability gate (review meet 2026-11-24) before ranking: no fall in any scenario, both pushes
survived, no physical self-contact, base height within 6 cm of stance on flat, mean hip abduction
<= 0.15 rad, spot-turn yaw ratio >= 0.9 and 0.8 at speed. Score of a gated checkpoint = mean of the
flat 0 kg / 10 kg top speeds - 0.3 x flat CoT. The best one is copied to ``--best-dir``.

After every check the forward-cap ceiling (best flat 0 kg top speed of the last 3 checks, floored at
the saved best, + 0.5 m/s, rounded to 0.25) is written to ``--ceiling-file``; training reads it
through ``XT_CAP_CEILING_FILE`` so the speed cap cannot run far ahead of what the robot reaches.

Results: ``<run>/_goal/<N>.json`` and TensorBoard scalars ``Goal/*`` in ``<run>/goal_tb``.

    python scripts/cg_goal_probe.py check <run>/model_N.pt
    python scripts/cg_goal_probe.py watch <runs_root> [--glob '*oneshot*'] [--every 200]
        [--ceiling-file F] [--best-dir D]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
XMLS = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls"
VX_MAX = 7.0
EXPORT_ARGS = ["--vx-min", "-2.0", "--vx-max", str(VX_MAX), "--vy-max", "0.5", "--wz-max", "2.0",
               "--ax", "3.0", "--ax-down", "3.0"]
# Top-speed scenarios (``ramp``): a second export whose command shaper rises at RAMP_AX m/s^2 (0 -> 7 m/s
# over 14 s), and "speed" = the best 1 s mean forward speed before any fall. An instant full stick asks a
# policy trained to a lower cap for speeds it has never seen; it tips over and the old last-3-s mean read
# 0, which pulled the cap ceiling down (v2 run 2, 2026-11-24).
RAMP_AX = 0.5
RAW_EXPORT_ARGS = ["--vx-min", "-2.0", "--vx-max", str(VX_MAX), "--vy-max", "2.0", "--wz-max", "2.0",
                   "--ax", "100", "--ax-down", "100"]
RAMP_EXPORT_ARGS = [x if x != "3.0" or EXPORT_ARGS[i - 1] != "--ax" else str(RAMP_AX)
                    for i, x in enumerate(EXPORT_ARGS)]
STANCE_H = 0.44049
SCEN = {
    "flat_0kg": dict(scene="flat", cmd=(10.0, 0.0, 0.0), dur=16.0, kg=0.0, ramp=True),
    "flat_10kg": dict(scene="flat", cmd=(10.0, 0.0, 0.0), dur=16.0, kg=10.0, ramp=True),
    "uneven_0kg": dict(scene="uneven", cmd=(10.0, 0.0, 0.0), dur=16.0, kg=0.0, ramp=True),
    "kerbs_10kg": dict(scene="kerbs", cmd=(10.0, 0.0, 0.0), dur=16.0, kg=10.0, ramp=True),
    "kerbs_2ms_10kg": dict(scene="kerbs", cmd=(2.0, 0.0, 0.0), dur=12.0, kg=10.0),
    # full stick through the submission's own command shaper (3 m/s^2): the fall check for top speed. The ramp
    # scenarios above sweep the command to 7 m/s on purpose and always end past the policy's limit, so their
    # falls are not counted (2026-11-25: they kept "falls" > 0, so no best model was ever saved)
    "sprint_flat": dict(scene="flat", cmd=(10.0, 0.0, 0.0), dur=12.0, kg=0.0),
    "turn_spot": dict(scene="flat", cmd=(0.0, 0.0, 2.0), dur=8.0, kg=0.0),
    "turn_spot_05": dict(scene="flat", cmd=(0.0, 0.0, 0.5), dur=8.0, kg=0.0),
    "sideways_04": dict(scene="flat", cmd=(0.0, 0.4, 0.0), dur=8.0, kg=0.0),
    "turn_fast": dict(scene="flat", cmd=(5.0, 0.0, 0.5), dur=10.0, kg=0.0),
    "push_side": dict(scene="flat", cmd=(3.0, 0.0, 0.0), dur=8.0, kg=10.0, push=(250.0, 4.0)),
    "stand_push": dict(scene="flat", cmd=(0.0, 0.0, 0.0), dur=6.0, kg=10.0, push=(150.0, 3.0)),
    # turning while moving (user 2026-11-26): 1 rad/s at 2 m/s, through the deploy shaper (counts as a fall check)
    "turn_2ms_1rad": dict(scene="flat", cmd=(2.0, 0.0, 1.0), dur=10.0, kg=0.0),
    # ``raw``: no command shaper (an instant step, sideways not clamped). Diagnostics only, never counted in falls
    # or roll: the 10,100-12,100 branch drove backwards on these while every shaped check looked fine.
    "raw_step_4": dict(scene="flat", cmd=(4.0, 0.0, 0.0), dur=8.0, kg=0.0, raw=True),
    "raw_side_10": dict(scene="flat", cmd=(0.0, 1.0, 0.0), dur=8.0, kg=0.0, raw=True),
}


# --------------------------------------------------------------------------- scenes
def scene_path(kind: str) -> Path:
    sys.path.insert(0, str(REPO / "scripts"))
    import _scene_builder as sb

    if kind == "flat":
        p = XMLS / "scene_flat.xml"
        if not p.exists():
            sb.write_scene(sb.build_flat_scene(), "scene_flat.xml")
        return p
    if kind == "uneven":
        p = XMLS / "scene_probe_uneven.xml"
        if not p.exists():
            sb.write_scene(sb.build_uneven_scene(noise_height=0.06, half_extent=30.0, spacing=0.8, seed=3),
                           p.name)
        return p
    if kind == "kerbs":
        p = XMLS / "scene_probe_kerbs.xml"
        if not p.exists():
            bars = "\n".join(
                f'    <geom name="kerb_{i}" type="box" size="0.15 3.0 0.05" pos="{3.0 + 4.0 * i:.2f} 0 0.05"'
                f' material="stair" contype="1" conaffinity="1"/>' for i in range(20))
            flat = sb.build_flat_scene()
            sb.write_scene(flat.replace("  </worldbody>\n", bars + "\n  </worldbody>\n")
                           .replace("dhav1w_flat", "dhav1w_probe_kerbs"), p.name)
        return p
    raise ValueError(kind)


# --------------------------------------------------------------------------- one rollout
def run_one(name: str, final: Path, dep: Path, out: Path) -> dict:
    import csv

    s = SCEN[name]
    if s.get("ramp"):
        final, dep = final.parent.parent / "export_ramp" / final.name, dep.parent.parent / "export_ramp" / dep.name
    elif s.get("raw"):
        final, dep = final.parent.parent / "export_raw" / final.name, dep.parent.parent / "export_raw" / dep.name
    d = out / name
    argv = [PY, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"), "-m", str(scene_path(s["scene"])), "-p", str(final),
            "--deploy-cfg", str(dep), "--cmd-vel", *map(str, s["cmd"]), "--duration", str(s["dur"]),
            "--analyze", "--analyze-dir", str(d)]
    if s["kg"]:
        argv += ["--payload-kg", str(s["kg"]), "--payload-com-z", "0.14"]
    if s.get("push"):
        f, t0 = s["push"]
        argv += ["--push-force-n", str(f), "--push-dir", "0", "1", "0", "--push-start-s", str(t0),
                 "--push-dur-s", "0.1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MUJOCO_GL="egl", PYTHONPATH=str(REPO))
    r = subprocess.run(argv, cwd=REPO, env=env, capture_output=True, text=True, timeout=3600)
    try:
        m = json.load(open(d / "metrics.json"))
        rows = list(csv.DictReader(open(d / "timeseries_policy.csv")))
    except (OSError, ValueError):
        return {"error": (r.stderr or r.stdout)[-400:]}
    t = [float(x["t"]) for x in rows]
    vx = [float(x["v_x"]) for x in rows]
    wz = [float(x["w_z"]) for x in rows]
    last = [i for i, ti in enumerate(t) if ti >= t[-1] - 3.0] or list(range(len(t)))
    st = m.get("stability", {})
    sc = m.get("self_collision", {})
    stance = (m.get("stance") or {}).get("all") or {}
    res = {
        "fell": bool(st.get("fell", False)),
        "roll_max_deg": round(57.3 * st.get("roll_abs_max", 0.0), 1),
        "pitch_max_deg": round(57.3 * st.get("pitch_abs_max", 0.0), 1),
        "speed": round(_best_held_speed(t, vx, st) if s.get("ramp") else sum(vx[i] for i in last) / len(last), 3),
        "speed_peak": round(max(vx), 3),
        "cot": round(float((m.get("cost_of_transport") or {}).get("mech_cot", float("nan"))), 3),
        "self_contact_frac": float(sc.get("steps_frac", 0.0)),
        "self_clearance_min_m": sc.get("min_clearance_m"),
        "height_err_mean": round(float((m.get("pose_tracking") or {}).get("height_err_mean", 0.0)), 4),
        "hip_abd_mean": round(float(stance.get("abduction_abs_mean", 0.0)), 4),
        "heading_drift_deg": round(57.3 * _drift_before_fall(t, rows, st), 2),
    }
    if s["cmd"][2]:
        res["yaw_ratio"] = round(sum(wz[i] for i in last) / len(last) / s["cmd"][2], 3)
    if s["cmd"][1]:
        vy = [float(x["v_y"]) for x in rows]
        res["vy_ratio"] = round(sum(vy[i] for i in last) / len(last) / s["cmd"][1], 3)
    return res


def _drift_before_fall(t: list[float], rows: list[dict], st: dict) -> float:
    """Heading change (rad) from the start to 0.5 s before a fall (the whole run without one). The
    analyser's ``heading_drift_rad`` runs to the end, so a robot tumbling after a fall read +-180 deg
    (2026-11-25)."""
    import math

    end = float(st["fell_at_s"]) - 0.5 if st.get("fell") and st.get("fell_at_s") is not None else None
    idx = [i for i, ti in enumerate(t) if end is None or ti <= end]
    if len(idx) < 2:
        return 0.0
    d = float(rows[idx[-1]]["yaw"]) - float(rows[idx[0]]["yaw"])
    return math.atan2(math.sin(d), math.cos(d))


def _best_held_speed(t: list[float], vx: list[float], st: dict, window_s: float = 1.0) -> float:
    """Best window_s mean forward speed before the fall (the whole run when it did not fall)."""
    end = st.get("fell_at_s") if st.get("fell") else None
    idx = [i for i, ti in enumerate(t) if end is None or ti < float(end) - 0.5]
    if not idx:
        return 0.0
    dt = (t[-1] - t[0]) / max(len(t) - 1, 1)
    n = max(1, int(round(window_s / max(dt, 1e-6))))
    v = [vx[i] for i in idx]
    if len(v) < n:
        return sum(v) / len(v)
    run = sum(v[:n])
    best = run
    for k in range(n, len(v)):
        run += v[k] - v[k - n]
        best = max(best, run)
    return best / n


def check(ckpt: Path, workers: int = 4) -> dict:
    run = ckpt.parent
    n = int(re.search(r"model_(\d+)\.pt$", ckpt.name).group(1))
    out = run / "_goal" / str(n)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONPATH=str(REPO))
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(out / "export"), *EXPORT_ARGS],
                   cwd=REPO, env=env, check=True, capture_output=True)
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(out / "export_ramp"),
                    *RAMP_EXPORT_ARGS], cwd=REPO, env=env, check=True, capture_output=True)
    subprocess.run([PY, str(REPO / "scripts/export_cg.py"), str(ckpt), "--out", str(out / "export_raw"),
                    *RAW_EXPORT_ARGS], cwd=REPO, env=env, check=True, capture_output=True)
    final, dep = out / "export/final.pt", out / "export/deploy.yaml"
    for k in {v["scene"] for v in SCEN.values()}:
        scene_path(k)  # build once, before the workers race to write them
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {k: ex.submit(run_one, k, final, dep, out) for k in SCEN}
        res = {k: f.result() for k, f in futs.items()}
    g = lambda k, f: res[k].get(f)  # noqa: E731
    summary = {
        "iteration": n,
        "top_speed_flat_0kg": g("flat_0kg", "speed"),
        "top_speed_flat_0kg_peak": g("flat_0kg", "speed_peak"),
        "top_speed_flat_10kg": g("flat_10kg", "speed"),
        "top_speed_uneven_0kg": g("uneven_0kg", "speed"),
        "top_speed_kerbs_10kg": g("kerbs_10kg", "speed"),
        "kerbs_2ms_10kg_speed": g("kerbs_2ms_10kg", "speed"),
        "kerbs_2ms_10kg_fell": int(bool(res["kerbs_2ms_10kg"].get("fell", True))),
        "yaw_ratio_spot_05rad": g("turn_spot_05", "yaw_ratio"),
        "vy_ratio_04": g("sideways_04", "vy_ratio"),
        "cot_flat_0kg": g("flat_0kg", "cot"),
        "cot_flat_10kg": g("flat_10kg", "cot"),
        "yaw_ratio_spot_2rad": g("turn_spot", "yaw_ratio"),
        "yaw_ratio_5ms_05rad": g("turn_fast", "yaw_ratio"),
        "yaw_ratio_2ms_1rad": g("turn_2ms_1rad", "yaw_ratio"),
        "raw_step4_speed": g("raw_step_4", "speed"),
        "raw_step4_fell": int(bool(res["raw_step_4"].get("fell", True))),
        "raw_side10_vy_ratio": g("raw_side_10", "vy_ratio"),
        "raw_side10_fell": int(bool(res["raw_side_10"].get("fell", True))),
        "falls": sum(1 for k, r in res.items() if (r.get("fell") and not SCEN[k].get("ramp") and not SCEN[k].get("raw"))
                    or ("error" in r and not SCEN[k].get("raw"))),
        "ramp_falls": sum(1 for k, r in res.items() if r.get("fell") and SCEN[k].get("ramp")),
        # the same without the kerb scenarios (provisional best until kerbs are trained, S3)
        "falls_no_kerbs": sum(1 for k, r in res.items() if SCEN[k]["scene"] != "kerbs"
                              and not SCEN[k].get("raw")
                              and ((r.get("fell") and not SCEN[k].get("ramp")) or "error" in r)),
        "self_contact_frac_max_no_kerbs": max(float(r.get("self_contact_frac", 0.0)) for k, r in res.items()
                                              if SCEN[k]["scene"] != "kerbs" and not SCEN[k].get("raw")),
        "push_survived": int(not res["push_side"].get("fell", True)),
        "stand_push_survived": int(not res["stand_push"].get("fell", True)),
        "self_contact_frac_max": max(float(r.get("self_contact_frac", 0.0)) for k, r in res.items()
                                     if not SCEN[k].get("raw")),
        "roll_max_deg": max(float(r.get("roll_max_deg", 0.0)) for k, r in res.items() if not SCEN[k].get("raw")),
        # the same over runs that did not fall (a fall reads ~180 deg and hides everything else; 2026-11-25)
        "roll_max_deg_upright": max([float(r.get("roll_max_deg", 0.0)) for k, r in res.items() if not r.get("fell") and not SCEN[k].get("raw")] or [0.0]),
        "pitch_max_deg_upright": max([float(r.get("pitch_max_deg", 0.0)) for k, r in res.items() if not r.get("fell") and not SCEN[k].get("raw")] or [0.0]),
        "pitch_max_deg": max(float(r.get("pitch_max_deg", 0.0)) for k, r in res.items() if not SCEN[k].get("raw")),
        "height_err_flat_0kg": g("flat_0kg", "height_err_mean"),
        "hip_abd_mean_flat_0kg": g("flat_0kg", "hip_abd_mean"),
        "heading_drift_flat_deg": g("flat_0kg", "heading_drift_deg"),
        "vx_clamp": VX_MAX,
        "runs": res,
    }
    summary["deploy_gate_ok"] = int(deploy_gate(summary))
    (run / "_goal" / f"{n}.json").write_text(json.dumps(summary, indent=1))
    return summary


# --------------------------------------------------------------------------- gate, score, best
def deploy_gate(s: dict, kerbs: bool = True) -> bool:
    """xTerra deployability. kerbs=False: the same without the kerb scenarios (provisional best)."""
    try:
        falls = s["falls"] if kerbs else s["falls_no_kerbs"]
        contact = s["self_contact_frac_max"] if kerbs else s["self_contact_frac_max_no_kerbs"]
        return (falls == 0 and s["push_survived"] and s["stand_push_survived"]
                and float(contact) == 0.0
                and abs(float(s["height_err_flat_0kg"])) <= 0.06
                and float(s["hip_abd_mean_flat_0kg"]) <= 0.15
                and float(s["yaw_ratio_spot_2rad"]) >= 0.9 and float(s["yaw_ratio_5ms_05rad"]) >= 0.8)
    except (KeyError, TypeError, ValueError):
        return False


def goal_score(s: dict, kerbs: bool = True) -> float | None:
    if not deploy_gate(s, kerbs):
        return None
    try:
        return 0.5 * (float(s["top_speed_flat_0kg"]) + float(s["top_speed_flat_10kg"])) - 0.3 * float(s["cot_flat_0kg"])
    except (KeyError, TypeError, ValueError):
        return None


def update_best(best_dir: Path, ckpt: Path, s: dict, kerbs: bool = True) -> bool:
    score = goal_score(s, kerbs)
    if score is None:
        return False
    try:
        old = json.loads((best_dir / "best.json").read_text()).get("score")
    except (OSError, ValueError):
        old = None
    if old is not None and score <= float(old):
        return False
    n = int(re.search(r"model_(\d+)", ckpt.name).group(1))
    tmp = best_dir.with_name(best_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in (ckpt.parent / "_goal" / str(n) / "export").glob("*"):
        if f.is_file():
            shutil.copy2(f, tmp / f.name)
    shutil.copy2(ckpt, tmp / ckpt.name)
    (tmp / "best.json").write_text(json.dumps(
        {"score": score, "iteration": n, "checkpoint": str(ckpt), **{k: v for k, v in s.items() if k != "runs"}},
        indent=1))
    shutil.rmtree(best_dir, ignore_errors=True)
    tmp.replace(best_dir)
    return True


def best_top_speed(best_dir: Path | None) -> float | None:
    if best_dir is None:
        return None
    try:
        return float(json.loads((best_dir / "best.json").read_text())["top_speed_flat_0kg"])
    except (OSError, ValueError, KeyError):
        return None


def cap_ceiling_from(goal_dirs: list[Path], margin: float, last: int = 3, floor_speed: float | None = None):
    """Best flat 0 kg top speed of the newest ``last`` checks (by iteration) + margin, rounded to 0.25 m/s.
    Training uses it only to stop the forward cap from GROWING past it."""
    items = []
    for gd in goal_dirs:
        for f in gd.glob("*.json"):
            if f.stem.isdigit():
                try:
                    v = json.loads(f.read_text())["top_speed_flat_0kg"]
                    if v is not None:
                        items.append((int(f.stem), float(v)))
                except (OSError, ValueError, KeyError):
                    pass
    if not items:
        return None
    best = max(v for _, v in sorted(items)[-last:])
    if floor_speed is not None:
        best = max(best, floor_speed)
    return round((best + margin) * 4.0) / 4.0


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def to_tb(run: Path, s: dict | None = None) -> None:
    """Rewrite the run's ``Goal/*`` curves as ONE event file, in iteration order, from every ``_goal/<N>.json``
    of every folder of this run (same name after the timestamp), into the NEWEST folder's ``goal_tb``.

    Each resume makes a new folder, and backlog checks of older checkpoints finish after newer ones;
    TensorBoard drops every point at or after a step that arrives out of order, so appending one file per
    check split the curves and wiped history (2026-11-26). ``s`` is unused (kept for callers).
    """
    from torch.utils.tensorboard import SummaryWriter

    sibs = sorted(d for d in run.parent.iterdir() if d.is_dir() and d.name[19:] == run.name[19:]) or [run]
    by_it: dict[int, tuple[float, dict]] = {}
    for d in sibs:
        for f in (d / "_goal").glob("*.json"):
            try:
                g = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if "error" in g or "iteration" not in g:
                continue
            m = f.stat().st_mtime
            if g["iteration"] not in by_it or m > by_it[g["iteration"]][0]:
                by_it[int(g["iteration"])] = (m, g)
    out = sibs[-1] / "goal_tb"
    out.mkdir(exist_ok=True)
    old = list(out.glob("events.out.tfevents.*"))
    w = SummaryWriter(str(out))
    for it in sorted(by_it):
        g = by_it[it][1]
        for k, v in g.items():
            if k not in ("runs", "iteration") and isinstance(v, (int, float)):
                w.add_scalar(f"Goal/{k}", float(v), it)
        sc = goal_score(g)
        w.add_scalar("Goal/score", float(sc) if sc is not None else 0.0, it)
    w.close()
    for f in old:
        f.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("ckpt", type=Path)
    c.add_argument("--workers", type=int, default=4)
    w = sub.add_parser("watch")
    w.add_argument("root", type=Path, help="folder holding the run folders (each resume makes one)")
    w.add_argument("--glob", default="*oneshot*")
    w.add_argument("--every", type=int, default=200)
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--ceiling-file", type=Path, default=None)
    w.add_argument("--ceiling-margin", type=float, default=0.5)
    w.add_argument("--best-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "check":
        s = check(a.ckpt, a.workers)
        to_tb(a.ckpt.parent, s)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}))
        return 0
    while True:
        runs = sorted(p for p in a.root.glob(a.glob) if p.is_dir())
        cks = [q for r in runs for q in r.glob("model_*.pt")]
        # newest first: the current policy is checked (and sets the ceiling) before the old backlog
        cks.sort(key=lambda q: (q.stat().st_mtime), reverse=True)
        # run folders are named <date>_<time>_<name>: the newest by NAME is the current run (folder mtimes
        # change whenever a goal check writes into them)
        newest_run = max(runs, key=lambda r: r.name) if runs else None
        for p in cks:
            n = int(re.search(r"model_(\d+)", p.name).group(1))
            if n % a.every or (p.parent / "_goal" / f"{n}.json").exists():
                continue
            time.sleep(20)  # let the trainer finish writing the checkpoint
            try:
                s = check(p, a.workers)
                to_tb(p.parent, s)
                print(f"[goal] {json.dumps({k: v for k, v in s.items() if k != 'runs'})}", flush=True)
                if a.best_dir is not None and update_best(a.best_dir, p, s):
                    print(f"[goal] NEW BEST {n} (score {goal_score(s):.3f}) -> {a.best_dir}", flush=True)
                nk = a.best_dir.with_name(a.best_dir.name + "_no_kerbs") if a.best_dir is not None else None
                if nk is not None and update_best(nk, p, s, kerbs=False):
                    print(f"[goal] NEW BEST without kerbs {n} (score {goal_score(s, False):.3f}) -> {nk}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[goal] {p}: failed: {e}", flush=True)
                (p.parent / "_goal").mkdir(exist_ok=True)
                write_atomic(p.parent / "_goal" / f"{n}.json", json.dumps({"iteration": n, "error": str(e)}))
            # the ceiling follows the CURRENT run only, from its newest checks (never the old backlog)
            if a.ceiling_file is not None and p.parent == newest_run:
                cval = cap_ceiling_from([newest_run / "_goal"], a.ceiling_margin,
                                        floor_speed=best_top_speed(a.best_dir))
                if cval is not None:
                    write_atomic(a.ceiling_file, f"{cval:.2f}\n")
                    print(f"[goal] cap ceiling -> {cval:.2f} m/s ({a.ceiling_file})", flush=True)
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
