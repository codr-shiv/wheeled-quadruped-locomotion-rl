"""Limit-finding battery for the ORIGINAL starter policy (xTerra commit 346c1db).

The starter ("barebones") policy PASSED the hidden leaderboard eval: no fall, no
self-collision, Max vx 0.51 m/s. So for every condition we can vary, the point
where it breaks is an UPPER BOUND on what the hidden eval applies. This harness
sweeps every dimension the clean repo's own sim2sim driver can express (plus
payload x/y offset and friction, applied in memory by ``bb_sim2sim.py``) and
records, per run: falls under three rules, self-collision, speed statistics,
CoT, drift.

Instrument: ``$BB/scripts/sim2sim_mujoco_dhav1w.py --analyze`` from the clean
export, unchanged. Policy: ``$BB/submission/final.pt`` + its own deploy.yaml.

    python bb_harness.py --bb <export> --out <dir> --group <name> [--jobs 4]
    python bb_harness.py --list                      # print the run list only

Groups: smoke, speed, turn, push, payload, terrain, misc (or 'all').
Each run writes <out>/runs/<id>/{result.json, metrics.json, trace.csv, log.txt};
finished runs are skipped on a re-run, so a timed-out job can just be resubmitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECLARED_MAX = 0.5          # barebones deploy.yaml twist_command.lin_vel_x[1]
LEADERBOARD_VX = 0.51       # what the hidden eval reported for it


# ------------------------------------------------------------------ run list
def R(group, series, x, *, vx=0.0, vy=0.0, wz=0.0, dur=10.0, scene="flat", push=None,
      kick=None, payload=0.0, com_z=0.10, payload_xy=None, mu=None, dt=None, pose=None,
      actuator=None, spawn_surface_z=None, note=""):
    rid = f"{group}__{series}__{x}".replace(" ", "").replace("/", "_")
    return dict(id=rid, group=group, series=series, x=x, vx=vx, vy=vy, wz=wz, dur=dur,
                scene=scene, push=push, kick=kick, payload=payload, com_z=com_z,
                payload_xy=payload_xy, mu=mu, dt=dt, pose=pose, actuator=actuator,
                spawn_surface_z=spawn_surface_z, note=note)


def frange(a, b, s):
    n = int(round((b - a) / s))
    return [round(a + i * s, 4) for i in range(n + 1)]


def build_runs() -> list[dict]:
    runs = []
    # smoke: one of each instrument path, short
    runs += [R("smoke", "flat", 0.5, vx=0.5, dur=4.0),
             R("smoke", "push", 250, vx=0.5, dur=5.0, push=(250.0, (0, 1, 0), 2.0, 0.1)),
             R("smoke", "payload_xy", 10, vx=0.5, dur=4.0, payload=10.0, com_z=0.14, payload_xy=(0.07, 0.07)),
             R("smoke", "friction", 0.3, vx=0.5, dur=4.0, mu=0.3)]

    # ---- speed: how is "Max vx" measured, and how far does the command go
    for d in (6.0, 8.0, 10.0, 15.0, 20.0, 30.0):                         # T1 statistic
        runs.append(R("speed", "stat_cmd0.5_dur", d, vx=0.5, dur=d))
    for v in frange(0.25, 5.0, 0.25):                                    # T2 forward
        runs.append(R("speed", "fwd", v, vx=v))
    for v in (0.35, 0.4, 0.45, 0.55, 0.6, 0.65):                         # fine, around the declared max
        runs.append(R("speed", "fwd_fine", v, vx=v))
    for v in frange(0.25, 3.0, 0.25):                                    # reverse
        runs.append(R("speed", "rev", -v, vx=-v))
    runs.append(R("speed", "stand", 0.0, vx=0.0))
    for v in (0.5, 1.0, 2.0, 3.0):                                       # T11 motor model
        runs.append(R("speed", "fwd_ideal_motor", v, vx=v, actuator="ideal"))

    # ---- turn: lateral, yaw, combined
    for v in frange(0.25, 2.0, 0.25):
        runs += [R("turn", "lat+", v, vy=v), R("turn", "lat-", -v, vy=-v)]
    for w in frange(0.25, 3.0, 0.25):
        runs += [R("turn", "yaw+", w, wz=w), R("turn", "yaw-", -w, wz=-w)]
    for vx in (0.5, 1.0):
        for w in (0.5, 1.0, 2.0):
            runs += [R("turn", f"vx{vx}_yaw+", w, vx=vx, wz=w), R("turn", f"vx{vx}_yaw-", -w, vx=vx, wz=-w)]
    runs += [R("turn", "vx0.5_lat", 0.5, vx=0.5, vy=0.5), R("turn", "vx0.5_lat", -0.5, vx=0.5, vy=-0.5)]

    # ---- push: force (PS = 250 N x 0.1 s lateral), kicks
    for f in frange(50, 600, 50):
        for cmd in (0.0, 0.5):
            runs += [R("push", f"lat+y_cmd{cmd}", f, vx=cmd, dur=8.0, push=(f, (0, 1, 0), 3.0, 0.1)),
                     R("push", f"lat-y_cmd{cmd}", f, vx=cmd, dur=8.0, push=(f, (0, -1, 0), 3.0, 0.1))]
        runs += [R("push", "fwd+x_cmd0.5", f, vx=0.5, dur=8.0, push=(f, (1, 0, 0), 3.0, 0.1)),
                 R("push", "back-x_cmd0.5", f, vx=0.5, dur=8.0, push=(f, (-1, 0, 0), 3.0, 0.1))]
    for f in frange(150, 400, 50):
        runs.append(R("push", "lat+y_cmd1.0", f, vx=1.0, dur=8.0, push=(f, (0, 1, 0), 3.0, 0.1)))
    for d in (0.2, 0.3, 0.5):
        runs.append(R("push", "250N_lat+y_cmd0.5_dur", d, vx=0.5, dur=8.0, push=(250.0, (0, 1, 0), 3.0, d)))
    for v in frange(0.25, 2.5, 0.25):
        for cmd in (0.0, 0.5):
            runs.append(R("push", f"kick+y_cmd{cmd}", v, vx=cmd, dur=8.0, kick=(v, (0, 1, 0), 3.0)))

    # ---- payload: mass, COM height, PS corners, payload + push
    for m in frange(0.0, 30.0, 2.5):
        for z in (0.10, 0.14, 0.20):
            for cmd in (0.0, 0.5):
                runs.append(R("payload", f"mass_z{z}_cmd{cmd}", m, vx=cmd, dur=8.0, payload=m, com_z=z))
    for x in (-0.07, 0.07):
        for y in (-0.07, 0.07):
            for z in (0.0, 0.14):
                for cmd in (0.0, 0.5):
                    runs.append(R("payload", f"corner10kg_z{z}_cmd{cmd}", f"{x:+.2f},{y:+.2f}", vx=cmd, dur=8.0,
                                  payload=10.0, com_z=z, payload_xy=(x, y)))
    for m in (5.0, 10.0):
        for sgn in (1, -1):
            for cmd in (0.0, 0.5):
                runs.append(R("payload", f"{m:g}kg_z0.14_push250{'+' if sgn > 0 else '-'}y", cmd, vx=cmd, dur=8.0,
                              payload=m, com_z=0.14, push=(250.0, (0, sgn, 0), 3.0, 0.1)))
    for v in (1.0, 2.0):
        runs.append(R("payload", "10kg_z0.14_fwd", v, vx=v, payload=10.0, com_z=0.14))

    # ---- terrain: uneven, stairs, drop (clean scene tokens)
    for h in frange(0.02, 0.20, 0.02):
        for cmd in (0.25, 0.5, 1.0):
            runs.append(R("terrain", f"uneven_cmd{cmd}", h, vx=cmd, scene=f"uneven:{h}"))
        for cmd in (0.5, 1.0):
            runs.append(R("terrain", f"stairs_cmd{cmd}", h, vx=cmd, scene=f"stairs:{h}"))
    for h in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        runs.append(R("terrain", "drop_cmd0.5", h, vx=0.5, dur=12.0, scene=f"drop:{h}", spawn_surface_z=h))
        runs.append(R("terrain", "drop_cmd1.0", h, vx=1.0, dur=8.0, scene=f"drop:{h}", spawn_surface_z=h))

    # ---- misc: friction, timestep, pose, long runs
    for mu in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0):
        runs += [R("misc", "friction_cmd0.5", mu, vx=0.5, mu=mu),
                 R("misc", "friction_cmd1.0", mu, vx=1.0, mu=mu),
                 R("misc", "friction_cmd0.5_push250", mu, vx=0.5, dur=8.0, mu=mu, push=(250.0, (0, 1, 0), 3.0, 0.1))]
    for dt in (0.0005, 0.001, 0.002, 0.005, 0.01):
        runs += [R("misc", "timestep_cmd0.5", dt, vx=0.5, dt=dt), R("misc", "timestep_cmd0.0", dt, vx=0.0, dt=dt)]
    for h in (-0.30, -0.20, -0.10, 0.05):
        runs.append(R("misc", "pose_height", h, pose=(h, 0.0, 0.0)))
    for p in (-0.3, -0.15, 0.15, 0.3):
        runs.append(R("misc", "pose_pitch", p, pose=(0.0, p, 0.0)))
    for r in (-0.2, -0.1, 0.1, 0.2):
        runs.append(R("misc", "pose_roll", r, pose=(0.0, 0.0, r)))
    runs += [R("misc", "pose_h-0.3_vx0.5", 0.5, vx=0.5, pose=(-0.30, 0.0, 0.0)),
             R("misc", "pose_p0.3_vx0.5", 0.5, vx=0.5, pose=(0.0, 0.3, 0.0))]
    runs += [R("misc", "dash100m_cmd0.5", 0.5, vx=0.5, dur=215.0),
             R("misc", "long_cmd1.0", 1.0, vx=1.0, dur=60.0),
             R("misc", "long_stand", 0.0, vx=0.0, dur=60.0)]
    ids = [r["id"] for r in runs]
    assert len(ids) == len(set(ids)), "duplicate run ids"
    return runs


# ------------------------------------------------------------------- running
def _scene_path(bb: Path, token: str, cache: dict) -> str:
    if token not in cache:
        sys.path.insert(0, str(bb / "scripts"))
        import _scene_builder as sb  # noqa: E402  (the clean repo's builder)
        cache[token] = str(sb.resolve_scene(token))
    return cache[token]


def _argv(r: dict, bb: Path, scene: str, rdir: Path) -> list[str]:
    a = [sys.executable, "-W", "ignore", str(HERE / "bb_sim2sim.py"),
         "--model", scene, "--policy", str(bb / "submission" / "final.pt"),
         "--cmd-vel", str(r["vx"]), str(r["vy"]), str(r["wz"]),
         "--duration", str(r["dur"]),
         "--analyze", "--analyze-dir", str(rdir), "--no-csv", "--plot-format", "none",
         "--no-analyze-rewards", "--trace-out", str(rdir / "trace.csv")]
    if r["push"]:
        f, d, t0, dur = r["push"]
        a += ["--push-force-n", str(f), "--push-dir", *map(str, d), "--push-start-s", str(t0), "--push-dur-s", str(dur)]
    if r["kick"]:
        v, d, t0 = r["kick"]
        a += ["--push-vel-mps", str(v), "--push-vel-dir", *map(str, d), "--push-vel-start-s", str(t0)]
    if r["payload"]:
        a += ["--payload-kg", str(r["payload"]), "--payload-com-z", str(r["com_z"])]
    if r["dt"]:
        a += ["--sim-timestep", str(r["dt"])]
    if r["pose"]:
        a += ["--cmd-pose", *map(str, r["pose"])]
    if r["actuator"]:
        a += ["--actuator-model", r["actuator"]]
    if r["spawn_surface_z"] is not None:
        a += ["--spawn-surface-z", str(r["spawn_surface_z"])]
    return a


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _summarise(r: dict, rdir: Path, rc: int, wall: float) -> dict:
    out = {k: r[k] for k in ("id", "group", "series", "x", "vx", "vy", "wz", "dur", "scene", "payload",
                              "com_z", "mu", "dt", "actuator", "note")}
    out.update(push=json.dumps(r["push"]), kick=json.dumps(r["kick"]), payload_xy=json.dumps(r["payload_xy"]),
               pose=json.dumps(r["pose"]), rc=rc, wall_s=round(wall, 1), ok=False, error="")
    mpath = rdir / "metrics.json"
    if rc != 0 or not mpath.exists():
        tail = ""
        if (rdir / "log.txt").exists():
            tail = " | ".join((rdir / "log.txt").read_text(errors="ignore").strip().splitlines()[-3:])
        out["error"] = f"rc={rc} no metrics.json. {tail}"[:400]
        return out
    m = json.loads(mpath.read_text())
    st = m.get("stability") or {}
    sc = m.get("self_collision") or {}
    tr = m.get("tracking") or {}
    en = (m.get("energy") or {})
    roll, pitch = _f(st.get("roll_abs_max")), _f(st.get("pitch_abs_max"))
    tilt = max(roll, pitch) if not (math.isnan(roll) or math.isnan(pitch)) else float("nan")
    out.update(
        ok=True,
        fell_57deg_0p2s=bool(st.get("fell", False)), fell_at_s=st.get("fell_at_s"),
        tilt_max_deg=round(math.degrees(tilt), 1) if not math.isnan(tilt) else None,
        fell_64deg_any=bool(tilt > math.radians(64)) if not math.isnan(tilt) else None,
        fell_70deg_any=bool(tilt > math.radians(70)) if not math.isnan(tilt) else None,
        base_z_min=st.get("base_z_min"), heading_drift_rad=st.get("heading_drift_rad"),
        xy_displacement_m=st.get("xy_displacement_m"),
        selfcol_steps_frac=sc.get("steps_frac", 0.0), selfcol_max_force_N=sc.get("max_force_N", 0.0),
        selfcol_min_clearance_m=sc.get("min_clearance_m"), selfcol_pairs=json.dumps(sc.get("pairs") or {})[:300],
        vx_mean_all=tr.get("achieved_vx_mean"), vy_mean_all=tr.get("achieved_vy_mean"),
        wz_mean_all=tr.get("achieved_wz_mean"), vx_err_rms=tr.get("vx_err_rms"),
        vy_err_rms=tr.get("vy_err_rms"), wz_err_rms=tr.get("wz_err_rms"),
    )
    full = en.get("full") or {}
    mass = _f(en.get("robot_mass_kg"))
    path = _f(full.get("path_xy_m"))
    E = _f(full.get("mech_energy_J"))
    out["cot_mech"] = round(E / (mass * 9.81 * path), 4) if path > 0.5 and mass > 0 else None
    out["mass_kg"] = mass
    # speed statistics from the per-policy-step trace
    tp = rdir / "trace.csv"
    if tp.exists():
        rows = list(csv.DictReader(open(tp)))
        t = [_f(x["t"]) for x in rows]
        v = [_f(x["vfwd_body"]) for x in rows]
        bx = [_f(x["base_x"]) for x in rows]
        if len(t) > 5:
            pdt = (t[-1] - t[0]) / max(len(t) - 1, 1)
            n1 = max(1, int(round(1.0 / pdt)))

            def mean_after(s):
                xs = [vi for ti, vi in zip(t, v) if ti >= t[0] + s]
                return round(sum(xs) / len(xs), 4) if xs else None
            roll1 = [sum(v[i:i + n1]) / n1 for i in range(0, len(v) - n1 + 1)]
            last2 = [vi for ti, vi in zip(t, v) if ti >= t[-1] - 2.0]
            out.update(vx_peak=round(max(v), 4), vx_min=round(min(v), 4),
                       vx_best1s=round(max(roll1), 4) if roll1 else None,
                       vx_mean_trace=round(sum(v) / len(v), 4),
                       vx_after1s=mean_after(1.0), vx_after2s=mean_after(2.0), vx_after2p5s=mean_after(2.5),
                       vx_last2s=round(sum(last2) / len(last2), 4) if last2 else None,
                       dist_x_m=round(bx[-1] - bx[0], 3),
                       progress_speed=round((bx[-1] - bx[0]) / (t[-1] - t[0]), 4) if t[-1] > t[0] else None)
            hit = next((ti for ti, xi in zip(t, bx) if xi - bx[0] >= 100.0), None)
            out["t_100m_s"] = round(hit - t[0], 2) if hit is not None else None
    sp = out.get("selfcol_steps_frac") or 0.0
    out["passed"] = bool(not out["fell_57deg_0p2s"] and sp == 0.0)
    return out


def run_one(r: dict, bb: Path, outdir: Path, scenes: dict) -> dict:
    rdir = outdir / "runs" / r["id"]
    res = rdir / "result.json"
    if res.exists():
        return json.loads(res.read_text())
    rdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, BB=str(bb), PYTHONPATH=str(bb), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
    env.pop("BB_PAYLOAD_XY", None); env.pop("BB_FRICTION", None)
    if r["payload_xy"]:
        env["BB_PAYLOAD_XY"] = f"{r['payload_xy'][0]},{r['payload_xy'][1]}"
    if r["mu"]:
        env["BB_FRICTION"] = str(r["mu"])
    argv = _argv(r, bb, scenes[r["scene"]], rdir)
    (rdir / "cmd.txt").write_text(" ".join(argv) + "\n")
    t0 = time.time()
    try:
        with open(rdir / "log.txt", "w") as log:
            rc = subprocess.run(argv, cwd=str(bb), env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=r["dur"] * 40 + 300).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    out = _summarise(r, rdir, rc, time.time() - t0)
    res.write_text(json.dumps(out, indent=1, default=str))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", default=None, help="clean export dir (xTerra commit 346c1db)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--group", default="all")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    runs = build_runs()
    sel = [r for r in runs if a.group == "all" or r["group"] == a.group]
    if a.group == "all":
        sel = [r for r in sel if r["group"] != "smoke"]
    if a.list:
        from collections import Counter
        for g, n in Counter(r["group"] for r in runs).items():
            print(f"{g:8s} {n:4d} runs, {sum(r['dur'] for r in runs if r['group'] == g):7.0f} s simulated")
        print(f"total    {len(runs):4d} runs")
        return 0
    bb = Path(a.bb or os.environ.get("BB", "")).resolve()
    pol = bb / "submission" / "final.pt"
    if not pol.exists() or not (bb / "scripts" / "sim2sim_mujoco_dhav1w.py").exists():
        print(f"STOP: {bb} is not the clean export (no submission/final.pt or sim2sim)")
        return 2
    outdir = Path(a.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    # Scenes: generated ONCE (by the smoke job, or --group prep) for every run in
    # the battery and recorded in scenes.json; later groups only read that map,
    # so concurrent jobs never rewrite a scene file another job is loading.
    man = outdir / "scenes.json"
    scenes = json.loads(man.read_text()) if man.exists() else {}
    if a.group in ("smoke", "prep") or not man.exists():
        for tok in sorted({r["scene"] for r in runs}):
            if tok not in scenes:
                scenes[tok] = _scene_path(bb, tok, {})
                print(f"[bb] scene {tok:16s} -> {scenes[tok]}", flush=True)
        man.write_text(json.dumps(scenes, indent=1))
        if a.group == "prep":
            return 0
    missing = [r["scene"] for r in sel if r["scene"] not in scenes or not Path(scenes[r["scene"]]).exists()]
    if missing:
        print(f"STOP: scenes missing from {man}: {sorted(set(missing))}. Run --group prep first.")
        return 2
    (outdir / "PROVENANCE.txt").write_text(
        f"clean export: {bb}\ncommit file: {(bb.parent / (bb.name + '.COMMIT'))}\n"
        f"policy: {pol}\npython: {sys.executable}\n")
    print(f"[bb] group {a.group}: {len(sel)} runs, {a.jobs} in parallel -> {outdir}", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {ex.submit(run_one, r, bb, outdir, scenes): r for r in sel}
        for fu in cf.as_completed(futs):
            r = futs[fu]
            done += 1
            try:
                o = fu.result()
                flag = ("ERROR " + o.get("error", "")) if not o.get("ok") else (
                    "PASS" if o.get("passed") else
                    f"FAIL fell={o.get('fell_57deg_0p2s')} tilt={o.get('tilt_max_deg')} selfcol={o.get('selfcol_steps_frac')}")
                vx = o.get("vx_after2p5s")
                print(f"[{done:4d}/{len(sel)}] {r['id']:60s} vx2.5={vx} {flag}  ({o.get('wall_s')} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{done:4d}/{len(sel)}] {r['id']} HARNESS ERROR {e!r}", flush=True)
    print(f"[bb] group {a.group} finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
