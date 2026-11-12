"""Checks for one checkpoint of a TwoFold-Gait run: append a report row, log to TensorBoard, flag dips.

    XT_RUN=<run name> python scripts/overnight_check.py <iteration>

Environment:
  XT_RUN          run name (the folder ends with it), required
  XT_EXP          experiment folder under logs/him_rsl_rl (default mjlab/dhav1w/gait)
  XT_STAGE_START  iteration the current stage started from (dips are judged against it;
                  default: the first checked iteration of the run)
  XT_FULL_EVERY   full checks every N iterations (default 400)

Every checkpoint (CPU only, so the GPU keeps training):
  health_check   log, checkpoint, two exports (network alone, heading hold) + --check + evaluator
  speed_probe    speed at 1-7 m/s commands, official evaluator
  motor_probe    motor speed and torque as % of limits at 6 m/s
  gait_probe     cruise at 0 and 10 kg, landing, stance per leg, torque limits
  drift_check    network alone: 2, 4, 7 m/s x (0 kg, 10 kg, 12 kg COM +14 cm, 10 kg COM 7 cm
                 left / right) x physics steps 0.0005 / 0.01 s; heading from the quaternion;
                 pass at 5 deg and 5 m at 100 m (PB 3.2)
  robust_suite   stop from 7 m/s, launches, stick jitter, standing pose under payload
Every XT_FULL_EVERY iterations, also:
  robust_probe   randomised high-speed worlds and 10 cm kerbs
  eval_battery   problem-statement battery at steps 0.0005 / 0.005 / 0.01 s with a forward sweep
                 through the 2.5-3.5 m/s self-collision band; falls AND self-collision
  official       eval_policy_dhav1w.py --terrain all (flat, uneven, stairs), sideways and yaw
                 included; falls
  drift_check    again on the heading-hold export (the submission candidate)

Writes analysis/checks/<run>/<iteration>/ (exports, CSVs), a row in analysis/checks/<run>/report.md,
TensorBoard scalars in <run folder>/_checks, the best folders best_measured/, best_balanced/ and
best_robust/, and prints DIP lines for anything worse than at the stage start.
"""

import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
RUN = os.environ["XT_RUN"]
EXP = os.environ.get("XT_EXP", "mjlab/dhav1w/gait")
FULL_EVERY = int(os.environ.get("XT_FULL_EVERY", "400"))
it = int(sys.argv[1])
# A resumed run writes a new folder; use the newest one that holds this checkpoint.
run = [d for d in sorted(glob.glob(os.path.join(REPO, "logs", "him_rsl_rl", EXP, f"*_{RUN}")))
       if os.path.exists(os.path.join(d, f"model_{it}.pt"))][-1]
LOG = os.path.join(REPO, "logs", "him_rsl_rl", EXP, f"{RUN}.stdout.log")
CHK = os.path.join(REPO, "analysis", "checks", RUN)
OUT = os.path.join(CHK, str(it))
os.makedirs(OUT, exist_ok=True)
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
full = it % FULL_EVERY == 0
M = {}  # measured numbers for this checkpoint (also history.json and TensorBoard)
lines = []


def sh(args, timeout=3600):
    t0 = time.time()
    try:
        r = subprocess.run([PY, *args], cwd=REPO, capture_output=True, text=True, env=ENV, timeout=timeout)
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = f"TIMEOUT after {timeout}s " + str(e.stdout or "")[-300:]
    M[f"t_{os.path.basename(args[0]).split('.')[0]}"] = round(time.time() - t0)
    return out


def grab(text, prefix):
    hits = [l for l in text.splitlines() if l.startswith(prefix)]
    return hits[-1] if hits else f"{prefix} err " + text[-300:].replace("\n", " ")


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


# ---- health and exports ---------------------------------------------------------
h = sh(["scripts/health_check.py", run, LOG, str(it), OUT])
M["health_fails"] = float(h.count("\nFAIL") + h.startswith("FAIL"))
lines.append(f"health {'PASS' if 'RESULT PASS' in h else 'FAIL'}" + "".join(
    f"\n  {l}" for l in h.splitlines() if l.startswith("FAIL") or l.startswith("action std")))
NET, HH = os.path.join(OUT, "net", "final.pt"), os.path.join(OUT, "hh", "final.pt")
if not os.path.exists(NET):
    print("\n".join(lines))
    sys.exit(1)
sys.path.insert(0, REPO)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT  # noqa: E402

# gait_v2: the actor reads its heading error from the wheel slots, which only the hh/ export
# fills, so that export is the policy every probe measures; net/ (zeros there) is checked for
# drift on the full checks only, as the fallback if a stateful policy is not allowed.
HEADING_OBS = GAIT.drift.heading_obs and os.path.exists(HH)
if HEADING_OBS:
    NET, BARE = HH, NET

# ---- speed, motors, gait ----------------------------------------------------------
sp = grab(sh(["scripts/speed_probe.py", NET, str(it), run]), "SPEED")
lines.append(sp)
m = re.search(r"SPEED top (\S+) median (\S+)", sp)
M["top_speed"] = num(m.group(1)) if m else float("nan")
pc = re.search(r"per_cmd (.*)$", sp)
per = {float(k): float(v) for k, v in (x.split(":") for x in pc.group(1).split())} if pc else {}
acc = [abs(per[c] - c) / c for c in (1.0, 2.0, 3.0, 4.0, 5.0) if c in per]
M["accuracy_err"] = sum(acc) / len(acc) if acc else float("nan")  # mean relative speed error at 1-5 m/s
lines.append(grab(sh(["scripts/motor_probe.py", NET, str(it), run]), "MOTORS"))
gp = grab(sh(["scripts/gait_probe.py", NET, str(it), run]), "GAIT")
lines.append(gp)
m = re.search(r"GAIT cruise (\S+) m/s \(10 kg (\S+)\)", gp)
M["cruise_0kg"], M["cruise_10kg"] = (num(m.group(1)), num(m.group(2))) if m else (float("nan"),) * 2


# ---- drift ---------------------------------------------------------------------------
def drift(policy, tag, deploy):
    csv_path = os.path.join(OUT, f"drift_{tag}.csv")
    txt = sh(["scripts/drift_check.py", "--policy", policy, "--deploy-cfg", deploy, "--jobs", "10", "--out", csv_path])
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    if not rows:
        lines.append(f"DRIFT {tag} err " + txt[-300:].replace("\n", " "))
        return
    ok = sum(r["pass_"] == "True" for r in rows)
    M[f"drift_{tag}_pass"] = ok / len(rows)
    M[f"drift_{tag}_falls"] = float(sum(r["fell"] == "True" for r in rows))
    by = {}
    for r in rows:
        by.setdefault(float(r["cmd"]), []).append(r)
    parts = []
    for v, rs in sorted(by.items()):
        hd = max(abs(num(r["heading_deg"])) for r in rs)
        sd = max(abs(num(r["side_m"])) for r in rs)
        M[f"drift_{tag}_{v:g}_heading_deg"], M[f"drift_{tag}_{v:g}_side_m"] = hd, sd
        # Course angle: direction travelled vs the desired one over 100 m (side is scaled to 100 m).
        cd = max(abs(math.degrees(math.atan2(num(r["side_m"]), 100.0))) for r in rs)
        M[f"drift_{tag}_{v:g}_course_deg"] = cd
        parts.append(f"{v:g} m/s worst {hd:.1f} deg {sd:.1f} m (course {cd:.1f} deg)")
    # Top speed along the straight line the robot should hold (start heading), at the highest
    # command: mean over the physics steps, per payload case.
    top_cmd = max(by)
    al = {}
    for r in by[top_cmd]:
        if r.get("v_along") not in (None, "") and r["fell"] != "True":
            al.setdefault(r["case"], []).append(num(r["v_along"]))
    al = {c: sum(v) / len(v) for c, v in al.items()}
    if al:
        for c in ("0kg", "10kg"):
            if c in al:
                M[f"along_speed_{c}"] = al[c]
        wc = min(al, key=al.get)
        M["along_speed_worst"] = al[wc]
        if tag == ("hh" if HEADING_OBS else "net"):
            lines.append(f"ALONG speed along the line at a {top_cmd:g} m/s command: " + " | ".join(
                f"{c} {v:.2f}" for c, v in al.items()) + f" | worst {wc} {al[wc]:.2f} m/s")
    # The robot model's own physics step (0.0005 s, RK4) is what the official evaluator runs.
    # At 0.01 s its RK4 leaves the gyro it reads from an intermediate solver stage, so the
    # coarse rows carry an evaluator error on top of the policy's (GAIT_V2_LOG.md section 4).
    off = [r for r in rows if abs(num(r["dt"]) - 0.0005) < 1e-9]
    if off:
        M[f"drift_{tag}_official_pass"] = sum(r["pass_"] == "True" for r in off) / len(off)
        op = []
        for v in sorted({float(r["cmd"]) for r in off}):
            rs = [r for r in off if float(r["cmd"]) == v]
            hd = max(abs(num(r["heading_deg"])) for r in rs)
            sd = max(abs(num(r["side_m"])) for r in rs)
            M[f"drift_{tag}_official_{v:g}_heading_deg"], M[f"drift_{tag}_official_{v:g}_side_m"] = hd, sd
            op.append(f"{v:g} m/s worst {hd:.1f} deg {sd:.1f} m")
        lines.append(f"DRIFT {tag} official step 0.0005 s: {sum(r['pass_'] == 'True' for r in off)}/{len(off)} pass | " + " | ".join(op))
    worst = sorted(rows, key=lambda r: -abs(num(r["heading_deg"])))[:2]
    still = sum(r.get("moved") == "False" for r in rows)
    lines.append(f"DRIFT {tag} {ok}/{len(rows)} pass (5 deg, 5 m, moving){f' ({still} too slow)' if still else ''} | " + " | ".join(parts) + " | worst " + ", ".join(
        f"{r['case']} {num(r['cmd']):g} m/s dt {r['dt']}: {num(r['heading_deg']):+.1f} deg {num(r['side_m']):+.1f} m" for r in worst))


deploy_net = os.path.join(OUT, "net", "deploy.yaml")
if HEADING_OBS:
    drift(HH, "hh", os.path.join(OUT, "hh", "deploy.yaml"))
else:
    drift(NET, "net", deploy_net)

# ---- real-run suite: stop, launch, stick, standing pose -------------------------------
st = sh(["scripts/robust_suite.py", NET, str(it), run, "--only=launch_,stop_,stick_,stand_"])
lines += [l for l in st.splitlines() if l.startswith("SUITE")] or ["SUITE err " + st[-300:].replace("\n", " ")]
suite = {}
if os.path.exists(os.path.join(run, f"suite_{it}.json")):
    suite = json.load(open(os.path.join(run, f"suite_{it}.json")))
M["suite_falls"] = float(sum(bool(r.get("fell")) or "error" in r for r in suite.values())) if suite else float("nan")

# ---- full checks ---------------------------------------------------------------------------
if full:
    rp = grab(sh(["scripts/robust_probe.py", NET, str(it), run]), "ROBUST")
    lines.append(rp)
    m = re.search(r"highspeed (\d+)/\d+ kerb (\d+)/\d+", rp)
    M["robust_highspeed_falls"], M["kerb_falls"] = (float(m.group(1)), float(m.group(2))) if m else (float("nan"),) * 2

    deploy_hh = os.path.join(OUT, "hh", "deploy.yaml")
    bat_dir = os.path.join(OUT, "battery")
    sweep = ["1.0", "2.0", "2.5", "2.75", "3.0", "3.25", "3.5", "4.0", "4.5", "5.0", "5.5", "6.0", "6.5", "7.0"]
    bt = sh(["scripts/eval_battery.py", "--policy", HH, "--deploy-cfg", deploy_hh, "--vmax", "7.0",
             "--sweep", *sweep, "--out", bat_dir], timeout=7200)
    g = re.search(r"gates: (\d+)/(\d+) passed", bt)
    rows = list(csv.DictReader(open(os.path.join(bat_dir, "battery.csv")))) if os.path.exists(os.path.join(bat_dir, "battery.csv")) else []
    M["battery_gates_failed"] = float(int(g.group(2)) - int(g.group(1))) if g else float("nan")
    M["battery_falls"] = float(sum(r.get("fell") == "True" for r in rows)) if rows else float("nan")
    M["battery_self_collision"] = float(sum(num(r.get("self")) > 0 for r in rows)) if rows else float("nan")
    lines.append(f"BATTERY gates {g.group(1)}/{g.group(2)} | runs {len(rows)} falls {M['battery_falls']:.0f} "
                 f"self-collision {M['battery_self_collision']:.0f} | " + " ".join(
                     l.strip() for l in bt.splitlines() if l.strip().startswith("FAILED"))[:600] if g else "BATTERY err " + bt[-300:])

    off_dir = os.path.join(OUT, "official")
    of = sh(["scripts/eval_policy_dhav1w.py", "--policy", HH, "--deploy-cfg", deploy_hh, "--terrain", "all",
             "--axes", "forward", "lateral", "yaw", "--vx", "-2", "-1", "0", "1", "2", "3", "4", "5", "6", "7",
             "--out", off_dir], timeout=7200)  # the default sweep stops at 3 m/s (PB 1)
    rows = list(csv.DictReader(open(os.path.join(off_dir, "runs.csv")))) if os.path.exists(os.path.join(off_dir, "runs.csv")) else []
    falls = [r for r in rows if r.get("fell") == "True"]
    M["official_falls"] = float(len(falls)) if rows else float("nan")
    lines.append(f"OFFICIAL --terrain all: runs {len(rows)} falls {len(falls)}" + (" | " + ", ".join(
        f"{r.get('terrain')} {r.get('axis')} vx {num(r.get('cmd_vx')):g} vy {num(r.get('cmd_vy')):g} wz {num(r.get('cmd_wz')):g}"
        for r in falls[:8]) if falls else "") if rows else "OFFICIAL err " + of[-300:].replace("\n", " "))
    if HEADING_OBS:
        drift(BARE, "net", deploy_net)
    else:
        drift(HH, "hh", deploy_hh)

    # Turning, yaw tracking, sideways and self-collision at the official step.
    tp = sh(["scripts/turn_probe.py", "--policy", HH, "--deploy-cfg", deploy_hh, "--cases", "0kg", "10kg",
             "--out", os.path.join(OUT, "turn.csv")], timeout=3600)
    tl = grab(tp, "TURN")
    lines.append(tl)
    m = re.search(r"TURN runs (\d+) falls (\d+) self-collision runs (\d+) leg-on-ground runs (\d+)", tl)
    if m:
        M["turn_falls"], M["turn_self_collision"], M["turn_leg_ground"] = (float(m.group(i)) for i in (2, 3, 4))
    for w, v in re.findall(r"\|wz\| (\S+): (\S+?)[,\s]", tl):
        M[f"turn_yaw_ratio_{w}"] = num(v)
    m = re.search(r"sideways reached / commanded (\S+)", tl)
    if m:
        M["turn_side_ratio"] = num(m.group(1))

    # Where the speed above rolling comes from: thigh and knee share of the stance stroke.
    sp = sh(["scripts/stroke_probe.py", "--policy", HH, "--deploy-cfg", deploy_hh, "--speed", "7"], timeout=900)
    sl = grab(sp, "STROKE")
    lines.append(sl)
    m = re.search(r"front (\S+) \(thigh (\S+) knee (\S+)\) rear (\S+) \(thigh (\S+) knee (\S+)\) \| thigh in stance (\d+)% knee (\d+)%", sl)
    if m:
        M["stroke_hub_front"], M["stroke_hub_rear"] = num(m.group(1)), num(m.group(4))
        M["stroke_thigh_front"], M["stroke_thigh_rear"] = num(m.group(2)), num(m.group(5))
        M["stroke_thigh_stance_pct"], M["stroke_knee_stance_pct"] = num(m.group(7)), num(m.group(8))

# ---- TensorBoard -----------------------------------------------------------------------------
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

w = SummaryWriter(os.path.join(run, "_checks"))
for k, v in M.items():
    if isinstance(v, float) and v == v and not k.startswith("t_"):
        w.add_scalar(f"Checks/{k}", v, it)
w.close()

# ---- history, dips against the stage start ---------------------------------------------------
hist_path = os.path.join(CHK, "history.json")
hist = json.load(open(hist_path)) if os.path.exists(hist_path) else {}
hist[str(it)] = M
json.dump(hist, open(hist_path, "w"), indent=1)
# Cap ceiling for the trainer: best MuJoCo top speed of the last three checks plus the lead.
try:
    _tf = GAIT.curriculum
    _tops = [hist[k].get("top_speed", float("nan")) for k in sorted(hist, key=int)[-3:]]
    _tops = [t for t in _tops if t == t]
    if _tops:  # same rule as twofold_curriculum.ceiling_from_speed (not imported: it needs torch)
        _c = _tf.x_start + math.floor((max(_tops) + _tf.x_cap_lead - _tf.x_start) / _tf.x_step + 0.5 + 1e-6) * _tf.x_step
        _c = min(max(_c, _tf.x_start), _tf.x_limit)
        with open(os.path.join(CHK, "cap_ceiling.tmp"), "w") as _f:
            _f.write(f"{_c:.2f}\n")
        os.replace(os.path.join(CHK, "cap_ceiling.tmp"), os.path.join(CHK, "cap_ceiling"))
        lines.append(f"    CAP ceiling {_c:.2f} m/s (best top speed of the last {len(_tops)} checks {max(_tops):.2f} + {_tf.x_cap_lead:g})")
except Exception as _e:  # the ceiling must never break a check
    lines.append(f"    CAP ceiling not written: {_e}")
# Default baseline: the first checkpoint that moves (a standing policy "passes" drift trivially).
moving = [k for k, h in hist.items() if h.get("top_speed", 0.0) >= 0.5] or list(hist)
start = os.environ.get("XT_STAGE_START") or min(moving, key=int)
base = hist.get(str(start), {})
HIGHER_IS_BETTER = ("top_speed", "cruise_0kg", "cruise_10kg", "drift_net_pass", "drift_hh_pass",
                    "drift_hh_official_pass", "drift_net_official_pass", "turn_side_ratio",
                    "turn_yaw_ratio_0.5", "turn_yaw_ratio_1", "turn_yaw_ratio_2",
                    "along_speed_0kg", "along_speed_10kg", "along_speed_worst")
TOL = {"along_speed_0kg": 0.05, "along_speed_10kg": 0.05, "along_speed_worst": 0.05, "top_speed": 0.05, "cruise_0kg": 0.05, "cruise_10kg": 0.05, "accuracy_err": 0.02,
       "drift_net_pass": 0.0, "drift_hh_pass": 0.0}
dips = []
for k, v in M.items():
    b = base.get(k)
    if k.startswith("t_") or b is None or not (v == v and b == b) or str(start) == str(it):
        continue
    if k in HIGHER_IS_BETTER:
        worse = v < b - TOL.get(k, 0.0)
    elif k.endswith(("falls", "self_collision", "leg_ground", "gates_failed", "_heading_deg", "_course_deg", "_side_m", "health_fails")) or k == "accuracy_err":
        worse = v > b + TOL.get(k, (0.5 if k.endswith(("_heading_deg", "_course_deg", "_side_m")) else 0.0))
    else:
        continue
    if worse:
        dips.append(f"DIP {k}: {v:.3g} (stage start {start}: {b:.3g})")
lines += dips or [f"no dip against the stage start ({start})"]


# ---- best folders ------------------------------------------------------------------------------
def save_best(name, score, info):
    d = os.path.join(run, name)
    i = os.path.join(d, "best_info.json")
    prev = json.load(open(i)) if os.path.exists(i) else None
    if prev is not None and score <= prev["score"]:
        return f"{name}: {prev['checkpoint']}"
    os.makedirs(os.path.join(d, "params"), exist_ok=True)
    shutil.copy2(os.path.join(run, f"model_{it}.pt"), os.path.join(d, "model_best.pt"))
    for src, dst in ((f"deploy_model_{it}.yaml", "deploy.yaml"), ("agent.yaml", "agent.yaml")):
        if os.path.exists(os.path.join(run, "params", src)):
            shutil.copy2(os.path.join(run, "params", src), os.path.join(d, "params", dst))
    json.dump({"checkpoint": f"model_{it}", "score": score, **info}, open(i, "w"), indent=1)
    return f"{name}: model_{it} (new)"


best = []
top, falls = M.get("top_speed", float("nan")), M.get("suite_falls", float("nan"))
if top == top and top < 1.0:
    top = float("nan")  # nothing qualifies before the policy drives at 1 m/s
if top == top and falls == 0:
    best.append(save_best("best_measured", top, {"top_speed": top}))
if full and top == top:
    clean = M.get("kerb_falls") == 0 and M.get("official_falls") == 0 and M.get("battery_self_collision") == 0
    if clean:
        dk = "drift_hh_pass" if HEADING_OBS else "drift_net_pass"
        score = min(top, 7.0) / 6.0 + (1.0 - M.get("accuracy_err", 1.0)) + M.get(dk, 0.0)
        best.append(save_best("best_balanced", score, {k: M.get(k) for k in ("top_speed", "accuracy_err", dk)}))
    if clean and falls == 0 and M.get("battery_falls") == 0:
        score = M.get("drift_hh_pass", 0.0) * 10.0 + M.get("cruise_10kg", 0.0)
        best.append(save_best("best_robust", score, {k: M.get(k) for k in ("drift_hh_pass", "cruise_0kg", "cruise_10kg")}))
lines.append("BEST " + (" | ".join(best) or "none qualified"))

# ---- report ------------------------------------------------------------------------------------------
eta = re.findall(r"ETA:\s*([\d:]+)", open(LOG, errors="ignore").read()) if os.path.exists(LOG) else []
rep = os.path.join(CHK, "report.md")
with open(rep, "a") as f:
    if os.path.getsize(rep) == 0:
        f.write(f"# {RUN}\n\nRun folder: `{os.path.relpath(run, REPO)}`\n")
    f.write(f"\n## {it} ({time.strftime('%Y-%m-%d %H:%M')}{', ETA ' + eta[-1] if eta else ''}{', full' if full else ''})\n\n")
    f.write("\n".join(f"    {l}" for l in lines) + "\n")
print(f"=== CHECK {it}{' (full)' if full else ''}")
print("\n".join(lines))
print("TIMES " + " ".join(f"{k[2:]}:{v}s" for k, v in M.items() if k.startswith("t_")))
