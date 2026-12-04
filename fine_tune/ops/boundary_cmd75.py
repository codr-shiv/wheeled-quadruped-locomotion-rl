"""Round-boundary change (user 2026-12-05: "we have trained the policy up to 7.5 m/s, make sure to check up till here").

    python fine_tune/ops/boundary_cmd75.py --after-round 1

1. touch <hub>/STOP: the coordinator stops by itself right after round N is decided;
2. apply fine_tune/ops/cmd75_evaluator.patch: at cap >= 7.5 the evaluator also probes cmd 7.5 (speed at 34 / 33 / 35
   rad/s, 0 / 10 kg; sustained torque) and the speed score spreads its weights over 6.0 / 6.5 / 7.0 / 7.5 (members
   evaluated without 7.5 fall back to the common commands);
3. probe REF (hi75) at cmd 7.5 the same way (same export, same tools) and merge into ref/metrics.json, so members and
   REF are compared on the same commands; the torque bound uses the worst RMS over all commands incl. 7.5;
4. re-sync state.json's code hash (old -> new in PBT_LOG.md and provenance/config_changes.json), round N + 1,
   remove STOP / STOPPED, relaunch xt-robustmaxnew, re-arm xt-after-search.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
import common as K  # noqa: E402

AFTER = ["systemd-run", "--user", "--unit=xt-after-search", f"--working-directory={REPO}", "/bin/bash",
         str(REPO / "fine_tune" / "ops" / "after_search.sh")]   # re-arm the after-search watcher (transient unit)

CFG = REPO / "fine_tune" / "robustmaxnew.yaml"
PATCH = REPO / "fine_tune" / "ops" / "cmd75_evaluator.patch"


def probe_ref(H: Path) -> dict:
    import speedmax as S
    ev = H / "ref" / "eval"
    pol = next(ev.glob("S4V/gates/*/export/final_unclamped.pt"))
    out = H / "ref" / "cmd75"
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in K.EXTRA_SCRUB}
    env.update({"OMP_NUM_THREADS": "1", "XT_EVAL_WHEEL_MODE": "damping"})
    for w, name in (("34.0", "probe"), ("33.0", "probe33"), ("35.0", "probe35")):
        f = out / f"speed_{w}.json"
        if not f.exists():
            subprocess.call([K.PY, "train/eval/speed_probe.py", str(pol), "--cmds", "7.5", "--payloads", "0", "10",
                             "--workers", "4", "--actuator-model", "xterra2026", "--out", str(f)], cwd=REPO,
                            env={**env, "XT_EVAL_WHEEL_WMAX": w}, stdout=open(out / f"speed_{w}.log", "w"),
                            stderr=subprocess.STDOUT)
    tq = out / "torque_rms.json"
    if not tq.exists():
        subprocess.call([K.PY, "train/eval/torque_rms_probe.py", f"m={pol}", "--cmds", "7.5", "--payloads", "0", "10",
                         "--workers", "4", "--out", str(tq)], cwd=REPO, env={**env, "XT_EVAL_WHEEL_WMAX": "34.0"},
                        stdout=open(out / "torque_rms.log", "w"), stderr=subprocess.STDOUT)
    m = K.read_json(H / "ref" / "metrics.json")
    for w, name in (("34.0", "probe"), ("33.0", "probe33"), ("35.0", "probe35")):
        for r in K.read_json(out / f"speed_{w}.json") or []:
            m.setdefault(name, {})[f"{float(r['v_cmd']):g}@{float(r['kg']):g}kg"] = float(r.get("vx_mean", 0.0))
    rows = (K.read_json(ev / "torque_rms.json") or []) + (K.read_json(tq) or [])
    m["torque"] = S.torque_max(rows)
    m["cmd75_added"] = K.now()
    K.write_json(H / "ref" / "metrics.json", m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after-round", type=int, required=True)
    a = ap.parse_args()
    C = K.load_cfg(CFG)
    H = K.hub(C)
    (H / "STOP").touch()
    K.log(H, f"[ops] STOP requested: after round {a.after_round}, add cmd 7.5 to the evaluation (boundary_cmd75.py)")
    while not (H / "STOPPED").exists():
        time.sleep(60)
    txt = (H / "STOPPED").read_text()
    if f"after round {a.after_round}:" not in txt or "user STOP file" not in txt:
        K.log(H, f"[ops] NOT applying cmd 7.5: STOPPED says {txt.strip()!r}")
        subprocess.call(AFTER)   # a real end: let the after-search run
        return 2
    st = json.load(open(H / "state.json"))
    old = st["code_hash"]
    if old != K.code_hash(C):
        K.log(H, "[ops] NOT applying: the code changed since init (hash differs)")
        return 3
    if subprocess.call(["git", "apply", "-p1", str(PATCH)], cwd=REPO) != 0:
        K.log(H, f"[ops] NOT applying: {PATCH.name} does not apply")
        return 4
    m = probe_ref(H)
    K.log(H, f"[ops] REF at cmd 7.5: 34 rad/s 0 kg {m['probe'].get('7.5@0kg')} / 10 kg {m['probe'].get('7.5@10kg')}, "
             f"torque {m['torque']['nm']:.2f} N*m ({m['torque']['v_cmd']} m/s, {m['torque']['kg']} kg)")
    new = K.code_hash(K.load_cfg(CFG))
    st.update({"code_hash": new, "round": a.after_round + 1, "phase": "round"})
    json.dump(st, open(H / "state.json", "w"), indent=1)
    rec = H / "provenance" / "config_changes.json"
    hist = json.load(open(rec)) if rec.exists() else []
    hist.append({"at": K.now(), "after_round": a.after_round, "change": {"cmd 7.5": PATCH.name},
                 "old_code_hash": old, "new_code_hash": new,
                 "why": "user 2026-12-05: policy trained to 7.5 m/s; evaluate speed / torque up to 7.5; REF re-probed"})
    rec.parent.mkdir(parents=True, exist_ok=True)
    json.dump(hist, open(rec, "w"), indent=1)
    for f in ("STOP", "STOPPED"):
        (H / f).unlink(missing_ok=True)
    K.log(H, f"[ops] resumed at round {a.after_round + 1} with cmd 7.5 checks; code hash {old[:12]} -> {new[:12]}")
    rc = subprocess.call(["bash", str(REPO / C.get("launcher", "fine_tune/launch_robustmaxnew.sh"))], cwd=REPO)
    subprocess.call(AFTER)
    return rc


if __name__ == "__main__":
    sys.exit(main())
