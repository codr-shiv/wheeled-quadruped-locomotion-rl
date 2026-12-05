"""Round-boundary change of the limits (user 2026-12-05, "Yes, apply them"): after round 3 is decided

    falls          screen <= 12 / 288, fresh <= 12 / 288   (was 5 / 6; hi75 itself: 38 / 33)
    torque         not worse than REF (`torque_max: ref` = hi75's 28.51 N*m)  (was 26.5; hi75 is 26.5-28.5 at cmd 6.5-7.5)
    10 kg speed    tolerance vs REF 0.30 m/s at 34 rad/s, 0.35 at 33 rad/s     (was 0.10 / 0.15; 0 kg unchanged)

    systemd-run --user --unit xt-boundary-limits --working-directory=$PWD \
        /home/team8914/miniconda3/envs/dhav/bin/python fine_tune/ops/boundary_limits_r3.py --after-round 3

1. stop the after-search watcher (it would run `final` on the boundary STOPPED), touch <hub>/STOP: the coordinator
   stops by itself right after round N is decided (under the old limits);
2. apply fine_tune/ops/limits_r3.patch (config limits, per-payload speed tolerance in robustmaxnew.py, tests);
3. re-decide round N under the new limits (old decision.json / report kept as *_limits_r1-3.*), so round N + 1's
   parents and scales come from the new bounds. Rounds 1 .. N-1 keep their decisions (they ran as decided; under the
   new limits no member of rounds 1-2 passes either, checked 2026-12-05 11:20);
4. re-sync state.json's code hash (old -> new in PBT_LOG.md and provenance/config_changes.json), round N + 1,
   remove STOP / STOPPED, relaunch xt-robustmaxnew, re-arm xt-after-search. If the stop rule still fires under the new
   limits, the search stays stopped and the after-search watcher runs `final` instead.
"""
from __future__ import annotations

import argparse
import json
import shutil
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
PATCH = REPO / "fine_tune" / "ops" / "limits_r3.patch"
WHY = ("user 2026-12-05: falls <= 12 / 12 (5 / 6 unreachable: hi75 38 / 33), torque <= REF (hi75 itself above 26.5 at "
       "cmd >= 6.5), 10 kg speed tolerance 0.30 (W34) / 0.35 (W33); 0 kg tolerances, audit, push, gap, ww unchanged")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after-round", type=int, required=True)
    a = ap.parse_args()
    N = a.after_round
    C = K.load_cfg(CFG)
    H = K.hub(C)
    subprocess.call(["systemctl", "--user", "stop", "xt-after-search"])
    (H / "STOP").touch()
    K.log(H, f"[ops] STOP requested: after round {N}, new limits (boundary_limits_r3.py): {WHY}")
    while not (H / "STOPPED").exists():
        time.sleep(60)
    while subprocess.call(["systemctl", "--user", "is-active", "-q", "xt-robustmaxnew"]) == 0:
        time.sleep(10)
    txt = (H / "STOPPED").read_text()
    if f"after round {N}:" not in txt:
        K.log(H, f"[ops] NOT applying the new limits: STOPPED says {txt.strip()!r}")
        subprocess.call(AFTER)
        return 2
    st = json.load(open(H / "state.json"))
    old = st["code_hash"]
    if old != K.code_hash(C):
        K.log(H, "[ops] NOT applying: the code changed since init (hash differs)")
        return 3
    if subprocess.call(["git", "apply", "-p1", str(PATCH)], cwd=REPO) != 0:
        K.log(H, f"[ops] NOT applying: {PATCH.name} does not apply")
        return 4

    import coordinator as CO   # imported after the patch: robustmaxnew.py is the new one
    C = K.load_cfg(CFG)
    new = K.code_hash(C)
    R = K.rdir(H, N)
    for f, keep in ((R / "decision.json", R / "decision_limits_r1-3.json"),
                    (R / "decision_inputs.json", R / "decision_inputs_limits_r1-3.json"),
                    (H / "reports" / f"round_{N:02d}.md", H / "reports" / f"round_{N:02d}_limits_r1-3.md")):
        if f.exists() and not keep.exists():
            shutil.copy2(f, keep)
    d = CO.decide_round(C, H, st, N)
    acts = ", ".join(f"{m}: {x['action']} <- {x['parent']}" for m, x in d["actions"].items())
    CO.write_report(C, H, N)
    K.log(H, f"[ops] round {N} RE-DECIDED under the new limits: best {d.get('best')} (F {d.get('best_F')}); "
             f"actions {acts}; "
             f"old decision kept as decision_limits_r1-3.json")
    rec = H / "provenance" / "config_changes.json"
    hist = json.load(open(rec)) if rec.exists() else []
    hist.append({"at": K.now(), "after_round": N, "change": {"limits": PATCH.name, "limits_now": C["limits"]},
                 "old_code_hash": old, "new_code_hash": new, "redecided_round": N, "why": WHY,
                 "note": "stop-rule progress compares round N (new P_pen) with round N-1 (old P_pen)"})
    rec.parent.mkdir(parents=True, exist_ok=True)
    json.dump(hist, open(rec, "w"), indent=1)
    st["code_hash"] = new
    why = CO.stop_reason(C, st, N)
    if why:
        (H / "STOP").unlink(missing_ok=True)
        (H / "STOPPED").write_text(f"{K.now()} stopped after round {N}: {why} (new limits)\n")
        st["phase"] = "stopped"
        json.dump(st, open(H / "state.json", "w"), indent=1)
        K.log(H, f"[ops] new limits applied (code hash {old[:12]} -> {new[:12]}), but the stop rule fires: {why}. "
                 f"The after-search watcher runs `final`.")
        subprocess.call(AFTER)
        return 0
    st.update({"round": N + 1, "phase": "round"})
    json.dump(st, open(H / "state.json", "w"), indent=1)
    for f in ("STOP", "STOPPED"):
        (H / f).unlink(missing_ok=True)
    K.log(H, f"[ops] resumed at round {N + 1} with the new limits; code hash {old[:12]} -> {new[:12]}")
    rc = subprocess.call(["bash", str(REPO / C.get("launcher", "fine_tune/launch_robustmaxnew.sh"))], cwd=REPO)
    subprocess.call(AFTER)
    return rc


if __name__ == "__main__":
    sys.exit(main())
