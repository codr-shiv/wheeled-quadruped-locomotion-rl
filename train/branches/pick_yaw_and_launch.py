"""Pick the S4T yaw variant and launch the full S4T re-run (user 2026-12-01 ~08:00, asleep: "just pick the best and
start S4T training and continue"). Rule fixed before the results:
  1. safety vs S4T m1000 (reference, same seeds): slope battery 15-25 deg falls and self-contacts not higher; broad 72
     not significantly worse (Wilson intervals overlap); no fall in the slope yaw / hold set;
  2. among safe variants: highest mean turning-while-driving ratio (turn3 up / across, 0 and 10 kg, 0-25 deg),
     ties -> mean spin ratio;
  3. none safe -> keep the current S4T (no re-run) and go to S4V.
Then: yaw_track into configs/pipeline.yaml, archive logs/pipeline/S4T + its run dir, drop S4T from state, [decision]
line, train/launch.sh."""
import json, math, shutil, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402

E = REPO / "logs/branches/screens/eval"
VAR = {"Y3": {"std": 0.25, "weight": 3.0}, "Y45": {"std": 0.25, "weight": 4.5}}


def broad(p):
    r = json.load(open(p)); return sum(1 for x in r if x.get("fell")), len(r)


def slope(p):
    d = json.load(open(p))["results"]
    return sum(bool(v.get("fell")) for v in d.values()), sum(1 for v in d.values() if v.get("self_contact_ticks", 0) > 0)


def yaw(p):
    d = json.load(open(p))["results"]
    turn = [v["wz_ratio"] for k, v in d.items() if "_turn3_" in k and v.get("wz_ratio") is not None]
    spin = [v["wz_ratio"] for k, v in d.items() if "_spin_" in k and v.get("wz_ratio") is not None]
    hold = max((v.get("hold_speed_mps") or 0) for k, v in d.items() if "_hold_" in k)
    return sum(turn) / len(turn), sum(spin) / len(spin), any(v.get("fell") for v in d.values()), hold


def main():
    ref_b = broad(REPO / "logs/branches/screens/eval/lock8/terrain72.json")
    ref_s = slope(REPO / "logs/branches/screens/eval/lock8/slope/audit.json")
    ref_y = yaw(REPO / "logs/branches/screens/eval/slope_yaw/S4T_g1000/audit/audit.json")
    _, hi_ref = rp.wilson(*ref_b)
    rows, safe = {}, []
    for v in VAR:
        try:
            b = broad(E / f"val_{v}/terrain72.json"); s = slope(E / f"val_{v}/slope/audit.json")
            y = yaw(E / f"val_{v}/slope_yaw/audit.json")
        except Exception as e:  # missing evaluation = not safe
            rows[v] = {"error": str(e)}; continue
        lo, _ = rp.wilson(*b)
        ok = s[0] <= ref_s[0] and s[1] <= ref_s[1] and lo <= hi_ref and not y[2]
        rows[v] = {"broad": b, "slope_falls_selfc": s, "turn": round(y[0], 3), "spin": round(y[1], 3),
                   "yaw_set_fell": y[2], "hold_max": round(y[3], 3), "safe": ok}
        if ok:
            safe.append(v)
    rows["REF_S4T_m1000"] = {"broad": ref_b, "slope_falls_selfc": ref_s, "turn": round(ref_y[0], 3),
                             "spin": round(ref_y[1], 3), "hold_max": round(ref_y[3], 3)}
    out = E / "yaw_pick.json"
    pick = max(safe, key=lambda v: (rows[v]["turn"], rows[v]["spin"])) if safe else None
    json.dump({"rows": rows, "pick": pick}, open(out, "w"), indent=1)
    print(json.dumps({"rows": rows, "pick": pick}, indent=1), flush=True)
    st = rp.load_state()
    if pick is None:
        rp.log(st, f"[decision] S4T yaw validation: no variant safe ({rows}); current S4T kept, S4V next")
        rp.save_state(st); return 0
    # config
    cfgp = REPO / "configs/pipeline.yaml"; txt = cfgp.read_text()
    old = "  yaw_track: null"
    assert old in txt
    y = VAR[pick]
    txt = txt.replace(old, f"  yaw_track: {{std: {y['std']}, weight: {y['weight']}}}", 1)
    cfgp.write_text(txt)
    # archive the first S4T (pipeline dir + run dir out of logs/him_rsl_rl, state entry)
    ts = time.strftime("%Y%m%d_%H%M")
    arc = rp.PIPE / f"_superseded_{ts}_S4T_v1_no_yaw"
    arc.mkdir(parents=True)
    shutil.move(str(rp.PIPE / "S4T"), str(arc / "S4T"))
    for d in (REPO / "logs/him_rsl_rl/mjlab/e2e/dhav1w").glob("*_e2e_S4T*"):
        shutil.move(str(d), str(arc / d.name))
    shutil.copy(rp.PIPE / "state.json", arc / "state.json.before")
    old_s4t = st["stages"].pop("S4T", None)
    json.dump(old_s4t, open(arc / "S4T_state.json", "w"), indent=1)
    rp.log(st, f"[decision] S4T re-run with yaw_track {pick} {y} (user asleep: 'pick the best and start S4T'). "
               f"Validation (72 broad / slopes 15-25 / slope-yaw set, lock w_eps 8): {rows}. First S4T archived in {arc.name}.")
    rp.save_state(st)
    subprocess.run(["bash", str(REPO / "train/launch.sh")], check=True,
                   env={**__import__("os").environ, "PY": "/home/team8914/miniconda3/envs/dhav/bin/python"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
