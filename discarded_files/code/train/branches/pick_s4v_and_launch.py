"""After the S4V screens (run_s4v_screen.sh): pick the S4V variant by SLOPE_PLAN.md 10.3 (+ the 2026-12-01 wheel-contact
rule) and launch the full S4V stage (user asleep 2026-12-01: "pick the best ... and continue"). Rule, fixed before
the results, every check vs the S4T winner's baseline v_base (same seeds, cap 6.5, export wheel lock):
  broad 72 falls not significantly worse (Wilson); slope battery 15-25 deg falls and self-contacts not higher;
  same-side gap (audit min_same_side_clear_m) >= speed.same_side.floor; same-side wheel contacts (ww_probe) not above
  the baseline beyond Poisson noise (ww_worse); flat top speed at 0 kg (max over the probed commands) >= base + 0.1.
Among passing variants: highest 0 kg top speed (ties: fewer broad falls). None passing -> log and stop (no S4V).
Then: the variant's values into configs/pipeline.yaml, S4V `hold` removed, [decision] line, train/launch.sh."""
import json, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402

E = REPO / "logs/branches/screens/eval"
VARS = ("G", "4", "4a", "4t")


def load(tag):
    d = E / f"v_{tag}"
    r = json.load(open(d / "terrain72.json")); b = (sum(1 for x in r if x.get("fell")), len(r))
    s = json.load(open(d / "slope/audit.json"))["results"]
    sl = (sum(bool(v.get("fell")) for v in s.values()), sum(1 for v in s.values() if v.get("self_contact_ticks", 0) > 0))
    gap = rp.same_side_gap(json.load(open(d / "audit/audit.json")))
    sp = json.load(open(d / "speedprobe.json"))
    top = {kg: max((float(x["vx_mean"]) for x in sp if float(x["kg"]) == kg), default=None) for kg in (0.0, 10.0)}
    ww = d / ("ww.json" if tag == "base" else f"v_{tag}.ww.json")
    n = len(json.load(open(ww))["events"]) if ww.exists() else None
    return {"broad": b, "slope": sl, "gap": gap, "top0": top[0.0], "top10": top[10.0], "ww": n}


def main():
    P = rp.load_cfg(); floor = float(P["speed"]["same_side"]["floor"])
    base = load("base"); _, hi = rp.wilson(*base["broad"])
    rows, ok = {"base": base}, []
    for v in VARS:
        try:
            r = load(v)
        except Exception as e:  # noqa: BLE001
            rows[v] = {"error": str(e)}; continue
        why = []
        if rp.wilson(*r["broad"])[0] > hi: why.append("broad worse")
        if r["slope"][0] > base["slope"][0] or r["slope"][1] > base["slope"][1]: why.append("slopes worse")
        if not (r["gap"] >= floor): why.append(f"gap {r['gap']} < {floor}")
        if r["ww"] is None or base["ww"] is None or rp.ww_worse(base["ww"], r["ww"]): why.append("wheel contacts")
        if r["top0"] is None or base["top0"] is None or r["top0"] < base["top0"] + 0.1: why.append("no speed gain")
        r["fails"] = why; rows[v] = r
        if not why: ok.append(v)
    pick = max(ok, key=lambda v: (rows[v]["top0"], -rows[v]["broad"][0])) if ok else None
    json.dump({"rows": rows, "pick": pick}, open(E / "s4v_pick.json", "w"), indent=1)
    print(json.dumps({"rows": rows, "pick": pick}, indent=1), flush=True)
    st = rp.load_state()
    if pick is None:
        rp.log(st, f"[decision] S4V screens: no variant passes 10.3 ({rows}); S4V NOT started, report to the user")
        rp.save_state(st); return 0
    cfgp = REPO / "configs/pipeline.yaml"; t = cfgp.read_text()
    if pick == "G":
        t = t.replace("same_side: {enabled: true,", "same_side: {enabled: false,", 1)
    if pick == "4t":
        t = t.replace("thigh_drive: {weight: 0.0,", "thigh_drive: {weight: 1.0,", 1)
    if pick == "4a":
        t = re.sub(r"(name: S4V,.*?anchor_beta: )0\.3", r"\g<1>0.1", t, count=1, flags=re.S)
    t2 = re.sub(r"accept_vs: S4T,\s*\n\s*hold: true\}", "accept_vs: S4T}", t, count=1)
    assert "hold: true" not in t2.split("name: S4V", 1)[1].split("\n  - ", 1)[0], "S4V hold not removed"
    cfgp.write_text(t2)
    rp.load_cfg()   # still valid YAML
    rp.log(st, f"[decision] S4V variant {pick} picked by SLOPE_PLAN 10.3 + wheel-contact rule (user asleep: 'pick the best "
               f"and continue'); screens: {rows}. S4V hold removed; full S4V launched.")
    rp.save_state(st)
    subprocess.run(["bash", str(REPO / "train/launch.sh")], check=True,
                   env={**os.environ, "PY": "/home/team8914/miniconda3/envs/dhav/bin/python"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
