"""Extra runs on top of the 432-run battery, same instrument and pass rule
(no 57 deg / 0.2 s fall, zero self-collision steps).

    python bb_extra.py --bb <export> --scenes <existing results>/scenes.json --out <dir> [--jobs 4]

Runs: the forward band around 3 m/s (where the teammate policy self-collided),
the top range up to its declared 7.2 m/s, a 25 s run at 7.2, and 7.2 m/s with a
10 kg payload (COM +14 cm) and with a 250 N x 0.1 s lateral push.
"""
import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_harness as h  # noqa: E402


def runs():
    out = [h.R("extra", "fwd_band", v, vx=v, dur=10.0) for v in (2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3)]
    out += [h.R("extra", "fwd_top", v, vx=v, dur=10.0) for v in (5.5, 6.0, 6.5, 7.0, 7.2)]
    out += [h.R("extra", "dash25s", 7.2, vx=7.2, dur=25.0)]
    out += [h.R("extra", "payload10kg_z0.14", 7.2, vx=7.2, dur=10.0, payload=10.0, com_z=0.14)]
    out += [h.R("extra", f"push250_{s}y", 7.2, vx=7.2, dur=10.0, push=(250.0, (0, d, 0), 4.0, 0.1))
            for s, d in (("+", 1), ("-", -1))]
    return out


def hidden(v=7.2):
    """What could make the hidden eval read ~2.6 m/s at the declared top command:
    physics step, payload, actuator model."""
    out = [h.R("hidden", "dt", dt, vx=v, dur=10.0, dt=dt) for dt in (0.0005, 0.001, 0.002, 0.005, 0.01)]
    out += [h.R("hidden", f"payload_z{z}", kg, vx=v, dur=10.0, payload=kg, com_z=z)
            for kg in (2.5, 5.0, 10.0) for z in (0.10, 0.14)]
    out += [h.R("hidden", "payload10kg_z0.14_dt", dt, vx=v, dur=10.0, payload=10.0, com_z=0.14, dt=dt) for dt in (0.005, 0.01)]
    out += [h.R("hidden", "ideal_motor", v, vx=v, dur=10.0, actuator="ideal")]
    out += [h.R("hidden", "uneven", hh, vx=v, dur=10.0, scene=f"uneven:{hh}") for hh in (0.02, 0.06)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--set", choices=("extra", "hidden"), default="extra")
    a = ap.parse_args()
    bb, out = Path(a.bb).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scenes = json.loads(Path(a.scenes).read_text())
    sel = runs() if a.set == "extra" else hidden()
    miss = sorted({r["scene"] for r in sel} - set(scenes))
    if miss:
        print(f"STOP: scenes {miss} not in {a.scenes}"); return 2
    print(f"[extra] {len(sel)} runs, policy {bb / 'submission' / 'final.pt'} -> {out}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(lambda r: h.run_one(r, bb, out, scenes), sel))
    print(f"\n{'run':40s} {'vx':>6s} {'best1s':>6s} {'peak':>6s} {'prog_v':>6s} {'fell':>5s} {'self%':>6s}  pairs")
    for o in res:
        sc = 100 * (o.get("selfcol_steps_frac") or 0.0)
        print(f"{o['id']:40s} {h._f(o.get('vx_after2p5s')):6.2f} {h._f(o.get('vx_best1s')):6.2f} {h._f(o.get('vx_peak')):6.2f} "
              f"{h._f(o.get('progress_speed')):6.2f} {str(o.get('fell_57deg_0p2s')):>5s} {sc:6.1f}  "
              f"{o.get('selfcol_pairs') or ''}{'' if o.get('ok') else '  ERROR ' + str(o.get('error'))}")
    print(f"--- {sum(bool(o.get('passed')) for o in res)}/{len(res)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
