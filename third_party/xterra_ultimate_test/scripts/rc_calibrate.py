#!/usr/bin/env python3
"""Calibrate the 3 driving sticks of a FlySky CT6B (FS-R6B -> ESP32 -> USB).

    python scripts/rc_calibrate.py            # calibrate, then live test
    python scripts/rc_calibrate.py --test     # live test with the saved calibration
    python scripts/rc_calibrate.py --raw      # raw pulse widths (wiring / binding check)
    python scripts/rc_calibrate.py --doctor   # something is wrong? checks everything, prints the fix
    options: --port /dev/ttyUSB0   --out <file>   (default ~/.config/xterra/rc_calibration.json)

    vx  RIGHT stick up/down      (CH2)
    vy  RIGHT stick left/right   (CH1)
    wz  LEFT stick left/right    (CH4)

For each stick it measures the resting centre, both end points (direction included), the noise and
how repeatably the stick re-centres (-> deadband), and confirms which channel the stick drives.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rc_input as rc  # noqa: E402

# command -> (prompt for the negative end, prompt for the positive end)
ENDS = {
    "vx": ("RIGHT stick fully DOWN (towards you)", "RIGHT stick fully UP (away from you)"),
    "vy": ("RIGHT stick fully LEFT", "RIGHT stick fully RIGHT"),
    "wz": ("LEFT stick fully LEFT", "LEFT stick fully RIGHT"),
}
MIN_MOVE_US = 150        # the stick must change its channel by at least this much
FULL_RANGE_US = 800      # a healthy channel spans about 1000-2000 us


def record(link: rc.SerialRC, seconds: float) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(6)]
    last, t_end = None, time.monotonic() + seconds
    while time.monotonic() < t_end:
        f = link.latest()
        if f is not None and (f.seq, f.t) != last:
            last = (f.seq, f.t)
            for i in range(6):
                out[i].append(f.pw[i])
        time.sleep(0.004)
    if not out[0]:
        sys.exit("No data from the ESP32: check the USB cable / port.")
    return out


def hold(link: rc.SerialRC, prompt: str, seconds: float = 1.5) -> tuple[list[float], list[float]]:
    input(f"  -> {prompt}, keep it there and press Enter ")
    time.sleep(0.3)
    s = record(link, seconds)
    return [statistics.median(c) for c in s], [statistics.pstdev(c) for c in s]


def live(link: rc.SerialRC, show) -> None:
    print("Ctrl+C to stop.\n")
    try:
        while True:
            f = link.latest()
            if f is not None:
                print("\r" + show(f) + " " * 6, end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def raw_view(f: rc.Frame) -> str:
    return " | ".join(f"CH{i + 1} {f.pw[i]:4d}{'!' if f.stale_mask & (1 << i) else ' '}" for i in range(6))


def bar(x: float, w: int = 11) -> str:
    k = round((x + 1.0) / 2.0 * (w - 1))
    return "[" + "".join("#" if i == k else ("|" if i == w // 2 else "-") for i in range(w)) + "]"


def calibrate(link: rc.SerialRC, out: Path) -> None:
    print("\n=== 0. Link check: move ALL sticks around for 3 s ===")
    input("  press Enter, then move the sticks ")
    s = record(link, 3.0)
    f = link.latest()
    span = [max(c) - min(c) for c in s]
    print(f"  {link.stats.rate_hz():.0f} frames/s, checksum errors {link.stats.bad_checksum}; "
          f"channel movement (us): " + ", ".join(f"CH{i + 1} {span[i]}" for i in range(6)))
    if f.stale_mask:
        print(f"  WARNING: no pulses on CH{[i + 1 for i in range(6) if f.stale_mask & (1 << i)]}")
    if max(span) < MIN_MOVE_US:
        sys.exit("\n  The channels do not follow the sticks. Check: transmitter ON, receiver LED SOLID (blinking ="
                 "\n  not bound: re-bind), receiver powered, signal wires on GPIO 32/33/25/26/27/14.")

    print("\n=== 1. Rest: let go of all sticks (trim sliders in the middle) ===")
    rest, rest_sd = hold(link, "sticks released", 3.0)

    print("\n=== 2. End points: hold each end ===")
    cal: dict[str, rc.ControlCal] = {}
    for k, (p_lo, p_hi) in ENDS.items():
        name, expect = rc.AXES[k]
        print(f"\n  {k}: {name}")
        a, _ = hold(link, p_lo)
        b, _ = hold(link, p_hi)
        d = [abs(b[i] - a[i]) for i in range(6)]
        order = sorted(range(6), key=lambda i: -d[i])
        ch = order[0] + 1
        if d[ch - 1] < MIN_MOVE_US:
            sys.exit(f"     this stick did not move any channel (largest change {d[ch - 1]:.0f} us). "
                     f"Check the wiring of CH{expect} and run again.")
        if ch != expect:
            print(f"     NOTE: it drives CH{ch}, not CH{expect} (Mode 1 transmitter or a remap): using CH{ch}")
        if d[order[1]] > 0.3 * d[ch - 1]:
            print(f"     WARNING: it also moves CH{order[1] + 1}: a MIX is active in the transmitter "
                  "(T6config: model type Airplane, mixes off)")
        if any(c.ch == ch for c in cal.values()):
            sys.exit(f"     CH{ch} is already used by another stick: check the transmitter mixes.")
        lo, hi = a[ch - 1], b[ch - 1]
        cal[k] = rc.ControlCal(ch=ch, kind="stick", lo=lo, hi=hi, center=rest[ch - 1])
        print(f"     CH{ch}: {lo:.0f} -> {hi:.0f} us ({'reversed' if hi < lo else 'normal'} direction)")
        if abs(hi - lo) < FULL_RANGE_US:
            print(f"     NOTE: span only {abs(hi - lo):.0f} us: end points (EPA) reduced or a trim at its limit")

    print("\n=== 3. Re-centring: wiggle BOTH sticks, let go, press Enter (3 times) ===")
    rel: dict[str, list[float]] = {k: [] for k in cal}
    for n in range(3):
        m, _ = hold(link, f"released {n + 1}/3", 0.6)
        for k, c in cal.items():
            rel[k].append(m[c.ch - 1])
    for k, c in cal.items():
        vals = rel[k] + [rest[c.ch - 1]]
        c.center = statistics.median(vals)
        spread = max(vals) - min(vals)
        c.deadband = float(max(10.0, round(4 * rest_sd[c.ch - 1] + spread + 4)))
        off = (c.center - (c.lo + c.hi) / 2) / (abs(c.hi - c.lo) / 2)
        print(f"  {k}: centre {c.center:.0f} us, noise {rest_sd[c.ch - 1]:.1f} us, re-centre spread "
              f"{spread:.0f} us -> deadband {c.deadband:.0f} us")
        if abs(off) > 0.15:
            print(f"     NOTE: centre is {off * 100:+.0f} % off the middle of the range: move that trim slider to the middle")

    p = rc.Calibration(controls=cal, meta={"date": time.strftime("%Y-%m-%d %H:%M"), "rest_us": rest,
                                           "rest_sd_us": rest_sd, "transmitter": "FlySky CT6B"}).save(out)
    print(f"\nSaved {p}")


def test_view(link: rc.SerialRC, cal_path: Path) -> None:
    try:
        inp = rc.RCInput(cal=cal_path, link=link)       # reuse the open serial link
    except RuntimeError as e:
        sys.exit(str(e))
    print("\n=== Live test ===")
    print("released sticks -> 0.00; RIGHT stick UP -> vx > 0; RIGHT stick RIGHT -> vy < 0 (moves right);")
    print("LEFT stick RIGHT -> wz < 0 (turns right).")

    def show(f: rc.Frame) -> str:
        c = inp.command()
        u = inp.cal.read(f)
        axes = " ".join(f"{k} {bar(u[k])}{u[k]:+.2f}" for k in rc.AXES)
        return f"{axes} || vx {c.vx:+5.2f} m/s  vy {c.vy:+5.2f} m/s  wz {c.wz:+5.2f} rad/s  {c.reason}"

    live(link, show)


def _port_users(port: str) -> list[str]:
    """Other processes that have ``port`` open (Linux /proc)."""
    import os

    real, users = os.path.realpath(port), []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
            if any(os.path.realpath(f"/proc/{pid}/fd/{fd}") == real for fd in fds):
                users.append(f"{pid} {open(f'/proc/{pid}/cmdline').read().replace(chr(0), ' ').strip()[:90]}")
        except OSError:
            continue
    return users


def doctor(port: str, cal_path: Path) -> None:
    """Check the whole chain and say what is wrong, in order. Exit code 0 = ready to drive."""
    import glob
    import os

    ok = True

    def bad(msg: str, fix: str) -> None:
        nonlocal ok
        ok = False
        print(f"  [X] {msg}\n      FIX: {fix}")

    print(f"RC doctor ({port})")
    if not os.path.exists(port):
        ports = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
        bad(f"{port} does not exist (found: {ports or 'no serial ports'})",
            "plug the ESP32 in (data USB cable, not charge-only)" if not ports else f"use --port {ports[0]}")
        sys.exit(1)
    users = _port_users(port)
    if users:
        bad("another program has the port open: " + "; ".join(users),
            "close it (pkill -f 'Terrain.py|rc_calibrate.py|teleop_flat.py', Arduino Serial Monitor)")
    try:
        link = rc.SerialRC(port)
    except Exception as e:  # noqa: BLE001
        bad(f"cannot open {port}: {e}", "check permissions (dialout group) and that nothing else uses it")
        sys.exit(1)
    time.sleep(1.5)                                  # the ESP32 restarts when the port opens
    frames, seqs, t0 = [], [], time.monotonic()
    last = None
    while time.monotonic() - t0 < 3.0:
        f = link.latest()
        if f is not None and (f.seq, f.t) != last:
            last = (f.seq, f.t)
            frames.append(f)
            seqs.append(f.seq)
        time.sleep(0.004)
    link.close()
    rate = len(frames) / 3.0
    print(f"  link: {rate:.0f} frames/s, checksum errors {link.stats.bad_checksum}, garbage {link.stats.garbage}")
    if not frames:
        bad("no data from the ESP32", "re-flash rc_control/rc_reader/rc_reader.ino; check the USB cable")
        sys.exit(1)
    if frames[-1].seq < 0:
        bad("old firmware (no signal-loss detection)", "flash rc_control/rc_reader/rc_reader.ino")
    if rate < 60:
        bad(f"only {rate:.0f} frames/s (expected ~100)", "another reader on the port, or a bad USB cable / hub")
    if any(b < a for a, b in zip(seqs, seqs[1:])):
        bad("the ESP32 RESTARTED during the check (power dip)",
            "power the receiver from its own 5 V supply (common ground), not the ESP32 pin; try another USB cable / port")
    f = frames[-1]
    if f.stale_mask:
        chs = [i + 1 for i in range(6) if f.stale_mask & (1 << i)]
        if len(chs) == 6:
            bad("no pulses on ANY channel", "transmitter ON? receiver powered? receiver LED solid (blinking = re-bind)?")
        else:
            bad(f"no pulses on CH{chs}", "check those signal wires (receiver -> GPIO 32/33/25/26/27/14)")
    try:
        cal = rc.Calibration.load(cal_path)
        missing = [k for k in rc.AXES if k not in cal.controls]
        if missing:
            bad(f"calibration has no {missing}", "python scripts/rc_calibrate.py")
        else:
            off = {k: f.pw[c.ch - 1] - c.center for k, c in cal.controls.items()}
            print("  released sticks, offset from calibrated centre (us): "
                  + ", ".join(f"{k} {v:+.0f}" for k, v in off.items()))
            far = [k for k, v in off.items() if abs(v) > rc.START_TOL_US]
            if far and not f.stale_mask:
                bad(f"{far} not at rest (more than {rc.START_TOL_US} us off): driving will not start",
                    "let go of the sticks; if they ARE released, centre that trim slider or recalibrate")
    except FileNotFoundError:
        bad(f"no calibration file {cal_path}", "python scripts/rc_calibrate.py")
    print("  RESULT: ready to drive" if ok else "  RESULT: fix the [X] items above, top first")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=rc.DEFAULT_PORT)
    ap.add_argument("--out", type=Path, default=rc.DEFAULT_CAL)
    ap.add_argument("--test", action="store_true", help="live test with the saved calibration")
    ap.add_argument("--raw", action="store_true", help="raw pulse widths (wiring / binding check)")
    ap.add_argument("--doctor", action="store_true", help="check the whole chain and say what is wrong")
    a = ap.parse_args()
    if a.doctor:
        doctor(a.port, a.out)
    link = rc.SerialRC(a.port)
    try:
        if a.raw:
            live(link, raw_view)
        elif a.test:
            test_view(link, a.out)
        else:
            calibrate(link, a.out)
            if input("\nStart the live test now? [Y/n]: ").strip().lower() != "n":
                test_view(link, a.out)
    finally:
        link.close()


if __name__ == "__main__":
    main()
