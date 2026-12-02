#!/usr/bin/env python3
"""Transmitter check: FlySky CT6B -> FS-R6B receiver -> ESP32 (rc_reader.ino) -> USB -> this laptop.

Walks the chain from the laptop outwards and stops at the FIRST broken link, telling you what to do:

  1. python packages      pyserial installed
  2. USB device           an ESP32 USB-serial chip (CP210x / CH34x / FTDI / native USB) is plugged in
  3. permission           your user may open the port (dialout group)
  4. port free            no other program (Terrain.py, teleop, Arduino serial monitor, ...) holds it
  5. USB link             bytes actually arrive; kernel USB errors (e.g. "status: -71") are looked up
  6. ESP32 firmware       lines are rc_reader.ino frames at ~100 Hz with good checksums, no restarts
  7. receiver / TX        pulses on the driving channels (stale = transmitter off, not bound, or wire off)
  8. calibration          ~/.config/xterra/rc_calibration.json exists and the released sticks sit at centre
  9. sticks (optional)    move each stick when asked; the matching command must follow (--sticks)

    python rc/rc_check.py              # steps 1-8, exit code 0 = ready to drive
    python rc/rc_check.py --sticks     # + the guided stick test
    python rc/rc_check.py --live       # after the checks: live command view until Ctrl+C
    python rc/rc_check.py --port /dev/ttyUSB1

Calibrate (first time, new transmitter, or step 8 fails): python rc/rc_calibrate.py
"""
from __future__ import annotations

import argparse
import glob
import grp
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

G, R, Y, B, N = ('\033[32m', '\033[31m', '\033[33m', '\033[1m', '\033[0m') if sys.stdout.isatty() else ('',) * 5
USB_CHIPS = ('CP210', 'CP2102', 'Silicon_Labs', 'CH340', 'CH341', 'CH34', 'QinHeng', 'FTDI', 'FT232', 'Espressif',
             'USB_JTAG', 'USB_Single_Serial', 'wch')


def ok(msg):
    print(f'  {G}[OK]{N} {msg}')


def warn(msg):
    print(f'  {Y}[!]{N}  {msg}')


def fail(step, msg, fixes):
    print(f'  {R}[X]{N}  {msg}')
    print(f'\n{B}STOPPED at step {step}. Do this, then run the check again:{N}')
    for i, f in enumerate(fixes, 1):
        print(f'   {i}. {f}')
    sys.exit(1)


def head(n, title):
    print(f'{B}{n}. {title}{N}')


# --------------------------------------------------------------------------------------------- helpers
def find_ports():
    """[(device, description)], ESP32-looking USB-serial devices first."""
    out = []
    for link in sorted(glob.glob('/dev/serial/by-id/*')):
        out.append((os.path.realpath(link), os.path.basename(link)))
    seen = {d for d, _ in out}
    for dev in sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*')):
        if dev not in seen:
            out.append((dev, 'no by-id name'))
    out.sort(key=lambda p: not any(c.lower() in p[1].lower() for c in USB_CHIPS))
    return out


def port_users(port):
    real, users = os.path.realpath(port), []
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            if any(os.path.realpath(f'/proc/{pid}/fd/{fd}') == real for fd in os.listdir(f'/proc/{pid}/fd')):
                users.append(f'PID {pid}: {open(f"/proc/{pid}/cmdline").read().replace(chr(0), " ").strip()[:100]}')
        except OSError:
            continue
    return users


def kernel_usb_errors(dev, minutes=10):
    """Recent kernel lines about this tty / its USB driver that mean a broken USB link."""
    name = os.path.basename(dev)
    cmds = [['journalctl', '-k', '--no-pager', '-q', '--since', f'-{minutes}min'], ['dmesg', '--since', f'-{minutes}min'],
            ['dmesg']]
    for c in cmds:
        try:
            txt = subprocess.run(c, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        if txt:
            bad = [ln for ln in txt.splitlines()
                   if (name in ln or 'cp210x' in ln or 'ch341' in ln or 'ftdi' in ln)
                   and any(k in ln for k in ('status: -71', 'status: -32', 'error -71', '-EPROTO', 'failed', 'disconnect',
                                             'unable to enumerate', 'over-current'))]
            return bad[-6:]
    return []


def read_raw(port, seconds):
    """(bytes, error) read with DTR/RTS released so the ESP32 is not held in reset by the auto-reset circuit."""
    import serial

    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 0.1
    s.dtr = False
    s.rts = False
    data, err = b'', None
    try:
        s.open()
        t = time.monotonic()
        while time.monotonic() - t < seconds:
            data += s.read(4096)
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        try:
            s.close()
        except Exception:  # noqa: BLE001
            pass
    return data, err


# --------------------------------------------------------------------------------------------- checks
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', default=None, help='serial port (default: auto-detect)')
    ap.add_argument('--sticks', action='store_true', help='guided stick test after the checks')
    ap.add_argument('--live', action='store_true', help='live command view after the checks (Ctrl+C to stop)')
    ap.add_argument('--cal', type=Path, default=None, help='calibration file (default ~/.config/xterra/rc_calibration.json)')
    a = ap.parse_args()
    print(f'{B}Transmitter check{N}  (transmitter ON, receiver powered, ESP32 plugged in)\n')

    head(1, 'Python packages')
    try:
        import serial  # noqa: F401
    except ImportError:
        fail(1, 'pyserial is not installed in this Python', [f'{sys.executable} -m pip install pyserial'])
    import _rc_input as rc
    ok(f'pyserial (python {sys.executable})')

    head(2, 'USB device')
    ports = find_ports()
    if a.port:
        port = a.port
        if not os.path.exists(port):
            fail(2, f'{port} does not exist. Serial devices present: {[p for p, _ in ports] or "none"}',
                 ['plug the ESP32 in (or use --port with one of the devices above)'])
    elif not ports:
        fail(2, 'no USB-serial device at all (/dev/ttyUSB*, /dev/ttyACM* empty)',
             ['plug the ESP32 into the laptop DIRECTLY (no hub)',
              'use a DATA USB cable: many cables are charge-only. Swap the cable if unsure',
              'still nothing: run  sudo dmesg -w  while plugging it in; no new lines = cable / port / board dead'])
    else:
        port = ports[0][0]
    for dev, desc in ports:
        ok(f'{dev}  ({desc})' + ('   <- using this' if dev == os.path.realpath(port) else ''))

    head(3, 'Permission')
    if not os.access(port, os.R_OK | os.W_OK):
        st = os.stat(port)
        group = grp.getgrgid(st.st_gid).gr_name
        in_group = group in [grp.getgrgid(g).gr_name for g in os.getgroups()]
        fail(3, f'your user cannot open {port} (owned by group "{group}")',
             [f'sudo usermod -aG {group} $USER   then LOG OUT and back in (or reboot)'] if not in_group else
             ['you were added to the group but this login session predates it: log out and back in'])
    ok(f'{port} readable and writable')

    head(4, 'Port free')
    users = port_users(port)
    if users:
        fail(4, 'another program has the port open: ' + '; '.join(users),
             ['close it (the viewer / teleop window, Arduino IDE Serial Monitor, screen/minicom), or',
              f'kill {" ".join(u.split()[1].rstrip(":") for u in users)}'])
    ok('no other program holds it')

    head(5, 'USB link (do bytes arrive?)')
    data, err = read_raw(port, 2.5)
    kerr = kernel_usb_errors(port)
    if err is not None or not data:
        why = f'error: {err}' if err is not None else 'the port opened but NOTHING arrived in 2.5 s'
        fixes = []
        if kerr or (err is not None and 'returned no data' in str(err)):
            print(f'  {R}[X]{N}  {why}')
            for ln in kerr:
                print(f'       kernel: {ln.strip()[-110:]}')
            fail(5, 'the USB link between the laptop and the ESP32 is failing (protocol errors such as "status: -71" '
                    'mean the electrical USB connection is bad, not the software)',
                 ['unplug the ESP32, wait 5 s, plug it into a DIFFERENT USB port directly on the laptop (no hub, no dock)',
                  'swap the USB cable for a short, known-good DATA cable',
                  'unplug the receiver from the ESP32 power pins and test again: if it now works, the receiver is '
                  'browning out the board; power the receiver from its own 5 V (shared ground)',
                  'press the ESP32 EN/RST button once, then run the check again'])
        fixes = ['press the ESP32 EN/RST button once (it may be stuck in the boot loader), then run the check again',
                 'unplug / replug the ESP32; try another USB port and cable',
                 'still nothing: flash rc/firmware/rc_reader.ino (Arduino IDE, board "ESP32 Dev Module", 115200 baud)']
        fail(5, why, fixes)
    ok(f'{len(data)} bytes in 2.5 s')
    if kerr:
        warn('kernel reported USB errors in the last 10 min (link worked now, but it is flaky: swap cable / port if '
             'it drops):')
        for ln in kerr[-3:]:
            print(f'       {ln.strip()[-110:]}')

    head(6, 'ESP32 firmware')
    lines = [ln.decode('ascii', 'ignore').strip() for ln in data.split(b'\n')[1:-1]]
    frames = [p for p in (rc.parse_line(ln) for ln in lines) if p is not None]
    rcl = [ln for ln in lines if ln.startswith('RC,')]
    if not frames and data.count(0) > 0.95 * len(data):
        fail(6, f'only zero bytes arrive ({len(data)} in 2.5 s, more than 115200 baud can carry): the ESP32 transmit '
                'line is held LOW, i.e. the ESP32 is not running (no power to the chip, brown-out, or stuck in reset). '
                'The laptop and the USB chip are fine',
             ['unplug ALL receiver wires from the ESP32 (power and signals), keep only USB, run the check again. '
              'Now OK (step 7 will say "no pulses") -> the receiver wiring drags the ESP32 down: check that receiver '
              '+ is on 5 V / VIN (never 3V3), that no wire touches TX / GPIO1, and power the receiver separately',
              'still zeros with only USB: press the EN/RST button once; check the ESP32 power LED is on',
              'still zeros: re-flash rc/firmware/rc_reader.ino (hold BOOT while it says "Connecting..."); if flashing '
              'fails too, the ESP32 board is damaged: swap it'])
    if not frames:
        sample = data[:80]
        if sum(32 <= c < 127 or c in (10, 13) for c in data) < 0.8 * len(data):
            fail(6, f'bytes arrive but are not text ({sample!r}): wrong baud rate or a different sketch',
                 ['flash rc/firmware/rc_reader.ino (Serial.begin(115200))'])
        fail(6, f'text arrives but it is not rc_reader frames: {lines[:2]}',
             ['flash rc/firmware/rc_reader.ino (the board runs another sketch)'])
    bad_cs = sum(1 for ln in rcl if rc.parse_line(ln) is None)
    rate = len(frames) / 2.5
    seqs = [f[0] for f in frames if f[0] >= 0]
    if not rcl:
        warn('old firmware (no checksum / signal-loss detection): flash rc/firmware/rc_reader.ino when convenient')
    if any(b < a2 for a2, b in zip(seqs, seqs[1:])):
        fail(6, 'the ESP32 RESTARTED during the check (sequence number went back): power dips',
             ['power the receiver from its own 5 V supply (common ground), not from the ESP32 pin',
              'use another USB cable / port (a weak port cannot power ESP32 + receiver)'])
    if rate < 60:
        warn(f'only {rate:.0f} frames/s (expected ~100): bad cable / hub, or the board is busy')
    else:
        ok(f'{rate:.0f} frames/s, {bad_cs} checksum errors')
    if bad_cs > 0.05 * max(len(rcl), 1):
        warn(f'{bad_cs} corrupt lines: electrical noise on the USB cable; swap it')

    head(7, 'Receiver and transmitter')
    seq, pw, stale = frames[-1]
    chans = ' '.join(f'CH{i + 1} {pw[i]}{"(no signal)" if stale & (1 << i) else ""}' for i in range(6))
    print(f'       {chans}')
    drive = [ch for _, ch in rc.AXES.values()]
    dead = [ch for ch in drive if stale & (1 << (ch - 1))]
    if dead:
        allc = stale & 0x3F == 0x3F
        fail(7, f'no pulses on {"ANY channel" if allc else f"CH{dead}"}',
             (['transmitter switched ON? (power LED on, battery not low)',
               'receiver powered? its LED must be SOLID. Blinking = not bound: bind it again (bind plug in BAT, '
               'power on, hold BIND on the transmitter while switching it on, remove the plug)',
               'receiver + / - and ground wired to the 5 V supply AND the ESP32 GND']
              if allc else [f'signal wire of CH{dead} -> ESP32 GPIO (CH1..CH6 = 32, 33, 25, 26, 27, 14) loose or swapped']))
    ok(f'pulses on the driving channels {drive}')
    if all(abs(pw[ch - 1] - pw[drive[0] - 1]) < 3 for ch in drive) and pw[drive[0] - 1] in (1000, 1500):
        warn('channels sit at the firmware defaults: maybe the receiver is not really sending (check its LED)')

    head(8, 'Calibration')
    cal_path = a.cal or rc.DEFAULT_CAL
    try:
        cal = rc.Calibration.load(cal_path)
    except FileNotFoundError:
        fail(8, f'no calibration file {cal_path}', [f'{sys.executable} {HERE / "rc_calibrate.py"}'])
    missing = [k for k in rc.AXES if k not in cal.controls]
    if missing:
        fail(8, f'calibration has no {missing}', [f'{sys.executable} {HERE / "rc_calibrate.py"}'])
    off = {k: pw[c.ch - 1] - c.center for k, c in cal.controls.items()}
    print('       released-stick offset from centre (us): ' + ', '.join(f'{k} {v:+.0f}' for k, v in off.items()))
    far = [k for k, v in off.items() if abs(v) > rc.START_TOL_US]
    if far:
        fail(8, f'{far} not at rest: driving would not start',
             ['let go of BOTH sticks and run the check again',
              'if they ARE released: centre the trim slider next to that stick, or recalibrate: '
              f'{sys.executable} {HERE / "rc_calibrate.py"}',
              'keep the top-right switch (CH2 dual rate) in its usual position'])
    ok(f'{cal_path} (from {cal.meta.get("date", "?")}); sticks at rest')

    if a.sticks:
        stick_test(rc, port, cal_path)
    print(f'\n{G}{B}READY: the transmitter drives. Start practising:{N}  ./practice.sh <policy.pt> [scene]')
    if a.live:
        live(rc, port, cal_path)
    sys.exit(0)


def stick_test(rc, port, cal_path):
    head(9, 'Stick test (move each stick fully when asked, then let go)')
    inp = rc.RCInput(port, cal_path)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3 and not inp.command().active:
            time.sleep(0.02)
        tests = [('vx', +1, 'RIGHT stick UP'), ('vx', -1, 'RIGHT stick DOWN'), ('vy', -1, 'RIGHT stick RIGHT'),
                 ('vy', +1, 'RIGHT stick LEFT'), ('wz', -1, 'LEFT stick RIGHT'), ('wz', +1, 'LEFT stick LEFT')]
        for key, sign, what in tests:
            print(f'       -> {what} (fully) ... ', end='', flush=True)
            t0, best = time.monotonic(), 0.0
            while time.monotonic() - t0 < 8:
                c = inp.command()
                v = getattr(c, key) * sign
                best = max(best, v)
                if best > 0.6 * abs(rc.LIMITS[key][1]):
                    break
                time.sleep(0.02)
            if best > 0.6 * abs(rc.LIMITS[key][1]):
                print(f'{G}ok{N} ({key} {sign * best:+.2f})')
            else:
                print(f'{R}no{N}')
                fail(9, f'{what} did not produce {key} (got {sign * best:+.2f}; last state: {inp.command().reason})',
                     ['dual-rate switch (top right) back to its usual position', 'recalibrate: python rc/rc_calibrate.py'])
            print('          let go ... ', end='', flush=True)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 8 and abs(getattr(inp.command(), key)) > 1e-6:
                time.sleep(0.02)
            print(f'{G}centred{N}' if abs(getattr(inp.command(), key)) < 1e-6 else f'{Y}not back to 0{N}')
    finally:
        inp.close()


def live(rc, port, cal_path):
    inp = rc.RCInput(port, cal_path)
    print('Live commands (Ctrl+C to stop):')
    try:
        while True:
            c = inp.command()
            print(f'\r  vx {c.vx:+5.2f}  vy {c.vy:+5.2f}  wz {c.wz:+5.2f}   {c.reason:<45}', end='', flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        inp.close()


if __name__ == '__main__':
    main()
