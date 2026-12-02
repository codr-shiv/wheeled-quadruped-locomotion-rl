"""FlySky CT6B (FS-R6B receiver -> ESP32 -> USB serial) as a velocity-command source.

Pipeline: ESP32 line -> raw pulse widths (us) -> calibrated, normalised controls -> (vx, vy, wz).

Three inputs, on the spring-centred sticks of a Mode 2 transmitter (all return to 0 = stop):

    vx  right stick up/down     CH2 (elevator)   up = forward, down = reverse
    vy  right stick left/right  CH1 (aileron)    right = move right
    wz  left stick left/right   CH4 (rudder)     right = turn right; centred = heading held

Safety rules, applied in ``RCInput.command()`` (everything else returns a zero command):
* data must be fresh (< 0.25 s old) and none of the 3 channels may be stale (no pulses for 100 ms);
* commands start only after all 3 sticks have been centred (at start-up and after any fault), so a
  stick held at start or a glitch never makes the robot jump;
* the FS-R6B keeps sending the last stick positions when the transmitter is switched off, so always
  let go of the sticks before switching the transmitter off.

The calibration file is written by ``rc_calibrate.py``.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_CAL = Path(os.environ.get("XT_RC_CAL", Path.home() / ".config" / "xterra" / "rc_calibration.json"))
# Team CT6B calibration shipped with the gym branch (rc/rc_calibration.json): used when this machine has none yet.
# rc_calibrate.py still saves to DEFAULT_CAL, so a fresh calibration on this machine takes precedence.
BUNDLED_CAL = next((p for p in (Path(__file__).resolve().parent / "rc_calibration.json",
                                Path(__file__).resolve().parents[2] / "rc" / "rc_calibration.json") if p.is_file()), None)

# command -> (stick, expected channel on a Mode 2 CT6B). Calibration confirms the channel.
AXES = {"vx": ("RIGHT stick, up/down", 2), "vy": ("RIGHT stick, left/right", 1), "wz": ("LEFT stick, left/right", 4)}

# Full-stick commands (both directions): vx +-6 m/s, vy +-1 m/s, wz +-1.5 rad/s.
LIMITS = {"vx": (-6.0, 6.0), "vy": (-1.0, 1.0), "wz": (-1.5, 1.5)}
EXPO = {"vx": 0.0, "vy": 0.0, "wz": 0.0}         # linear: command proportional to stick (raise for finer control near centre)
FRESH_S = 0.25
START_TOL_US = 100     # at start a stick counts as released within this of its calibrated centre
MIN_DEADBAND_US = 25   # dead zone around the centre, at least


# --------------------------------------------------------------------------- serial reader
@dataclass
class Frame:
    pw: list[int]                 # 6 pulse widths, us
    stale_mask: int = 0           # bit i: channel i+1 has no pulses
    t: float = 0.0                # host receive time (time.monotonic)
    seq: int = -1


@dataclass
class LinkStats:
    lines: int = 0
    frames: int = 0
    bad_checksum: int = 0
    garbage: int = 0
    dropped_seq: int = 0
    started: float = field(default_factory=time.monotonic)

    def rate_hz(self) -> float:
        return self.frames / max(time.monotonic() - self.started, 1e-6)


def parse_line(line: str) -> tuple[int, list[int], int] | None:
    """``RC,seq,c1..c6,stale,checksum`` (rc_reader.ino) or the old ``c1,...,c6`` format.
    Returns (seq, pulse widths, stale mask), or None for a corrupt line."""
    line = line.strip()
    if line.startswith("RC,"):
        body, _, cs = line[3:].rpartition(",")
        try:
            x = 0
            for ch in body:
                x ^= ord(ch)
            if x != int(cs):
                raise ValueError("checksum")
            f = [int(v) for v in body.split(",")]
        except ValueError:
            return None
        if len(f) != 8:
            return None
        return f[0], f[1:7], f[7]
    parts = line.split(",")
    if len(parts) == 6:
        try:
            pw = [int(p) for p in parts]
        except ValueError:
            return None
        return -1, pw, 0
    return None


class SerialRC:
    """Background thread reading the ESP32. ``latest()`` returns the newest Frame (or None)."""

    def __init__(self, port: str = DEFAULT_PORT, baud: int = 115200):
        import serial  # pyserial

        self.port, self.baud = port, baud
        try:
            self.ser = serial.Serial(port, baud, timeout=0.05)
            time.sleep(0.5)
            self.ser.reset_input_buffer()
        except Exception as e:  # noqa: BLE001  ESP32 not plugged in yet: the reader thread keeps retrying
            self.ser = None
            print(f"[RC] {port} not available ({e.__class__.__name__}); will connect when it is plugged in",
                  flush=True)
        self.reconnects = 0
        self.stats = LinkStats()
        self._frame: Frame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        """Read everything waiting in the serial buffer and keep only the NEWEST valid line.

        When the main program keeps Python busy (MuJoCo, the policy), this thread runs late and lines
        pile up in the USB buffer. Reading them one by one would replay old stick positions seconds
        late (each stamped as fresh); draining the buffer and using the last line avoids that."""
        buf = b""
        if self.ser is None:
            self._reopen()
        while not self._stop.is_set():
            try:
                chunk = self.ser.read(self.ser.in_waiting or 1)
            except Exception:  # noqa: BLE001  (unplugged / ESP32 reset): reopen the port when it is back
                buf = b""
                self._reopen()
                continue
            if not chunk:
                continue
            buf += chunk
            if b"\n" not in buf:
                continue
            *lines, buf = buf.split(b"\n")          # keep the unfinished tail for the next read
            newest = None
            for raw in lines:
                self.stats.lines += 1
                p = parse_line(raw.decode("ascii", errors="ignore"))
                if p is None:
                    if raw.startswith(b"RC,"):
                        self.stats.bad_checksum += 1
                    else:
                        self.stats.garbage += 1
                    continue
                self.stats.frames += 1
                newest = p
            if newest is not None:
                seq, pw, stale = newest
                with self._lock:
                    self._frame = Frame(pw=pw, stale_mask=stale, t=time.monotonic(), seq=seq)

    def _reopen(self) -> None:
        import serial

        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        while not self._stop.is_set():
            time.sleep(0.5)
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
                self.reconnects += 1
                print(f"[RC] serial port {self.port} reconnected", flush=True)
                return
            except Exception:  # noqa: BLE001  (not back yet)
                continue

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._stop.set()
        self._th.join(timeout=1.0)
        if self.ser is not None:
            self.ser.close()


# --------------------------------------------------------------------------- calibration
@dataclass
class ControlCal:
    ch: int                       # 1..6
    kind: str                     # "stick" | "throttle" | "knob" | "switch"
    lo: float                     # pulse width at the NEGATIVE / zero / off end (after direction)
    hi: float                     # pulse width at the POSITIVE / full / on end
    center: float | None = None   # sticks: resting pulse width
    deadband: float = 10.0        # us around the centre (sticks) or the zero end (throttle)

    def norm(self, pw: float) -> float:
        """Sticks: -1..1 (0 inside the deadband); throttle / knob: 0..1; switch: 0 or 1."""
        if self.kind == "switch":
            return 1.0 if (pw - self.lo) / (self.hi - self.lo) > 0.5 else 0.0
        if self.kind == "stick":
            c, d = self.center, pw - self.center
            span = (self.hi - c) if (d > 0) == (self.hi > c) else (c - self.lo)
            x = abs(d)
            if x <= self.deadband:
                return 0.0
            v = min((x - self.deadband) / max(abs(span) - self.deadband, 1.0), 1.0)
            s = 1.0 if (d > 0) == (self.hi > c) else -1.0
            return s * v
        t = (pw - self.lo) / (self.hi - self.lo)                 # throttle / knob, 0..1
        dz = self.deadband / abs(self.hi - self.lo)
        return min(max((t - dz) / (1.0 - dz), 0.0), 1.0)


@dataclass
class Calibration:
    controls: dict[str, ControlCal]   # keys: "vx", "vy", "wz"
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CAL) -> "Calibration":
        path = Path(path)
        if not path.is_file() and path == DEFAULT_CAL and BUNDLED_CAL is not None:
            print(f"[RC] no calibration at {path}: using the team calibration {BUNDLED_CAL}", flush=True)
            path = BUNDLED_CAL
        d = json.loads(path.read_text())
        cal = cls(controls={k: ControlCal(**v) for k, v in d["controls"].items() if k in AXES},
                  meta=d.get("meta", {}))
        for c in cal.controls.values():
            c.deadband = max(c.deadband, MIN_DEADBAND_US)
        return cal

    def save(self, path: Path | str = DEFAULT_CAL) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"controls": {k: vars(v) for k, v in self.controls.items()},
                                 "meta": self.meta}, indent=1))
        return p

    def read(self, frame: Frame) -> dict[str, float]:
        return {k: c.norm(frame.pw[c.ch - 1]) for k, c in self.controls.items()}

    def channels_used(self) -> list[int]:
        return sorted({c.ch for c in self.controls.values()})


# --------------------------------------------------------------------------- commands
def _expo(x: float, e: float) -> float:
    return (1.0 - e) * x + e * x * x * x


@dataclass
class Command:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    active: bool = False          # commands are passing (sticks were centred after start / fault)
    reason: str = "no data"


class RCInput:
    """Serial reader + calibration + the safety rules -> Command."""

    def __init__(self, port: str = DEFAULT_PORT, cal: Path | str = DEFAULT_CAL, limits: dict | None = None,
                 link: "SerialRC | None" = None):
        self.cal = Calibration.load(cal)
        missing = [k for k in AXES if k not in self.cal.controls]
        if missing:
            raise RuntimeError(f"RC calibration has no {missing}: run scripts/rc_calibrate.py again")
        self.link = link if link is not None else SerialRC(port)
        self.limits = dict(LIMITS, **(limits or {}))
        self._active = False

    def _fault(self, reason: str) -> Command:
        self._active = False
        return Command(reason=reason)

    def command(self) -> Command:
        f = self.link.latest()
        if f is None:
            return self._fault("no data from ESP32")
        age = time.monotonic() - f.t
        if age > FRESH_S:
            return self._fault(f"data {age:.1f} s old (USB / ESP32?)")
        stale = [ch for ch in self.cal.channels_used() if f.stale_mask & (1 << (ch - 1))]
        if stale:
            return self._fault(f"no pulses on CH{stale} (transmitter / receiver / wiring)")
        if not self._active:
            # Start (and restart after a fault) only with the sticks released. "Released" = within
            # START_TOL_US of the calibrated centre; the current resting values then become zero,
            # because the resting position drifts (trim sliders, spring): 1510 -> 1498 -> 1481 us seen.
            cs = self.cal.controls
            off = {k: f.pw[c.ch - 1] - c.center for k, c in cs.items()}
            if any(abs(v) > START_TOL_US for v in off.values()):
                return Command(reason="let go of all sticks to start")
            for k, c in cs.items():
                c.center = float(f.pw[c.ch - 1])
            self._active = True
        u = self.cal.read(f)
        x = u["vx"]
        vx = x * (self.limits["vx"][1] if x > 0 else -self.limits["vx"][0])
        vy = -_expo(u["vy"], EXPO["vy"]) * self.limits["vy"][1]     # stick right = move right (vy < 0)
        wz = -_expo(u["wz"], EXPO["wz"]) * self.limits["wz"][1]     # stick right = turn right (wz < 0)
        return Command(vx=vx, vy=vy, wz=wz, active=True, reason="DRIVING")

    def close(self) -> None:
        self.link.close()
