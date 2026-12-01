# Driving the robot with a FlySky CT6B

Chain: **CT6B transmitter -> FS-R6B receiver -> ESP32 (pulse timing) -> USB serial -> PC ->
velocity command (vx, vy, wz) -> policy**. The same PC side drives the MuJoCo simulator now and the
robot later, so practising in simulation trains exactly the controls used on the day.

| File | What |
|---|---|
| `rc_control/rc_reader/rc_reader.ino` | ESP32 firmware: 6 channels, 100 Hz, checksum, signal-loss flags |
| `scripts/_rc_input.py` (repo) | serial reader, calibration, safety rules, stick -> command |
| `scripts/rc_calibrate.py` (repo) | calibration + live test |
| `scripts/Terrain.py --rc` (repo) | drive the simulated robot with the transmitter |

## 1. Controls (Mode 2 transmitter)

| Command | Stick | Channel | Range |
|---|---|---|---|
| **vx** forward / reverse | RIGHT stick up / down | CH2 | -2.0 .. +6.65 m/s |
| **vy** sideways | RIGHT stick left / right | CH1 | +-0.5 m/s |
| **wz** turn | LEFT stick left / right | CH4 | +-4.0 rad/s |

All three sticks spring back to the centre: **let go = stop** (and, for wz, hold the current heading).
The ranges are the trained ones from `submission/deploy.yaml`. Not used: left stick up/down
(throttle), knobs, switches. The **4 small trim sliders** next to the sticks shift each centre: set all
four to the middle before calibrating and never touch them while driving.

## 2. Setup

1. Flash `rc_reader/rc_reader.ino` to the ESP32 (Arduino IDE, board "ESP32 Dev Module"). Wiring:
   receiver CH1-CH6 signal -> GPIO 32, 33, 25, 26, 27, 14; common ground. Close the Serial Monitor
   after uploading (it blocks the port).
2. `pip install pyserial` in the `dhav` env.
3. Transmitter ON, receiver powered; the receiver LED must be **solid** (blinking = not bound: re-bind).

## 3. Calibrate

```bash
cd fresh/xterra_high_speed_challenge
python scripts/rc_calibrate.py --raw     # numbers must change when you move the sticks
python scripts/rc_calibrate.py           # calibrate (about 1 minute), then live test
python scripts/rc_calibrate.py --test    # live test only
```
Live-test checklist: released sticks read `+0.00`; each stick reaches `+-1.00`; RIGHT stick UP ->
`vx > 0`; RIGHT stick RIGHT -> `vy < 0` (moves right); LEFT stick RIGHT -> `wz < 0` (turns right).

## 4. Safety rules (in `_rc_input.py`)

| Situation | Result |
|---|---|
| start-up, or after any fault | zero command until all 3 sticks are centred |
| no new data for 0.25 s (USB unplugged, ESP32 crash) | zero command |
| a used channel without pulses for 0.1 s (receiver unpowered, wire off) | zero command |
| transmitter switched off / out of range | **not detected**: the FS-R6B keeps sending the last positions |

So: **let go of the sticks before switching the transmitter off**, and keep the robot in range.

## 5. Practice in the simulator

```bash
python scripts/teleop_flat.py --rc            # flat checkerboard, no disturbances
python scripts/Terrain.py --rc                # competition-like terrain
python scripts/Terrain.py --rc --gamma 1      # payload, low friction, obstacles
```
Simulator keys still work (R reset, P / O shove, K friction change, G harder, H HUD); the speed keys
are overridden by the transmitter.

| # | Drill | Goal |
|---|---|---|
| 1 | Half stick forward, release, repeat | feel acceleration and the stop |
| 2 | Straight line 20 s at 30 / 60 / 100 % stick | straight heading: leave the turn stick alone |
| 3 | 60 s dash at full stick | count metres; only small turn-stick touches |
| 4 | Figure-of-eight at about 2 m/s | turning without tipping |
| 5 | Dash with shoves (P / O) | no over-correction |
| 6 | Dash at `--gamma 1` | ease off on rough ground |
| 7 | Stop from full speed (release) | know the stopping distance |

The run is scored on distance in 60 s with no re-run after a fall: log drill 3 distances and falls.
