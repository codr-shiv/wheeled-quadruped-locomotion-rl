# Quickstart: drive a policy on our terrains with the transmitter

Full details: [XTERRA_GYM.md](XTERRA_GYM.md).

## Every time

```bash
conda activate dhav
cd <this repo>                     # e.g. ~/Desktop/code/xterra/gym_branch
./practice.sh <path/to/final.pt>   # endless lane (includes the 15/20/25 deg ramp tile)
```

To pick a scene, add its name after the policy:

```bash
./practice.sh <final.pt> ramps               # ramp course: up 15/20/25 deg, then down
./practice.sh <final.pt> myo_dense           # dense obstacle course
./practice.sh <final.pt> dash100             # fixed 100 m steering lane
./practice.sh <final.pt> flat --keyboard     # no transmitter
./practice.sh <final.pt> ramps --gamma 0     # nominal robot (default gamma is 1.0)
./practice.sh <final.pt> --vx-max 7          # full throttle = vx 7 m/s (default 6); --vx-rev 2 = full reverse -2 m/s
```

`practice.sh` first checks the transmitter chain, then opens the viewer. If the check fails, it prints what to fix and
offers to drive with the keyboard instead.

Any `.pt` works:
- an exported `final.pt` (any history length, including LSTM exports);
- a raw training checkpoint with an MLP actor, such as `model_N.pt` or `final_weights.pt`.

## Controls

| Transmitter (Mode 2) | Command |
|---|---|
| Right stick up / down | Forward / reverse (vx) |
| Right stick left / right | Sideways (vy) |
| Left stick left / right | Turn (wz) |

**Let go of all sticks to start.** The robot keeps its heading while you don't turn. Keep the top-right switch (dual
rate) in its usual position.

The keyboard drives whenever the transmitter isn't driving:

| Key | Action |
|---|---|
| W / S (or Up / Down) | vx |
| A / D (or Left / Right) | vy |
| J / L | wz |
| C | Lock heading |
| G | Change gamma |
| H | HUD on / off |
| R | Reset |

The viewer is the team's Terrain.py, copied unchanged into `terrain_tool/` from the `ultimate_test` branch, running
on this branch's scenes. **Its default is gamma 1.0** (10 kg payload, low wheel friction, 250 N pushes every 6 s). Add
`--gamma 0` for the nominal robot. Any other Terrain.py flag can also go after the scene name.

`ENGINE=gym ./practice.sh ...` uses the older gym-quadruped viewer (`examples/teleop.py`) instead.

## If the transmitter doesn't respond

```bash
python rc/rc_check.py            # stops at the first broken link and says what to do
python rc/rc_check.py --sticks   # also tests every stick direction
python rc/rc_check.py --live     # live vx / vy / wz numbers (Ctrl+C to stop)
```

Order of things to switch on:
1. ESP32 plugged into the laptop (directly, no hub);
2. receiver powered (LED solid; blinking means it needs binding);
3. transmitter ON.

**If the ESP32 gets hot, unplug it at once.** That is a wiring fault or a dead board.

## First time on a new machine

1. **Get the code:**
   ```bash
   git clone -b gym github-team:team-8914/xterra_high_speed_challenge.git xterra_gym
   cd xterra_gym
   ```
2. **Python packages** (skip if a `dhav`-like env exists):
   ```bash
   pip install mujoco torch pyyaml pyserial gymnasium scipy noise opencv-python
   ```
3. **Serial port permission:**
   ```bash
   sudo usermod -aG dialout $USER
   ```
   Then log out and back in.
4. **Calibration: nothing to do.** The team CT6B's calibration ships in `rc/rc_calibration.json` and is used
   automatically when the machine has none of its own. If the sticks don't sit at zero (`rc_check` step 8) or the
   range feels off, run `python rc/rc_calibrate.py` once. It saves to `~/.config/xterra/rc_calibration.json`, which
   then takes precedence over the bundled one.

## Hardware reference

**ESP32 firmware:** `rc/firmware/rc_reader.ino`. Flash it in the Arduino IDE with board "ESP32 Dev Module" and the
port set to `/dev/ttyUSB0`. Connect only USB while flashing. Hold BOOT if the upload stalls at `Connecting...`.

**Wiring, FS-R6B receiver to ESP32:**

| Receiver | ESP32 |
|---|---|
| CH1 signal | GPIO 32 |
| CH2 signal | GPIO 33 |
| CH4 signal | GPIO 26 |
| CH3 / CH5 / CH6 signal (optional) | GPIO 25 / 27 / 14 |
| + (any channel's middle pin) | VIN / 5V (**never 3V3**) |
| − | GND |

A 1 kΩ resistor in series on each signal wire is recommended.

## Without driving: batch test any policy

```bash
./run_policy.sh <final.pt> all -- --vx 2 --duration 10       # every scene, table + results/*.json
./run_policy.sh <final.pt> ramps -- --vx 2 --duration 40 --stop-x 47
```
