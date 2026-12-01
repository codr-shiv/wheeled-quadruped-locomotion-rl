import serial
import time

PORT = "/dev/ttyUSB0"  # Change to /dev/ttyACM0 if needed
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=0.1)
time.sleep(1)  # Wait for serial connection to settle
ser.reset_input_buffer()

mins = [9999] * 6
maxs = [0] * 6
curr = [1500] * 6

print("Connected! Move all sticks and knobs to their full extremes.")
print("Leave sticks centered before pressing Ctrl+C to see final summary.\n")

try:
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parts = line.split(",")
        if len(parts) == 6:
            try:
                vals = [int(p) for p in parts]
                for i in range(6):
                    # Filter out occasional startup glitches
                    if 850 <= vals[i] <= 2150:
                        curr[i] = vals[i]
                        if vals[i] < mins[i]:
                            mins[i] = vals[i]
                        if vals[i] > maxs[i]:
                            maxs[i] = vals[i]

                status = " | ".join(
                    [f"CH{i+1}: {curr[i]:4d} [{mins[i]:4d}..{maxs[i]:4d}]" for i in range(6)]
                )
                print(f"\r{status}", end="", flush=True)
            except ValueError:
                pass

except KeyboardInterrupt:
    print("\n\n--- Calibration Results (Copy these into your MuJoCo script) ---")
    print(f"CH_MIN = {mins}")
    print(f"CH_CENTER = {curr}  # Resting values when stopped")
    print(f"CH_MAX = {maxs}")
finally:
    ser.close()