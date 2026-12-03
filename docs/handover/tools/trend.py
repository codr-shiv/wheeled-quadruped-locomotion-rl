"""Per-iteration trend of run C's key terms from the training log. usage: trend.py LOG [every]"""
import re, sys
txt = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1]).read())
every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
blocks = txt.split("Learning iteration")[1:]
keys = ["track_lin_vel_x_exp", "track_lin_vel_x_progress", "smooth_target_rate", "smooth_joint_acc", "leg_power_pos",
        "ride_heave", "ride_attitude_rate", "mean episode length", "fell_over", "self_collision", "mean action std", "lin_vel_x_max"]
hdr = ["it", "F", "rate", "acc", "power", "heave", "ride", "eplen", "fell", "selfc", "std", "vxmax", "C/F"]
print(" ".join(f"{h:>7s}" for h in hdr))
for b in blocks:
    it = int(b.split("/")[0])
    if it % every: continue
    v = {}
    for k in keys:
        m = re.search(re.escape(k) + r":\s*(-?[\d.eE+-]+|nan)", b)
        v[k] = float(m.group(1)) if m else float("nan")
    F = v["track_lin_vel_x_exp"] + v["track_lin_vel_x_progress"]
    C = -(v["smooth_target_rate"] + v["smooth_joint_acc"] + v["leg_power_pos"] + v["ride_heave"])
    row = [it, F, v["smooth_target_rate"], v["smooth_joint_acc"], v["leg_power_pos"], v["ride_heave"], v["ride_attitude_rate"],
           v["mean episode length"], v["fell_over"], v["self_collision"], v["mean action std"], v["lin_vel_x_max"], C / F if F else 0]
    print(" ".join(f"{x:7.0f}" if i in (0, 7) else f"{x:7.3f}" for i, x in enumerate(row)))
