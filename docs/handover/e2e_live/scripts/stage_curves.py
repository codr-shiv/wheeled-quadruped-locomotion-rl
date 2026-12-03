"""Training curves of one pipeline stage per window, from its tensorboard event files.

Usage: python stage_curves.py S2 [window=250]
Columns: reward, episode length, value loss (median), std, forward cap, band error, demotions, falls, base contact,
self-collision, off-grid, xy / yaw tracking error, terrain level, track/progress/gait/stroke/cg/ride/torque/fall-penalty
reward terms.
"""
import glob
import math
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path(__file__).resolve().parents[4]
stage = sys.argv[1] if len(sys.argv) > 1 else "S2"
W = int(sys.argv[2]) if len(sys.argv) > 2 else 250
T = {"R": "Train/mean_reward", "len": "Train/mean_episode_length", "vl_med": "Loss/value", "std": "Policy/mean_std",
     "cap": "Curriculum/command_levels/lin_vel_x_max", "band": "Curriculum/command_levels/band_x_rel_err",
     "demot": "Curriculum/command_levels/x_demotions", "fall": "Episode_Termination/fell_over",
     "base": "Episode_Termination/base_contact", "sc": "Episode_Termination/self_collision",
     "offg": "Episode_Termination/off_grid", "err": "Metrics/twist/error_vel_xy", "erry": "Metrics/twist/error_vel_yaw",
     "terr": "Curriculum/terrain_levels/mean", "trkx": "Episode_Reward/track_lin_vel_x_exp",
     "prog": "Episode_Reward/track_lin_vel_x_progress", "diag": "Episode_Reward/diagonal_pair_gait",
     "strk": "Episode_Reward/stroke_headroom", "cgr": "Episode_Reward/cg_rate", "ride": "Episode_Reward/ride_attitude_rate",
     "stl": "Episode_Reward/soft_torque_limit", "fpen": "Episode_Reward/fall_penalty", "anch": "Loss/anchor"}
data = {}
for d in sorted(glob.glob(str(REPO / f"logs/him_rsl_rl/mjlab/e2e/dhav1w/*_e2e_{stage}*"))):
    if "ABORT" in d:
        continue
    for f in glob.glob(d + "/events*"):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags()["scalars"]:
            for e in ea.Scalars(t):
                data.setdefault(t, {})[e.step] = e.value
if not data:
    sys.exit(f"no event files for {stage}")
last = max(data["Train/mean_reward"])
print("it    " + "".join(f"{k:>8s}" for k in T))
for a in range(0, last + 1, W):
    row = []
    for k, t in T.items():
        v = sorted(x for s, x in data.get(t, {}).items() if a <= s < a + W and math.isfinite(x))
        row.append((v[len(v) // 2] if k == "vl_med" else sum(v) / len(v)) if v else float("nan"))
    print(f"{a:5d} " + "".join(f"{x:8.3g}" for x in row))
print("last iteration", last)
