#!/usr/bin/env python3
"""Write a TensorBoard "Custom Scalars" dashboard with only the curves that matter.

    python scripts/tb_dashboard.py <logdir>
    tensorboard --logdir <logdir>        # then open the CUSTOM SCALARS tab

Six charts only: speed, reward, drift, falls, four-leg contact share, self-collision. Everything else stays under SCALARS. Checks/* come from
the MuJoCo checks every 100 iterations (scripts/overnight_check.py); the rest from
training. <logdir> is the folder you point TensorBoard at (a run folder, or a folder of
runs). The layout is written to <logdir>/_dashboard/ and does not touch the
runs themselves, so it is safe while training is running.
"""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

LAYOUT = {
    "gait run: the six that matter": {
        "1. Speed: measured top speed, speed along the straight line at 0 / 10 kg, and the commanded cap (m/s)": [
            "Multiline", [r"Checks/top_speed$", r"Checks/along_speed_0kg$", r"Checks/along_speed_10kg$",
                          r"Curriculum/twofold/cap_x$"]],
        "2. Reward (training mean)": ["Multiline", [r"Train/mean_reward$"]],
        "3. Drift: heading after 100 m at 2 / 4 / 7 m/s, worst payload case, official physics step (deg; pass 5)": [
            "Multiline", [r"Checks/drift_hh_official_.*_heading_deg$"]],
        "4. Falls: top-speed fall share in training, falls in the MuJoCo checks": [
            "Multiline", [r"Curriculum/twofold/hi_falls$", r"Checks/suite_falls$", r"Checks/battery_falls$",
                          r"Checks/official_falls$"]],
        "6. Self-collision runs: battery and turning test (must be 0 for the leaderboard)": [
            "Multiline", [r"Checks/battery_self_collision$", r"Checks/turn_self_collision$"]],
        "5. Four legs: ground-contact share per leg (equal = shared work)": [
            "Multiline", [r"Curriculum/gait/stance_(FL|FR|RL|RR)$"]],
    },
}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]) / "_dashboard"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("events.out.tfevents.*"):  # one layout only: drop the previous one
        f.unlink()
    w = SummaryWriter(str(out))
    w.add_custom_scalars(LAYOUT)
    w.close()
    print(f"[OK] dashboard layout written to {out}; open TensorBoard's CUSTOM SCALARS tab")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
