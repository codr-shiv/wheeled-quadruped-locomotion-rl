"""Reset the saved speed cap of a checkpoint (copy) so a resume starts from a cap the policy can track.

    python scripts/set_curriculum.py <model_N.pt> <out.pt> --cap-x 4.75

The forward cap rises when the top speed band is tracked within 14 %. If it rose on evidence
that no longer holds (run 10b: a loose gate; gait_v2b: a resume that put the fleet on level-0
terrain for 600 iterations) the fleet trains on targets it cannot reach, and the robustness level
rho, which follows the cap, is too high as well. This writes a copy with ``cap_x`` set, rho
lowered to the ceiling that belongs to that cap, and the gate statistics and streaks cleared, so
the cap has to be earned again. Weights, optimizer, iteration and terrain levels are untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def reset_state(st: dict, cap_x: float, tf, cap_y: float | None = None, cap_yaw: float | None = None) -> dict:
    """Return the two-fold state with a new forward cap (and optionally sideways and yaw caps)."""
    from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import rho_ceiling

    out = dict(st)
    out["cap_x"] = float(cap_x)
    out["rho"] = min(float(st.get("rho", 0.0)), rho_ceiling(tf, float(cap_x)))
    if cap_y is not None:
        out["cap_y"] = min(max(float(cap_y), tf.y_start), tf.y_limit)
    if cap_yaw is not None:
        out["cap_yaw"] = min(max(float(cap_yaw), tf.yaw_start), tf.yaw_limit)
    for k in ("streak_x", "streak_y", "streak_yaw"):
        out[k] = 0
    out["sums"] = {k: 0.0 for k in st.get("sums", {})}
    out["eps_hi"], out["falls_hi"] = 0.0, 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--cap-x", type=float, required=True)
    ap.add_argument("--cap-y", type=float, default=None, help="sideways cap [m/s] (default: unchanged)")
    ap.add_argument("--cap-yaw", type=float, default=None, help="yaw cap [rad/s] (default: unchanged)")
    a = ap.parse_args()
    import torch
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

    ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
    st = ckpt["xt_curriculum"]["_xt_speed_twofold"]
    if not GAIT.curriculum.x_start <= a.cap_x <= GAIT.curriculum.x_limit:
        raise SystemExit(f"cap {a.cap_x} outside [{GAIT.curriculum.x_start}, {GAIT.curriculum.x_limit}]")
    new = reset_state(st, a.cap_x, GAIT.curriculum, a.cap_y, a.cap_yaw)
    ckpt["xt_curriculum"]["_xt_speed_twofold"] = new
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, a.dst)
    print(f"cap_y {st['cap_y']:.2f} -> {new['cap_y']:.2f}, cap_yaw {st['cap_yaw']:.2f} -> {new['cap_yaw']:.2f}")
    print(f"cap_x {st['cap_x']:.2f} -> {new['cap_x']:.2f}, rho {st['rho']:.3f} -> {new['rho']:.3f}, gate statistics cleared -> {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
