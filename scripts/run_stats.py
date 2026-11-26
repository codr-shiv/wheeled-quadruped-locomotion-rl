"""Summarise a training log at one iteration (the last block at or before N) plus the newest MuJoCo goal check.

    python scripts/run_stats.py <train_log> [N]

Prints one markdown block: training state, CG zones, hips, speed tracking, terminations, goal check."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def block(log: Path, n: int | None) -> tuple[int, dict[str, float]]:
    txt = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="ignore"))
    parts = re.split(r"Learning iteration (\d+)/\d+", txt)
    best = None
    for i in range(1, len(parts) - 1, 2):
        it = int(parts[i])
        if n is None or it <= n:
            best = (it, parts[i + 1])
    if best is None:
        raise SystemExit("no iteration yet")
    vals = {}
    for k, v in re.findall(r"^\s*([\w/ .\-]+?):\s+(-?[\d.,e+-]+|nan)\s*$", best[1], re.M):
        try:
            vals[k.strip()] = float(v.replace(",", ""))
        except ValueError:
            pass
    return best[0], vals


def goal(root: Path) -> dict | None:
    f = root / "goal_watch.log"
    if not f.exists():
        return None
    rows = [l for l in f.read_text(errors="ignore").splitlines() if l.startswith("[goal] {")]
    return json.loads(rows[-1][7:]) if rows else None


def main() -> int:
    log = Path(sys.argv[1])
    it, v = block(log, int(sys.argv[2]) if len(sys.argv) > 2 else None)
    g = lambda k, f="{:.3f}": f.format(v[k]) if k in v else "n/a"  # noqa: E731
    out = [f"### Iteration {it}",
           f"* Stage S{g('one_shot/stage_stage', '{:.0f}')}, caps vx {g('one_shot/cap_x', '{:.2f}')} m/s, "
           f"vy {g('one_shot/cap_y', '{:.2f}')}, yaw {g('one_shot/cap_yaw', '{:.2f}')} rad/s, rho {g('one_shot/rho', '{:.2f}')}, "
           f"cap ceiling {g('one_shot/stage_cap_ceiling', '{:.2f}')}",
           f"* Mean reward {g('mean reward', '{:.1f}')}, episode length {g('mean episode length', '{:.0f}')}/700, "
           f"falls {g('one_shot/stage_fall_frac')}, action std {g('mean action std', '{:.2f}')}",
           f"* Speed: error at cap {g('one_shot/hi_err')} m/s, low-speed error {g('one_shot/lo_err')}, "
           f"turn-error/command {g('one_shot/stage_yaw_err_rel')}",
           f"* CG zones (moving): zone 1 {g('monitor/cg_zone1_frac')}, zone 3 {g('monitor/cg_zone3_frac')}, "
           f"zone 4 {g('monitor/cg_zone4_frac')}, d worst 5 % {g('monitor/cg_d_p95')} m, inside 8 cm gate "
           f"{g('one_shot/stage_gate_cg_in8_frac')}",
           f"* Hips: mean |hip| {g('monitor/hip_abs_mean')} rad, 99th pct {g('monitor/hip_abs_p99')} rad (limit 0.419); "
           f"hip_posture {g('hip_posture')}, hip_limit {g('hip_limit')}",
           f"* Deploy gate {g('one_shot/stage_deploy_gate_ok', '{:.0f}')}, kerb success {g('one_shot/stage_kerb_success_frac')}, "
           f"CG height p01 {g('monitor/cg_h_p01')} m, flight (fast) {g('monitor/fast_flight_frac')}"]
    gl = goal(log.parent)
    if gl:
        out.append(f"* MuJoCo goal check @ {gl.get('iteration')}: top speed flat {gl.get('top_speed_flat_0kg')} m/s "
                   f"(10 kg {gl.get('top_speed_flat_10kg')}), uneven {gl.get('top_speed_uneven_0kg')}, kerbs "
                   f"{gl.get('top_speed_kerbs_10kg')}; falls {gl.get('falls')}/8; spot-turn ratio "
                   f"{gl.get('yaw_ratio_spot_05rad')}, sideways ratio {gl.get('vy_ratio_04')}; pushes "
                   f"{gl.get('push_survived')}/{gl.get('stand_push_survived')}; gate {gl.get('deploy_gate_ok')}; "
                   f"CoT {gl.get('cot_flat_0kg')}")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
