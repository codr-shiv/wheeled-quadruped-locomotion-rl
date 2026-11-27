"""Summarise a doomsday run at one iteration: curriculum state, gates, monitors, newest MuJoCo check.

    python scripts/run_stats.py <run folder | train log> [N]

With a run folder: the newest ``train_*.log`` in it, the last ``[decision]`` / ``[stage]`` / flag lines, and
the newest MuJoCo result in ``<run>/_goal``. Prints one markdown block."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def block(log: Path, n: int | None) -> tuple[int, dict[str, float]]:
    txt = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="ignore"))
    parts = re.split(r"Learning iteration (\d+)/\d+", txt)
    last, vals = None, {}
    for i in range(1, len(parts) - 1, 2):   # newest value of every key at or before N (an iteration without
        it = int(parts[i])                   # resets prints no Curriculum section)
        if n is not None and it > n:
            continue
        last = it
        for k, v in re.findall(r"^\s*([\w/ .\-]+?):\s+(-?[\d.,e+-]+|nan|inf)\s*$", parts[i + 1], re.M):
            try:
                vals[k.strip()] = float(v.replace(",", ""))
            except ValueError:
                pass
    if last is None:
        raise SystemExit("no iteration yet")
    return last, vals


def tail_lines(log: Path, prefixes: tuple[str, ...], k: int) -> list[str]:
    rows = [ln for ln in log.read_text(errors="ignore").splitlines() if ln.startswith(prefixes)]
    return rows[-k:]


def goal(run: Path) -> dict | None:
    g = run / "_goal"
    files = sorted((f for f in g.glob("*.json") if f.stem.isdigit()), key=lambda f: int(f.stem)) if g.is_dir() else []
    for f in reversed(files + ([g / "latest.json"] if (g / "latest.json").exists() else [])):
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            continue
    return None


def main() -> int:
    src = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if src.is_dir():
        logs = sorted(src.glob("train_*.log"))
        if not logs:
            raise SystemExit(f"no train_*.log in {src}")
        log, run = logs[-1], src
    else:
        log, run = src, src.parent
    it, v = block(log, n)
    g = lambda k, f="{:.3f}": f.format(v[k]) if k in v else "n/a"  # noqa: E731
    stages = ["S1", "S2", "S3", "S4", "S5a", "S5b", "S5c"]
    si = v.get("xt/stage/index")
    stage = stages[int(si) - 1] if si is not None and 1 <= int(si) <= 7 else "n/a"
    out = [f"### Iteration {it} ({log.name})",
           f"* Stage {stage} ({g('xt/stage/iters_in_stage', '{:.0f}')} it in it, exit streak "
           f"{g('xt/stage/exit_streak', '{:.0f}')}); c_x {g('xt/dial/cap_x', '{:.2f}')} m/s (limit "
           f"{g('xt/dial/x_limit', '{:.2f}')}, MuJoCo ceiling {g('xt/dial/ceiling', '{:.2f}')}), c_obs "
           f"{g('xt/dial/cap_obs', '{:.2f}')}, c_y {g('xt/dial/cap_y', '{:.2f}')}, rho {g('xt/dial/rho')}, "
           f"row cap {g('xt/dial/row_cap', '{:.0f}')}, P2 blend {g('xt/dial/p2_blend', '{:.2f}')}, frozen "
           f"{g('xt/dial/frozen', '{:.0f}')}",
           f"* Gates: forward error {g('xt_mon/x/err')} (promote <= {g('xt_mon/x/bar_up')}, demote > "
           f"{g('xt_mon/x/bar_down')}, n {g('xt_mon/x/n', '{:.0f}')}); sideways {g('xt_mon/y/err')}; slow band "
           f"{g('xt_mon/slow/err')}; standing drift {g('xt_mon/standing/drift')}; falls {g('xt_mon/falls/gated')} "
           f"(all {g('xt_mon/falls/all')}, stop lane {g('xt_mon/falls/stop_lane')})",
           f"* Obstacles: success {g('xt_mon/obs/success')}, falls {g('xt_mon/obs/falls')}, stalls "
           f"{g('xt_mon/obs/stalls')} over {g('xt_mon/obs/strikes', '{:.0f}')} strikes; speed kept "
           f"{g('xt_mon/obs/speed_kept')}; terrain mean row {g('terrain_levels/mean', '{:.2f}')}",
           f"* Gait above 3 m/s: flight {g('xt_mon/gait/flight')}, diagonal {g('xt_mon/gait/diagonal')}; turns "
           f"large {g('xt_mon/turn/large_rel')}, small {g('xt_mon/turn/small_rel')}, at speed "
           f"{g('xt_mon/turn/speed_rel')} (error / command)",
           f"* Deployability {g('xt_mon/deploy/ok', '{:.0f}')}: low {g('xt_mon/deploy/low_frac')}, in 7 cm "
           f"{g('xt_mon/deploy/in7_frac')}, outside wheels {g('xt_mon/deploy/out_frac')}, near collision "
           f"{g('xt_mon/deploy/near_frac')}, front ok {g('xt_mon/deploy/front_ok_frac')}, hip p99 "
           f"{g('xt_mon/deploy/hip_p99_deg', '{:.1f}')} deg, knee p01 {g('xt_mon/deploy/knee_p01_m')} m",
           f"* Interlock: pause {g('xt/interlock/pause', '{:.0f}')}, ramp {g('xt/interlock/ramp_active', '{:.0f}')}, "
           f"noise rising {g('xt/interlock/noise_rising', '{:.0f}')} (legs {g('xt_mon/noise/std_legs')}, wheels "
           f"{g('xt_mon/noise/std_wheels')}), lane alarms {g('xt/interlock/lane_alarm', '{:.0f}')}; lane speeds "
           f"at-cap {g('xt_mon/lane_v/at_cap', '{:.2f}')}, dash {g('xt_mon/lane_v/dash', '{:.2f}')}, full-stick "
           f"{g('xt_mon/lane_v/full_stick', '{:.2f}')}",
           f"* Mean reward {g('mean reward', '{:.1f}')}, episode length {g('mean episode length', '{:.0f}')}/700, "
           f"action std {g('mean action std', '{:.2f}')}, CG band v{g('cg_band/version', '{:.0f}')}"]
    recent = tail_lines(log, ("[decision]", "[stage]", "[curriculum flag]"), 6)
    if recent:
        out.append("* Recent:\n" + "\n".join(f"  * `{r}`" for r in recent))
    gl = goal(run)
    if gl:
        keys = ("iteration", "clean_top_speed", "full_stick_pass", "kerb_2ms_pass", "speed_sweep_no_give_up",
                "speed_sweep_confirmed", "drift_battery_pass", "top_speed_flat_0kg", "falls")
        out.append("* MuJoCo check: " + ", ".join(f"{k} {gl[k]}" for k in keys if k in gl))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
