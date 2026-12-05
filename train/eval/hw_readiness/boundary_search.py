"""Systematic difficulty & failure-boundary search for DHAV-1W.

Searches 6 continuous physical stress dimensions via adaptive binary search plus
3-seed independent validation at the discovered boundary:
  1. Max traversable frontal obstacle height [m]
  2. Min traversable narrow-gap width [m]
  3. Max recoverable lateral impulse [N*s]
  4. Max recoverable ramp slope [deg]
  5. Max safe speed over dense 10 cm obstacles [m/s]
  6. Max off-center corner-CG payload over 8 cm obstacle [kg]

Results report measured robustness margins and failure modes; they are NOT
binary pass/fail safety gates.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Callable

from .sim_engine import SimScenarioSpec, run_single_rollout
from .thresholds import ThresholdConfig


def _is_boundary_safe(res: dict[str, Any], allow_major_non_chassis: bool = False) -> bool:
    """Safety criterion for a boundary trial: upright, recoverable, no critical/prohibited impacts."""
    out = res.get("outcome", {})
    fa = res.get("fall_analysis", {})
    col = res.get("collisions", {})
    if out.get("fell") or fa.get("unrecoverable"):
        return False
    if int(col.get("critical_count", 0)) > 0 or int(col.get("prohibited_self_count", 0)) > 0:
        return False
    if not allow_major_non_chassis and int(col.get("major_count", 0)) > 0:
        return False
    return bool(res.get("passed", False))


def _spec_builder_for_axis(axis_id: str, val: float, actuator_model: str, duration: float) -> SimScenarioSpec:
    if axis_id == "BND_OBS_HEIGHT":
        return SimScenarioSpec(
            scenario_id="BND_OBS_HEIGHT",
            title=f"Boundary: obstacle height {val:.3f}m",
            category="BoundarySearch",
            phase="D",
            priority="P2",
            duration=duration,
            window=(1.0, duration),
            cmd_kind="ramp",
            cmd_params={"vx": 2.5, "t0": 0.4, "t_ramp": 0.6},
            cmd_ref=(2.5, 0.0, 0.0),
            terrain=f"obs_single:{val:.4f}:0.60:0.0:2.5",
            actuator_model=actuator_model,
        )
    if axis_id == "BND_GAP_WIDTH":
        return SimScenarioSpec(
            scenario_id="BND_GAP_WIDTH",
            title=f"Boundary: narrow gap {val:.3f}m",
            category="BoundarySearch",
            phase="D",
            priority="P2",
            duration=duration,
            window=(1.0, duration),
            cmd_kind="ramp",
            cmd_params={"vx": 2.0, "t0": 0.4, "t_ramp": 0.6},
            cmd_ref=(2.0, 0.0, 0.0),
            terrain=f"narrow_gap:{val:.4f}:0.28:2.5",
            actuator_model=actuator_model,
        )
    if axis_id == "BND_LATERAL_IMPULSE":
        force_n = float(val) / 0.20
        return SimScenarioSpec(
            scenario_id="BND_LATERAL_IMPULSE",
            title=f"Boundary: lateral impulse {val:.1f} Ns",
            category="BoundarySearch",
            phase="E",
            priority="P2",
            duration=duration,
            window=(1.0, duration),
            cmd_kind="ramp",
            cmd_params={"vx": 2.0, "t0": 0.4, "t_ramp": 0.6},
            cmd_ref=(2.0, 0.0, 0.0),
            forces=[{"t": 2.0, "dur": 0.20, "body": "base", "force": (0.0, force_n, 0.0)}],
            actuator_model=actuator_model,
        )
    if axis_id == "BND_RAMP_SLOPE":
        return SimScenarioSpec(
            scenario_id="BND_RAMP_SLOPE",
            title=f"Boundary: ramp slope {val:.1f} deg",
            category="BoundarySearch",
            phase="D",
            priority="P2",
            duration=duration,
            window=(1.5, duration),
            cmd_kind="ramp",
            cmd_params={"vx": 2.0, "t0": 0.4, "t_ramp": 0.6},
            cmd_ref=(2.0, 0.0, 0.0),
            terrain=f"ramp:{val:.2f}:4.5:1.5:1.5",
            actuator_model=actuator_model,
        )
    if axis_id == "BND_OBS_SPEED":
        return SimScenarioSpec(
            scenario_id="BND_OBS_SPEED",
            title=f"Boundary: speed {val:.2f} m/s over dense 10cm obs",
            category="BoundarySearch",
            phase="D",
            priority="P2",
            duration=duration,
            window=(1.2, duration),
            cmd_kind="ramp",
            cmd_params={"vx": float(val), "t0": 0.4, "t_ramp": 0.8},
            cmd_ref=(float(val), 0.0, 0.0),
            terrain="dense_10cm:8",
            actuator_model=actuator_model,
        )
    if axis_id == "BND_CORNER_PAYLOAD":
        return SimScenarioSpec(
            scenario_id="BND_CORNER_PAYLOAD",
            title=f"Boundary: corner payload {val:.1f} kg over 8cm obs",
            category="BoundarySearch",
            phase="E",
            priority="P2",
            duration=duration,
            window=(1.0, duration),
            cmd_kind="ramp",
            cmd_params={"vx": 2.0, "t0": 0.4, "t_ramp": 0.6},
            cmd_ref=(2.0, 0.0, 0.0),
            payload=(float(val), 0.14, 0.08, 0.05),
            terrain="obs_single:0.08:0.60:0.0:2.5",
            actuator_model=actuator_model,
        )
    raise ValueError(f"Unknown boundary axis {axis_id}")


BOUNDARY_AXES: list[dict[str, Any]] = [
    {
        "axis_id": "BND_OBS_HEIGHT",
        "name": "Max traversable obstacle height",
        "unit": "m",
        "safe_dir": "higher",   # larger value is harder
        "lo": 0.04,
        "hi": 0.24,
        "step": 0.01,
        "duration": 6.0,
        "max_iters": 6,
    },
    {
        "axis_id": "BND_GAP_WIDTH",
        "name": "Min traversable gap width",
        "unit": "m",
        "safe_dir": "lower",    # smaller gap is harder
        "lo": 0.36,
        "hi": 0.90,
        "step": 0.02,
        "duration": 6.0,
        "max_iters": 6,
    },
    {
        "axis_id": "BND_LATERAL_IMPULSE",
        "name": "Max recoverable lateral impulse (0.20s push @ 2 m/s)",
        "unit": "N*s",
        "safe_dir": "higher",
        "lo": 10.0,
        "hi": 120.0,
        "step": 5.0,
        "duration": 6.0,
        "max_iters": 6,
    },
    {
        "axis_id": "BND_RAMP_SLOPE",
        "name": "Max traversable ramp slope",
        "unit": "deg",
        "safe_dir": "higher",
        "lo": 10.0,
        "hi": 40.0,
        "step": 1.0,
        "duration": 8.0,
        "max_iters": 6,
    },
    {
        "axis_id": "BND_OBS_SPEED",
        "name": "Max safe speed over dense 10 cm obstacles",
        "unit": "m/s",
        "safe_dir": "higher",
        "lo": 1.0,
        "hi": 6.5,
        "step": 0.25,
        "duration": 7.0,
        "max_iters": 6,
    },
    {
        "axis_id": "BND_CORNER_PAYLOAD",
        "name": "Max off-center payload (corner CG) over 8 cm obstacle",
        "unit": "kg",
        "safe_dir": "higher",
        "lo": 0.0,
        "hi": 18.0,
        "step": 0.5,
        "duration": 6.0,
        "max_iters": 6,
    },
]


def _run_one_axis(payload: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    ax, cfg = payload
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    policy_path = Path(cfg["policy_path"])
    deploy_path = Path(cfg["deploy_path"])
    actuator_model = cfg.get("actuator_model", "xterra2026")
    fast = bool(cfg.get("fast", False))
    thresholds = ThresholdConfig.from_overrides(cfg.get("threshold_overrides"))
    val_seeds = [101, 102] if fast else [101, 102, 103]

    axis_id = ax["axis_id"]
    higher_is_harder = ax["safe_dir"] == "higher"
    lo = float(ax["lo"])
    hi = float(ax["hi"])
    step = float(ax["step"])
    dur = float(ax["duration"]) * (0.75 if fast else 1.0)
    history: list[dict[str, Any]] = []

    def _eval(v: float, seed: int) -> tuple[bool, dict[str, Any]]:
        spec = _spec_builder_for_axis(axis_id, v, actuator_model, dur)
        r = run_single_rollout(spec, seed, policy_path, deploy_path, thresholds=thresholds, fast=fast)
        ok = _is_boundary_safe(r)
        history.append({
            "value": round(v, 4),
            "seed": seed,
            "safe": ok,
            "status": r.get("status"),
            "failure_reason": r.get("failure_reason"),
            "fall_classification": r.get("fall_analysis", {}).get("final_classification"),
            "max_collision_severity": r.get("collisions", {}).get("max_severity"),
        })
        return ok, r

    if higher_is_harder:
        # easy is lo, hard is hi
        ok_lo, r_lo = _eval(lo, 0)
        if not ok_lo:
            return {
                "axis_id": axis_id,
                "name": ax["name"],
                "unit": ax["unit"],
                "boundary_value": None,
                "status": "FAILED_AT_MINIMUM",
                "lowest_tested": lo,
                "first_failure_reason": r_lo.get("failure_reason"),
                "validation_seeds": 0,
                "validation_passes": 0,
                "trials": history,
            }
        ok_hi, r_hi = _eval(hi, 0)
        if ok_hi:
            best_pass = hi
            first_fail = None
            fail_reason = ""
        else:
            best_pass = lo
            first_fail = hi
            fail_reason = str(r_hi.get("failure_reason") or "")
            l_b, r_b = lo, hi
            for _ in range(int(ax["max_iters"])):
                if (r_b - l_b) <= step:
                    break
                mid = round((0.5 * (l_b + r_b)) / step) * step
                if mid <= l_b or mid >= r_b:
                    break
                ok_m, r_m = _eval(mid, 0)
                if ok_m:
                    best_pass = mid
                    l_b = mid
                else:
                    first_fail = mid
                    fail_reason = str(r_m.get("failure_reason") or "")
                    r_b = mid
    else:
        # lower gap is harder: easy is hi, hard is lo
        ok_hi, r_hi = _eval(hi, 0)
        if not ok_hi:
            return {
                "axis_id": axis_id,
                "name": ax["name"],
                "unit": ax["unit"],
                "boundary_value": None,
                "status": "FAILED_AT_MAXIMUM_EASY",
                "highest_tested": hi,
                "first_failure_reason": r_hi.get("failure_reason"),
                "validation_seeds": 0,
                "validation_passes": 0,
                "trials": history,
            }
        ok_lo, r_lo = _eval(lo, 0)
        if ok_lo:
            best_pass = lo
            first_fail = None
            fail_reason = ""
        else:
            best_pass = hi
            first_fail = lo
            fail_reason = str(r_lo.get("failure_reason") or "")
            l_b, r_b = lo, hi
            for _ in range(int(ax["max_iters"])):
                if (r_b - l_b) <= step:
                    break
                mid = round((0.5 * (l_b + r_b)) / step) * step
                if mid <= l_b or mid >= r_b:
                    break
                ok_m, r_m = _eval(mid, 0)
                if ok_m:
                    best_pass = mid
                    r_b = mid
                else:
                    first_fail = mid
                    fail_reason = str(r_m.get("failure_reason") or "")
                    l_b = mid

    # Multi-seed validation at discovered passing boundary (back off 1 step if flaky)
    validated_val = best_pass
    val_passes = 0
    for attempt in range(2):
        val_passes = 0
        for sd in val_seeds:
            ok_v, r_v = _eval(validated_val, sd)
            if ok_v:
                val_passes += 1
            elif not fail_reason:
                fail_reason = str(r_v.get("failure_reason") or "")
        if val_passes == len(val_seeds):
            break
        nxt = validated_val - step if higher_is_harder else validated_val + step
        if (higher_is_harder and nxt < lo) or (not higher_is_harder and nxt > hi):
            break
        validated_val = round(nxt, 4)

    return {
        "axis_id": axis_id,
        "name": ax["name"],
        "unit": ax["unit"],
        "boundary_value": round(validated_val, 4),
        "first_failing_value": round(first_fail, 4) if first_fail is not None else None,
        "first_failure_reason": fail_reason,
        "validation_seeds": len(val_seeds),
        "validation_passes": val_passes,
        "status": "VALIDATED" if val_passes == len(val_seeds) else "MARGINAL",
        "trials": history,
    }


def run_boundary_suite(
    policy_path: Path,
    deploy_path: Path,
    thresholds: ThresholdConfig,
    actuator_model: str = "xterra2026",
    workers: int = 4,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute systematic 6-axis boundary estimation (parallelized across axes)."""
    t0 = time.perf_counter()
    cfg = {
        "policy_path": str(policy_path),
        "deploy_path": str(deploy_path),
        "actuator_model": actuator_model,
        "fast": fast,
        "threshold_overrides": thresholds.user_overrides,
    }
    payloads = [(ax, cfg) for ax in BOUNDARY_AXES]
    if workers <= 1:
        axes_out = [_run_one_axis(p) for p in payloads]
    else:
        n_w = min(workers, len(payloads))
        with mp.get_context("spawn").Pool(processes=n_w) as pool:
            axes_out = pool.map(_run_one_axis, payloads)

    return {
        "schema_version": "2.0",
        "note": "Measured empirical robustness boundaries (binary search + independent-seed validation). Reported for engineering margin characterization, NOT binary pass/fail gating.",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "axes": axes_out,
    }

