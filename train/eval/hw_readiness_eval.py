#!/usr/bin/env python3
"""XTerra DHAV-1W Sim Safety & Hardware Readiness Qualification CLI (475 scenarios, Gates G1-G12).

Follows the complete 475-scenario safety & hardware readiness test plan across Phases A-H
and Priorities P0-P3, reusing the repository's compatible evaluation scripts and
calibrating FallDetector, ContactMonitor, and ThresholdConfig against robot geometry
and the official xterra2026 actuator curve.

Examples:
    # List all 475 scenarios with phase, priority, and category
  python train/eval/hw_readiness_eval.py --list

  # Dry-run artifact & contract verification (no MuJoCo rollouts)
  python train/eval/hw_readiness_eval.py --policy submission/final.pt --dry-run

  # Fast smoke run on Phase A + P0 critical gates + boundary search
  python train/eval/hw_readiness_eval.py --policy submission/final.pt --priorities P0 --fast --boundary-search --workers 8 --out analysis/hw_readiness_p0_smoke

    # Full 475-scenario qualification run on exact submission artifacts
  python train/eval/hw_readiness_eval.py \\
    --policy submission/final.pt \\
    --deploy submission/deploy.yaml \\
    --agent submission/agent.yaml \\
    --checkpoint submission/final_weights.pt \\
    --train-log-dir logs/pipeline/S4V \\
    --actuator-model xterra2026 \\
    --boundary-search \\
    --workers 8 \\
    --out analysis/hw_readiness_full
"""
from __future__ import annotations

import argparse
import ctypes.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
if "MUJOCO_GL" not in os.environ and ctypes.util.find_library("EGL") is None:
    os.environ["MUJOCO_GL"] = "glfw"

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from train.eval.hw_readiness.boundary_search import run_boundary_suite
from train.eval.hw_readiness.contracts import (
    _extract_ckpt_action_std,
    collect_provenance,
    load_yaml_permissive,
    run_integrity_check,
    run_std_checkpoint_check,
    run_timing_bench,
)
from train.eval.hw_readiness.gates_report import (
    aggregate_paired_runs,
    aggregate_sim_runs,
    evaluate_gates,
    resolve_aggregate_scenario,
    run_actuator_curve_validation,
    write_immutable_report,
)
from train.eval.hw_readiness.scenarios import EXPECTED_CATEGORY_COUNTS, ScenarioEntry, build_all_scenarios
from train.eval.hw_readiness.sim_engine import SimScenarioSpec, run_single_rollout
from train.eval.hw_readiness.thresholds import ThresholdConfig

PHASE_ORDER = {p: i for i, p in enumerate("ABCDEFGH")}


def _worker_sim(payload: tuple) -> tuple[str, str, int, dict[str, Any]]:
    """Top-level spawn-safe worker executing a single (scenario, role, seed) MuJoCo rollout."""
    sid, role, spec, seed, cfg = payload
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    t_cfg = ThresholdConfig.from_overrides(cfg.get("threshold_overrides"))
    res = run_single_rollout(
        spec=spec,
        seed=seed,
        policy_path=Path(cfg["policy_path"]),
        deploy_path=Path(cfg["deploy_path"]),
        raw_policy_path=Path(cfg["raw_policy_path"]) if cfg.get("raw_policy_path") else None,
        tip_control_policy_path=Path(cfg["tip_control_policy_path"]) if cfg.get("tip_control_policy_path") else None,
        stochastic_std=cfg.get("stochastic_std"),
        continuous_torque_nm=cfg.get("continuous_torque_nm"),
        fast=bool(cfg.get("fast", False)),
        thresholds=t_cfg,
        viewer=bool(cfg.get("viewer", False)),
        viewer_speed=float(cfg.get("viewer_speed", 1.0)),
    )
    return (sid, role, seed, res)


def _auto_path(explicit: Path | None, candidates: list[Path]) -> Path | None:
    if explicit is not None:
        return explicit.resolve()
    for c in candidates:
        if c.is_file() or c.is_dir():
            return c.resolve()
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=REPO / "submission" / "final.pt", help="Submission TorchScript final.pt")
    ap.add_argument("--deploy", type=Path, default=None, help="deploy.yaml (auto-detected next to --policy or repo root)")
    ap.add_argument("--agent", type=Path, default=None, help="agent.yaml (auto-detected next to --policy)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Raw training checkpoint (final_weights.pt / model_N.pt) for per-dim std")
    ap.add_argument("--train-log-dir", type=Path, default=None, help="Training log directory (TensorBoard / train.log) for Gate G3 diagnostic")
    ap.add_argument("--raw-policy", type=Path, default=None, help="Optional unclamped raw actor TorchScript for WRP_02 diagnostic")
    ap.add_argument("--tip-control-policy", type=Path, default=None, help="Optional modified TorchScript policy for paired G7 tip-control tests")
    ap.add_argument("--baseline-report", type=Path, default=None, help="Optional previous report.json for STA_09 & regression_comparison.json")
    ap.add_argument("--thresholds-config", type=Path, default=None, help="Optional JSON/YAML threshold overrides file")
    ap.add_argument("--collision-mode", choices=("self_only", "all"), default=None, help="Collision verdict mode: self_only (default: PROHIBITED_SELF only) or all (includes external obstacle/ground/trunk impacts)")
    ap.add_argument("--actuator-model", choices=("xterra2026", "xterra2026_dcbrake", "auto", "ideal"), default="xterra2026")
    ap.add_argument("--continuous-torque-nm", type=float, default=None, help="Official continuous motor torque limit [Nm] if available; omit for explicit torque-duty proxy")
    ap.add_argument("--phases", nargs="+", choices=list("ABCDEFGH"), default=None, help="Filter execution phases (default: all A..H)")
    ap.add_argument("--priorities", nargs="+", choices=("P0", "P1", "P2", "P3"), default=None, help="Filter priorities (default: all)")
    ap.add_argument("--categories", nargs="+", default=None, help="Filter categories (substring match, case-insensitive)")
    ap.add_argument("--scenarios", nargs="+", default=None, help="Filter explicit scenario IDs (e.g. INT_01 SLP_05 SLP_06)")
    ap.add_argument("--seeds-nominal", type=int, default=10, help="Seed count for STA_01 nominal repeat (default: 10)")
    ap.add_argument("--seeds-highrisk", type=int, default=20, help="Seed count for STA_02 high-risk repeat (default: 20)")
    ap.add_argument("--workers", type=int, default=min(8, max(1, os.cpu_count() or 4)), help="Parallel CPU MuJoCo workers (default: min(8, cpu_count))")
    ap.add_argument("--viewer", "--visualize", dest="viewer", action="store_true", help="Launch interactive MuJoCo viewer for selected scenarios (forces --workers 1)")
    ap.add_argument("--viewer-speed", type=float, default=1.0, help="Playback speed multiplier in --viewer mode (default: 1.0)")
    ap.add_argument("--fast", action="store_true", help="Shorten long durations/soaks/seeds for quick smoke runs (clearly flagged; prevents SAFETY_PASS)")
    ap.add_argument("--boundary-search", action="store_true", help="Run 6-axis systematic difficulty/failure-boundary search (outputs boundary_report.json)")
    ap.add_argument("--allow-major-nonchassis-warn", action="store_true", help="Downgrade MAJOR non-chassis obstacle grazes to WARN instead of FAIL (CRITICAL/prohibited self still FAIL)")
    ap.add_argument("--strict-coverage", action="store_true", help="Return non-zero exit code if verdict is INCOMPLETE as well as SAFETY_FAIL")
    ap.add_argument("--list", action="store_true", help="Print all registered scenarios and exit")
    ap.add_argument("--dry-run", action="store_true", help="Validate registry, artifacts, thresholds, and filters without running MuJoCo")
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "hw_readiness", help="Output directory for immutable report bundle")
    args = ap.parse_args()

    policy_path = args.policy.resolve()
    pdir = policy_path.parent
    deploy_path = _auto_path(args.deploy, [pdir / "deploy.yaml", pdir / "params" / "deploy.yaml", REPO / "deploy.yaml"])
    agent_path = _auto_path(args.agent, [pdir / "agent.yaml", pdir / "params" / "agent.yaml", REPO / "submission" / "agent.yaml"])
    checkpoint_path = _auto_path(args.checkpoint, [pdir / "final_weights.pt", REPO / "submission" / "final_weights.pt"])
    raw_policy_path = _auto_path(args.raw_policy, [pdir / "final_unclamped.pt"])
    tip_policy_path = args.tip_control_policy.resolve() if args.tip_control_policy else None
    train_log_dir = args.train_log_dir.resolve() if args.train_log_dir else None

    if deploy_path is None or not deploy_path.is_file():
        raise SystemExit(f"[ERROR] deploy.yaml not found (pass --deploy explicitly). Checked near {pdir}")

    t_cfg = ThresholdConfig.from_file(args.thresholds_config)
    overrides = dict(t_cfg.user_overrides)
    if args.collision_mode is not None:
        overrides["collision_eval_mode"] = args.collision_mode
    if args.allow_major_nonchassis_warn:
        overrides["major_collision_is_hard_fail"] = False
    if overrides:
        t_cfg = ThresholdConfig.from_overrides(overrides)

    deploy_cfg = load_yaml_permissive(deploy_path)
    seeds_nom = min(args.seeds_nominal, 3) if args.fast else args.seeds_nominal
    seeds_hr = min(args.seeds_highrisk, 4) if args.fast else args.seeds_highrisk
    all_entries = build_all_scenarios(
        deploy_cfg,
        actuator_model=args.actuator_model,
        seeds_nominal=seeds_nom,
        seeds_highrisk=seeds_hr,
    )

    if args.list:
        print(f"XTerra DHAV-1W Hardware Readiness Test Plan — {len(all_entries)} Scenarios ({len(EXPECTED_CATEGORY_COUNTS)} Categories)")
        for e in sorted(all_entries, key=lambda x: (PHASE_ORDER[x.phase], x.scenario_id)):
            n_s = len(e.sim_spec.seeds) if e.sim_spec else 1
            print(f"  {e.scenario_id:7s} | Phase {e.phase} | {e.priority} | {e.kind:14s} | seeds={n_s:2d} | {e.category:34s} | {e.title}")
        return 0

    selected: list[ScenarioEntry] = []
    for e in all_entries:
        if args.phases and e.phase not in args.phases:
            continue
        if args.priorities and e.priority not in args.priorities:
            continue
        if args.categories and not any(c.lower() in e.category.lower() for c in args.categories):
            continue
        if args.scenarios and e.scenario_id not in set(args.scenarios):
            continue
        selected.append(e)
    selected.sort(key=lambda x: (PHASE_ORDER[x.phase], x.scenario_id))

    if not selected and not args.boundary_search:
        raise SystemExit("[ERROR] No scenarios matched the given filters.")

    provenance = collect_provenance(
        policy_path, deploy_path, agent_path, checkpoint_path, train_log_dir, raw_policy_path, tip_policy_path
    )
    print(f"[hw_readiness] policy={policy_path.name} (sha256={str(provenance['artifacts']['final_pt']['sha256'])[:12]}) | thresholds={t_cfg.version}")
    print(f"[hw_readiness] deploy={deploy_path} | agent={agent_path} | ckpt={checkpoint_path}")
    print(f"[hw_readiness] selected {len(selected)}/{len(all_entries)} scenarios | workers={args.workers} | fast={args.fast} | law={args.actuator_model}")

    if args.dry_run:
        by_phase = {}
        for e in selected:
            by_phase[e.phase] = by_phase.get(e.phase, 0) + 1
        print(f"[dry-run] phase breakdown: {by_phase}")
        print(f"[dry-run] OK — registry verified ({len(all_entries)} total scenarios across {len(EXPECTED_CATEGORY_COUNTS)} categories, threshold config {t_cfg.version}).")
        return 0

    t_start = time.perf_counter()
    out_dir = args.out.resolve()
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ctx: dict[str, Any] = {
        "policy_path": policy_path,
        "deploy_path": deploy_path,
        "agent_path": agent_path,
        "checkpoint_path": checkpoint_path,
        "train_log_dir": train_log_dir,
        "actuator_model": args.actuator_model,
        "fast": args.fast,
        "thresholds": t_cfg,
    }
    stoch_std = _extract_ckpt_action_std(checkpoint_path)

    results_by_id: dict[str, dict[str, Any]] = {}

    for e in selected:
        if e.kind == "integrity":
            r = run_integrity_check(e.scenario_id, ctx)
            r.update({"title": e.title, "category": e.category, "phase": e.phase, "priority": e.priority})
            results_by_id[e.scenario_id] = r
            print(f"  [{r['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {r['summary']}")
        elif e.kind == "timing":
            r = run_timing_bench(e.scenario_id, ctx)
            r.update({"title": e.title, "category": e.category, "phase": e.phase, "priority": e.priority})
            results_by_id[e.scenario_id] = r
            print(f"  [{r['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {r['summary']}")
        elif e.kind == "std_ckpt":
            r = run_std_checkpoint_check(e.scenario_id, ctx)
            r.update({"title": e.title, "category": e.category, "phase": e.phase, "priority": e.priority})
            results_by_id[e.scenario_id] = r
            print(f"  [{r['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {r['summary']}")
        elif e.kind == "actuator_curve":
            r = run_actuator_curve_validation(deploy_cfg)
            r.update({"title": e.title, "category": e.category, "phase": e.phase, "priority": e.priority})
            results_by_id[e.scenario_id] = r
            print(f"  [{r['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {r['summary']}")

    if args.viewer:
        args.workers = 1
    worker_cfg = {
        "policy_path": str(policy_path),
        "deploy_path": str(deploy_path),
        "raw_policy_path": str(raw_policy_path) if raw_policy_path else None,
        "tip_control_policy_path": str(tip_policy_path) if tip_policy_path else None,
        "stochastic_std": stoch_std,
        "continuous_torque_nm": args.continuous_torque_nm,
        "fast": args.fast,
        "threshold_overrides": t_cfg.user_overrides,
        "viewer": bool(args.viewer),
        "viewer_speed": float(args.viewer_speed),
    }
    jobs: list[tuple] = []
    sim_entries = [e for e in selected if e.kind in ("sim", "paired")]
    for e in sim_entries:
        assert e.sim_spec is not None
        seeds = e.sim_spec.seeds[:2] if (args.fast and len(e.sim_spec.seeds) > 2 and e.scenario_id not in ("STA_01", "STA_02")) else e.sim_spec.seeds
        for sd in seeds:
            if e.kind == "sim":
                jobs.append((e.scenario_id, "single", e.sim_spec, sd, worker_cfg))
            else:
                assert e.paired_spec is not None
                jobs.append((e.scenario_id, "base", e.sim_spec, sd, worker_cfg))
                jobs.append((e.scenario_id, "mod", e.paired_spec, sd, worker_cfg))

    if jobs:
        print(f"[hw_readiness] running {len(jobs)} MuJoCo rollouts across {args.workers} CPU workers...")
        collected: dict[tuple[str, str], list[dict[str, Any]]] = {}
        if args.workers <= 1:
            for jb in jobs:
                sid, role, sd, res = _worker_sim(jb)
                collected.setdefault((sid, role), []).append(res)
        else:
            with mp.get_context("spawn").Pool(processes=args.workers) as pool:
                for done_i, (sid, role, sd, res) in enumerate(pool.imap_unordered(_worker_sim, jobs), 1):
                    collected.setdefault((sid, role), []).append(res)
                    if done_i % 25 == 0 or done_i == len(jobs):
                        print(f"  [sim progress] {done_i}/{len(jobs)} rollouts completed ({time.perf_counter() - t_start:.1f}s)")

        for e in sim_entries:
            if e.kind == "sim":
                runs = sorted(collected[(e.scenario_id, "single")], key=lambda x: x["seed"])
                rec = aggregate_sim_runs(e, runs)
            else:
                b_runs = sorted(collected[(e.scenario_id, "base")], key=lambda x: x["seed"])
                m_runs = sorted(collected[(e.scenario_id, "mod")], key=lambda x: x["seed"])
                rec = aggregate_paired_runs(e, b_runs, m_runs)
            results_by_id[e.scenario_id] = rec
            print(f"  [{rec['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {rec['summary']}")

    baseline_rep = json.loads(args.baseline_report.read_text()) if (args.baseline_report and args.baseline_report.is_file()) else None
    for e in selected:
        if e.kind == "aggregate":
            rec = resolve_aggregate_scenario(e, results_by_id, baseline_rep)
            results_by_id[e.scenario_id] = rec
            print(f"  [{rec['status']:8s}] {e.scenario_id} ({e.phase}/{e.priority}): {rec['summary']}")

    boundary_results = None
    if args.boundary_search:
        print(f"[hw_readiness] running 6-axis systematic difficulty boundary search...")
        boundary_results = run_boundary_suite(
            policy_path=policy_path,
            deploy_path=deploy_path,
            thresholds=t_cfg,
            actuator_model=args.actuator_model,
            workers=args.workers,
            fast=args.fast,
        )
        for ax in boundary_results.get("axes", []):
            print(f"  [BOUNDARY] {ax['axis_id']:20s}: {ax['boundary_value']} {ax['unit']} ({ax['status']}, val={ax['validation_passes']}/{ax['validation_seeds']})")

    ordered_out = [results_by_id[e.scenario_id] for e in selected]
    for rec in ordered_out:
        (raw_dir / f"{rec['scenario_id']}.json").write_text(json.dumps(rec, indent=2))

    gates, decision, restrictions = evaluate_gates(
        results_by_id=results_by_id,
        total_executed=len(ordered_out),
        total_registered=len(all_entries),
        fast_mode=args.fast,
        continuous_torque_nm=args.continuous_torque_nm,
        thresholds=t_cfg,
    )
    config_echo = {
        "policy": str(policy_path),
        "deploy": str(deploy_path),
        "agent": str(agent_path) if agent_path else None,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "train_log_dir": str(train_log_dir) if train_log_dir else None,
        "thresholds_config": str(args.thresholds_config) if args.thresholds_config else None,
        "threshold_config_version": t_cfg.version,
        "collision_eval_mode": str(t_cfg.val("collision_eval_mode")),
        "actuator_model": args.actuator_model,
        "continuous_torque_nm": args.continuous_torque_nm,
        "phases": args.phases,
        "priorities": args.priorities,
        "categories": args.categories,
        "fast": args.fast,
        "boundary_search": args.boundary_search,
        "workers": args.workers,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    md_path = write_immutable_report(
        out_dir=out_dir,
        provenance=provenance,
        scenarios_out=ordered_out,
        all_entries=all_entries,
        gates=gates,
        decision=decision,
        restrictions=restrictions,
        config_echo=config_echo,
        thresholds=t_cfg,
        baseline_report=baseline_rep,
        boundary_results=boundary_results,
    )
    print("\n" + "=" * 72)
    print(f"[hw_readiness] FINAL SAFETY VERDICT: {decision}")
    print(f"[hw_readiness] Report written: {md_path}")
    print(f"[hw_readiness] Elapsed: {config_echo['wall_seconds']}s")
    print("=" * 72)
    if decision == "SAFETY_FAIL":
        return 2
    if args.strict_coverage and decision == "INCOMPLETE":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
