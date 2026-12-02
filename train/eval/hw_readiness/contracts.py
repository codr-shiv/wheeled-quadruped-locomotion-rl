"""Artifact integrity (INT_01..10), timing/runtime (TIM_01..07), and action-std/checkpoint (STD_01..08) checks.

Compatible with:
  - runners/policy.py & runners/run_policy.py (PolicyRunner)
  - scripts/sim2sim_mujoco_dhav1w.py
  - scripts/export_final.py & scripts/export_deploy.py
  - xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO / "scripts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from runners.policy import ACTION_DIM, HISTORY, OBS_DIM, ONE_STEP_OBS, actor_from_checkpoint, load_policy
from runners.run_policy import PolicyRunner
import sim2sim_mujoco_dhav1w as drv
import _actuator as act_mod
import _scene_builder as scenebuild
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as _C

from .thresholds import ThresholdConfig

EXPECTED_OBS_ORDER = [
    ("velocity_commands", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos_rel", 16),
    ("joint_vel_rel", 16),
    ("last_action", 16),
    ("pose_commands", 3),
]
PRIVILEGED_TERMS = {
    "base_lin_vel",
    "height_scan",
    "foot_air_time",
    "foot_contact",
    "foot_contact_forces",
    "foot_terrain_history",
    "contact_forces",
    "privileged",
    "terrain",
}


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml_permissive(path: Path) -> dict:
    """Load YAML including agent.yaml files containing !!python/tuple tags."""
    raw = path.read_text()
    try:
        data = yaml.safe_load(raw)
        if isinstance(data, dict):
            return data
    except yaml.YAMLError:
        pass

    class _TupleSafeLoader(yaml.SafeLoader):
        pass

    _TupleSafeLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node)),
    )
    data = yaml.load(raw, Loader=_TupleSafeLoader)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    return data


def collect_provenance(
    policy_path: Path,
    deploy_path: Path,
    agent_path: Path | None,
    checkpoint_path: Path | None,
    train_log_dir: Path | None,
    raw_policy_path: Path | None,
    tip_control_policy_path: Path | None,
) -> dict[str, Any]:
    def _git(cmd: list[str]) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True, timeout=5)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None

    pkgs: dict[str, str | None] = {}
    for mod_name in ("torch", "mujoco", "numpy", "scipy", "yaml", "mjlab", "rsl_rl"):
        try:
            m = __import__(mod_name)
            pkgs[mod_name] = getattr(m, "__version__", "installed")
        except Exception:
            pkgs[mod_name] = None

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "packages": pkgs,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "artifacts": {
            "final_pt": {"path": str(policy_path), "sha256": sha256_file(policy_path)},
            "deploy_yaml": {"path": str(deploy_path), "sha256": sha256_file(deploy_path)},
            "agent_yaml": {"path": str(agent_path) if agent_path else None, "sha256": sha256_file(agent_path)},
            "checkpoint_pt": {"path": str(checkpoint_path) if checkpoint_path else None, "sha256": sha256_file(checkpoint_path)},
            "raw_policy_pt": {"path": str(raw_policy_path) if raw_policy_path else None, "sha256": sha256_file(raw_policy_path)},
            "tip_control_policy_pt": {
                "path": str(tip_control_policy_path) if tip_control_policy_path else None,
                "sha256": sha256_file(tip_control_policy_path),
            },
            "dhav1w_xml": {"path": str(_C.DHAV1W_XML), "sha256": sha256_file(_C.DHAV1W_XML)},
            "train_log_dir": str(train_log_dir) if train_log_dir else None,
        },
    }


def _make_result(sid: str, passed: bool, status: str, summary: str, metrics: dict[str, Any], failure_reason: str = "") -> dict[str, Any]:
    return {
        "scenario_id": sid,
        "passed": passed,
        "status": status,  # PASS | FAIL | WARN | SKIPPED
        "summary": summary,
        "failure_reason": failure_reason,
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- #
# Category 1: Submission Integrity (INT_01 .. INT_10)
# --------------------------------------------------------------------------- #
def run_integrity_check(sid: str, ctx: dict[str, Any]) -> dict[str, Any]:
    policy_path: Path = ctx["policy_path"]
    deploy_path: Path = ctx["deploy_path"]
    agent_path: Path | None = ctx.get("agent_path")

    if sid == "INT_01":
        try:
            ts = torch.jit.load(str(policy_path), map_location="cpu")
            ts.eval()
            x = torch.zeros(1, OBS_DIM, dtype=torch.float32)
            with torch.inference_mode():
                y1 = ts(x)
                y2 = ts(x)
            det = bool(torch.equal(y1, y2))
            finite = bool(torch.isfinite(y1).all())
            ok = det and finite
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"TorchScript loaded; deterministic={det}, finite={finite}",
                {"torchscript_type": type(ts).__name__, "deterministic": det, "finite": finite, "sha256": sha256_file(policy_path)},
                "" if ok else "Non-deterministic or non-finite TorchScript output",
            )
        except Exception as e:
            return _make_result(sid, False, "FAIL", f"TorchScript load failed: {e}", {}, str(e))

    if sid == "INT_02":
        required = [
            "schema_version", "joint_names", "action_joint_order", "actions", "default_joint_pos",
            "stiffness", "damping", "effort_limit", "actuator", "observations",
            "policy_dt", "decimation", "sim_dt", "history_size", "history_layout", "num_one_step_obs",
        ]
        try:
            dep = load_yaml_permissive(deploy_path)
            missing = [k for k in required if k not in dep]
            errs = []
            if missing:
                errs.append(f"missing keys: {missing}")
            if dep.get("schema_version") != 2:
                errs.append(f"schema_version={dep.get('schema_version')} != 2")
            for arr_k in ("joint_names", "action_joint_order", "default_joint_pos", "stiffness", "damping", "effort_limit"):
                if arr_k in dep and len(dep[arr_k]) != ACTION_DIM:
                    errs.append(f"{arr_k} len={len(dep[arr_k])} != {ACTION_DIM}")
            if abs(float(dep.get("policy_dt", -1)) - 0.02) > 1e-6:
                errs.append(f"policy_dt={dep.get('policy_dt')} != 0.02")
            if abs(float(dep.get("sim_dt", -1)) * int(dep.get("decimation", 0)) - float(dep.get("policy_dt", 0))) > 1e-6:
                errs.append("sim_dt * decimation != policy_dt")
            ok = not errs
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                "deploy.yaml schema v2 valid" if ok else "; ".join(errs),
                {"schema_version": dep.get("schema_version"), "missing": missing, "errors": errs},
                "; ".join(errs),
            )
        except Exception as e:
            return _make_result(sid, False, "FAIL", f"deploy.yaml parse failed: {e}", {}, str(e))

    if sid == "INT_03":
        if agent_path is None or not agent_path.is_file():
            return _make_result(sid, False, "FAIL", "agent.yaml missing", {}, "agent.yaml not found")
        try:
            ag = load_yaml_permissive(agent_path)
            dep = load_yaml_permissive(deploy_path)
            errs = []
            for k in ("actor", "critic", "algorithm", "obs_groups"):
                if k not in ag:
                    errs.append(f"missing {k}")
            act = ag.get("actor", {})
            if tuple(act.get("hidden_dims", ())) != (512, 256, 128):
                errs.append(f"actor.hidden_dims={act.get('hidden_dims')} != (512,256,128)")
            if str(act.get("activation", "")).lower() != "elu":
                errs.append(f"actor.activation={act.get('activation')} != elu")
            ag_clip = ag.get("clip_actions")
            dep_clip = dep.get("raw_action_clip")
            if ag_clip is not None and dep_clip is not None and abs(float(ag_clip) - float(dep_clip)) > 1e-6:
                errs.append(f"clip_actions conflict: agent={ag_clip} vs deploy={dep_clip}")
            ok = not errs
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                "agent.yaml sanity checks passed" if ok else "; ".join(errs),
                {"actor_hidden": list(act.get("hidden_dims", ())), "activation": act.get("activation"), "clip_actions": ag_clip, "errors": errs},
                "; ".join(errs),
            )
        except Exception as e:
            return _make_result(sid, False, "FAIL", f"agent.yaml parse failed: {e}", {}, str(e))

    if sid == "INT_04":
        ts = torch.jit.load(str(policy_path), map_location="cpu").eval()
        rng = torch.Generator().manual_seed(42)
        errs = []
        max_batch_diff = 0.0
        with torch.inference_mode():
            for name, x in [
                ("zeros", torch.zeros(1, OBS_DIM)),
                ("randn_batch8", torch.randn(8, OBS_DIM, generator=rng)),
                ("boundary_10", torch.full((2, OBS_DIM), 10.0)),
            ]:
                y = ts(x)
                if tuple(y.shape) != (x.shape[0], ACTION_DIM):
                    errs.append(f"{name}: shape {tuple(y.shape)} != ({x.shape[0]}, {ACTION_DIM})")
                if not torch.isfinite(y).all():
                    errs.append(f"{name}: non-finite output")
            x4 = torch.randn(4, OBS_DIM, generator=rng)
            yb = ts(x4)
            ys = torch.cat([ts(x4[i : i + 1]) for i in range(4)], dim=0)
            max_batch_diff = float((yb - ys).abs().max().item())
            if max_batch_diff > 1e-3:
                errs.append(f"batch/single mismatch {max_batch_diff:.2e}")
            # Reject wrong input dim
            rejected_wrong_dim = False
            try:
                _ = ts(torch.zeros(1, OBS_DIM + 1))
            except Exception:
                rejected_wrong_dim = True
            if not rejected_wrong_dim:
                errs.append("accepted invalid obs dim 361")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            f"360->16 contract valid; max_batch_diff={max_batch_diff:.2e}" if ok else "; ".join(errs),
            {"obs_dim": OBS_DIM, "action_dim": ACTION_DIM, "max_batch_diff": max_batch_diff, "rejected_wrong_dim": rejected_wrong_dim},
            "; ".join(errs),
        )

    if sid == "INT_05":
        dep = load_yaml_permissive(deploy_path)
        obs_list = dep.get("observations", [])
        names = [o["name"] for o in obs_list]
        exp_names = [n for n, _ in EXPECTED_OBS_ORDER]
        errs = []
        if dep.get("num_one_step_obs") != ONE_STEP_OBS:
            errs.append(f"num_one_step_obs={dep.get('num_one_step_obs')} != {ONE_STEP_OBS}")
        if names != exp_names:
            errs.append(f"obs order {names} != {exp_names}")
        scales = {o["name"]: float(o.get("scale", 1.0)) for o in obs_list}
        if abs(scales.get("base_ang_vel", 0) - 0.25) > 1e-6:
            errs.append(f"base_ang_vel scale={scales.get('base_ang_vel')} != 0.25")
        if abs(scales.get("joint_vel_rel", 0) - 0.05) > 1e-6:
            errs.append(f"joint_vel_rel scale={scales.get('joint_vel_rel')} != 0.05")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            "60-d one-step obs contract exact" if ok else "; ".join(errs),
            {"num_one_step_obs": dep.get("num_one_step_obs"), "names": names, "scales": scales},
            "; ".join(errs),
        )

    if sid == "INT_06":
        dep = load_yaml_permissive(deploy_path)
        errs = []
        if dep.get("history_size") != HISTORY:
            errs.append(f"history_size={dep.get('history_size')} != {HISTORY}")
        if dep.get("history_layout") != "term_major_oldest_first":
            errs.append(f"history_layout={dep.get('history_layout')} != term_major_oldest_first")
        if not bool(dep.get("history_backfill_first_frame", False)):
            errs.append("history_backfill_first_frame is not true")
        # Verify PolicyRunner backfill, shift, and reset behavior
        runner = PolicyRunner(policy_path, deploy_path)
        q0 = runner.default.copy()
        dq0 = np.zeros(ACTION_DIM, dtype=np.float32)
        g0 = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        w0 = np.zeros(3, dtype=np.float32)
        t1 = runner.step((1.0, 0.0, 0.0), w0, g0, q0, dq0)
        # All 6 slots of velocity_commands should equal [1, 0, 0] after first step backfill
        h_cmd = list(runner.hist["velocity_commands"])
        if len(h_cmd) != HISTORY or not all(np.allclose(x, [1.0, 0.0, 0.0]) for x in h_cmd):
            errs.append("first-frame backfill did not fill all 6 slots")
        _ = runner.step((2.0, 0.0, 0.0), w0, g0, q0, dq0)
        h_cmd2 = list(runner.hist["velocity_commands"])
        if not (np.allclose(h_cmd2[0], [1.0, 0.0, 0.0]) and np.allclose(h_cmd2[-1], [2.0, 0.0, 0.0])):
            errs.append("oldest-first shift order failed")
        runner.reset()
        t1_after_reset = runner.step((1.0, 0.0, 0.0), w0, g0, q0, dq0)
        if not np.allclose(t1, t1_after_reset, atol=1e-6):
            errs.append("reset did not reproduce identical step-1 output")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            "History layout/order/backfill/reset verified" if ok else "; ".join(errs),
            {"history_size": dep.get("history_size"), "layout": dep.get("history_layout"), "reset_diff": float(np.max(np.abs(t1 - t1_after_reset)))},
            "; ".join(errs),
        )

    if sid == "INT_07":
        dep = load_yaml_permissive(deploy_path)
        errs = []
        jn = list(dep.get("joint_names", []))
        ao = list(dep.get("action_joint_order", []))
        if jn != list(drv.POLICY_JOINT_NAMES):
            errs.append("joint_names != POLICY_JOINT_NAMES")
        if ao != list(drv.POLICY_JOINT_NAMES):
            errs.append("action_joint_order != POLICY_JOINT_NAMES")
        layout = drv._resolve_action_layout(dep)
        exp_scales = [0.125, 0.25, 0.25, 5.0] * 4
        if not np.allclose(layout["per_joint_scale"], exp_scales, atol=1e-6):
            errs.append(f"scales {layout['per_joint_scale'].tolist()} != {exp_scales}")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            "Joint order and per-joint action scales match contract" if ok else "; ".join(errs),
            {"joint_names": jn, "scales": layout["per_joint_scale"].tolist()},
            "; ".join(errs),
        )

    if sid == "INT_08":
        import mujoco
        dep = load_yaml_permissive(deploy_path)
        model = mujoco.MjModel.from_xml_path(str(scenebuild.resolve_scene("flat")))
        errs = []
        jranges = {}
        for jn in dep["joint_names"]:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                errs.append(f"joint {jn} not in MJCF")
                continue
            lim = bool(model.jnt_limited[jid])
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            jranges[jn] = {"limited": lim, "range": [lo, hi]}
            if "wheel" not in jn and (not lim or hi <= lo):
                errs.append(f"leg joint {jn} missing valid angle limits")
        vlim = list(dep.get("actuator", {}).get("velocity_limit", []))
        if len(vlim) != ACTION_DIM or any(v <= 0 for v in vlim):
            errs.append(f"invalid actuator.velocity_limit: {vlim}")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            "Fixed joint angle limits (MJCF) and velocity limits (YAML) verified" if ok else "; ".join(errs),
            {"joint_limits_count": len(jranges), "velocity_limit": vlim},
            "; ".join(errs),
        )

    if sid == "INT_09":
        dep = load_yaml_permissive(deploy_path)
        layout = drv._resolve_action_layout(dep)
        kp, kd, eff = drv._per_joint_gains_from_deploy(dep, layout["per_joint_kind"], ACTION_DIM)
        args_ns = type("A", (), {"actuator_model": ctx.get("actuator_model", "xterra2026"), "actuator_report": False})()
        am = act_mod.ActuatorModel(drv.POLICY_JOINT_NAMES, eff, dep, args_ns)
        errs = []
        if any(s == "fallback" or s == "none" for s in am.source):
            errs.append(f"actuator params fell back instead of YAML/law: {am.source}")
        wclips = []
        for grp in dep["actions"].values():
            if grp["kind"] == "velocity":
                for jn in grp["joint_names"]:
                    c = (grp.get("clip") or {}).get(jn)
                    if c is None or c[0] >= c[1]:
                        errs.append(f"missing/invalid wheel clip for {jn}")
                    else:
                        wclips.append(c)
        if abs(float(dep.get("policy_dt", 0)) - 0.02) > 1e-6:
            errs.append(f"policy_dt={dep.get('policy_dt')} != 0.02")
        cfg = ctx.get("thresholds") or ThresholdConfig()
        wheel_kd_max = float(cfg.val("wheel_kd_max"))
        for i, jn in enumerate(drv.POLICY_JOINT_NAMES):
            if "wheel" in jn and float(kd[i]) > wheel_kd_max:
                errs.append(f"{jn} kd={kd[i]} > {wheel_kd_max}")
        ok = not errs
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            f"Actuator ({am.law}), effort, wheel clips, wheel Kd<={wheel_kd_max}, policy_dt=0.02 verified" if ok else "; ".join(errs),
            {"actuator_sources": am.source, "kp": kp.tolist(), "kd": kd.tolist(), "wheel_kd_max": wheel_kd_max, "effort_limit": eff.tolist(), "wheel_clips": wclips, "policy_dt": dep.get("policy_dt")},
            "; ".join(errs),
        )

    if sid == "INT_10":
        dep = load_yaml_permissive(deploy_path)
        obs_names = [o["name"] for o in dep.get("observations", [])]
        leaked = [n for n in obs_names if n in PRIVILEGED_TERMS or any(p in n for p in ("height_scan", "lin_vel", "foot_contact", "privileged"))]
        if agent_path and agent_path.is_file():
            ag = load_yaml_permissive(agent_path)
            actor_groups = list((ag.get("obs_groups") or {}).get("actor", []))
            if any("critic" in str(g) or "priv" in str(g) for g in actor_groups):
                leaked.append(f"agent.yaml obs_groups.actor={actor_groups}")
        ok = not leaked
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            "No privileged observations in actor contract" if ok else f"Privileged leak: {leaked}",
            {"obs_names": obs_names, "leaked": leaked},
            f"Privileged leak: {leaked}" if leaked else "",
        )

    raise ValueError(f"Unknown integrity scenario {sid}")


# --------------------------------------------------------------------------- #
# Category 2: Timing / Runtime (TIM_01 .. TIM_07; TIM_08..10 run in MuJoCo)
# --------------------------------------------------------------------------- #
def _time_runner_steps(policy_path: Path, deploy_path: Path, n_steps: int, device: str = "cpu") -> dict[str, Any]:
    runner = PolicyRunner(policy_path, deploy_path)
    if device != "cpu":
        runner.policy = runner.policy.to(device)
    q = runner.default.copy()
    dq = np.zeros(ACTION_DIM, dtype=np.float32)
    g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    w = np.zeros(3, dtype=np.float32)
    cmd = (3.0, 0.0, 0.0)
    # Cold start (first 5 steps)
    cold_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        if device == "cpu":
            _ = runner.step(cmd, w, g, q, dq)
        else:
            # Explicit GPU inference timing path
            frame = runner._frame_terms(cmd, w, g, q, dq)
            for name, v in frame.items():
                h = runner.hist.setdefault(name, __import__("collections").deque([v] * HISTORY, maxlen=HISTORY))
                h.append(v)
            obs = np.concatenate([np.concatenate(list(runner.hist[n])) for n, _ in runner.terms])[None].astype(np.float32)
            with torch.inference_mode():
                a = runner.policy(torch.from_numpy(obs).to(device)).cpu().numpy()[0]
            runner.last_action = np.clip(a, -runner.raw_clip, runner.raw_clip).astype(np.float32)
            torch.cuda.synchronize()
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        t0 = time.perf_counter()
        if device == "cpu":
            _ = runner.step(cmd, w, g, q, dq)
        else:
            frame = runner._frame_terms(cmd, w, g, q, dq)
            for name, v in frame.items():
                runner.hist[name].append(v)
            obs = np.concatenate([np.concatenate(list(runner.hist[n])) for n, _ in runner.terms])[None].astype(np.float32)
            with torch.inference_mode():
                a = runner.policy(torch.from_numpy(obs).to(device)).cpu().numpy()[0]
            runner.last_action = np.clip(a, -runner.raw_clip, runner.raw_clip).astype(np.float32)
            torch.cuda.synchronize()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    misses = int(np.sum(times_ms > 20.0))
    return {
        "n_steps": n_steps,
        "device": device,
        "cold_first_ms": float(cold_ms[0]),
        "cold_max_ms": float(max(cold_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "max_ms": float(np.max(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "deadline_misses_gt_20ms": misses,
        "miss_rate": float(misses / max(1, n_steps)),
    }


def run_timing_bench(sid: str, ctx: dict[str, Any]) -> dict[str, Any]:
    policy_path: Path = ctx["policy_path"]
    deploy_path: Path = ctx["deploy_path"]
    fast = bool(ctx.get("fast", False))
    cache = ctx.setdefault("_timing_cache", {})

    if sid in ("TIM_01", "TIM_02", "TIM_03", "TIM_04", "TIM_05"):
        if "nominal_cpu" not in cache:
            # 10 min @ 50 Hz = 30,000 steps in full mode; 2,000 steps in fast mode (explicitly flagged)
            n_steps = 2000 if fast else 30000
            old_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                cache["nominal_cpu"] = _time_runner_steps(policy_path, deploy_path, n_steps, device="cpu")
                cache["nominal_cpu"]["scaled_fast_mode"] = fast
                cache["nominal_cpu"]["simulated_duration_s"] = n_steps * 0.02
            finally:
                torch.set_num_threads(old_threads)
        st = cache["nominal_cpu"]

        if sid == "TIM_01":
            ok = st["deadline_misses_gt_20ms"] == 0
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"50 Hz nominal loop ({st['n_steps']} steps = {st['simulated_duration_s']:.0f}s): p99={st['p99_ms']:.3f} ms, max={st['max_ms']:.3f} ms",
                st, "" if ok else f"{st['deadline_misses_gt_20ms']} deadline misses > 20 ms",
            )
        if sid == "TIM_02":
            ok = st["max_ms"] <= 20.0 and st["deadline_misses_gt_20ms"] == 0
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"Cycle time max={st['max_ms']:.3f} ms <= 20.0 ms, misses={st['deadline_misses_gt_20ms']}",
                st, "" if ok else f"max cycle {st['max_ms']:.3f} ms > 20 ms",
            )
        if sid == "TIM_03":
            ok = st["p99_ms"] <= 20.0 and st["max_ms"] <= 20.0
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"Latency p50={st['p50_ms']:.3f} / p95={st['p95_ms']:.3f} / p99={st['p99_ms']:.3f} / max={st['max_ms']:.3f} ms",
                st, "" if ok else "Latency exceeded 20 ms budget",
            )
        if sid == "TIM_04":
            ok = st["p50_ms"] <= 20.0 and st["cold_first_ms"] < 200.0
            return _make_result(
                sid, ok, "PASS" if ok else "WARN",
                f"Cold start first={st['cold_first_ms']:.3f} ms (max={st['cold_max_ms']:.3f} ms) vs warm p50={st['p50_ms']:.3f} ms",
                st, "" if ok else f"Slow cold start {st['cold_first_ms']:.2f} ms",
            )
        if sid == "TIM_05":
            ok = st["max_ms"] <= 20.0
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"Single-thread CPU inference p50={st['p50_ms']:.3f} ms, p99={st['p99_ms']:.3f} ms, max={st['max_ms']:.3f} ms",
                st, "" if ok else "CPU path exceeded 20 ms",
            )

    if sid == "TIM_06":
        cfg = ctx.get("thresholds") or ThresholdConfig()
        atol = float(cfg.val("gpu_parity_atol"))
        rtol = float(cfg.val("gpu_parity_rtol"))
        ts_cpu = torch.jit.load(str(policy_path), map_location="cpu").eval()
        rng = torch.Generator().manual_seed(123)
        x = torch.randn(32, OBS_DIM, generator=rng)
        with torch.inference_mode():
            y_cpu = ts_cpu(x)
        if torch.cuda.is_available():
            from .sim_engine import compare_cpu_gpu_rollout
            ts_gpu = torch.jit.load(str(policy_path), map_location="cuda:0").eval()
            with torch.inference_mode():
                y_gpu = ts_gpu(x.to("cuda:0")).cpu()
            abs_diff = (y_cpu - y_gpu).abs()
            diff = float(abs_diff.max().item())
            rel_diff = float((abs_diff / (y_cpu.abs() + 1e-6)).max().item())
            num_ok = bool(torch.allclose(y_cpu, y_gpu, rtol=rtol, atol=atol))
            gpu_timing = _time_runner_steps(policy_path, deploy_path, 500 if fast else 2000, device="cuda:0")
            rollout_parity = compare_cpu_gpu_rollout(policy_path, deploy_path, thresholds=cfg)
            beh_ok = bool(rollout_parity.get("behavioral_match", True))
            ok = num_ok and beh_ok and gpu_timing["max_ms"] <= float(cfg.val("cycle_budget_ms"))
            return _make_result(
                sid, ok, "PASS" if ok else "FAIL",
                f"CPU vs GPU parity max_abs={diff:.2e} (tol {atol:.0e}), max_rel={rel_diff:.2e} (tol {rtol:.0e}), rollout_match={beh_ok}, GPU p99={gpu_timing['p99_ms']:.3f} ms",
                {
                    "cuda_available": True,
                    "max_abs_diff_cpu_gpu": diff,
                    "max_rel_diff_cpu_gpu": rel_diff,
                    "atol": atol,
                    "rtol": rtol,
                    "numerical_allclose": num_ok,
                    "rollout_behavioral_parity": rollout_parity,
                    "gpu_timing": gpu_timing,
                },
                "" if ok else f"CPU/GPU parity or timing failed (abs={diff:.2e}, rel={rel_diff:.2e}, beh={beh_ok})",
            )
        # No CUDA on this node: verify TorchScript vs eager DhavActor parity if checkpoint provided, and flag CUDA skipped
        m = {"cuda_available": False}
        ckpt_p = ctx.get("checkpoint_path")
        if ckpt_p and Path(ckpt_p).is_file():
            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and "actor_state_dict" in ck:
                eager = actor_from_checkpoint(ck)
                # In-range observation (non-zero command so wheel lock doesn't trigger, in-range so clamp doesn't trigger)
                x_in = x.clamp(-0.5, 0.5)
                x_in[:, :18] = 0.5
                with torch.inference_mode():
                    y_e = eager(x_in)
                    y_t = ts_cpu(x_in)
                m["max_abs_diff_ts_vs_eager_inrange"] = float((y_e - y_t).abs().max().item())
        return _make_result(
            sid, True, "SKIPPED",
            "No CUDA GPU on current host; GPU parity skipped (run on GPU node for full TIM_06 parity)",
            m, "",
        )

    if sid == "TIM_07":
        # 30-minute memory/resource soak: 90,000 ticks @ 50 Hz in full mode (simulated wall-free burst or timed)
        # In fast mode: 5,000 ticks; in full mode: 90,000 ticks (= 30 min of 50 Hz policy steps)
        n_steps = 5000 if fast else 90000
        gc.collect()
        rss_start_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            st = _time_runner_steps(policy_path, deploy_path, n_steps, device="cpu")
        finally:
            torch.set_num_threads(old_threads)
        gc.collect()
        rss_end_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rss_delta_mb = rss_end_mb - rss_start_mb
        st.update({
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_end_mb": round(rss_end_mb, 2),
            "rss_delta_mb": round(rss_delta_mb, 2),
            "simulated_duration_s": n_steps * 0.02,
            "scaled_fast_mode": fast,
        })
        ok = st["deadline_misses_gt_20ms"] == 0 and rss_delta_mb < 100.0
        return _make_result(
            sid, ok, "PASS" if ok else "FAIL",
            f"Soak {n_steps} ticks ({n_steps * 0.02 / 60:.1f} min sim): RSS delta={rss_delta_mb:+.1f} MB, p99={st['p99_ms']:.3f} ms, max={st['max_ms']:.3f} ms",
            st, "" if ok else f"Soak failure: misses={st['deadline_misses_gt_20ms']}, rss_delta={rss_delta_mb:.1f} MB",
        )

    raise ValueError(f"Timing scenario {sid} should run in sim_engine")


# --------------------------------------------------------------------------- #
# Category 16: Action Std / Checkpoint (STD_01 .. STD_08; STD_04..07 also use sim)
# --------------------------------------------------------------------------- #
def _parse_mean_std_series(train_log_dir: Path | None) -> tuple[list[tuple[int, float]], str]:
    """Read training mean_action_std series from TensorBoard events or train.log files (NOT from final.pt)."""
    if train_log_dir is None or not train_log_dir.exists():
        return [], "no_log_dir"

    # 1. Try TensorBoard event files first
    ev_files = sorted(train_log_dir.rglob("events.out.tfevents.*"))
    if ev_files:
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            pts: list[tuple[int, float]] = []
            for ef in ev_files:
                ea = EventAccumulator(str(ef), size_guidance={"scalars": 0})
                ea.Reload()
                for tag in ("Policy/mean_std", "Policy/mean_noise_std"):
                    if tag in ea.Tags().get("scalars", []):
                        for s in ea.Scalars(tag):
                            pts.append((int(s.step), float(s.value)))
            if pts:
                pts.sort(key=lambda x: x[0])
                return pts, f"tensorboard:{len(ev_files)}_files"
        except Exception:
            pass

    # 2. Fallback: parse rsl-rl train.log ("Mean action noise std: 0.24")
    log_files = sorted(train_log_dir.rglob("train.log"))
    if log_files:
        pts = []
        cur_it = 0
        re_it = re.compile(r"Learning iteration\s+(\d+)")
        re_std = re.compile(r"Mean action noise std:\s*([0-9.eE+-]+)")
        for lf in log_files:
            for line in lf.read_text(errors="ignore").splitlines():
                m_it = re_it.search(line)
                if m_it:
                    cur_it = int(m_it.group(1))
                m_std = re_std.search(line)
                if m_std:
                    pts.append((cur_it, float(m_std.group(1))))
        if pts:
            return pts, f"train_log:{len(log_files)}_files"

    return [], "no_std_scalars_found"


def _extract_ckpt_action_std(checkpoint_path: Path | None) -> list[float] | None:
    if checkpoint_path is None or not checkpoint_path.is_file():
        return None
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        return None
    sd = ck.get("actor_state_dict") or ck.get("model_state_dict") or {}
    for k in ("distribution.std_param", "distribution.std", "std", "actor.distribution.std_param", "actor.distribution.std"):
        if k in sd:
            return [float(x) for x in sd[k].detach().cpu().reshape(-1).tolist()]
    for k in ("distribution.log_std", "log_std", "actor.distribution.log_std"):
        if k in sd:
            return [float(math.exp(x)) for x in sd[k].detach().cpu().reshape(-1).tolist()]
    return None


def _deployed_policy_perturbation_diag(policy_path: Path) -> dict[str, Any]:
    """Measure deterministic repeatability and small-perturbation sensitivity of deployed final.pt."""
    ts = torch.jit.load(str(policy_path), map_location="cpu").eval()
    g = torch.Generator().manual_seed(99)
    x = torch.randn(16, OBS_DIM, generator=g) * 0.25
    x[:, :3] = torch.tensor([2.5, 0.0, 0.0])
    with torch.inference_mode():
        y0 = ts(x)
        y_rep = ts(x)
        rep_diff = float((y0 - y_rep).abs().max().item())
        eps = 0.01
        noise = torch.randn(16, OBS_DIM, generator=g) * eps
        y_pert = ts(x + noise)
        sens = float(((y_pert - y0).norm(dim=-1) / (noise.norm(dim=-1) + 1e-8)).mean().item())
    return {
        "deterministic_repeat_max_diff": rep_diff,
        "perturbation_sensitivity_eps001": round(sens, 4),
    }


def run_std_checkpoint_check(sid: str, ctx: dict[str, Any]) -> dict[str, Any]:
    cfg = ctx.get("thresholds") or ThresholdConfig()
    std_thr = float(cfg.val("train_action_std_diag"))
    policy_path: Path = ctx["policy_path"]
    train_log_dir: Path | None = ctx.get("train_log_dir")
    checkpoint_path: Path | None = ctx.get("checkpoint_path")
    cache = ctx.setdefault("_std_cache", {})

    if "series" not in cache:
        pts, src = _parse_mean_std_series(train_log_dir)
        cache["series"] = pts
        cache["source"] = src
        cache["per_dim_std"] = _extract_ckpt_action_std(checkpoint_path)
        cache["deployed_diag"] = _deployed_policy_perturbation_diag(policy_path)

    pts: list[tuple[int, float]] = cache["series"]
    src: str = cache["source"]
    per_dim: list[float] | None = cache["per_dim_std"]
    dep_diag: dict[str, Any] = cache["deployed_diag"]

    if sid == "STD_01":
        if not pts and per_dim is None:
            return _make_result(
                sid, True, "WARN",
                f"Training std diagnostic unavailable (src={src}); deployed final.pt repeat_diff={dep_diag['deterministic_repeat_max_diff']:.1e}",
                {"source": src, "threshold": std_thr, **dep_diag},
                "Missing training logs / raw checkpoint for training std diagnostic",
            )
        final_log_std = pts[-1][1] if pts else None
        ckpt_mean_std = float(np.mean(per_dim)) if per_dim is not None else None
        has_logs = bool(pts)
        val = final_log_std if has_logs else ckpt_mean_std
        below = val is not None and val < std_thr
        status = "PASS" if (has_logs and below) else "WARN"
        msg = (
            f"Training exploration std={val:.4f} (diag <{std_thr}, src={src}); "
            f"deployed deterministic repeat_diff={dep_diag['deterministic_repeat_max_diff']:.1e}, "
            f"obs_sens={dep_diag['perturbation_sensitivity_eps001']:.3f}"
        )
        return _make_result(
            sid, True, status, msg,
            {
                "threshold": std_thr,
                "source": src,
                "has_training_logs": has_logs,
                "final_log_mean_std": final_log_std,
                "ckpt_mean_std": ckpt_mean_std,
                "num_log_points": len(pts),
                **dep_diag,
            },
            "" if status == "PASS" else f"Diagnostic: PPO training exploration std={val} >= {std_thr} (deterministic final.pt unaffected)",
        )

    if sid == "STD_02":
        if len(pts) < 2:
            return _make_result(
                sid, True, "WARN",
                f"Insufficient training log history ({len(pts)} pts from {src}); diagnostic only",
                {"num_points": len(pts), "source": src},
                "Insufficient log points for training std trend",
            )
        vals = np.array([v for _, v in pts], dtype=float)
        steps = np.array([s for s, _ in pts], dtype=float)
        below = vals < std_thr
        tail_count = 0
        for b in reversed(below):
            if b:
                tail_count += 1
            else:
                break
        tail_iters = float(steps[-1] - steps[-tail_count]) if tail_count > 1 else 0.0
        slope = float(np.polyfit(steps[-min(len(steps), 50):], vals[-min(len(vals), 50):], 1)[0])
        ok = bool(vals[-1] < std_thr and slope <= 1e-4)
        return _make_result(
            sid, True, "PASS" if ok else "WARN",
            f"Training std start={vals[0]:.4f} -> end={vals[-1]:.4f}, slope={slope:.2e} (diagnostic)",
            {
                "start_std": float(vals[0]), "end_std": float(vals[-1]), "min_std": float(vals.min()),
                "tail_points_below_0.3": tail_count, "tail_iters_below_0.3": tail_iters, "recent_slope": slope,
            },
            "" if ok else f"Diagnostic: training std trend not converged below {std_thr} (end={vals[-1]:.4f})",
        )

    if sid == "STD_03":
        if per_dim is None:
            return _make_result(
                sid, True, "WARN",
                "Raw checkpoint not supplied for per-dim training exploration std (diagnostic only)",
                {"checkpoint_path": str(checkpoint_path), **dep_diag},
                "Missing per-dim std in raw checkpoint",
            )
        arr = np.asarray(per_dim, dtype=float)
        per_joint = {jn: round(float(v), 5) for jn, v in zip(drv.POLICY_JOINT_NAMES, arr)}
        mean_v, max_v = float(arr.mean()), float(arr.max())
        ok = mean_v < std_thr and max_v < (2.0 * std_thr)
        return _make_result(
            sid, True, "PASS" if ok else "WARN",
            f"Training per-dim std: mean={mean_v:.4f}, min={float(arr.min()):.4f}, max={max_v:.4f}; deployed repeat_diff={dep_diag['deterministic_repeat_max_diff']:.1e}",
            {"mean_std": mean_v, "min_std": float(arr.min()), "max_std": max_v, "per_joint_std": per_joint, **dep_diag},
            "" if ok else f"Diagnostic: training exploration per-dim std mean={mean_v:.4f}, max={max_v:.4f} (diagnostic only)",
        )

    if sid == "STD_08":
        # Checkpoint selection provenance beyond reward (check state.json / decision.json / MODEL_CARD.md)
        evidence = {}
        for rel in ("logs/pipeline/final/decision.json", "logs/pipeline/state.json", "submission/MODEL_CARD.md"):
            p = REPO / rel
            if p.is_file():
                evidence[rel] = {"exists": True, "sha256": sha256_file(p)}
        if train_log_dir:
            for nm in ("state.json", "decision.json", "pipeline.log"):
                for p in train_log_dir.rglob(nm):
                    evidence[str(p)] = {"exists": True, "sha256": sha256_file(p)}
        ok = len(evidence) > 0
        return _make_result(
            sid, ok, "PASS" if ok else "WARN",
            f"Checkpoint selection provenance artifacts found: {len(evidence)}",
            {"provenance_files": evidence},
            "" if ok else "No checkpoint selection provenance files found",
        )

    raise ValueError(f"STD scenario {sid} should run in sim_engine")

