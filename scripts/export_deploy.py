"""Export an lstm_final checkpoint as the deployable ``final.pt``: stateful LSTM + command clamp (no governor).

The PDF allows commands outside the trained range to be ignored, and Terrain.py showed out-of-range commands ending
in falls, so the policy clamps the velocity command it sees (the first 3 inputs of the 60-d frame) to the trained
range, plus the lateral-acceleration envelope |wz| <= lat_acc / |vx|. Architecture and memory contract:
runners/policy.py (``StatefulLSTMPolicy``). deploy.yaml's ``twist_command`` is rewritten to the trained range and a
``policy_state`` block documents the stateful contract.

    python scripts/export_deploy.py <run>/model_N.pt --out <dir> [--vx-max 6.5] [--lat-acc 2.943] [--wheel-lock ...]

Writes <dir>/final.pt (clamped), final_unclamped.pt, final_weights.pt (the raw checkpoint), deploy.yaml, agent.yaml.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from runners.policy import ACTION_DIM, OBS_DIM, StatefulLSTMPolicy, is_lstm_checkpoint  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT  # noqa: E402


def trained_box(vx_max: float, min_x: float = -1.5, max_y: float = 1.0, max_yaw: float = 1.5) -> dict:
    return {"lin_vel_x": (float(min_x), float(vx_max)), "lin_vel_y": (-float(max_y), float(max_y)),
            "ang_vel_z": (-float(max_yaw), float(max_yaw))}


def checkpoint_vx_cap(path: Path):
    """Forward cap the command curriculum had reached when ``path`` was saved (None if absent)."""
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        return float(ck["xt_curriculum"]["_xt_speed_deploy_curr"]["ranges"]["lin_vel_x"][1])
    except Exception:
        return None


def _pipeline_command() -> dict:
    try:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import load_pipeline_cfg

        return load_pipeline_cfg()["command"]
    except Exception:  # noqa: BLE001
        return {"min_x": -1.5, "max_y": 1.0, "max_yaw": 1.5}


POLICY_STATE_DOC = {
    "type": "lstm",
    "stateful": True,
    "input": "one 60-d frame per 50 Hz step (history_size 1)",
    "state_shape": "h, c: (1, B, 256)",
    "power_on": "h = c = 0 (the module starts zeroed when loaded)",
    "reset": "never reset during operation, not even between episodes (trained so: 93 % of training resets keep the "
             "memory, 7 % start from zeros); a call with a new batch size re-creates zeros for that batch",
    "api": {"forward(obs)": "(B, 60) -> (B, 16), state kept inside the module",
            "reset_state(B)": "zeros for B robots (optional, power-on)",
            "step(obs, h, c)": "-> (action, h, c), pure",
            "get_state()": "-> (h, c)"},
    "deploy_runner": "runners/run_policy.py: zeros at power-on, 1 s stand-still command before the dash",
}


def wheel_lock_indices(dep: dict) -> tuple[list[int], list[int], float]:
    """Wheel joint_vel_rel slots of the ONE 60-d frame (deploy.yaml order), wheel action slots, joint_vel obs scale."""
    order = list(dep["action_joint_order"])
    wheels = [i for i, j in enumerate(order) if "wheel" in j]
    obs = dep["observations"]
    sizes = {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16,
             "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3}
    start, off = {}, 0
    for t in obs:
        start[t["name"]] = off
        off += sizes[t["name"]]
    assert off == OBS_DIM and start.get("velocity_commands") == 0, (start, off)
    vscale = float(next(t for t in obs if t["name"] == "joint_vel_rel").get("scale", 1.0))
    return [start["joint_vel_rel"] + w for w in wheels], wheels, vscale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vx-max", type=float, default=None,
                    help="forward clamp. Default: the checkpoint's own forward range (xt_curriculum), else the wheel "
                         "limit. Never above the trained range.")
    ap.add_argument("--lat-acc", type=float, default=0.0,
                    help="lateral-acceleration envelope |wz| <= lat_acc/|vx| in m/s^2 (0 = off; pipeline: 2.943)")
    ap.add_argument("--wheel-lock", action="store_true",
                    help="zero-command wheel lock inside the module (user decision 2026-12-01)")
    ap.add_argument("--lock-cmd-eps", type=float, default=0.05, help="command |vx|,|vy|,|wz| below this = zero")
    ap.add_argument("--lock-w-eps", type=float, default=2.0, help="lock only when every wheel is below this [rad/s]")
    ap.add_argument("--lock-brake-k", type=float, default=0.0,
                    help="locked wheel target = -k * wheel speed (0 = plain zero target)")
    a = ap.parse_args()
    ck = torch.load(str(a.checkpoint), map_location="cpu", weights_only=False)
    if not is_lstm_checkpoint(ck):
        raise SystemExit(f"[ERROR] {a.checkpoint}: not an LSTM checkpoint of this branch")
    cur_cap = checkpoint_vx_cap(a.checkpoint)
    vx_max = a.vx_max if a.vx_max is not None else (cur_cap if cur_cap is not None else WHEEL_ROLL_LIMIT)
    if cur_cap is not None and vx_max > cur_cap + 1e-6:
        print(f"[export] WARNING: --vx-max {vx_max} is above the checkpoint's trained range {cur_cap}")
    c = _pipeline_command()
    box = trained_box(vx_max, c.get("min_x", -1.5), c.get("max_y", 1.0), c.get("max_yaw", 1.5))
    print(f"[export] forward clamp {vx_max} m/s (checkpoint range: {cur_cap}); box {box}")
    a.out.mkdir(parents=True, exist_ok=True)
    raw = StatefulLSTMPolicy.from_actor_state_dict(ck["actor_state_dict"])
    raw_ts = torch.jit.script(raw)
    raw_ts.save(str(a.out / "final_unclamped.pt"))
    pol = StatefulLSTMPolicy.from_actor_state_dict(ck["actor_state_dict"])
    lo = [box["lin_vel_x"][0], box["lin_vel_y"][0], box["ang_vel_z"][0]]
    hi = [box["lin_vel_x"][1], box["lin_vel_y"][1], box["ang_vel_z"][1]]
    pol.set_command_clamp(lo, hi, a.lat_acc)
    ts = torch.jit.script(pol)
    # in-range commands (|vx| small, so the envelope does not bind either) must be untouched
    x = torch.randn(20, 3, OBS_DIM) * 0.3
    x[:, :, :3] = x[:, :, :3].clamp(-0.5, 0.5)   # commands strictly inside the box (and |vx wz| far below lat_acc)
    with torch.inference_mode():
        ts.reset_state(3)
        raw_ts.reset_state(3)
        err = max(float((ts(x[i]) - raw_ts(x[i])).abs().max()) for i in range(20))
    assert err < 1e-6, f"clamp changed in-range output by {err}"
    shutil.copy2(a.checkpoint, a.out / "final_weights.pt")
    src_params = a.checkpoint.parent / "params"
    if src_params.is_dir():
        shutil.copytree(src_params, a.out / "params", dirs_exist_ok=True)
    dep_path = a.out / "deploy.yaml"
    dep = yaml.safe_load(open(dep_path if dep_path.exists() else a.out / "params" / "deploy.yaml"))
    assert dep.get("num_one_step_obs") == OBS_DIM and int(dep.get("history_size", 0)) == 1, (
        f"unexpected obs layout {dep.get('num_one_step_obs')} x {dep.get('history_size')}: expected {OBS_DIM} x 1")
    if a.wheel_lock:
        wv, wa, sc = wheel_lock_indices(dep)
        wscale = float(dep["actions"]["Vel_FL"]["scale"][0])
        pol.set_wheel_lock(wv, wa, sc, a.lock_cmd_eps, a.lock_w_eps, a.lock_brake_k, wscale)
        ts = torch.jit.script(pol)
        moving = torch.randn(20, 3, OBS_DIM) * 0.3
        moving[:, :, 0] = 0.4   # non-zero command: the lock must not act
        with torch.inference_mode():
            ts.reset_state(3)
            raw_ts.reset_state(3)
            err = max(float((ts(moving[i]) - raw_ts(moving[i])).abs().max()) for i in range(20))
        assert err < 1e-6, f"wheel lock changed a non-zero-command output by {err}"
        dep["wheel_lock"] = {"in_policy": True, "cmd_eps": a.lock_cmd_eps, "wheel_speed_eps_rad_s": a.lock_w_eps,
                             "brake_k": a.lock_brake_k,
                             "rule": "current frame: all |cmd| < cmd_eps and all |wheel speed| < eps -> wheel "
                                     "targets -brake_k * wheel speed (0 = brake); the LSTM memory still advances"}
    else:
        dep.pop("wheel_lock", None)
    ts.reset_state(1)
    ts.save(str(a.out / "final.pt"))
    dep["twist_command"] = {k: list(v) for k, v in box.items()}
    dep["command_clamp"] = {"in_policy": True, **{k: list(v) for k, v in box.items()},
                            **({"lat_acc_max": float(a.lat_acc)} if a.lat_acc > 0 else {})}
    dep["policy_state"] = POLICY_STATE_DOC
    dep.pop("slowdown_governor", None)   # no governor in this pipeline
    from xterra_loco import actuator_curves as xtc
    pl, c0, c1, c2, z = xtc.coeffs()
    dep.setdefault("actuator", {})["leg_curve"] = {
        "source": "official XTerra o40 P50 fit",
        "tau_hip_thigh": f"min({pl}, {c0} - {c1} w - {c2} w^2), 0 <= |w| <= {z}",
        "knee": "2 x tau(2 w)", "braking": xtc.braking_mode(),
        "coeffs": {"plateau": pl, "c0": c0, "c1": c1, "c2": c2, "zero_speed": z}}
    yaml.safe_dump(dep, open(dep_path, "w"), sort_keys=False)
    if (a.out / "params").is_dir():
        shutil.copy(dep_path, a.out / "params" / "deploy.yaml")
        if (a.out / "params" / "agent.yaml").exists():
            shutil.copy(a.out / "params" / "agent.yaml", a.out / "agent.yaml")
    print(f"[OK] stateful LSTM policy -> {a.out / 'final.pt'} (obs {OBS_DIM} -> {ACTION_DIM}, trained range {box})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
