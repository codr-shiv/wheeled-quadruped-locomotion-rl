"""Export a Deploy-family checkpoint with a command clamp to the trained range (no governor: final.pt = clamp + actor).

The PDF allows commands outside the trained range to be ignored, and the Terrain.py
stress test showed every out-of-range command (5-9 m/s, 3 m/s sideways) ending in a
fall. This wraps the stock export (``scripts/export_final.py``) so the policy itself
clamps the velocity command it sees to the trained range. The command term is the
first term of the term-major actor observation (6 frames x 3, oldest first), so the
contract (360-d in, 16-d out) is unchanged. ``deploy.yaml``'s ``twist_command`` is
rewritten to the trained range (the run's file records the curriculum's start).

    python scripts/export_deploy.py <run>/model_N.pt --out outputs/exports/<name>
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_NO_LOAD_SPEED, WHEEL_ROLL_LIMIT  # noqa: E402
from xterra_loco.deploy.torchscript import save_portable  # noqa: E402

TRAINED = {"lin_vel_x": (-1.5, WHEEL_ROLL_LIMIT), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.5, 1.5)}
ONE_STEP, HISTORY = 60, 6


def checkpoint_vx_cap(path: Path):
    """Forward cap the speed curriculum had reached when ``path`` was saved (None if absent)."""
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        return float(ck["xt_curriculum"]["_xt_speed_deploy_curr"]["ranges"]["lin_vel_x"][1])
    except Exception:
        return None


class ClampedPolicy(torch.nn.Module):
    """Clamp each history frame's (vx, vy, wz) to the trained box, then (lat_acc > 0) to the
    lateral-acceleration envelope |wz| <= lat_acc / |vx| (DEPLOYABILITY_RESEARCH.md 11.7)."""

    def __init__(self, policy: torch.nn.Module, lo: torch.Tensor, hi: torch.Tensor, lat_acc: float = 0.0):
        super().__init__()
        self.policy = policy
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        self.register_buffer("lat_acc", torch.tensor(float(lat_acc)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        n = self.lo.shape[0]
        cmd = torch.maximum(torch.minimum(obs[:, :n], self.hi), self.lo)
        if float(self.lat_acc) > 0.0:
            c = cmd.reshape(cmd.shape[0], -1, 3)
            lim = self.lat_acc / c[:, :, 0].abs().clamp_min(1e-3)
            wz = torch.maximum(torch.minimum(c[:, :, 2], lim), -lim)
            cmd = torch.stack([c[:, :, 0], c[:, :, 1], wz], dim=2).reshape(cmd.shape[0], n)
        return self.policy(torch.cat([cmd, obs[:, n:]], dim=1))


class HeadingHoldPolicy(torch.nn.Module):
    """Heading hold inside final.pt (port of upcomming_leaderboard scripts/export_heading_hold.py; the deploy-side
    replica of mjlab's heading_command loop, Terrain.py / sim2sim HeadingHold). The actor has no heading observation,
    so a zero yaw-rate command lets any yaw bias integrate into drift. This closes the loop from the observation:
    yaw is integrated from the newest gyro frame (base_ang_vel z, index 35, scale 0.25) at 0.02 s; while the user's
    newest wz is inside +-deadband AND the user commands motion (|vx| or |vy| >= move_eps), every history frame's wz
    slot (2:18:3) is rewritten with clip(k * wrap(target - yaw), +-wz_lim), kept consistent through a ring of the
    wrapper's own past outputs. A non-zero user wz passes through unchanged and re-anchors the target. Episode starts
    are detected from the backfilled first observation (history_backfill_first_frame: true) and reset the state.
    State: estimated yaw, target heading, command ring (declared in deploy.yaml stateful_wrapper)."""

    def __init__(self, inner: torch.nn.Module, k: float = 2.0, wz_lim: float = 1.5, deadband: float = 0.02,
                 move_eps: float = 0.05, dt: float = 0.02):
        super().__init__()
        self.inner = inner
        self.k = float(k)
        self.wz_lim = float(wz_lim)
        self.deadband = float(deadband)
        self.move_eps = float(move_eps)
        self.dt = float(dt)
        self.register_buffer("yaw", torch.zeros(1))
        self.register_buffer("target", torch.zeros(1))
        self.register_buffer("ring", torch.zeros(1, 6))   # oldest..newest effective wz

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.size(1) != 360:
            return self.inner(obs)
        B = obs.size(0)
        av = obs[:, 18:36].reshape(B, 6, 3)
        gv = obs[:, 36:54].reshape(B, 6, 3)
        jv = obs[:, 150:246].reshape(B, 6, 16)
        same = ((av == av[:, :1]).all(dim=2).all(dim=1)
                & (gv == gv[:, :1]).all(dim=2).all(dim=1)
                & (jv == jv[:, :1]).all(dim=2).all(dim=1))
        if self.yaw.size(0) != B:
            self.yaw = torch.zeros(B, dtype=obs.dtype, device=obs.device)
            self.target = torch.zeros(B, dtype=obs.dtype, device=obs.device)
            self.ring = torch.zeros(B, 6, dtype=obs.dtype, device=obs.device)
            same = torch.ones(B, dtype=torch.bool, device=obs.device)
        wz_body = obs[:, 35] / 0.25
        self.yaw = torch.where(same, torch.zeros_like(self.yaw), self.yaw + wz_body * self.dt)
        self.target = torch.where(same, torch.zeros_like(self.target), self.target)
        wz_user = obs[:, 17]
        moving = (obs[:, 15].abs() >= self.move_eps) | (obs[:, 16].abs() >= self.move_eps)
        passthrough = (wz_user.abs() > self.deadband) | (~moving)
        self.target = torch.where(passthrough, self.yaw, self.target)
        err = torch.remainder(self.target - self.yaw + math.pi, 2.0 * math.pi) - math.pi
        hold = torch.clamp(self.k * err, -self.wz_lim, self.wz_lim)
        eff = torch.where(passthrough, wz_user, hold)
        shifted = torch.cat([self.ring[:, 1:], eff.unsqueeze(1)], dim=1)
        self.ring = torch.where(same.unsqueeze(1), eff.unsqueeze(1).expand(B, 6), shifted)
        out = obs.clone()
        holdmask = (~passthrough).unsqueeze(1).expand(B, 6)
        out[:, 2:18:3] = torch.where(holdmask, self.ring, out[:, 2:18:3])
        return self.inner(out)


class CommandRampPolicy(torch.nn.Module):
    """Command slew-rate limit inside final.pt (user 2026-12-05, quick fix for the 10 kg step-command stall: an
    instantaneous 0 -> 4..7 m/s step with 10 kg leaves the Lim-derived policies near 1 m/s, the same command ramped
    over 2 s reaches 4.8-5.9 m/s; training ramps commands over ramp_time_s = 1 s for 80 % of the robots). The newest
    (vx, vy) the policy sees moves toward the user's newest (vx, vy) by at most acc * dt per 50 Hz tick; every history
    frame's (vx, vy) slots are rewritten from a ring of the wrapper's own past outputs, so the history is consistent.
    wz is untouched (heading hold / lateral envelope act on it). Episode starts (backfilled first observation, as in
    HeadingHoldPolicy) reset the ramp to rest (0), so a command that is already high at the first tick is ramped too.
    State: 6-frame (vx, vy) ring."""

    def __init__(self, inner: torch.nn.Module, acc: float = 3.0, dt: float = 0.02):
        super().__init__()
        self.inner = inner
        self.step = float(acc) * float(dt)
        self.register_buffer("ring", torch.zeros(1, 6, 2))   # oldest..newest effective (vx, vy)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.size(1) != 360:
            return self.inner(obs)
        B = obs.size(0)
        av = obs[:, 18:36].reshape(B, 6, 3)
        gv = obs[:, 36:54].reshape(B, 6, 3)
        jv = obs[:, 150:246].reshape(B, 6, 16)
        same = ((av == av[:, :1]).all(dim=2).all(dim=1)
                & (gv == gv[:, :1]).all(dim=2).all(dim=1)
                & (jv == jv[:, :1]).all(dim=2).all(dim=1))
        user = obs[:, 15:17]
        if self.ring.size(0) != B:
            self.ring = torch.zeros(B, 6, 2, dtype=obs.dtype, device=obs.device)
            same = torch.ones(B, dtype=torch.bool, device=obs.device)
        # an episode starts at rest: the ramp starts from 0, not from the user's (possibly already high) command
        ring = torch.where(same.view(B, 1, 1), torch.zeros_like(self.ring), self.ring)
        prev = ring[:, -1, :]
        eff = prev + torch.clamp(user - prev, -self.step, self.step)
        self.ring = torch.cat([ring[:, 1:, :], eff.unsqueeze(1)], dim=1)
        out = obs.clone()
        c = out[:, :18].reshape(B, 6, 3)
        c = torch.cat([self.ring, c[:, :, 2:3]], dim=2)
        out[:, :18] = c.reshape(B, 18)
        return self.inner(out)


class WheelLockPolicy(torch.nn.Module):
    """Zero-command wheel lock (user decision 2026-12-01, SLOPE_ROOT_CAUSE.md 16): every trained policy since S1 outputs
    a constant forward wheel target (~+3 rad/s) at zero command and creeps 0.06-0.14 m/s. Stateless rule on the newest
    frame: if |vx|, |vy|, |wz| of the command are all < cmd_eps AND every wheel turns slower than w_eps rad/s, the four
    wheel actions are replaced by 0 (wheel velocity target 0 = the velocity loop brakes the wheel). Any non-zero command,
    or a robot still rolling (stopping from speed), passes the policy's output through unchanged."""

    def __init__(self, inner: torch.nn.Module, cmd_idx: list[int], wvel_idx: list[int], wact_idx: list[int],
                 wvel_scale: float, cmd_eps: float, w_eps: float, brake_k: float = 0.0, act_scale: float = 5.0,
                 target_max: float = 10.0):
        super().__init__()
        self.inner = inner
        # brake_k > 0 (SLOPE_ROOT_CAUSE.md 18): wheel target = -brake_k * measured wheel speed instead of 0. The wheel
        # velocity loop's gain is 0.5 N m s/rad, so a zero target brakes with only 0.5 * w and the robot slides
        # ~0.3 m/s on 25 deg; -k * w raises the braking torque to 0.5 (1 + k) w. |target| <= target_max.
        self.register_buffer("brake_k", torch.tensor(float(brake_k)))
        self.register_buffer("inv_wvel_scale", torch.tensor(1.0 / float(wvel_scale)))
        self.register_buffer("inv_act_scale", torch.tensor(1.0 / float(act_scale)))
        self.register_buffer("target_max", torch.tensor(float(target_max)))
        self.register_buffer("cmd_idx", torch.tensor(cmd_idx, dtype=torch.long))
        self.register_buffer("wvel_idx", torch.tensor(wvel_idx, dtype=torch.long))
        self.register_buffer("wact_idx", torch.tensor(wact_idx, dtype=torch.long))
        self.register_buffer("cmd_eps", torch.tensor(float(cmd_eps)))
        self.register_buffer("w_eps_obs", torch.tensor(float(w_eps * wvel_scale)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        act = self.inner(obs)
        zero_cmd = (obs[:, self.cmd_idx].abs() < self.cmd_eps).all(dim=1)
        stopped = (obs[:, self.wvel_idx].abs() < self.w_eps_obs).all(dim=1)
        lock = (zero_cmd & stopped).unsqueeze(1)
        keep = torch.ones_like(act)
        keep[:, self.wact_idx] = 0.0
        hold = act * keep
        w = obs[:, self.wvel_idx] * self.inv_wvel_scale                       # wheel speeds [rad/s]
        tgt = torch.clamp(-self.brake_k * w, -self.target_max, self.target_max)
        hold[:, self.wact_idx] = tgt * self.inv_act_scale                     # raw action = target / action scale
        return torch.where(lock, hold, act)


def wheel_lock_indices(dep: dict) -> tuple[list[int], list[int], list[int], float]:
    """Newest-frame command, wheel joint_vel and wheel action indices for the term-major, oldest-first layout."""
    order = list(dep["action_joint_order"])
    wheels = [i for i, j in enumerate(order) if "wheel" in j]
    obs = dep["observations"]
    sizes = {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16,
             "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3}
    names = [t["name"] for t in obs]
    vscale = float(next(t for t in obs if t["name"] == "joint_vel_rel").get("scale", 1.0))
    start, off = {}, 0
    for t in names:
        start[t] = off
        off += sizes[t] * HISTORY
    assert off == ONE_STEP * HISTORY, (names, off)
    newest = lambda t: start[t] + sizes[t] * (HISTORY - 1)   # noqa: E731
    cmd = [newest("velocity_commands") + k for k in range(3)]
    wv = [newest("joint_vel_rel") + w for w in wheels]
    return cmd, wv, wheels, vscale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vx-max", type=float, default=None,
                    help="forward clamp. Default: the checkpoint's own curriculum cap (xt_curriculum ranges) "
                         f"if saved, else {WHEEL_ROLL_LIMIT:.2f} (Deploy/Step/Obstacle stages). Never above the trained cap.")
    ap.add_argument("--lat-acc", type=float, default=0.0,
                    help="lateral-acceleration envelope |wz| <= lat_acc/|vx| in m/s^2 (0 = off; Speed2: 2.943)")
    ap.add_argument("--wheel-lock", action="store_true",
                    help="zero-command wheel lock (WheelLockPolicy; user decision 2026-12-01)")
    ap.add_argument("--lock-cmd-eps", type=float, default=0.05, help="command |vx|,|vy|,|wz| below this = zero")
    ap.add_argument("--lock-w-eps", type=float, default=2.0, help="lock only when every wheel is below this [rad/s]")
    ap.add_argument("--lock-brake-k", type=float, default=0.0,
                    help="locked wheel target = -k * wheel speed (0 = plain zero target)")
    ap.add_argument("--vx-min", type=float, default=None, help="reverse clamp (default: trained -1.5)")
    ap.add_argument("--cmd-ramp", type=float, default=0.0,
                    help="command slew-rate limit [m/s^2] on (vx, vy) inside final.pt (CommandRampPolicy; 0 = off)")
    ap.add_argument("--heading-hold", type=float, default=0.0,
                    help="heading-hold gain k inside final.pt (HeadingHoldPolicy; 0 = off; reference 2.0)")
    a = ap.parse_args()
    if a.vx_min is not None:
        TRAINED["lin_vel_x"] = (float(a.vx_min), TRAINED["lin_vel_x"][1])
    cur_cap = checkpoint_vx_cap(a.checkpoint)
    vx_max = a.vx_max if a.vx_max is not None else (cur_cap if cur_cap is not None else TRAINED["lin_vel_x"][1])
    if cur_cap is not None and vx_max > cur_cap + 1e-6:
        print(f"[export] WARNING: --vx-max {vx_max} is above the checkpoint's trained cap {cur_cap}")
    print(f"[export] forward clamp {vx_max} m/s (checkpoint curriculum cap: {cur_cap})")
    TRAINED["lin_vel_x"] = (TRAINED["lin_vel_x"][0], float(vx_max))
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "final_unclamped.pt"
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "export_final.py"), str(a.checkpoint), "--out", str(raw)], check=True)
    src_params = a.checkpoint.parent / "params"
    if src_params.is_dir():
        shutil.copytree(src_params, a.out / "params", dirs_exist_ok=True)
    dep_path = a.out / "deploy.yaml"
    dep = yaml.safe_load(open(dep_path if dep_path.exists() else a.out / "params" / "deploy.yaml"))
    assert dep.get("num_one_step_obs") == ONE_STEP and dep.get("history_size") == HISTORY, "unexpected obs layout"
    assert dep.get("history_layout") == "term_major_oldest_first", dep.get("history_layout")
    lo = torch.tensor([TRAINED["lin_vel_x"][0], TRAINED["lin_vel_y"][0], TRAINED["ang_vel_z"][0]] * HISTORY)
    hi = torch.tensor([TRAINED["lin_vel_x"][1], TRAINED["lin_vel_y"][1], TRAINED["ang_vel_z"][1]] * HISTORY)
    pol = torch.jit.load(str(raw), map_location="cpu")
    wrapped = torch.jit.script(ClampedPolicy(pol, lo, hi, a.lat_acc))
    x = torch.randn(4, ONE_STEP * HISTORY)
    assert torch.allclose(wrapped(x.clamp(-0.9, 0.9)), pol(x.clamp(-0.9, 0.9)), atol=1e-6), "clamp changed in-range output"
    big = x.clone(); big[:, :18] *= 20
    if a.lat_acc <= 0:
        assert torch.allclose(wrapped(big), pol(torch.cat([big[:, :18].clamp(lo, hi), big[:, 18:]], 1)), atol=1e-6)
    else:  # slow frames (|vx| <= lat_acc / 1.5) are untouched by the envelope
        assert torch.allclose(wrapped(x.clamp(-0.9, 0.9)), pol(x.clamp(-0.9, 0.9)), atol=1e-6)
    if a.heading_hold > 0:
        wrapped = torch.jit.script(HeadingHoldPolicy(wrapped, k=a.heading_hold, wz_lim=TRAINED["ang_vel_z"][1]))
        dep["heading_hold"] = {"in_policy": True, "gain": a.heading_hold, "wz_lim": TRAINED["ang_vel_z"][1],
                               "deadband": 0.02, "move_eps": 0.05,
                               "rule": "user |wz| <= deadband and |vx| or |vy| >= move_eps: wz = clip(k wrap(target - "
                                       "yaw), +-wz_lim), yaw integrated from base_ang_vel z"}
        dep["stateful_wrapper"] = {"heading_hold": "estimated yaw, target heading, 6-frame wz ring; reset on a "
                                                   "backfilled (episode-start) observation"}
    else:
        dep.pop("heading_hold", None); dep.pop("stateful_wrapper", None)
    if a.cmd_ramp > 0:
        wrapped = torch.jit.script(CommandRampPolicy(wrapped, acc=a.cmd_ramp))
        dep["command_ramp"] = {"in_policy": True, "acc_m_s2": a.cmd_ramp, "axes": ["vx", "vy"],
                               "rule": "newest (vx, vy) moves toward the user's by <= acc * 0.02 per tick; history "
                                       "frames from the wrapper's own past outputs; reset to 0 on a backfilled observation"}
        dep.setdefault("stateful_wrapper", {})["command_ramp"] = "6-frame (vx, vy) ring; reset on a backfilled observation"
    else:
        dep.pop("command_ramp", None)
        if isinstance(dep.get("stateful_wrapper"), dict):
            dep["stateful_wrapper"].pop("command_ramp", None)
    if a.wheel_lock:
        ci, wv, wa, sc = wheel_lock_indices(dep)
        clamped = wrapped
        wscale = float(dep["actions"]["Vel_FL"]["scale"][0])
        wrapped = torch.jit.script(WheelLockPolicy(clamped, ci, wv, wa, sc, a.lock_cmd_eps, a.lock_w_eps,
                                                   a.lock_brake_k, wscale))
        moving = torch.randn(4, ONE_STEP * HISTORY); moving[:, ci] = 0.5
        ref = clamped(moving) if a.heading_hold <= 0 else None
        if ref is not None:
            assert torch.equal(wrapped(moving), ref), "wheel lock changed a non-zero-command output"
        dep["wheel_lock"] = {"in_policy": True, "cmd_eps": a.lock_cmd_eps, "wheel_speed_eps_rad_s": a.lock_w_eps,
                             "brake_k": a.lock_brake_k,
                             "rule": "newest frame: all |cmd| < cmd_eps and all |wheel speed| < eps -> wheel actions 0"}
    else:
        dep.pop("wheel_lock", None)
    save_portable(wrapped, a.out / "final.pt")   # no machine paths in the archive (xterra_loco/deploy/torchscript.py)
    dep["twist_command"] = {k: list(v) for k, v in TRAINED.items()}
    dep["command_clamp"] = {"in_policy": True, **{k: list(v) for k, v in TRAINED.items()},
                            **({"lat_acc_max": float(a.lat_acc)} if a.lat_acc > 0 else {})}
    dep.pop("slowdown_governor", None)   # no governor in this pipeline (user decision 2026-11-29)
    # Keep wheel actuator velocity_limit synced to dhav1w_constants.WHEEL_NO_LOAD_SPEED (38.85 rad/s),
    # while leaving actions.Vel_*.clip untouched at [-45.0, 45.0].
    act_block = dep.setdefault("actuator", {})
    jnames = dep.get("joint_names") or []
    vnl_list = act_block.get("velocity_limit")
    if isinstance(vnl_list, list) and len(vnl_list) == len(jnames):
        for i, jn in enumerate(jnames):
            if "_wheel_joint" in str(jn):
                vnl_list[i] = float(WHEEL_NO_LOAD_SPEED)
    # The leg torque law the policy was trained on (the DC "actuator" block above stays the organisers' contract).
    from xterra_loco import actuator_curves as xtc
    pl, c0, c1, c2, z = xtc.coeffs()
    dep.setdefault("actuator", {})["leg_curve"] = {
        "source": "official XTerra o40 P50 fit (docs/handover/image.png)",
        "tau_hip_thigh": f"min({pl}, {c0} - {c1} w - {c2} w^2), 0 <= |w| <= {z}",
        "knee": "2 x tau(2 w)", "braking": xtc.braking_mode(),
        "coeffs": {"plateau": pl, "c0": c0, "c1": c1, "c2": c2, "zero_speed": z}}
    yaml.safe_dump(dep, open(dep_path, "w"), sort_keys=False)
    if (a.out / "params").is_dir():
        shutil.copy(dep_path, a.out / "params" / "deploy.yaml")
    print(f"[OK] clamped policy -> {a.out / 'final.pt'}  (trained range {TRAINED})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
