"""Export a Deploy-family checkpoint with a command clamp to the trained range, optionally with the IMU slow-down
governor (``--slowdown``; final.pt = governor + clamp + actor, final_nogov.pt = clamp + actor).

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

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT  # noqa: E402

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


class GovernedPolicy(torch.nn.Module):
    """IMU slow-down governor (user idea 2026-11-25, validated in DEPLOYABILITY_RESEARCH.md 11.9/11.11).

    When the newest observed |roll rate| or |pitch rate| (the policy's own base_ang_vel input,
    unscaled) exceeds ``thr`` rad/s, the forward command is capped at ``v_safe`` m/s; the cap is
    held for ``hold_s`` after the LAST trigger, then released at ``rate`` m/s^2. The cap of every
    step is remembered, so each history frame carries the command that was actually applied
    then (identical to applying the cap upstream of the observation, as the emulation did).
    Stateful: one state row per batch row, re-initialised when the batch size changes."""

    def __init__(self, inner: torch.nn.Module, v_safe: float, hold_s: float, rate: float, thr: float,
                 dt: float, ang_scale: float, n_cmd: int = 18, history: int = HISTORY):
        super().__init__()
        self.inner = inner
        self.v_safe, self.hold_s, self.rate, self.thr = float(v_safe), float(hold_s), float(rate), float(thr)
        self.dt, self.ang_scale, self.n_cmd, self.history = float(dt), float(ang_scale), int(n_cmd), int(history)
        self.register_buffer("caps", torch.full((1, history), 1e6))
        self.register_buffer("v_cap", torch.full((1,), 1e6))
        self.register_buffer("since", torch.full((1,), 1e6))

    @torch.jit.export
    def reset_state(self, batch: int = 1):
        self.caps = torch.full((batch, self.history), 1e6)
        self.v_cap = torch.full((batch,), 1e6)
        self.since = torch.full((batch,), 1e6)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.caps.shape[0] != b:
            self.reset_state(b)
        a0 = self.n_cmd + 3 * (self.history - 1)  # newest base_ang_vel frame (term-major, oldest first)
        w = obs[:, a0:a0 + 3].detach() / self.ang_scale
        haz = (w[:, 0].abs() > self.thr) | (w[:, 1].abs() > self.thr)
        since = torch.where(haz, torch.zeros_like(self.since), self.since + self.dt)
        v_cap = torch.where(since < self.hold_s, torch.full_like(self.v_cap, self.v_safe),
                            (self.v_cap + self.rate * self.dt).clamp_max(1e6))
        caps = torch.cat([self.caps[:, 1:], v_cap.unsqueeze(1)], dim=1)
        self.since, self.v_cap, self.caps = since, v_cap, caps
        c = obs[:, :self.n_cmd].reshape(b, self.history, 3)
        vx = torch.minimum(c[:, :, 0], caps.to(obs.dtype))
        cmd = torch.stack([vx, c[:, :, 1], c[:, :, 2]], dim=2).reshape(b, self.n_cmd)
        return self.inner(torch.cat([cmd, obs[:, self.n_cmd:]], dim=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vx-max", type=float, default=None,
                    help="forward clamp. Default: the checkpoint's own curriculum cap (xt_curriculum ranges) "
                         "if saved, else 3.44 (Deploy/Step/Obstacle stages). Never above the trained cap.")
    ap.add_argument("--lat-acc", type=float, default=0.0,
                    help="lateral-acceleration envelope |wz| <= lat_acc/|vx| in m/s^2 (0 = off; Speed2: 2.943)")
    ap.add_argument("--slowdown", default="",
                    help="IMU slow-down governor 'v_safe,hold_s,rate,thr' (best_s2: 3.0,0.6,1.5,1.5); empty = off. "
                         "The ungoverned policy is also saved as final_nogov.pt")
    a = ap.parse_args()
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
    dep.pop("slowdown_governor", None)
    if a.slowdown:
        wrapped.save(str(a.out / "final_nogov.pt"))
        vs, hs, rt, th = (float(v) for v in a.slowdown.split(","))
        ang_scale = float(next(t for t in dep["observations"] if t["name"] == "base_ang_vel")["scale"])
        assert [t["name"] for t in dep["observations"]][:2] == ["velocity_commands", "base_ang_vel"], "obs term order"
        gov = torch.jit.script(GovernedPolicy(wrapped, vs, hs, rt, th, float(dep["policy_dt"]), ang_scale))
        calm = x.clamp(-0.9, 0.9); calm[:, 18:36] = 0.0  # no rotation: governor idle, output unchanged
        assert torch.allclose(gov(calm), wrapped(calm), atol=1e-6), "governor changed a calm output"
        gov.reset_state(1)
        wrapped = gov
        dep["slowdown_governor"] = {"in_policy": True, "v_safe": vs, "hold_s": hs, "release_mps2": rt,
                                    "gyro_thr_rad_s": th, "signal": "max(|roll rate|, |pitch rate|) of base_ang_vel",
                                    "fallback": "final_nogov.pt"}
    wrapped.save(str(a.out / "final.pt"))
    dep["twist_command"] = {k: list(v) for k, v in TRAINED.items()}
    dep["command_clamp"] = {"in_policy": True, **{k: list(v) for k, v in TRAINED.items()},
                            **({"lat_acc_max": float(a.lat_acc)} if a.lat_acc > 0 else {})}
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
    print(f"[OK] {'governed + ' if a.slowdown else ''}clamped policy -> {a.out / 'final.pt'}  (trained range {TRAINED})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
