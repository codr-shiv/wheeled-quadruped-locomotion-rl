#!/usr/bin/env python3
"""Export a Skate10P checkpoint (50-frame CNN predictor) as the submission ``final.pt``.

    python scripts/export_predictor.py <run>/model_N.pt [--out submission/] [--vx-max 10] [--ax 3]
    python scripts/export_final.py --check submission/final.pt

``final.pt`` = the actor (``rl/predictor.py``: LSTM over the newest 6 frames,
CNN predictor over all ``history_size`` frames, MLP head) inside the same
declared-state wrapper as ``export_skate10.py``, generalised to any history
length F (term-major layout: command 0:3F, gyro 3F:6F, gravity 6F:9F,
joint_pos 9F:25F, ...):

1. forward command clamped to [-2, vx_max] (vx_max = cap reached, <= 10 m/s)
   and slew-limited at ``ax`` m/s^2, all F vx slots rewritten from a ring;
1b. yaw-rate command clamped exactly as training's command generator does:
   ``|wz| <= min(cap_yaw, max(0.3, 3.0 / |vx|))`` with the shaped vx and the
   turning cap the run reached (14 Nov: three checkpoints trained to 0.5 rad/s
   tipped over in a +2 rad/s spot turn, which xTerra's evaluator commands);
2. heading error (gyro and yaw-command integrals, anti-windup e_max) in the
   wheel slots of every joint_pos frame (+k e left, -k e right).

Also exposed: ``predict(obs)`` (vel 3, payload 8, contact prob 4, friction 1,
log-variance 4) and ``last_pred`` (the predictions of the latest forward call),
which ``scripts/skate10_probe.py`` compares with MuJoCo's truth.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xterra_loco.mjlab.rl.predictor import HEAD_DIM, TemporalPredictor, TorchPredictorActor  # noqa: E402
from xterra_loco.mjlab.rl.window_rnn import rnn_from_state_dict  # noqa: E402

WHEEL = (3, 7, 11, 15)
SIGN = (1.0, -1.0, 1.0, -1.0)


def _seq(sd: dict, prefix: str) -> nn.Sequential:
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
    layers: list[nn.Module] = []
    for n, i in enumerate(idx):
        w = sd[f"{prefix}{i}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.load_state_dict({"weight": w, "bias": sd[f"{prefix}{i}.bias"]})
        layers.append(lin)
        if n < len(idx) - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def build_actor(sd: dict, frames: int) -> TorchPredictorActor:
    psd = {k[len("predictor."):]: v for k, v in sd.items() if k.startswith("predictor.")}
    if not psd:
        raise SystemExit("[ERROR] no predictor.* weights: not a Skate10P checkpoint")
    channels = int(psd["conv.0.weight"].shape[0])
    lin = sorted({int(k.split(".")[1]) for k in psd if k.startswith("mlp.") and k.endswith(".weight")})
    hidden = tuple(int(psd[f"mlp.{i}.weight"].shape[0]) for i in lin[:-1])
    probe = TemporalPredictor(frames, 60, channels, hidden, 0)
    flat = probe.mlp[0].in_features
    feat = int(psd[f"mlp.{lin[0]}.weight"].shape[1]) - flat
    pred = TemporalPredictor(frames, 60, channels, hidden, {0: 0, 44: 1}[feat])
    pred.load_state_dict(psd)
    mlp = _seq(sd, "mlp.")
    assert mlp[0].in_features == 128 + 60 + HEAD_DIM or mlp[0].in_features > 60
    return TorchPredictorActor(rnn_from_state_dict(sd), mlp, pred, frames=frames).eval()


class DeployWrapper(nn.Module):
    """Command shaping + heading-error slots for an F-frame actor (see module docstring)."""

    def __init__(self, actor: nn.Module, frames: int, vx_max: float, vx_min: float = -2.0, ax_up: float = 3.0,
                 ax_down: float = 6.0, k_slot: float = 2.0, e_max: float = 0.5, dt: float = 0.02,
                 wz_cap: float = 0.5, wz_lat_accel: float = 3.0, wz_floor: float = 0.3,
                 vy_max: float = 100.0) -> None:
        super().__init__()
        self.vy_max = float(vy_max)  # lateral command clamp (100 = off)
        F = int(frames)
        self.actor = actor
        self.F = F
        self.vx_max, self.vx_min = float(vx_max), float(vx_min)
        self.wz_cap, self.wz_lat, self.wz_floor = float(wz_cap), float(wz_lat_accel), float(min(wz_floor, wz_cap))
        self.register_buffer("wz_ring", torch.zeros(1, F))
        self.register_buffer("wz_idx", torch.arange(2, 3 * F, 3, dtype=torch.long))
        self.up, self.down = float(ax_up) * dt, float(ax_down) * dt
        self.k, self.e_max, self.dt = float(k_slot), float(e_max), float(dt)
        self.register_buffer("vx", torch.zeros(1))
        self.register_buffer("vx_ring", torch.zeros(1, F))
        self.register_buffer("yaw", torch.zeros(1))
        self.register_buffer("ref", torch.zeros(1))
        self.register_buffer("e_ring", torch.zeros(1, F))
        self.register_buffer("last_pred", torch.zeros(1, HEAD_DIM))
        self.register_buffer("vx_idx", torch.arange(0, 3 * F, 3, dtype=torch.long))
        self.register_buffer("vy_idx", torch.arange(1, 3 * F, 3, dtype=torch.long))
        idx = [9 * F + 16 * f + w for f in range(F) for w in WHEEL]
        self.register_buffer("slot_idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("slot_frame", torch.tensor([f for f in range(F) for _ in WHEEL], dtype=torch.long))
        self.register_buffer("slot_sign", torch.tensor([s for _ in range(F) for s in SIGN]))

    def _shape(self, obs: torch.Tensor) -> torch.Tensor:
        B, F = obs.size(0), self.F
        av = obs[:, 3 * F:6 * F].reshape(B, F, 3)
        gv = obs[:, 6 * F:9 * F].reshape(B, F, 3)
        jv = obs[:, 25 * F:41 * F].reshape(B, F, 16)
        same = ((av == av[:, :1]).all(dim=2).all(dim=1)
                & (gv == gv[:, :1]).all(dim=2).all(dim=1)
                & (jv == jv[:, :1]).all(dim=2).all(dim=1))
        if self.vx.size(0) != B:
            z = torch.zeros(B, dtype=obs.dtype, device=obs.device)
            self.vx, self.yaw, self.ref = z.clone(), z.clone(), z.clone()
            self.vx_ring = torch.zeros(B, F, dtype=obs.dtype, device=obs.device)
            self.wz_ring = torch.zeros(B, F, dtype=obs.dtype, device=obs.device)
            self.e_ring = torch.zeros(B, F, dtype=obs.dtype, device=obs.device)
            same = torch.ones(B, dtype=torch.bool, device=obs.device)
        tgt = torch.clamp(obs[:, 3 * F - 3], self.vx_min, self.vx_max)
        prev = torch.where(same, torch.zeros_like(self.vx), self.vx)
        rising = tgt.abs() > prev.abs()
        step = torch.where(rising, torch.full_like(tgt, self.up), torch.full_like(tgt, self.down))
        vx = prev + torch.clamp(tgt - prev, -step, step)
        self.vx = vx
        sh = torch.cat([self.vx_ring[:, 1:], vx.unsqueeze(1)], dim=1)
        self.vx_ring = torch.where(same.unsqueeze(1), vx.unsqueeze(1).expand(B, F), sh)
        lim = torch.clamp(self.wz_lat / vx.abs().clamp(min=1e-3), min=self.wz_floor, max=self.wz_cap)
        wz = torch.maximum(torch.minimum(obs[:, 3 * F - 1], lim), -lim)
        shw = torch.cat([self.wz_ring[:, 1:], wz.unsqueeze(1)], dim=1)
        self.wz_ring = torch.where(same.unsqueeze(1), wz.unsqueeze(1).expand(B, F), shw)
        yaw = torch.where(same, torch.zeros_like(self.yaw), self.yaw + (obs[:, 6 * F - 1] / 0.25) * self.dt)
        ref = torch.where(same, torch.zeros_like(self.ref), self.ref + wz * self.dt)
        e = torch.remainder(ref - yaw + math.pi, 2.0 * math.pi) - math.pi
        e = torch.clamp(e, -self.e_max, self.e_max)
        e = torch.where(same, torch.zeros_like(e), e)
        self.yaw = yaw
        self.ref = yaw + e
        she = torch.cat([self.e_ring[:, 1:], e.unsqueeze(1)], dim=1)
        self.e_ring = torch.where(same.unsqueeze(1), e.unsqueeze(1).expand(B, F), she)
        out = obs.clone()
        out[:, self.vx_idx] = self.vx_ring
        out[:, self.vy_idx] = torch.clamp(obs[:, self.vy_idx], -self.vy_max, self.vy_max)
        out[:, self.wz_idx] = self.wz_ring
        out[:, self.slot_idx] = self.slot_sign * self.k * self.e_ring[:, self.slot_frame]
        return out

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        o = self._shape(obs)
        self.last_pred = self.actor.predict(o)
        return self.actor(o)

    @torch.jit.export
    def predict(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor.predict(obs)

    @torch.jit.export
    def reset(self) -> None:
        self.vx = torch.zeros_like(self.vx)
        self.yaw = torch.zeros_like(self.yaw)
        self.ref = torch.zeros_like(self.ref)
        self.vx_ring = torch.zeros_like(self.vx_ring)
        self.wz_ring = torch.zeros_like(self.wz_ring)
        self.e_ring = torch.zeros_like(self.e_ring)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "submission")
    ap.add_argument("--vx-max", type=float, default=None, help="forward clamp; default = reached cap_x (<= 10)")
    ap.add_argument("--ax", type=float, default=3.0, help="max forward command rise, m/s^2")
    ap.add_argument("--wz-max", type=float, default=None, help="turn-rate clamp; default = reached cap_yaw")
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    run = a.checkpoint.parent
    m = re.search(r"model_(\d+)\.pt$", a.checkpoint.name)
    pinned = run / "params" / f"deploy_model_{m.group(1)}.yaml" if m else None
    dep = pinned if pinned and pinned.exists() else run / "params" / "deploy.yaml"
    frames = int(yaml.safe_load(dep.read_text())["history_size"])
    actor = build_actor(ckpt["actor_state_dict"], frames)
    st = (ckpt.get("xt_curriculum") or {}).get("_xt_speed_twofold") or {}
    vx_max = min(a.vx_max if a.vx_max is not None else float(st.get("cap_x", 10.0)), 10.0)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import FINETUNE10 as ft
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TWOFOLD_CURRICULUM as tf

    wz_cap = a.wz_max if a.wz_max is not None else float(st.get("cap_yaw", 0.5))
    wrapped = DeployWrapper(actor, frames, vx_max=vx_max, ax_up=a.ax, k_slot=ft.k_slot, e_max=ft.heading_e_max,
                            wz_cap=wz_cap, wz_lat_accel=tf.yaw_lat_accel, wz_floor=tf.yaw_cap_floor).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.out / "final.pt"
    torch.jit.script(wrapped).save(str(final))
    shutil.copy(a.checkpoint, a.out / "final_weights.pt")
    text = re.sub(r"\nstateful_wrapper:.*", "", dep.read_text(), flags=re.S)
    text += (
        "stateful_wrapper:\n"
        "  kind: skate10p_command_shaper_and_heading_slots\n"
        f"  vx_clip: [-2.0, {vx_max:.3f}]\n"
        f"  vx_rise_mps2: {a.ax}\n"
        "  vx_fall_mps2: 6.0\n"
        f"  wz_clip: min({wz_cap:.3f}, max({tf.yaw_cap_floor}, {tf.yaw_lat_accel} / |vx|))\n"
        f"  heading_slot_gain: {ft.k_slot}\n"
        f"  heading_e_max_rad: {ft.heading_e_max}\n"
        "  note: final.pt clamps and slew-limits the forward command (all vx history slots) and writes\n"
        "    the heading error integrated from the observation's own gyro and yaw command into the wheel\n"
        "    slots of joint_pos (zero in the contract). The actor contains a 50-frame CNN predictor\n"
        "    (velocity, payload/COM, wheel contact, friction) computed from the same inputs. State\n"
        "    resets on the backfilled first observation (history_backfill_first_frame).\n"
    )
    (a.out / "deploy.yaml").write_text(text)
    agent = run / "params" / "agent.yaml"
    if agent.exists():
        shutil.copy(agent, a.out / "agent.yaml")
    y = torch.jit.load(str(final))(torch.zeros(1, 60 * frames))
    sha = hashlib.sha256(final.read_bytes()).hexdigest()[:16]
    print(f"[OK] {final}  obs {60 * frames} -> action {tuple(y.shape)}  vx clamp {vx_max:.2f}  "
          f"wz clamp {wz_cap:.2f}  sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
