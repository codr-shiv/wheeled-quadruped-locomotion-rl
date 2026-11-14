#!/usr/bin/env python3
"""Export a Skate10 checkpoint as the submission ``final.pt`` (360 in -> 16 out, TorchScript).

    python scripts/export_skate10.py <run>/model_N.pt [--out submission/] [--vx-max 10] [--ax 3]
    python scripts/export_final.py --check submission/final.pt

The exported module is the trained actor (LSTM over the 6 frames + MLP head +
velocity/payload estimator, ``rl/estimator.py``) inside a small declared-state
wrapper that does exactly what training's environment did around the actor:

1. **Forward-command shaping.** The forward command is clamped to
   ``[vx_min, vx_max]`` (``vx_max`` = the forward cap the run actually reached,
   at most 10 m/s: commands beyond what was trained are out of distribution)
   and its magnitude may rise at most ``ax`` m/s^2 (falls pass at ``ax_down``).
   All six vx history slots (obs[:, 0:18:3]) are rewritten from a ring of the
   shaped values. Measured on run 14's 10,100: an instant 10 m/s command tipped
   it over in 1.2 s; clamped and ramped it cruised at 5.85 m/s.
2. **Heading error in the wheel slots** (the learned heading hold,
   ``mdp/finetune10.py``): ``yaw_est`` integrates the observation's own gyro
   yaw rate (obs[:, 35] / 0.25), ``ref`` integrates the newest commanded yaw
   rate (obs[:, 17]), ``e = clip(wrap(ref - yaw_est), +-e_max)`` with the
   reference pulled back to ``yaw_est + e`` (anti-windup). The four wheel
   slots of every joint_pos frame (always zero in the contract) get
   ``+k e`` (left wheels) / ``-k e`` (right) from a ring of past ``e``.

State resets on the backfilled first observation of an episode (all six frames
of gyro, gravity and joint velocity identical; deploy.yaml
``history_backfill_first_frame: true``). It is declared in deploy.yaml under
``stateful_wrapper``. The numbers (k, e_max, dt) come from the run's own
``Finetune10Cfg`` defaults and must match training.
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xterra_loco.mjlab.rl.estimator import TorchEstWindowRNNActor  # noqa: E402
from xterra_loco.mjlab.rl.window_rnn import rnn_from_state_dict  # noqa: E402

# obs layout (term-major, oldest first): command 0:18, ang_vel 18:36,
# gravity 36:54, joint_pos 54:150, joint_vel 150:246, actions 246:342, pose 342:360
JP0 = 54
WHEEL = (3, 7, 11, 15)
SIGN = (1.0, -1.0, 1.0, -1.0)


def _seq(sd: dict, prefix: str, act=nn.ELU) -> nn.Sequential:
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd
                  if k.startswith(prefix) and k.endswith(".weight")})
    layers: list[nn.Module] = []
    for n, i in enumerate(idx):
        w = sd[f"{prefix}{i}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.load_state_dict({"weight": w, "bias": sd[f"{prefix}{i}.bias"]})
        layers.append(lin)
        if n < len(idx) - 1:
            layers.append(act())
    return nn.Sequential(*layers)


def build_actor(sd: dict) -> nn.Module:
    if not any(k.startswith("estimator.") for k in sd):
        raise SystemExit("[ERROR] no estimator.* weights: not a Skate10 checkpoint (use export_final.py)")
    return TorchEstWindowRNNActor(rnn_from_state_dict(sd), _seq(sd, "mlp."), _seq(sd, "estimator.")).eval()


class Skate10Deploy(nn.Module):
    """Command shaping + heading-error slots around the actor. See the module docstring."""

    def __init__(self, actor: nn.Module, vx_max: float, vx_min: float = -2.0, ax_up: float = 3.0,
                 ax_down: float = 6.0, k_slot: float = 2.0, e_max: float = 0.5, dt: float = 0.02,
                 wz_cap: float = 0.5, wz_lat_accel: float = 3.0, wz_floor: float = 0.3) -> None:
        super().__init__()
        self.actor = actor
        # Yaw-rate clamp as training's command generator: |wz| <= min(cap, max(floor, a_lat/|vx|)).
        self.wz_cap, self.wz_lat, self.wz_floor = float(wz_cap), float(wz_lat_accel), float(min(wz_floor, wz_cap))
        self.register_buffer("wz_ring", torch.zeros(1, 6))
        self.vx_max = float(vx_max)
        self.vx_min = float(vx_min)
        self.up = float(ax_up) * dt
        self.down = float(ax_down) * dt
        self.k = float(k_slot)
        self.e_max = float(e_max)
        self.dt = float(dt)
        self.register_buffer("vx", torch.zeros(1))
        self.register_buffer("vx_ring", torch.zeros(1, 6))
        self.register_buffer("yaw", torch.zeros(1))
        self.register_buffer("ref", torch.zeros(1))
        self.register_buffer("e_ring", torch.zeros(1, 6))
        idx = [JP0 + 16 * f + w for f in range(6) for w in WHEEL]
        self.register_buffer("slot_idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("slot_frame", torch.tensor([f for f in range(6) for _ in WHEEL], dtype=torch.long))
        self.register_buffer("slot_sign", torch.tensor([s for _ in range(6) for s in SIGN]))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.size(0)
        av = obs[:, 18:36].reshape(B, 6, 3)
        gv = obs[:, 36:54].reshape(B, 6, 3)
        jv = obs[:, 150:246].reshape(B, 6, 16)
        same = ((av == av[:, :1]).all(dim=2).all(dim=1)
                & (gv == gv[:, :1]).all(dim=2).all(dim=1)
                & (jv == jv[:, :1]).all(dim=2).all(dim=1))
        if self.vx.size(0) != B:
            z = torch.zeros(B, dtype=obs.dtype, device=obs.device)
            self.vx, self.yaw, self.ref = z.clone(), z.clone(), z.clone()
            self.vx_ring = torch.zeros(B, 6, dtype=obs.dtype, device=obs.device)
            self.wz_ring = torch.zeros(B, 6, dtype=obs.dtype, device=obs.device)
            self.e_ring = torch.zeros(B, 6, dtype=obs.dtype, device=obs.device)
            same = torch.ones(B, dtype=torch.bool, device=obs.device)
        # 1. forward command: clamp + slew limit
        tgt = torch.clamp(obs[:, 15], self.vx_min, self.vx_max)
        prev = torch.where(same, torch.zeros_like(self.vx), self.vx)
        rising = tgt.abs() > prev.abs()
        step = torch.where(rising, torch.full_like(tgt, self.up), torch.full_like(tgt, self.down))
        vx = prev + torch.clamp(tgt - prev, -step, step)
        self.vx = vx
        sh = torch.cat([self.vx_ring[:, 1:], vx.unsqueeze(1)], dim=1)
        self.vx_ring = torch.where(same.unsqueeze(1), vx.unsqueeze(1).expand(B, 6), sh)
        # 2. heading error (same update as mdp/finetune10.heading_error_update)
        lim = torch.clamp(self.wz_lat / vx.abs().clamp(min=1e-3), min=self.wz_floor, max=self.wz_cap)
        wz = torch.maximum(torch.minimum(obs[:, 17], lim), -lim)
        shw = torch.cat([self.wz_ring[:, 1:], wz.unsqueeze(1)], dim=1)
        self.wz_ring = torch.where(same.unsqueeze(1), wz.unsqueeze(1).expand(B, 6), shw)
        yaw = torch.where(same, torch.zeros_like(self.yaw), self.yaw + (obs[:, 35] / 0.25) * self.dt)
        ref = torch.where(same, torch.zeros_like(self.ref), self.ref + wz * self.dt)
        e = torch.remainder(ref - yaw + math.pi, 2.0 * math.pi) - math.pi
        e = torch.clamp(e, -self.e_max, self.e_max)
        e = torch.where(same, torch.zeros_like(e), e)
        self.yaw = yaw
        self.ref = yaw + e
        she = torch.cat([self.e_ring[:, 1:], e.unsqueeze(1)], dim=1)
        self.e_ring = torch.where(same.unsqueeze(1), e.unsqueeze(1).expand(B, 6), she)
        out = obs.clone()
        out[:, 0:18:3] = self.vx_ring
        out[:, 2:18:3] = self.wz_ring
        out[:, self.slot_idx] = self.slot_sign * self.k * self.e_ring[:, self.slot_frame]
        return self.actor(out)

    @torch.jit.export
    def reset(self) -> None:
        self.vx = torch.zeros_like(self.vx)
        self.yaw = torch.zeros_like(self.yaw)
        self.ref = torch.zeros_like(self.ref)
        self.vx_ring = torch.zeros_like(self.vx_ring)
        self.wz_ring = torch.zeros_like(self.wz_ring)
        self.e_ring = torch.zeros_like(self.e_ring)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "submission")
    ap.add_argument("--vx-max", type=float, default=None,
                    help="forward clamp; default = the run's reached cap_x (<= 10)")
    ap.add_argument("--ax", type=float, default=3.0, help="max forward command rise, m/s^2")
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["actor_state_dict"]
    actor = build_actor(sd)
    st = (ckpt.get("xt_curriculum") or {}).get("_xt_speed_twofold") or {}
    cap = float(st.get("cap_x", 10.0))
    vx_max = min(a.vx_max if a.vx_max is not None else cap, 10.0)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import FINETUNE10 as ft

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TWOFOLD_CURRICULUM as tf

    wz_cap = float(st.get("cap_yaw", 0.5))
    wrapped = Skate10Deploy(actor, vx_max=vx_max, ax_up=a.ax, k_slot=ft.k_slot, e_max=ft.heading_e_max,
                            wz_cap=wz_cap, wz_lat_accel=tf.yaw_lat_accel, wz_floor=tf.yaw_cap_floor).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.out / "final.pt"
    torch.jit.script(wrapped).save(str(final))
    shutil.copy(a.checkpoint, a.out / "final_weights.pt")

    run = a.checkpoint.parent
    m = re.search(r"model_(\d+)\.pt$", a.checkpoint.name)
    pinned = run / "params" / f"deploy_model_{m.group(1)}.yaml" if m else None
    dep = pinned if pinned and pinned.exists() else run / "params" / "deploy.yaml"
    text = dep.read_text()
    text = re.sub(r"\nstateful_wrapper:.*", "", text, flags=re.S)
    text += (
        "stateful_wrapper:\n"
        "  kind: skate10_command_shaper_and_heading_slots\n"
        f"  vx_clip: [-2.0, {vx_max:.3f}]\n"
        f"  vx_rise_mps2: {a.ax}\n"
        "  vx_fall_mps2: 6.0\n"
        f"  wz_clip: min({wz_cap:.3f}, max({tf.yaw_cap_floor}, {tf.yaw_lat_accel} / |vx|))\n"
        f"  heading_slot_gain: {ft.k_slot}\n"
        f"  heading_e_max_rad: {ft.heading_e_max}\n"
        "  note: final.pt clamps and slew-limits the forward command (obs 0:18:3), and writes the\n"
        "    heading error integrated from the observation's own gyro (obs 35 / 0.25) and yaw command\n"
        "    (obs 17) into the wheel slots of joint_pos (zero in the contract). State resets on the\n"
        "    backfilled first observation (history_backfill_first_frame). final_weights.pt is the\n"
        "    bare checkpoint without it.\n"
    )
    (a.out / "deploy.yaml").write_text(text)
    agent = run / "params" / "agent.yaml"
    if agent.exists():
        shutil.copy(agent, a.out / "agent.yaml")
    x = torch.zeros(1, 360)
    y = torch.jit.load(str(final))(x)
    print(f"[OK] {final}  obs 360 -> action {tuple(y.shape)}  vx clamp {vx_max:.2f}  sha256 {_sha(final)[:16]}")
    print(f"[OK] deploy.yaml from {dep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
