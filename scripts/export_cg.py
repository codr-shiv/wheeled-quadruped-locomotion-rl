"""Export a one-shot CG checkpoint to ``final.pt`` (TorchScript) + ``deploy.yaml``.

    python scripts/export_cg.py <run>/model_N.pt --out <dir> [--vx-max 7.0] [--wz-max 2.0] ...

``final.pt`` = deploy command shaper + heading slots (``DeployWrapper``) around the CG actor
(``rl/cg_model.py``: physics wrapper, P1 / P2 predictors, Layer C, LSTM head). Input: the
history_size x 60 term-major observation the evaluator builds from ``deploy.yaml``; output: 16 actions.

The wrapper, every control step:
* clamps the forward command to [vx_min, vx_max] and slew-limits it (rise ``ax``, fall ``ax_down``
  m/s^2) in every history slot, so an instant full-stick command arrives as a ramp;
* clamps |vy| to ``vy_max`` and the turn rate to min(wz_max, max(floor, a_lat / |vx|));
* integrates the gyro and the commanded yaw rate into a heading error and writes it into the four
  wheel slots of joint_pos (zero in the contract), exactly as training's ``joint_pos_heading_slots``.
State resets on a backfilled first observation (``history_backfill_first_frame``).

Ported from gallop_experiment (``export_cg.py`` + ``export_predictor.DeployWrapper``), 2026-11-24.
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
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

WHEEL = (3, 7, 11, 15)
SIGN = (1.0, -1.0, 1.0, -1.0)  # +k e on the left wheels, -k e on the right (training convention)
K_SLOT = 2.0  # env_cfg: joint_pos_heading_slots k_slot
E_MAX = 0.5  # env_cfg: heading error clamp, rad
WZ_FLOOR = 0.3


def build_cg_actor(sd: dict, frames: int) -> nn.Module:
    from dataclasses import asdict

    from xterra_loco.mjlab.rl.cg_model import CgPredictorWindowRNNModel
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_ppo_runner_cfg

    a = asdict(dhav1w_ppo_runner_cfg().actor)
    for k in ("class_name", "cnn_cfg"):
        a.pop(k, None)
    a["frames"] = frames
    obs = TensorDict({"actor": torch.zeros(1, 60 * frames)}, batch_size=[1])
    m = CgPredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, **a)
    m.load_state_dict(sd)
    return m.eval().as_jit().eval()


class DeployWrapper(nn.Module):
    """Command shaping + heading-error slots for an F-frame actor (see module docstring)."""

    def __init__(self, actor: nn.Module, frames: int, vx_max: float, vx_min: float = -2.0, ax_up: float = 3.0,
                 ax_down: float = 3.0, k_slot: float = K_SLOT, e_max: float = E_MAX, dt: float = 0.02,
                 wz_cap: float = 0.5, wz_lat_accel: float = 3.0, wz_floor: float = WZ_FLOOR,
                 vy_max: float = 100.0) -> None:
        super().__init__()
        F = int(frames)
        self.actor = actor
        self.F = F
        self.vy_max = float(vy_max)
        self.vx_max, self.vx_min = float(vx_max), float(vx_min)
        self.wz_cap, self.wz_lat, self.wz_floor = float(wz_cap), float(wz_lat_accel), float(min(wz_floor, wz_cap))
        self.up, self.down = float(ax_up) * dt, float(ax_down) * dt
        self.k, self.e_max, self.dt = float(k_slot), float(e_max), float(dt)
        self.register_buffer("vx", torch.zeros(1))
        self.register_buffer("yaw", torch.zeros(1))
        self.register_buffer("ref", torch.zeros(1))
        self.register_buffer("vx_ring", torch.zeros(1, F))
        self.register_buffer("wz_ring", torch.zeros(1, F))
        self.register_buffer("e_ring", torch.zeros(1, F))
        self.register_buffer("vx_idx", torch.arange(0, 3 * F, 3, dtype=torch.long))
        self.register_buffer("vy_idx", torch.arange(1, 3 * F, 3, dtype=torch.long))
        self.register_buffer("wz_idx", torch.arange(2, 3 * F, 3, dtype=torch.long))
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
        return self.actor(self._shape(obs))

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
    ap.add_argument("--vx-min", type=float, default=-2.0, help="backward clamp, m/s (trained range -2)")
    ap.add_argument("--vy-max", type=float, default=None, help="lateral clamp |vy|, m/s; default = reached cap_y")
    ap.add_argument("--wz-max", type=float, default=None, help="turn-rate clamp; default = reached cap_yaw")
    ap.add_argument("--wz-lat-accel", type=float, default=3.0, help="turn clamp a_lat / |vx|, m/s^2")
    ap.add_argument("--ax", type=float, default=3.0, help="max forward command rise, m/s^2")
    ap.add_argument("--ax-down", type=float, default=3.0, help="max forward command fall, m/s^2")
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    run = a.checkpoint.parent
    m = re.search(r"model_(\d+)\.pt$", a.checkpoint.name)
    pinned = run / "params" / f"deploy_model_{m.group(1)}.yaml" if m else None
    dep = pinned if pinned and pinned.exists() else run / "params" / "deploy.yaml"
    frames = int(yaml.safe_load(dep.read_text())["history_size"])
    actor = build_cg_actor(ckpt["actor_state_dict"], frames)
    st = (ckpt.get("xt_curriculum") or {}).get("_xt_speed_twofold") or {}
    vx_max = min(a.vx_max if a.vx_max is not None else float(st.get("cap_x", 10.0)), 10.0)
    wz_cap = a.wz_max if a.wz_max is not None else float(st.get("cap_yaw", 0.5))
    vy_max = a.vy_max if a.vy_max is not None else float(st.get("cap_y", 0.5))
    wrapped = DeployWrapper(actor, frames, vx_max=vx_max, vx_min=a.vx_min, vy_max=vy_max, ax_up=a.ax,
                            ax_down=a.ax_down, wz_cap=wz_cap, wz_lat_accel=a.wz_lat_accel).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.out / "final.pt"
    torch.jit.script(wrapped).save(str(final))
    shutil.copy(a.checkpoint, a.out / "final_weights.pt")
    band = actor.derived.band
    text = re.sub(r"\nstateful_wrapper:.*", "", dep.read_text(), flags=re.S)
    wrapper = {"stateful_wrapper": {
        "kind": "cg_command_shaper_and_heading_slots",
        "vx_clip": [round(a.vx_min, 3), round(vx_max, 3)],
        "vy_clip": [round(-vy_max, 3), round(vy_max, 3)],
        "vx_rise_mps2": a.ax,
        "vx_fall_mps2": a.ax_down,
        "wz_clip": f"min({wz_cap:.3f}, max({WZ_FLOOR}, {a.wz_lat_accel} / |vx|))",
        "heading_slot_gain": K_SLOT,
        "heading_e_max_rad": E_MAX,
        "cg_band_v": [round(float(x), 3) for x in band.v],
        "cg_band_h_lo": [round(float(x), 4) for x in band.h_lo],
        "cg_band_h_safe": [round(float(x), 4) for x in band.h_safe],
        "cg_band_h_limit": [round(float(x), 4) for x in band.h_limit],
        "note": ("final.pt clamps and slew-limits the forward command, clamps the lateral command and the turn "
                 "rate, writes the heading error into the wheel slots of joint_pos, and contains the CG actor "
                 "(physics wrapper, CG predictors, derived CG / tip / band / support features). Hip abduction "
                 "targets are clipped to +-0.419 rad by the per-joint clip above (policy side)."),
    }}
    (a.out / "deploy.yaml").write_text(text.rstrip("\n") + "\n" + yaml.safe_dump(wrapper, sort_keys=False, width=100))
    agent = run / "params" / "agent.yaml"
    if agent.exists():
        shutil.copy(agent, a.out / "agent.yaml")
    y = torch.jit.load(str(final))(torch.zeros(2, 60 * frames))
    sha = hashlib.sha256(final.read_bytes()).hexdigest()[:16]
    print(f"[OK] {final}  obs {60 * frames} -> action {tuple(y.shape)}  vx clamp [{a.vx_min:.2f}, {vx_max:.2f}]  "
          f"vy clamp {vy_max:.2f}  wz clamp {wz_cap:.2f}  sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
