#!/usr/bin/env python3
"""Wrap a TorchScript actor with the deploy-side heading hold, for submission.

    python scripts/export_heading_hold.py submission/final.pt --out final_hh.pt

The wrapper keeps the submission contract: input (B, 360), output (B, 16),
TorchScript, no repo imports needed by the evaluator. It adds the one thing
the bare actor cannot do — hold a heading — by replicating mjlab's
``heading_command`` loop INSIDE the module:

* Yaw is integrated from the newest gyro frame of the observation itself
  (index 35, scale 0.25) at the 0.02 s policy step.
* While the incoming yaw-rate command is inside a ±0.02 rad/s deadband, the
  command wz slots (indices 2:18:3 — all 6 history frames, kept consistent
  through a ring of the wrapper's own past outputs) are rewritten with
  ``clip(k · wrap(yaw_target − yaw), ±wz_lim)``.
* A non-zero incoming yaw command passes through bit-exactly (the actor sees
  the observation unchanged) and re-anchors the target heading, so commanded
  turns and the yaw battery behave exactly as the bare actor.
* Episode starts are detected from the backfilled first observation (all six
  frames of the gyro, gravity and joint-velocity terms identical —
  ``history_backfill_first_frame: true`` in deploy.yaml guarantees this), and
  reset the state. A false positive merely re-anchors the hold: harmless.
* A non-360-d input bypasses the hold entirely and calls the actor directly.

The hidden state (estimated yaw, target heading, command ring) is declared in
``deploy.yaml`` under ``stateful_wrapper``, per the export contract's "no
hidden state unless your deploy.yaml says so".

Gain default 2.0: the training generator used 0.5, but the policy
under-responds to the tiny commands that produces; 2.0 measured best on
final.pt (flat, 20 s straight runs: heading drift 15.0° -> 1.0°, lateral
drift 1.30 -> 0.16 m per 10 m) while staying inside the trained ±0.5 rad/s
command range.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn


class HeadingHoldActor(nn.Module):
    """TorchScript-able heading-hold wrapper. See the module docstring."""

    def __init__(self, actor, k: float = 2.0, wz_lim: float = 0.5,
                 deadband: float = 0.02):
        super().__init__()
        self.actor = actor
        self.k = k
        self.wz_lim = wz_lim
        self.deadband = deadband
        self.register_buffer("yaw", torch.zeros(1))
        self.register_buffer("target", torch.zeros(1))
        self.register_buffer("ring", torch.zeros(1, 6))  # oldest..newest

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.size(1) != 360:
            return self.actor(obs)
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
        self.yaw = torch.where(same, torch.zeros_like(self.yaw),
                               self.yaw + wz_body * 0.02)
        self.target = torch.where(same, torch.zeros_like(self.target),
                                  self.target)
        wz_user = obs[:, 17]
        passthrough = wz_user.abs() > self.deadband
        self.target = torch.where(passthrough, self.yaw, self.target)
        err = self.target - self.yaw
        err = torch.remainder(err + math.pi, 2.0 * math.pi) - math.pi
        hold = torch.clamp(self.k * err, -self.wz_lim, self.wz_lim)
        eff = torch.where(passthrough, wz_user, hold)
        shifted = torch.cat([self.ring[:, 1:], eff.unsqueeze(1)], dim=1)
        self.ring = torch.where(same.unsqueeze(1),
                                eff.unsqueeze(1).expand(B, 6), shifted)
        out = obs.clone()
        holdmask = (~passthrough).unsqueeze(1).expand(B, 6)
        out[:, 2:18:3] = torch.where(holdmask, self.ring, out[:, 2:18:3])
        return self.actor(out)


def build(src: str | Path, dst: str | Path, k: float = 2.0,
          wz_lim: float = 0.5) -> Path:
    actor = torch.jit.load(str(src), map_location="cpu")
    actor.eval()
    wrapped = HeadingHoldActor(actor, k=k, wz_lim=wz_lim)
    wrapped.eval()
    torch.jit.script(wrapped).save(str(dst))
    return Path(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("actor", type=Path, help="TorchScript actor (e.g. submission/final.pt)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gain", type=float, default=2.0)
    ap.add_argument("--wz-lim", type=float, default=0.5,
                    help="must equal deploy.yaml twist_command.ang_vel_z")
    a = ap.parse_args()
    out = build(a.actor, a.out, k=a.gain, wz_lim=a.wz_lim)
    print(f"[OK] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
