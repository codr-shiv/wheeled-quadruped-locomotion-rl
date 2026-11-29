"""Export an LSTM (ShadowLSTMModel) checkpoint as a STATEFUL TorchScript ``final.pt`` (docs/LSTM_HEADING_HOLD.md).

    python scripts/export_lstm.py <run>/model_N.pt --out <dir> [--vx-max 5.5] [--lat-acc 2.943]

``final.pt``:
  * input  (B, 60): ONE observation frame, layout as deploy.yaml (history_size 1);
  * output (B, 16): deterministic action (distribution mean);
  * STATE: LSTM (h, c) kept as buffers and advanced on EVERY call, so memory persists for the whole run. Call it once
    per 20 ms control step, in order. ``reset_state(batch)`` zeroes the memory; call it ONLY when the robot starts.
    A call whose batch size differs from the state's raises instead of silently resetting;
  * the same command clamp as the MLP export: trained box, then the lateral-acceleration envelope |wz| <= a / |vx|.

``deploy.yaml`` (copied from the run's params) gets ``stateful: true`` and ``policy_reset: "reset_state(1) at start"``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ONE_STEP = 60


class StatefulLSTMPolicy(nn.Module):
    def __init__(self, lstm: nn.LSTM, mlp: nn.Sequential, lo: torch.Tensor, hi: torch.Tensor, lat_acc: float):
        super().__init__()
        self.lstm = lstm
        self.mlp = mlp
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        self.register_buffer("lat_acc", torch.tensor(float(lat_acc)))
        self.register_buffer("h", torch.zeros(lstm.num_layers, 1, lstm.hidden_size))
        self.register_buffer("c", torch.zeros(lstm.num_layers, 1, lstm.hidden_size))

    @torch.jit.export
    def reset_state(self, batch: int = 1):
        self.h = torch.zeros(self.lstm.num_layers, batch, self.lstm.hidden_size)
        self.c = torch.zeros(self.lstm.num_layers, batch, self.lstm.hidden_size)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.h.shape[1] != b:
            raise RuntimeError("batch size changed: call reset_state(batch) at the start of a run, never mid-run")
        cmd = torch.maximum(torch.minimum(obs[:, :3], self.hi), self.lo)
        if float(self.lat_acc) > 0.0:
            lim = self.lat_acc / cmd[:, 0].abs().clamp_min(1e-3)
            cmd = torch.stack([cmd[:, 0], cmd[:, 1], torch.maximum(torch.minimum(cmd[:, 2], lim), -lim)], dim=1)
        x = torch.cat([cmd, obs[:, 3:]], dim=1)
        out, (h, c) = self.lstm(x.unsqueeze(0), (self.h, self.c))
        self.h = h.detach()
        self.c = c.detach()
        return self.mlp(out.squeeze(0))


def build(ckpt: dict, lo, hi, lat_acc: float) -> StatefulLSTMPolicy:
    sd = ckpt["actor_state_dict"]
    w_ih = sd["rnn.rnn.weight_ih_l0"]
    hidden = sd["rnn.rnn.weight_hh_l0"].shape[1]
    layers = len([k for k in sd if k.startswith("rnn.rnn.weight_ih_l")])
    lstm = nn.LSTM(input_size=w_ih.shape[1], hidden_size=hidden, num_layers=layers)
    lstm.load_state_dict({k[len("rnn.rnn."):]: v for k, v in sd.items() if k.startswith("rnn.rnn.")})
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    dims = [int(sd[f"mlp.{idx[0]}.weight"].shape[1])] + [int(sd[f"mlp.{i}.weight"].shape[0]) for i in idx]
    layers_ = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers_ += [nn.Linear(a, b), nn.ELU()]
    mlp = nn.Sequential(*layers_[:-1])
    mlp.load_state_dict({k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")})
    pol = StatefulLSTMPolicy(lstm, mlp, torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32), lat_acc)
    return pol.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vx-max", type=float, default=None)
    ap.add_argument("--lat-acc", type=float, default=2.943)
    a = ap.parse_args()
    ck = torch.load(str(a.checkpoint), map_location="cpu", weights_only=False)
    cap = a.vx_max
    if cap is None:
        try:
            cap = float(ck["xt_curriculum"]["_xt_speed_deploy_curr"]["ranges"]["lin_vel_x"][1])
        except Exception:  # noqa: BLE001
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_ROLL_LIMIT
            cap = float(WHEEL_ROLL_LIMIT)
    lo, hi = [-1.5, -1.0, -1.5], [cap, 1.0, 1.5]
    pol = torch.jit.script(build(ck, lo, hi, a.lat_acc))
    a.out.mkdir(parents=True, exist_ok=True)
    pol.reset_state(1)
    pol.save(str(a.out / "final.pt"))
    src = a.checkpoint.parent / "params"
    if src.is_dir():
        shutil.copytree(src, a.out / "params", dirs_exist_ok=True)
    dp = a.out / "params" / "deploy.yaml"
    dep = yaml.safe_load(open(dp)) if dp.exists() else {}
    if dep:
        assert int(dep.get("history_size", 1)) == 1, "LSTM export expects a 1-frame observation (history_size 1)"
    dep.update({"stateful": True, "policy_reset": "reset_state(1) once at robot start; call once per 20 ms in order",
                "twist_command": {"lin_vel_x": [lo[0], hi[0]], "lin_vel_y": [lo[1], hi[1]], "ang_vel_z": [lo[2], hi[2]]},
                "command_clamp": {"in_policy": True, "lat_acc_max": a.lat_acc}})
    dep.pop("slowdown_governor", None)
    yaml.safe_dump(dep, open(a.out / "deploy.yaml", "w"), sort_keys=False)
    print(f"[OK] stateful LSTM policy -> {a.out / 'final.pt'} (forward clamp {cap})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
