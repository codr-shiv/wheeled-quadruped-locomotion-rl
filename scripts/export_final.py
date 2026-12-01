#!/usr/bin/env python3
"""Turn a training checkpoint into a TorchScript ``final.pt`` (stateful LSTM, branch ``lstm_scratch``).

    python scripts/export_final.py logs/.../model_5000.pt --out submission/final.pt
    python scripts/export_final.py --check final.pt

The architecture is defined in ``runners/policy.py`` (``StatefulLSTMPolicy``: LSTM 60 -> 256 -> MLP 512-256-128 ->
16). This script rebuilds it from the checkpoint's ``actor_state_dict`` (rsl_rl ``StatefulRNNModel`` keys
``rnn.rnn.*`` / ``mlp.*``), scripts it, and checks it against the training actor step by step.
``scripts/export_deploy.py`` (what the pipeline uses) adds the command clamp and writes deploy.yaml.

THE CONTRACT the scripted module satisfies (also written to deploy.yaml ``policy_state``):
  * ``module(obs)``: float (B, 60) -> float (B, 16), deterministic (the distribution mean). The LSTM state lives in
    the module: zeros at load (power-on), carried across calls, never reset by the module itself. A call with a
    different batch size B re-creates the state as zeros for that B (no error).
  * ``module.reset_state(B)``: zeros for B robots (optional; power-on).
  * ``module.step(obs, h, c) -> (action, h, c)``: pure, explicit state (h, c: (1, B, 256)).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from runners.policy import ACTION_DIM, OBS_DIM, StatefulLSTMPolicy, is_lstm_checkpoint  # noqa: E402


def build(checkpoint: Path) -> StatefulLSTMPolicy:
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if not is_lstm_checkpoint(ck):
        raise SystemExit(f"[ERROR] {checkpoint} is not an LSTM checkpoint of this branch (no rnn.rnn.weight_ih_l0)")
    return StatefulLSTMPolicy.from_actor_state_dict(ck["actor_state_dict"])


def check(path: Path, steps: int = 50) -> int:
    """Load a final.pt the way an evaluator would and verify the stateful contract."""
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        return 1
    ts.eval()
    for name in ("reset_state", "step", "get_state"):
        if not hasattr(ts, name):
            print(f"[FAIL] {path} has no {name}(): not a stateful LSTM export of this branch")
            return 1
    g = torch.Generator().manual_seed(0)
    x = torch.randn(steps, 1, OBS_DIM, generator=g) * 0.3
    with torch.inference_mode():
        ts.reset_state(1)
        a = [ts(x[i]) for i in range(steps)]
        h1 = ts.get_state()[0].clone()
        ts.reset_state(1)
        h, c = ts.get_state()
        b = []
        for i in range(steps):
            y, h, c = ts.step(x[i], h, c)
            b.append(y)
        out4 = ts(torch.zeros(4, OBS_DIM))         # batch change -> fresh zeros for 4, no error
    if a[0].shape != (1, ACTION_DIM) or out4.shape != (4, ACTION_DIM):
        print(f"[FAIL] action shapes {tuple(a[0].shape)} / {tuple(out4.shape)}, expected (B, {ACTION_DIM})")
        return 1
    err = max(float((p - q).abs().max()) for p, q in zip(a, b))
    if err > 1e-6:
        print(f"[FAIL] forward() and step() disagree by {err:.2e}")
        return 1
    if float(h1.abs().sum()) == 0.0:
        print("[FAIL] hidden state did not advance")
        return 1
    print(f"[OK] {path}: TorchScript stateful LSTM, obs {OBS_DIM} -> action {ACTION_DIM}; forward == step over "
          f"{steps} steps (max diff {err:.1e}); reset_state / get_state / batch change OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="a model_<N>.pt from a run, or --check a final.pt")
    ap.add_argument("--check", action="store_true", help="verify an existing final.pt instead of converting")
    ap.add_argument("--out", type=Path, default=Path("submission/final.pt"))
    a = ap.parse_args()
    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")
    pol = build(a.checkpoint)
    ts = torch.jit.script(pol)
    x = torch.randn(30, 2, OBS_DIM) * 0.3
    pol.reset_state(2)
    ts.reset_state(2)
    with torch.inference_mode():
        err = max(float((ts(x[i]) - pol(x[i])).abs().max()) for i in range(30))
    if err > 1e-6:
        raise SystemExit(f"[ERROR] scripted output differs by {err:.3e}; aborting")
    ts.reset_state(1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out} (scripted == eager to {err:.1e} over 30 steps)")
    run_dir = a.checkpoint.parent
    for name in ("deploy.yaml", "agent.yaml"):
        for cand in (run_dir / "params" / name, run_dir / name):
            if cand.exists():
                shutil.copy2(cand, a.out.parent / name)
                break
    return check(a.out)


if __name__ == "__main__":
    sys.exit(main())
