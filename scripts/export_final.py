#!/usr/bin/env python3
"""Turn a training checkpoint into the TorchScript ``submission/final.pt``.

    python scripts/export_final.py logs/.../model_5000.pt

Writes ``submission/final.pt`` (TorchScript) and ``submission/final_weights.pt``
(the raw checkpoint), and copies the run's ``deploy.yaml`` and ``agent.yaml``
next to them.

IF YOU CHANGED THE ARCHITECTURE this script cannot rebuild it for you -- it
only knows the stock rsl-rl MLP actor. Script your own actor instead; it is
three lines, and the contract is all that matters:

    actor.eval()
    ts = torch.jit.script(actor)        # or torch.jit.trace(actor, example_obs)
    ts.save("submission/final.pt")

THE CONTRACT the scripted module must satisfy:
  * input   a float tensor of shape (B, obs_dim) -- the actor observation,
            exactly as your deploy.yaml describes it
  * output  a float tensor of shape (B, 16) -- the action, deterministic
            (the distribution mean, NOT a sample)
  * no side effects, no hidden state between calls unless your deploy.yaml
    says so

Verify before you push:

    python scripts/export_final.py --check submission/final.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

_ACT = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh,
        "selu": nn.SELU, "crelu": nn.ReLU, "lrelu": nn.LeakyReLU}


def _activation(run_dir: Path) -> str:
    """The actor activation, read from the run's agent.yaml (weights omit it)."""
    for cand in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml"):
        if not cand.exists():
            continue
        in_actor = False
        for line in cand.read_text().splitlines():
            if line and not line[0].isspace():
                in_actor = line.rstrip() == "actor:"
                continue
            s = line.strip()
            if in_actor and s.startswith("activation:"):
                return s.split(":", 1)[1].strip().strip("'\"") or "elu"
    print("[WARN] no agent.yaml found; assuming activation 'elu'")
    return "elu"


def build_stock_actor(ckpt: dict, activation: str) -> tuple[nn.Module, list[int]]:
    """Rebuild the stock rsl-rl MLP actor from its state_dict."""
    sd = ckpt["actor_state_dict"]
    idx = sorted({int(k.split(".")[1]) for k in sd
                  if k.startswith("mlp.") and k.endswith(".weight")})
    if not idx:
        raise SystemExit(
            "[ERROR] 'actor_state_dict' has no 'mlp.N.weight' keys, so this is "
            "not the stock MLP actor. Script your own actor -- see the module "
            "docstring in this file."
        )
    dims = ([int(sd[f"mlp.{idx[0]}.weight"].shape[1])]
            + [int(sd[f"mlp.{i}.weight"].shape[0]) for i in idx])
    act = _ACT.get(activation.lower(), nn.ELU)
    layers: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), act()]
    net = nn.Sequential(*layers[:-1])            # no activation on the output
    net.load_state_dict({k[len("mlp."):]: v for k, v in sd.items()
                         if k.startswith("mlp.")})
    net.eval()
    est_idx = sorted({int(k.split(".")[1]) for k in sd
                      if k.startswith("estimator.") and k.endswith(".weight")})
    if est_idx:  # sprint-v2 EstimatorMLPModel: mlp(cat(obs, estimator(obs)))
        ed = ([int(sd[f"estimator.{est_idx[0]}.weight"].shape[1])]
              + [int(sd[f"estimator.{i}.weight"].shape[0]) for i in est_idx])
        el: list[nn.Module] = []
        for a, b in zip(ed[:-1], ed[1:]):
            el += [nn.Linear(a, b), act()]
        est = nn.Sequential(*el[:-1])
        est.load_state_dict({k[len("estimator."):]: v for k, v in sd.items()
                             if k.startswith("estimator.")})
        est.eval()
        net = _WithEstimator(est, net)
        dims = [ed[0]] + dims[1:]  # exported input = policy obs only
        print(f"[INFO] velocity estimator folded into the export: obs {ed[0]} -> v_hat {ed[-1]}")
    return net, dims


class _WithEstimator(nn.Module):
    """policy(obs) = mlp(cat(obs, estimator(obs))) -- same single input as before."""

    def __init__(self, estimator: nn.Module, mlp: nn.Module) -> None:
        super().__init__()
        self.estimator = estimator
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([x, self.estimator(x)], dim=-1))


class _HeadingHold(nn.Module):
    """Stateful heading hold around the policy (opt-in: ``--heading-hold``).

    The policy sees only the current yaw RATE, so a deviation that has already
    happened (an obstacle, a push, a payload-induced bias integrated over a
    100 m dash) is invisible to it. This wrapper integrates the gyro yaw rate
    the observation already carries into a heading estimate and, while the
    driver commands NO turn, adds a PI correction to the yaw-rate command the
    policy sees -- the policy is trained to follow yaw commands, so it steers
    back. Measured on SprintV2/model_9999 (MuJoCo, external PI 0.5/0.5): worst
    sideways-payload drift at 7 m/s 3.74 -> 0.38 m per 10 m.

    Contract unchanged: (B, 360) in, (B, 16) out. STATE between calls (declared
    in deploy.yaml ``policy_state``). The reference resets to the current
    heading whenever:
      * a run starts -- the evaluator back-fills all 6 history frames with the
        first one, so frame 0 == frame 5 for the command and joint blocks;
      * the driver commands a turn (|wz| > yaw_thr): the new heading is kept;
      * the command is ~zero (standing / stick released).
    The command history the policy sees is rebuilt from the CORRECTED commands
    so its 6 frames stay consistent.

    Layout (term-major, oldest frame first): command [0:18] (newest wz = 17),
    base_ang_vel [18:36] scaled by ``gyro_scale`` (newest wz = 35),
    joint_pos [54:150] (16 per frame).
    """

    def __init__(self, policy: nn.Module, policy_dt: float, kp: float = 0.5,
                 ki: float = 0.5, max_rate: float = 1.0, yaw_thr: float = 0.05,
                 move_thr: float = 0.1, gyro_scale: float = 0.25) -> None:
        super().__init__()
        self.policy = policy
        self.dt = float(policy_dt)
        self.kp, self.ki, self.max_rate = float(kp), float(ki), float(max_rate)
        self.imax = float(max_rate / ki) if ki > 0 else 0.0
        self.yaw_thr, self.move_thr, self.gyro_scale = float(yaw_thr), float(move_thr), float(gyro_scale)
        self.heading = torch.zeros(0)
        self.integ = torch.zeros(0)
        self.hist = torch.zeros(0, 6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        if self.heading.shape[0] != b or self.heading.device != x.device:
            self.heading = torch.zeros(b, device=x.device)
            self.integ = torch.zeros(b, device=x.device)
            self.hist = torch.zeros(b, 6, 3, device=x.device)
        cmd = x[:, 15:18]
        wz = x[:, 35] / self.gyro_scale
        fresh = (x[:, 0:3] == x[:, 15:18]).all(dim=1) & (x[:, 54:70] == x[:, 134:150]).all(dim=1)
        turning = cmd[:, 2].abs() > self.yaw_thr
        still = torch.linalg.norm(cmd[:, :2], dim=1) < self.move_thr
        reset = fresh | turning | still
        zero = torch.zeros_like(self.heading)
        heading = torch.where(reset, zero, self.heading + wz * self.dt)
        integ = torch.where(reset, zero, (self.integ - heading * self.dt).clamp(-self.imax, self.imax))
        u = (-self.kp * heading + self.ki * integ).clamp(-self.max_rate, self.max_rate)
        u = torch.where(reset, zero, u)
        new_cmd = torch.cat([cmd[:, :2], (cmd[:, 2] + u).unsqueeze(1)], dim=1)
        shifted = torch.cat([self.hist[:, 1:], new_cmd.unsqueeze(1)], dim=1)
        hist = torch.where(fresh.view(b, 1, 1), new_cmd.unsqueeze(1).expand(b, 6, 3), shifted)
        self.heading, self.integ, self.hist = heading, integ, hist
        y = torch.cat([hist.reshape(b, 18), x[:, 18:]], dim=1)
        return self.policy(y)


def _policy_dt(run_dir: Path) -> float:
    for cand in (run_dir / "params" / "deploy.yaml", run_dir / "deploy.yaml"):
        if cand.exists():
            for line in cand.read_text().splitlines():
                if line.startswith("policy_dt:"):
                    return float(line.split(":", 1)[1])
    return 0.02


def check(path: Path) -> int:
    """Load a final.pt the way we will and report what it is."""
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        print("       Run this script on your checkpoint to convert it.")
        return 1
    ts.eval()
    for dim in (360, 270, 60):
        try:
            with torch.inference_mode():
                out = ts(torch.zeros(1, dim))
        except Exception:
            continue
        print(f"[OK] TorchScript loads. obs {dim} -> action {tuple(out.shape)}")
        if out.shape[-1] != 16:
            print(f"[FAIL] action width {out.shape[-1]}, expected 16")
            return 1
        return 0
    print("[FAIL] loaded, but no common observation width was accepted. "
          "Check the input width against your deploy.yaml.")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path,
                    help="a model_<N>.pt from your run, or --check a final.pt")
    ap.add_argument("--check", action="store_true",
                    help="verify an existing final.pt instead of converting")
    ap.add_argument("--out", type=Path, default=Path("submission/final.pt"))
    ap.add_argument("--heading-hold", type=float, nargs=2, default=None, metavar=("KP", "KI"),
                    help="wrap the policy in the stateful gyro heading hold (e.g. 0.5 0.5); "
                         "declared in the exported deploy.yaml as policy_state")
    a = ap.parse_args()

    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and "actor_state_dict" in ckpt):
        raise SystemExit(
            f"[ERROR] {a.checkpoint} has no 'actor_state_dict'. If it is "
            "already TorchScript, just copy it to submission/final.pt and run "
            "--check. If it is a custom architecture, script your own actor "
            "(see the docstring in this file)."
        )

    run_dir = a.checkpoint.parent
    activation = _activation(run_dir)
    net, dims = build_stock_actor(ckpt, activation)
    print(f"[INFO] actor {' -> '.join(map(str, dims))}  {activation}")

    policy_dt = _policy_dt(run_dir)
    if a.heading_hold is not None:
        import copy as _copy
        kp, ki = a.heading_hold
        net = _HeadingHold(net, policy_dt, kp=kp, ki=ki)
        print(f"[INFO] stateful heading hold: kp {kp} ki {ki} dt {policy_dt}")
        eager = _copy.deepcopy(net)
    else:
        eager = net
    ts = torch.jit.script(net)
    err = 0.0
    with torch.inference_mode():
        for _ in range(3):  # several calls: the stateful wrapper must track too
            obs = torch.randn(4, dims[0])
            err = max(err, (ts(obs) - eager(obs)).abs().max().item())
    if err > 1e-6:
        raise SystemExit(f"[ERROR] scripted output differs by {err:.3e}; aborting")
    print(f"[INFO] scripted output matches eager to {err:.1e}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out}")

    weights = a.out.parent / "final_weights.pt"
    shutil.copy2(a.checkpoint, weights)
    print(f"[INFO] wrote {weights}")

    for name in ("deploy.yaml", "agent.yaml"):
        for cand in (run_dir / "params" / name, run_dir / name):
            if cand.exists():
                shutil.copy2(cand, a.out.parent / name)
                print(f"[INFO] copied {name}")
                break
        else:
            print(f"[WARN] no {name} found next to the checkpoint -- "
                  "we need it to replay your policy")
    if a.heading_hold is not None:
        dep = a.out.parent / "deploy.yaml"
        if dep.exists():
            with open(dep, "a") as f:
                f.write(
                    "policy_state:\n"
                    "  stateful: true\n"
                    "  kind: gyro_heading_hold\n"
                    f"  kp: {a.heading_hold[0]}\n  ki: {a.heading_hold[1]}\n"
                    "  note: final.pt keeps a heading estimate between calls (integrated\n"
                    "    base_ang_vel z) and adds a PI yaw-rate correction while no turn is\n"
                    "    commanded. Resets when history frames are back-filled (run start),\n"
                    "    on a turn command, or at a ~zero command. Call once per control step,\n"
                    "    in order, one row per robot.\n")
            print("[INFO] declared policy_state in deploy.yaml")
    print("\nCommit submission/ and push. Verify with:\n"
          f"  python scripts/export_final.py --check {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
