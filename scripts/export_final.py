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


def build_drift_hold(net: nn.Module, in_dim: int, pairs: list[str], cap_x: float | None = None) -> nn.Module:
    """DriftHold around ``net`` with the training's heading-observation settings, ``pairs`` override.

    ``vx_lead=L`` sets ``vx_max`` to the checkpoint's own forward cap ``cap_x`` (saved in the
    checkpoint's ``xt_curriculum``) plus ``L``; an explicit ``vx_max`` given after it wins.
    """
    from xterra_loco.mjlab.rl.heading_hold import DriftHold
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

    dc = GAIT.drift
    kw: dict = dict(obs=dc.heading_obs, scale=dc.heading_obs_scale, max_rad=dc.heading_obs_max_rad,
                    wz_deadband=dc.hh_deadband, min_speed=dc.hh_min_speed, frames=in_dim // 60)
    if dc.heading_hold:  # the same loop the policy trained with (twofold_commands._heading_hold)
        kw.update(kp=dc.hh_kp, ki=dc.hh_ki, kd=getattr(dc, "hh_kd", 0.0), limit=dc.hh_limit, lat_accel=0.0)
    for p in list(getattr(dc, "deploy_hold_extra", ())) + list(pairs):
        k, v = p.split("=", 1)
        if k == "vx_lead":
            if cap_x is None:
                print("[WARN] vx_lead given but the checkpoint has no forward cap; vx_max left as is")
            else:
                kw["vx_max"] = cap_x + float(v)
            continue
        kw[k] = v.lower() in ("1", "true", "yes") if k == "obs" else float(v)
    print(f"[INFO] drift hold settings: {kw}")
    return DriftHold(net, **kw).eval()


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
    return net, dims


def check(path: Path) -> int:
    """Load a final.pt the way we will and report what it is."""
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        print("       Run this script on your checkpoint to convert it.")
        return 1
    ts.eval()
    dims = [360, 270, 60]
    dep = path.parent / "deploy.yaml"  # README 8: the history length is ours; the width is in deploy.yaml
    if dep.exists():
        try:
            import yaml
            d = yaml.safe_load(dep.read_text()) or {}
            dims.insert(0, int(d.get("history_size", 6)) * int(d.get("num_one_step_obs", 60)))
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] could not read {dep}: {e}")
    for dim in dims:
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
    ap.add_argument("--lin-vel-x-max", type=float, default=None,
                    help="forward speed [m/s] to declare in deploy.yaml's "
                         "twist_command.lin_vel_x (the highest command the full "
                         "test battery passed at). deploy.yaml is written when "
                         "training STARTS, so without this it keeps the "
                         "curriculum's starting box (e.g. +0.5) and the policy is "
                         "commanded at that speed. Required unless --keep-deploy-range.")
    ap.add_argument("--heading-hold", action="store_true",
                    help="wrap the actor in HeadingHold (xterra_loco/mjlab/rl/heading_hold.py): "
                         "a heading loop on the yaw-rate command while no turn is commanded")
    ap.add_argument("--heading-obs", action="store_true",
                    help="wrap the actor in HeadingObs (xterra_loco/mjlab/rl/heading_hold.py): writes the "
                         "IMU heading error the gait_v2 actor trained with into the four wheel-angle "
                         "slots of the unchanged 360-d observation")
    ap.add_argument("--drift-hold", nargs="*", metavar="KEY=VALUE", default=None,
                    help="wrap the actor in DriftHold (xterra_loco/mjlab/rl/heading_hold.py): heading "
                         "observation plus optional PID on the yaw command, line following and gyro-bias "
                         "calibration, e.g. --drift-hold ki=0.5 los_lookahead=10 bias_tau=0.5")
    ap.add_argument("--keep-deploy-range", action="store_true",
                    help="copy deploy.yaml's twist_command unchanged")
    a = ap.parse_args()

    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")
    if a.lin_vel_x_max is None and not a.keep_deploy_range:
        raise SystemExit(
            "[ERROR] pass --lin-vel-x-max <validated m/s> (or --keep-deploy-range). "
            "deploy.yaml records the curriculum's STARTING forward range.")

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

    if a.heading_hold:
        from xterra_loco.mjlab.rl.heading_hold import HeadingHold
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        dc = GAIT.drift  # the same gains the policy trained with (heading hold in the loop)
        net = HeadingHold(net, kp=dc.hh_kp, ki=dc.hh_ki, limit=dc.hh_limit,
                          wz_deadband=dc.hh_deadband, min_speed=dc.hh_min_speed, frames=dims[0] // 60).eval()
        print("[INFO] heading hold on (stateful: resets on a back-filled history or reset())")

    if a.heading_obs:
        if a.heading_hold:
            raise SystemExit("[ERROR] --heading-obs and --heading-hold are alternatives")
        from xterra_loco.mjlab.rl.heading_hold import HeadingObs
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        dc = GAIT.drift  # the same scale, clamp and engage rule as the training observation
        net = HeadingObs(net, scale=dc.heading_obs_scale, max_rad=dc.heading_obs_max_rad,
                         wz_deadband=dc.hh_deadband, min_speed=dc.hh_min_speed, frames=dims[0] // 60).eval()
        print("[INFO] heading observation on (stateful: resets on a back-filled history or reset())")

    if a.drift_hold is not None:
        if a.heading_hold or a.heading_obs:
            raise SystemExit("[ERROR] --drift-hold replaces --heading-obs / --heading-hold")
        cap = ((ckpt.get("xt_curriculum") or {}).get("_xt_speed_twofold") or {}).get("cap_x")
        net = build_drift_hold(net, dims[0], a.drift_hold, None if cap is None else float(cap))
        print(f"[INFO] drift hold on ({' '.join(a.drift_hold) or 'defaults'}; stateful)")

    stateful = a.heading_hold or a.heading_obs or a.drift_hold is not None
    ts = torch.jit.script(net)
    obs = torch.randn(4, dims[0])
    with torch.inference_mode():
        err = (ts(obs) - net(obs)).abs().max().item()
    if stateful:
        ts.reset()
        net.reset()
    if err > 1e-6:
        raise SystemExit(f"[ERROR] scripted output differs by {err:.3e}; aborting")
    print(f"[INFO] scripted output matches eager to {err:.1e}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out}")

    weights = a.out.parent / "final_weights.pt"
    shutil.copy2(a.checkpoint, weights)
    print(f"[INFO] wrote {weights}")

    # A curriculum widens the trained command range, so prefer the deploy.yaml
    # the runner pinned to THIS checkpoint (params/deploy_<model_N>.yaml).
    pinned = run_dir / "params" / f"deploy_{a.checkpoint.stem}.yaml"
    for name in ("deploy.yaml", "agent.yaml"):
        cands = (run_dir / "params" / name, run_dir / name)
        if name == "deploy.yaml":
            cands = (pinned,) + cands
        for cand in cands:
            if cand.exists():
                shutil.copy2(cand, a.out.parent / name)
                print(f"[INFO] copied {name}")
                break
        else:
            print(f"[WARN] no {name} found next to the checkpoint -- "
                  "we need it to replay your policy")
    deploy = a.out.parent / "deploy.yaml"
    if (a.lin_vel_x_max is not None or stateful) and deploy.exists():
        import yaml
        d = yaml.safe_load(deploy.read_text())
        if a.lin_vel_x_max is not None:
            tw = d.setdefault("twist_command", {})
            lo = float((tw.get("lin_vel_x") or [-0.5, 0.5])[0])
            tw["lin_vel_x"] = [lo, float(a.lin_vel_x_max)]
            print(f"[INFO] deploy.yaml twist_command.lin_vel_x = {tw['lin_vel_x']}")
        if a.heading_hold:
            # The README contract allows hidden state only if deploy.yaml says so.
            d["policy_state"] = {
                "stateful": True,
                "kind": "heading_hold",
                "detail": "PI heading loop on the yaw-rate command while no turn is commanded "
                          "(xterra_loco/mjlab/rl/heading_hold.py); IMU data only",
                "reset": "automatic on a back-filled observation history (episode start), "
                         "or call reset() on the TorchScript module",
            }
        if a.heading_obs:
            d["policy_state"] = {
                "stateful": True,
                "kind": "heading_obs",
                "detail": "IMU-only heading error (gyro + gravity, integrated while no turn is commanded) "
                          "written into the four zero wheel-angle slots of the 360-d observation before "
                          "the stock MLP (xterra_loco/mjlab/rl/heading_hold.py: HeadingObs)",
                "reset": "automatic on a back-filled observation history (episode start), "
                         "or call reset() on the TorchScript module",
            }
        if a.drift_hold is not None:
            d["policy_state"] = {
                "stateful": True,
                "kind": "drift_hold",
                "detail": "local drift controller from IMU and wheel encoders (xterra_loco/mjlab/rl/heading_hold.py: "
                          "DriftHold): heading error in the wheel-angle slots, PID on the yaw-rate command, "
                          "line following, gyro-bias calibration while standing; settings: " + (" ".join(a.drift_hold) or "defaults"),
                "reset": "automatic on a back-filled observation history (episode start; the gyro bias is kept), "
                         "or call reset() on the TorchScript module (clears the bias too)",
            }
        deploy.write_text(yaml.safe_dump(d, sort_keys=False))
    print("\nCommit submission/ and push. Verify with:\n"
          f"  python scripts/export_final.py --check {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
