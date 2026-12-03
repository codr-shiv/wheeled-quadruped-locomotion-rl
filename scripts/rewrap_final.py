"""Rewrap the shipped final.pt with the current export wrappers, without re-exporting from a checkpoint.

final.pt = WheelLock( HeadingHold( Clamp+lat-acc envelope( actor ) ) ). The actor and the wheel-lock / envelope
parameters are taken from the given final.pt; clamp and heading hold come from the arguments. deploy.yaml's
twist_command / command_clamp / heading_hold / stateful_wrapper blocks are updated to match.

    python scripts/rewrap_final.py final.pt --deploy deploy.yaml --vx -1.5 7.0 --vy -1 1 --wz -1.5 1.5 --heading-hold 2.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_deploy as ed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--deploy", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: overwrite the input")
    ap.add_argument("--vx", type=float, nargs=2, default=(-1.5, 7.0))
    ap.add_argument("--vy", type=float, nargs=2, default=(-1.0, 1.0))
    ap.add_argument("--wz", type=float, nargs=2, default=(-1.5, 1.5))
    ap.add_argument("--heading-hold", type=float, default=2.0)
    a = ap.parse_args()
    m = torch.jit.load(str(a.policy), map_location="cpu")
    wl = m                                          # outer WheelLockPolicy
    inner = wl.inner
    if hasattr(inner, "k") and hasattr(inner, "ring"):  # already has a heading hold: unwrap it
        inner = inner.inner
    actor, lat = inner.policy, float(inner.lat_acc)
    rng = {"lin_vel_x": tuple(a.vx), "lin_vel_y": tuple(a.vy), "ang_vel_z": tuple(a.wz)}
    lo = torch.tensor([rng["lin_vel_x"][0], rng["lin_vel_y"][0], rng["ang_vel_z"][0]] * ed.HISTORY)
    hi = torch.tensor([rng["lin_vel_x"][1], rng["lin_vel_y"][1], rng["ang_vel_z"][1]] * ed.HISTORY)
    pol = torch.jit.script(ed.ClampedPolicy(actor, lo, hi, lat))
    if a.heading_hold > 0:
        pol = torch.jit.script(ed.HeadingHoldPolicy(pol, k=a.heading_hold, wz_lim=rng["ang_vel_z"][1]))
    wscale = float(wl.w_eps_obs) / 1.0
    vscale = 1.0 / float(wl.inv_wvel_scale)
    out = ed.WheelLockPolicy(pol, wl.cmd_idx.tolist(), wl.wvel_idx.tolist(), wl.wact_idx.tolist(), vscale,
                             float(wl.cmd_eps), wscale / vscale, float(wl.brake_k), 1.0 / float(wl.inv_act_scale),
                             float(wl.target_max))
    out = torch.jit.script(out)
    dst = a.out or a.policy
    out.save(str(dst))
    dep = yaml.safe_load(open(a.deploy))
    dep["twist_command"] = {k: list(v) for k, v in rng.items()}
    dep["command_clamp"] = {"in_policy": True, **{k: list(v) for k, v in rng.items()},
                            **({"lat_acc_max": lat} if lat > 0 else {})}
    if a.heading_hold > 0:
        dep["heading_hold"] = {"in_policy": True, "gain": a.heading_hold, "wz_lim": rng["ang_vel_z"][1],
                               "deadband": 0.02, "move_eps": 0.05,
                               "rule": "user |wz| <= deadband and |vx| or |vy| >= move_eps: wz = clip(k wrap(target - "
                                       "yaw), +-wz_lim), yaw integrated from base_ang_vel z"}
        dep["stateful_wrapper"] = {"heading_hold": "estimated yaw, target heading, 6-frame wz ring; reset on a "
                                                   "backfilled (episode-start) observation"}
    yaml.safe_dump(dep, open(a.deploy, "w"), sort_keys=False)
    print(f"[OK] {dst}: clamp {rng}, lat_acc {lat}, heading hold k={a.heading_hold}, wheel lock kept")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
