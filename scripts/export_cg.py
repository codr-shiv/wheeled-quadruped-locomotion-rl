#!/usr/bin/env python3
"""Export a CG-task checkpoint (``...-TwoFold-CG``) as a self-contained TorchScript ``final.pt``.

final.pt = deploy command shaper + heading slots (``export_predictor.DeployWrapper``: forward clamp
to the reached speed cap with a 3 m/s^2 rise, turn-rate clamp min(cap_yaw, max(0.3, 3/|vx|)), heading
error integrated into the wheel slots) around the whole CG actor: LSTM + P1 + physics wrapper (Layer A)
+ predictor P2 + Layer C (with the CG band table current at that checkpoint). The hip clip is in
``deploy.yaml`` (per-joint clip, written by the trainer from the env's action config).

    python scripts/export_cg.py <run>/model_N.pt [--out submission] [--ax-down 6]

Writes final.pt, final_weights.pt, deploy.yaml (the checkpoint's pinned copy + the wrapper notes),
agent.yaml; prints a smoke check. ``export_final.py --check`` only knows 360/270/60-input MLPs; check
this file with the xTerra MuJoCo driver (``scripts/sim2sim_mujoco_dhav1w.py``) instead.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import shutil
import sys
from pathlib import Path

import torch
import yaml
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def build_cg_actor(sd: dict, frames: int):
    from dataclasses import asdict

    from xterra_loco.mjlab.rl.cg_model import CgPredictorWindowRNNModel
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_cg_ppo_runner_cfg

    a = asdict(dhav1w_cg_ppo_runner_cfg().actor)
    for k in ("class_name", "cnn_cfg"):
        a.pop(k, None)
    a["frames"] = frames
    obs = TensorDict({"actor": torch.zeros(1, 60 * frames)}, batch_size=[1])
    m = CgPredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, **a)
    m.load_state_dict(sd)
    return m.eval().as_jit().eval()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "submission")
    ap.add_argument("--vx-max", type=float, default=None, help="forward clamp; default = reached cap_x (<= 10)")
    ap.add_argument("--ax", type=float, default=3.0, help="max forward command rise, m/s^2")
    ap.add_argument("--ax-down", type=float, default=6.0, help="max forward command fall, m/s^2 (plan 5.6: 3 is safer)")
    ap.add_argument("--wz-max", type=float, default=None, help="turn-rate clamp; default = reached cap_yaw")
    ap.add_argument("--wz-lat-accel", type=float, default=None,
                    help="turn limit at speed, |wz| <= a / |vx| (m/s^2); default = the run's yaw_lat_accel (env.yaml)")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("exp_p", REPO / "scripts/export_predictor.py")
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import FINETUNE10 as ft
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TWOFOLD_CURRICULUM as tf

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
    # The turn limit the run TRAINED with (CgCfg.yaw_lat_accel -> env.yaml), not the module default.
    env_yaml = run / "params" / "env.yaml"
    run_lat, run_floor = tf.yaw_lat_accel, tf.yaw_cap_floor
    if env_yaml.exists():
        mm = re.search(r"\n\s*yaw_lat_accel:\s*([0-9.]+)", env_yaml.read_text())
        mf = re.search(r"\n\s*yaw_cap_floor:\s*([0-9.]+)", env_yaml.read_text())
        run_lat = float(mm.group(1)) if mm else run_lat
        run_floor = float(mf.group(1)) if mf else run_floor
    wz_lat = a.wz_lat_accel if a.wz_lat_accel is not None else run_lat
    wrapped = ep.DeployWrapper(actor, frames, vx_max=vx_max, ax_up=a.ax, ax_down=a.ax_down, k_slot=ft.k_slot,
                               e_max=ft.heading_e_max, wz_cap=wz_cap, wz_lat_accel=wz_lat,
                               wz_floor=run_floor).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.out / "final.pt"
    torch.jit.script(wrapped).save(str(final))
    shutil.copy(a.checkpoint, a.out / "final_weights.pt")
    band = actor.derived.band
    text = re.sub(r"\nstateful_wrapper:.*", "", dep.read_text(), flags=re.S)
    wrapper = {"stateful_wrapper": {
        "kind": "cg_command_shaper_and_heading_slots",
        "vx_clip": [-2.0, round(vx_max, 3)],
        "vx_rise_mps2": a.ax,
        "vx_fall_mps2": a.ax_down,
        "wz_clip": f"min({wz_cap:.3f}, max({run_floor}, {wz_lat} / |vx|))",
        "heading_slot_gain": ft.k_slot,
        "heading_e_max_rad": ft.heading_e_max,
        "cg_band_v": [round(float(x), 3) for x in band.v],
        "cg_band_h_safe": [round(float(x), 4) for x in band.h_safe],
        "cg_band_h_limit": [round(float(x), 4) for x in band.h_limit],
        "note": ("final.pt clamps and slew-limits the forward command, clamps the turn rate, writes the heading "
                 "error into the wheel slots of joint_pos, and contains the CG actor (physics wrapper with joint "
                 "torques, wheel forces, mass, centre of pressure and leg odometry computed by formulas from the "
                 "same inputs; CG predictor for CG height, friction and residuals; derived CG, tip and band "
                 "features). Hip abduction is clipped to +-0.419 rad by the per-joint clip above (policy side, "
                 "not a joint limit)."),
    }}
    text = text.rstrip("\n") + "\n" + yaml.safe_dump(wrapper, sort_keys=False, width=100)
    (a.out / "deploy.yaml").write_text(text)
    agent = run / "params" / "agent.yaml"
    if agent.exists():
        shutil.copy(agent, a.out / "agent.yaml")
    f = torch.jit.load(str(final))
    x = torch.zeros(2, 60 * frames)
    x[:, 6 * frames:9 * frames] = 0.0
    y = f(x)
    sha = hashlib.sha256(final.read_bytes()).hexdigest()[:16]
    print(f"[OK] {final}  obs {60 * frames} -> action {tuple(y.shape)}  vx clamp {vx_max:.2f}  wz clamp {wz_cap:.2f}  "
          f"sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
