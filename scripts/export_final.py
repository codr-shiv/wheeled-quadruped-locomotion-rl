#!/usr/bin/env python3
"""Turn a training checkpoint into the submission: ``final.pt`` (TorchScript) + ``deploy.yaml``.

    python scripts/export_final.py logs/.../model_N.pt [--out submission] [--vx-max 6.2] [--governor]
    python scripts/export_final.py --check submission/final.pt

``final.pt`` = the deploy wrapper (``xterra_loco/deploy/wrapper.py``: clamp -> governor (off unless
``--governor``, D10) -> 3 m/s^2 shaper -> turn limit, the command rewritten in every history frame, the heading
error in the wheel slots) around the CG actor (``rl/cg_model.py``, ``as_jit()``: physics wrapper, P1 / P2
predictors, Layer C, LSTM head, deterministic output). Input (B, 60 x history) term-major oldest-first, output
(B, 16), deterministic. CURRICULUM_PLAN 12.4, IMPLEMENTATION_GUIDE WP9, README section 1.

Written to ``--out``: ``final.pt``, ``final_weights.pt`` (the checkpoint), ``deploy.yaml`` (the run's
descriptor + command limits = the frozen forward cap, pose command 0, the measured leg actuator curve, the CG
band, the wrapper's declared state and reset rule, history size) and ``agent.yaml``.

The forward limit defaults to the checkpoint's curriculum ``cap_x``; the export refuses an unfrozen cap
unless ``--vx-max`` is given or ``--allow-unfrozen`` (CP 12: the deploy command limit equals the frozen cap).

``--check`` loads ``final.pt`` the way the organisers do (``torch.jit.load`` + the ``deploy.yaml`` next to it:
history size, term-major layout, history back-filled with the first frame) and runs two back-to-back
episodes of a full-stick start from a standing frame: output (1, 16), finite, the same in both episodes and
the same from a fresh load (deterministic). For the full MuJoCo replay: ``scripts/eval_hs_dhav1w.sh final.pt``.

(Port of ``scripts/export_cg.py``, which stays for v2 checkpoints.)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from xterra_loco.deploy.wrapper import build_deploy_wrapper, curriculum_cfg  # noqa: E402

CURR_KEY = "_xt_speed_curr"   # xt_state.CURR_ATTR: the curriculum state saved in ckpt["xt_curriculum"]


# --------------------------------------------------------------------------- actor
def actor_kwargs(run: Path | None) -> dict:
    """The actor's constructor arguments: the run's ``params/agent.yaml`` (what it trained with), else the
    task's ``rl_cfg`` (imports the task package)."""
    for cand in ((run / "params" / "agent.yaml", run / "agent.yaml") if run is not None else ()):
        if cand.exists():
            agent = yaml.unsafe_load(cand.read_text()) or {}
            a = dict(agent.get("actor") or {})
            if a:
                break
    else:
        from dataclasses import asdict

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_ppo_runner_cfg

        a = asdict(dhav1w_ppo_runner_cfg().actor)
    for k in ("class_name", "cnn_cfg"):
        a.pop(k, None)
    return a


def build_cg_actor(sd: dict | None, frames: int, kwargs: dict) -> tuple[nn.Module, nn.Module]:
    """(training-form actor, TorchScript-ready deterministic actor). ``sd = None``: random initialisation."""
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.cg_model import CgPredictorWindowRNNModel

    kw = dict(kwargs)
    kw["frames"] = int(frames)
    obs = TensorDict({"actor": torch.zeros(1, 60 * int(frames))}, batch_size=[1])
    m = CgPredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, **kw)
    if sd is not None:
        m.load_state_dict(sd)
    m.eval()
    return m, m.as_jit().eval()


def band_table(model: nn.Module) -> dict | None:
    if hasattr(model, "band_table"):
        return model.band_table()
    b = getattr(getattr(model, "derived", None), "band", None)
    if b is None:
        return None
    return {"v": b.v.tolist(), "h_lo": b.h_lo.tolist(), "h_safe": b.h_safe.tolist(), "h_limit": b.h_limit.tolist()}


def gyro_scale_of(deploy: dict) -> float:
    for term in deploy.get("observations") or ():
        if term.get("name") == "base_ang_vel":
            s = term.get("scale", 1.0)
            return float(s if not isinstance(s, list) else s[0])
    raise SystemExit("[ERROR] deploy.yaml has no base_ang_vel observation term: cannot place the gyro")


# --------------------------------------------------------------------------- export
def export(actor_train: nn.Module, actor_jit: nn.Module, deploy: dict, out: Path, vx_max: float,
           governor: bool | None, checkpoint: Path | None = None, agent_yaml: Path | None = None) -> Path:
    """Script ``wrapper + actor`` to ``out/final.pt`` and write ``deploy.yaml`` (and the weights / agent.yaml)."""
    from xterra_loco.deploy.mjlab_writer import finalize_deploy_descriptor

    C = curriculum_cfg()
    frames = int(deploy["history_size"])
    if deploy.get("history_layout", "term_major_oldest_first") != "term_major_oldest_first":
        raise SystemExit(f"[ERROR] history_layout {deploy.get('history_layout')!r}: the wrapper is term-major")
    gscale = gyro_scale_of(deploy)
    wrapped = build_deploy_wrapper(actor_jit, vx_max=vx_max, frames=frames, gyro_scale=gscale,
                                   governor=governor).eval()
    scripted = torch.jit.script(wrapped)
    x = torch.randn(4, 60 * frames) * 0.1
    with torch.no_grad():
        err = (scripted(x) - wrapped(x)).abs().max().item()
    if err > 1e-4:
        raise SystemExit(f"[ERROR] scripted final.pt differs from the eager wrapper by {err:.2e}")
    out.mkdir(parents=True, exist_ok=True)
    final = out / "final.pt"
    torch.jit.save(scripted, str(final))
    if checkpoint is not None:
        shutil.copy(checkpoint, out / "final_weights.pt")
    else:
        torch.save({"actor_state_dict": actor_train.state_dict()}, out / "final_weights.pt")
    sh = wrapped.shaper
    gov = {"enabled": bool(sh.governor), "rate_rad_s": sh.gov_rate, "speed_limit_mps": round(sh.gov_speed, 3),
           "hold_s": sh.gov_hold_s, "release_mps2": sh.gov_release,
           "rule": "max(|roll rate|, |pitch rate|) > rate -> |vx| <= speed_limit for hold_s, then the limit "
                   "rises at release_mps2"}
    dep = finalize_deploy_descriptor(deploy, wrapper_limits=wrapped.limits(), frames=frames,
                                     k_slot=C.HEADING_SLOT_K, e_max=C.HEADING_SLOT_EMAX, gyro_scale=gscale,
                                     governor=gov, band=band_table(actor_train))
    (out / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False, width=110))
    if agent_yaml is not None and agent_yaml.exists():
        shutil.copy(agent_yaml, out / "agent.yaml")
    return final


def _run_deploy_yaml(run: Path, ckpt_name: str) -> Path:
    m = re.search(r"model_(\d+)\.pt$", ckpt_name)
    pinned = run / "params" / f"deploy_model_{m.group(1)}.yaml" if m else None
    return pinned if pinned is not None and pinned.exists() else run / "params" / "deploy.yaml"


# --------------------------------------------------------------------------- check
def _standing_frame(deploy: dict, cmd: list[float], rng: torch.Generator, noise: float) -> torch.Tensor:
    """One raw 60-d frame (step order: command, gyro, gravity, joint_pos, joint_vel, action, pose), scaled the way
    deploy.yaml says (clip, then scale), with a little sensor noise so frames after the first differ."""
    parts = {"velocity_commands": torch.tensor(cmd), "base_ang_vel": noise * torch.randn(3, generator=rng),
             "projected_gravity": torch.tensor([0.0, 0.0, -1.0]) + 0.01 * noise * torch.randn(3, generator=rng),
             "joint_pos_rel": 0.01 * noise * torch.randn(16, generator=rng),
             "joint_vel_rel": noise * torch.randn(16, generator=rng), "last_action": torch.zeros(16),
             "pose_commands": torch.zeros(3)}
    out = []
    for term in deploy["observations"]:
        v = parts[term["name"]].clone()
        if "clip" in term:
            v = v.clamp(*term["clip"])
        s = term.get("scale", 1.0)
        out.append(v * (torch.tensor(s) if isinstance(s, list) else float(s)))
    return torch.cat(out)


def _term_major(hist_newest_first: list[torch.Tensor], deploy: dict) -> torch.Tensor:
    dims = []
    for term in deploy["observations"]:
        dims.append({"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16,
                     "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3}[term["name"]])
    frames = hist_newest_first[::-1]
    out, off = [], 0
    for d in dims:
        for f in frames:
            out.append(f[off:off + d])
        off += d
    return torch.cat(out).unsqueeze(0)


def check(path: Path, steps: int = 60) -> int:
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        return 1
    ts.eval()
    dep_path = path.parent / "deploy.yaml"
    if not dep_path.exists():
        print(f"[FAIL] no deploy.yaml next to {path}")
        return 1
    dep = yaml.safe_load(dep_path.read_text())
    H = int(dep["history_size"])
    if dep.get("history_layout") != "term_major_oldest_first" or not dep.get("history_backfill_first_frame"):
        print("[FAIL] deploy.yaml must say history_layout term_major_oldest_first and back-filled history")
        return 1
    if not (dep.get("stateful_wrapper") or {}).get("stateful"):
        print("[FAIL] final.pt keeps state between calls but deploy.yaml declares no stateful_wrapper")
        return 1
    vx_max = float(dep["twist_command"]["lin_vel_x"][1])

    def episode(model) -> list[torch.Tensor]:
        rng = torch.Generator().manual_seed(0)
        f0 = _standing_frame(dep, [0.0, 0.0, 0.0], rng, 0.0)
        hist = [f0] * H                                              # back-filled first observation
        outs = []
        for t in range(steps):
            if t:
                hist = [_standing_frame(dep, [10.0, 0.0, 0.0], rng, 0.05)] + hist[:-1]    # full stick
            with torch.inference_mode():
                outs.append(model(_term_major(hist, dep)))
        return outs

    a = episode(ts)
    b = episode(ts)                                                  # back to back, same module
    c = episode(torch.jit.load(str(path), map_location="cpu").eval())
    y = a[-1]
    if tuple(y.shape) != (1, 16) or not all(bool(torch.isfinite(o).all()) for o in a):
        print(f"[FAIL] output {tuple(y.shape)} (finite: {all(bool(torch.isfinite(o).all()) for o in a)})")
        return 1
    if not all(torch.equal(p, q) for p, q in zip(a, b)):
        print("[FAIL] two back-to-back episodes through one final.pt differ: wrapper state not reset")
        return 1
    if not all(torch.equal(p, q) for p, q in zip(a, c)):
        print("[FAIL] a fresh load gives different actions: not deterministic")
        return 1
    if hasattr(ts, "limits"):
        lim = ts.limits()
        if abs(lim[1] - vx_max) > 1e-6:
            print(f"[FAIL] final.pt forward clamp {lim[1]} != deploy.yaml twist_command {vx_max}")
            return 1
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"[OK] {path}: TorchScript, obs {60 * H} -> action {tuple(y.shape)}, {steps}-step full-stick episode "
          f"twice + fresh load identical, vx limit {vx_max:.2f}, sha256 {sha}")
    return 0


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="model_<N>.pt of the run, or with --check a final.pt")
    ap.add_argument("--check", action="store_true", help="verify an existing final.pt (and its deploy.yaml)")
    ap.add_argument("--out", type=Path, default=REPO / "submission")
    ap.add_argument("--vx-max", type=float, default=None, help="forward limit; default = the checkpoint's cap_x")
    ap.add_argument("--allow-unfrozen", action="store_true", help="export a cap the curriculum has not frozen")
    ap.add_argument("--governor", dest="governor", action="store_true", default=None,
                    help="ship the IMU slow-down governor (D10: off unless the S4 A/B says otherwise)")
    ap.add_argument("--no-governor", dest="governor", action="store_false")
    a = ap.parse_args()
    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")
    C = curriculum_cfg()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    run = a.checkpoint.parent
    dep_path = _run_deploy_yaml(run, a.checkpoint.name)
    deploy = yaml.safe_load(dep_path.read_text())
    frames = int(deploy["history_size"])
    st = (ckpt.get("xt_curriculum") or {}).get(CURR_KEY) or {}
    if a.vx_max is not None:
        vx_max = a.vx_max
    else:
        if "cap_x" not in st:
            raise SystemExit("[ERROR] the checkpoint has no curriculum cap_x: pass --vx-max")
        if not st.get("frozen", False) and not a.allow_unfrozen:
            raise SystemExit(f"[ERROR] cap_x {st['cap_x']} is not frozen (stage {st.get('stage')}): pass --vx-max "
                             "or --allow-unfrozen (CP 12: the deploy limit is the frozen cap)")
        vx_max = float(st["cap_x"])
    vx_max = min(float(vx_max), C.CAP_X_ABS_MAX)
    train_actor, jit_actor = build_cg_actor(ckpt["actor_state_dict"], frames, actor_kwargs(run))
    final = export(train_actor, jit_actor, deploy, a.out, vx_max, a.governor, checkpoint=a.checkpoint,
                   agent_yaml=run / "params" / "agent.yaml")
    print(f"[INFO] wrote {final} (vx limit {vx_max:.2f}, deploy.yaml from {dep_path.name})")
    return check(final)


if __name__ == "__main__":
    raise SystemExit(main())
