"""Watch an exported policy in the MuJoCo viewer with the live CoG overlay (WP10).

Runs ``final.pt`` through the shared check engine (``_check_sim.py``: the evaluator MJCF, deploy.yaml,
the measured leg curve, the deploy wrapper inside final.pt) and draws ``_cog_overlay.CogOverlay``: the
whole-robot CG, its drop line, the wheel support polygon, and a CG-height graph whose grey line is the
stance CG height h0 of THIS load (0.354 m unloaded, CP 9.1; computed at spawn with the payload).

    python scripts/view_cog.py submission/final.pt
    python scripts/view_cog.py <export>/final.pt --cmd 4 0 0 --payload 10 0 0 0.14 --scene kerbs:0.10:2.5
    python scripts/view_cog.py <export>/final.pt --ramp 0.5 --duration 20      # slow-ramp top speed

Scenes are the check-scene tokens of ``_scene_builder.resolve_check_scene`` (flat, kerbs:<h>:<spacing>,
course, slope:<deg>, stress:<gamma>:<seed>:<length>, ...@mu<value>). Needs a display.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _check_sim as cs  # noqa: E402
from _cog_overlay import CogOverlay  # noqa: E402


def stance_cg_height(model, data) -> float:
    """h0 at spawn: CG height above the base origin, plus the calibrated stance base height."""
    import mujoco

    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    return float(data.subtree_com[base][2] - data.xpos[base][2] + cs.STANCE_BASE_H)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="exported final.pt (deploy.yaml next to it)")
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--cmd", type=float, nargs=3, default=[2.0, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    ap.add_argument("--ramp", type=float, default=None, help="instead of --cmd: forward command rising at this m/s^2")
    ap.add_argument("--scene", default="flat")
    ap.add_argument("--payload", type=float, nargs=4, default=[0.0, 0.0, 0.0, 0.10], metavar=("KG", "X", "Y", "Z"))
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--noise", type=float, default=0.0, help="multiple of the CP 6.1 sensor noise")
    ap.add_argument("--raw", action="store_true", help="bypass the deploy wrapper (final_raw.pt or the actor submodule)")
    a = ap.parse_args()

    import mujoco
    from mujoco import viewer as mj_viewer

    import _scene_builder as sb

    cmd = ({"kind": "ramp", "acc": a.ramp, "vmax": cs.CFG.CAP_X_ABS_MAX, "t0": 0.5} if a.ramp
           else {"kind": "const", "v": list(a.cmd)})
    sc = cs.Scenario("view", a.duration, cmd, scene=a.scene, payload=tuple(a.payload), noise=a.noise)
    rt = cs.load_runtime(str(a.policy), a.deploy_cfg, raw=a.raw, quiet=False)
    model = cs.build_model(sc)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    viewer = mj_viewer.launch_passive(model, data, show_right_ui=False)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = base
    viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -18.0, 135.0
    state = {"overlay": None, "wall0": time.perf_counter(), "sim0": None}

    def hook(d):
        if not viewer.is_running():
            return False
        if state["overlay"] is None:       # first tick: spawn pose is set, so h0 is the stance CG
            h0 = stance_cg_height(model, d)
            print(f"[view_cog] stance CG height h0 = {h0:.3f} m (payload {a.payload[0]:g} kg)")
            state["overlay"] = CogOverlay(nominal_h=h0)
            state["sim0"] = d.time
        with viewer.lock():
            viewer.user_scn.ngeom = 0
            state["overlay"].draw(viewer, model, d)
        viewer.sync()
        lag = (d.time - state["sim0"]) - (time.perf_counter() - state["wall0"])
        if lag > 0:
            time.sleep(lag)
        return True

    tr = cs.rollout(model, data, rt, a.duration, lambda t: cs.cmd_at(cmd, t), noise=a.noise,
                    spawn_dz=sb.check_scene_spawn_dz(a.scene), stop_on_fall=False, viewer_hook=hook)
    s = cs.summarize(tr, sc)
    print(f"[view_cog] fell={s['fell']} ({s.get('fall_reason')}), best 1 s speed {s['speed_best_1s']} m/s, "
          f"self-contact ticks {s['self_contact_ticks']}, CG height mean {s['cg_h_mean']} m")
    while viewer.is_running():
        time.sleep(0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
