"""Thin wrapper around the CLEAN repo's own sim2sim driver.

Runs ``$BB/scripts/sim2sim_mujoco_dhav1w.py`` unchanged, with two optional
scene modifications the clean driver has no flag for, applied to the compiled
model in memory (no file in the clean tree is edited):

* ``BB_PAYLOAD_XY="x,y"``: the payload body (same name, size and rigid mount
  as the clean ``_scene_load.load_model``) is placed at (x, y, payload_com_z)
  in the base frame instead of (0, 0, payload_com_z). PS: COM +-7 cm x/y.
* ``BB_FRICTION="mu"``: every geom's sliding friction set to mu (MuJoCo takes
  the max over a contact pair, so ground and wheel both need it).

All other arguments are passed through to the clean driver verbatim.
"""
import os
import sys

BB = os.environ["BB"]
sys.path.insert(0, os.path.join(BB, "scripts"))

import mujoco  # noqa: E402
import _scene_load as sl  # noqa: E402
import sim2sim_mujoco_dhav1w as s2s  # noqa: E402

_orig_load = sl.load_model
_xy = os.environ.get("BB_PAYLOAD_XY", "").strip()
_mu = os.environ.get("BB_FRICTION", "").strip()


def _load(path, payload_kg=0.0, payload_com_z=0.10):
    if _xy and payload_kg:
        x, y = (float(v) for v in _xy.split(","))
        spec = mujoco.MjSpec.from_file(path)
        base = spec.body("base")
        body = base.add_body(name=sl.PAYLOAD_BODY, pos=[x, y, float(payload_com_z)])
        geom = body.add_geom(name=f"{sl.PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=list(sl.PAYLOAD_HALF_SIZE), contype=0, conaffinity=0,
                             rgba=[0.9, 0.4, 0.1, 1.0])
        geom.mass = float(payload_kg)
        model = spec.compile()
    else:
        model = _orig_load(path, payload_kg, payload_com_z)
    if _mu:
        model.geom_friction[:, 0] = float(_mu)
    if _xy or _mu:
        print(f"[bb] scene modified in memory: payload_xy={_xy or '-'} friction={_mu or '-'}", flush=True)
    return model


s2s.load_model = _load
sys.argv = [os.path.join(BB, "scripts", "sim2sim_mujoco_dhav1w.py")] + sys.argv[1:]
s2s.main()
