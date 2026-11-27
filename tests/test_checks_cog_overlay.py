"""WP10 CoG overlay: the nominal line is the stance CG height (0.354 m), not the 0.44 m base height."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _cog_overlay as co  # noqa: E402
import _scene_builder as sb  # noqa: E402

DEFAULT_Q = [0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.37528, 0.0] * 2
JOINTS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]


def _stance(payload_kg: float = 0.0):
    path = sb.resolve_check_scene("flat")
    if payload_kg:
        spec = mujoco.MjSpec.from_file(str(path))
        b = spec.body("base").add_body(name="eval_payload", pos=[0, 0, 0.14])
        g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.08, 0.05], contype=0, conaffinity=0)
        g.mass = payload_kg
        m = spec.compile()
    else:
        m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    d.qpos[m.jnt_qposadr[bj] + 2] = 0.44049
    for jn, q in zip(JOINTS, DEFAULT_Q):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = q
    mujoco.mj_forward(m, d)
    return m, d


def test_nominal_is_stance_cg_not_base_height():
    assert co.NOMINAL_H == pytest.approx(0.354)
    m, d = _stance()
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    assert d.subtree_com[base][2] == pytest.approx(co.NOMINAL_H, abs=0.003)     # CP 9.1 h0 = 0.354 m
    assert co.CogOverlay(nominal_h=0.44).nominal_h == 0.44


def test_view_cog_stance_height_with_payload():
    import view_cog

    m, d = _stance()
    assert view_cog.stance_cg_height(m, d) == pytest.approx(0.354, abs=0.003)
    m10, d10 = _stance(10.0)
    assert view_cog.stance_cg_height(m10, d10) > 0.40          # a high 10 kg payload lifts h0 (CP 9.1 example)


def test_draw_into_a_scene_headless():
    m, d = _stance()
    scn = mujoco.MjvScene(m, maxgeom=200)
    viewer = SimpleNamespace(user_scn=scn, is_running=lambda: False, set_figures=lambda *_: None)
    ov = co.CogOverlay(print_every=0)
    ov.draw(viewer, m, d)
    assert scn.ngeom == 3 + 4          # CoG sphere, drop line, ground disc, 4 support-polygon edges
    # the ground disc is green: the CoG projects inside the wheel polygon at stance
    assert np.allclose(scn.geoms[2].rgba[:3], [0.1, 0.9, 0.2], atol=1e-6)
