"""WP10 check scenes: every token compiles, obstacles are world geoms, ground friction only changes the ground."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _scene_builder as sb  # noqa: E402

TOKENS = ["flat", "flat@mu1.6", "kerbs:0.10:2.5", "blocks:0.093:1", "stepdowns:0.076", "fastobs:0.10:2",
          "course", "slope:10.5", "uneven:0.055:3", "stress:1.0:101:150"]


@pytest.mark.parametrize("tok", TOKENS)
def test_token_compiles_and_obstacles_are_world_geoms(tok):
    m = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene(tok)))
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    root = m.body_rootid[base]
    robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root}
    others = [g for g in range(m.ngeom) if g not in robot]
    assert others, "a scene needs ground"
    assert all(m.geom_bodyid[g] == 0 for g in others), "terrain must hang off the worldbody"
    assert m.opt.timestep == pytest.approx(0.0005)          # the evaluator MJCF is untouched


def test_resolve_is_deterministic():
    assert sb.resolve_check_scene("kerbs:0.10:2.5") == sb.resolve_check_scene("kerbs:0.10:2.5")
    assert sb.resolve_check_scene("kerbs:0.10:2.5") != sb.resolve_check_scene("kerbs:0.12:2.5")


def test_kerb_rows_geometry():
    m = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene("kerbs:0.10:2.5")))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    kerbs = sorted((d.geom_xpos[g][0], d.geom_xpos[g][2] + m.geom_size[g][2])
                   for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("kerb_"))
    assert len(kerbs) == 40
    assert all(top == pytest.approx(0.10) for _, top in kerbs)
    assert np.diff([x for x, _ in kerbs]) == pytest.approx(np.full(39, 2.5))


def test_ground_friction_changes_only_the_ground():
    flat = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene("flat")))
    hi = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene("flat@mu1.6")))
    fl = mujoco.mj_name2id(hi, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    wheel = mujoco.mj_name2id(hi, mujoco.mjtObj.mjOBJ_GEOM, "FL_wheel_collision")
    assert hi.geom_priority[fl] > hi.geom_priority[wheel]            # the ground's friction is the one used
    assert hi.geom_friction[fl][0] == pytest.approx(1.6)
    assert hi.geom_friction[fl][1:] == pytest.approx(hi.geom_friction[wheel][1:])   # torsion / rolling as the wheel's
    assert hi.geom_condim[fl] == hi.geom_condim[wheel]
    # robot geoms identical to the plain scene
    for g in range(flat.ngeom):
        if flat.geom_bodyid[g] != 0:
            assert np.allclose(flat.geom_friction[g], hi.geom_friction[g])
            assert flat.geom_priority[g] == hi.geom_priority[g]


def test_ground_friction_reaches_the_contact():
    """At mu 1.6 the wheel-ground contact really uses 1.6 (priority wins), with the wheel's condim."""
    m = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene("flat@mu1.6")))
    d = mujoco.MjData(m)
    bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    d.qpos[m.jnt_qposadr[bj] + 2] = 0.44
    mujoco.mj_forward(m, d)
    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    cons = [d.contact[i] for i in range(d.ncon) if fl in (d.contact[i].geom1, d.contact[i].geom2)]
    assert cons
    assert all(c.friction[0] == pytest.approx(1.6) and c.dim == 6 for c in cons)


def test_slope_top_meets_ground_and_plateau():
    m = mujoco.MjModel.from_xml_path(str(sb.resolve_check_scene("slope:10")))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "slope_up")
    R = d.geom_xmat[g].reshape(3, 3)
    hx, _, hz = m.geom_size[g]
    lo = d.geom_xpos[g] + R @ np.array([-hx, 0, hz])
    hi = d.geom_xpos[g] + R @ np.array([hx, 0, hz])
    rise = 6.0 * math.sin(math.radians(10))
    assert lo[0] == pytest.approx(3.0, abs=1e-3) and lo[2] == pytest.approx(0.0, abs=1e-3)
    assert hi[2] == pytest.approx(rise, abs=1e-3)
    top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "slope_top")
    assert d.geom_xpos[top][2] + m.geom_size[top][2] == pytest.approx(rise, abs=1e-3)


def test_step_down_spawn_height():
    assert sb.check_scene_spawn_dz("stepdowns:0.076") == pytest.approx(4 * 0.076)
    assert sb.check_scene_spawn_dz("course:0.1:0.09:0.08:0.1:0") == pytest.approx(3 * 0.08)
    assert sb.check_scene_spawn_dz("flat@mu1.6") == 0.0


def test_unknown_token():
    with pytest.raises(ValueError):
        sb.check_scene_xml("stairs")
