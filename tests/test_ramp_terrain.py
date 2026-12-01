"""Long ramps (CURRICULUM_V2_PLAN.md section 6, revision 2026-12-01): geometry, orientation fix, curriculum rule."""
import math

import mujoco
import numpy as np
import pytest
import torch
from mjlab.terrains import HfRandomUniformTerrainCfg

from xterra_loco.mjlab.rl.runner import remap_levels_by_tan
from xterra_loco.mjlab.tasks.velocity.mdp import ramp_terrain as rt

TAN25 = math.tan(math.radians(25.0))


def _compile(sub, difficulty=1.0):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = sub.function(difficulty, spec, np.random.default_rng(0))
    return spec.compile(), out


def _ray_z(model, x, y):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    gid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, d, np.array([x, y, 50.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
    return 50.0 - dist


def test_profile_ridge():
    half, p = 10.0, 1.0
    assert rt.ramp_profile(np.array([0.0]), TAN25, half, p)[0] == pytest.approx(TAN25 * 9.5)
    assert rt.ramp_profile(np.array([10.0]), TAN25, half, p)[0] == pytest.approx(0.0)
    assert rt.ramp_profile(np.array([-5.0]), TAN25, half, p)[0] == pytest.approx(TAN25 * 5.0)
    dz, gx = rt.ramp_height_grad(torch.tensor([3.0, -3.0, 0.2]), torch.tensor([TAN25] * 3), half, p)
    assert dz[0].item() == pytest.approx(-TAN25 * 2.5) and dz[2].item() == 0.0
    assert gx[0].item() == pytest.approx(-TAN25) and gx[1].item() == pytest.approx(TAN25) and gx[2].item() == 0.0
    assert rt.uphill_dir_x(torch.tensor([3.0, -3.0, 0.1, 11.0]), half, p).tolist() == [-1.0, 1.0, 0.0, 0.0]


def test_apron_flat_valley():
    z = rt.ramp_profile(np.array([9.5, 9.0, 8.0, 0.0]), TAN25, 10.0, 1.0, apron=1.0)
    assert z[0] == 0.0 and z[1] == pytest.approx(0.0) and z[2] == pytest.approx(TAN25) and z[3] == pytest.approx(TAN25 * 8.5)
    assert rt.uphill_dir_x(torch.tensor([9.5, 8.0]), 10.0, 1.0, apron=1.0).tolist() == [0.0, -1.0]


def test_ramp_geometry_in_mujoco_follows_x_not_y():
    sub = rt.HfRampTerrainCfg(proportion=1.0, slope_range=(0.0, TAN25), platform_width=1.0, apron=0.0)
    sub.size = (20.0, 10.0)
    model, out = _compile(sub, 1.0)
    cx, cy = 10.0, 5.0
    assert out.origin[2] == pytest.approx(TAN25 * 9.5, abs=0.01)
    for dx in (-8.0, -4.0, 4.0, 8.0):
        want = TAN25 * (10.0 - abs(dx))
        for dy in (-3.0, 0.0, 3.0):   # constant across y
            assert _ray_z(model, cx + dx, cy + dy) == pytest.approx(want, abs=0.03)
    z0 = _ray_z(model, cx + 6.0, cy)
    assert _ray_z(model, cx + 7.0, cy) == pytest.approx(z0 - TAN25, abs=0.03)   # 25 deg along x


def test_flat_at_difficulty_zero():
    sub = rt.HfRampTerrainCfg(proportion=1.0, slope_range=(0.0, TAN25))
    sub.size = (20.0, 10.0)
    model, out = _compile(sub, 0.0)
    assert abs(_ray_z(model, 12.0, 5.0)) < 0.01


def test_iso_hf_rows_along_y():
    sub = HfRandomUniformTerrainCfg(proportion=1.0, noise_range=(0.0, 0.1), noise_step=0.005, downsampled_scale=0.2,
                                    horizontal_scale=0.2)
    sub.size = (20.0, 10.0)
    iso = rt.iso_hf(sub)
    assert isinstance(iso, HfRandomUniformTerrainCfg) and rt.iso_hf(iso) is iso
    iso.size = (20.0, 10.0)
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = iso.function(1.0, spec, np.random.default_rng(0))
    f = out.geometries[0].hfield
    assert (f.nrow, f.ncol) == (50, 100)   # rows along y (10 m), columns along x (20 m), 0.2 m each


def test_level_rule():
    S = {"up_cmd": torch.tensor([6.0, 6.0, 0.0, 0.0, 30.0, 6.0]),
         "up_done": torch.tensor([3.5, 1.0, 0.0, 0.0, 5.5, 2.0]),
         "still_time": torch.tensor([0.0, 0.0, 4.0, 4.0, 0.0, 0.0]),
         "still_drift": torch.tensor([0.0, 0.0, 0.3, 1.5, 0.0, 0.0])}
    up, down = rt.ramp_level_moves(S, 2.0, 10.0, 0.5, 0.25, 3.0, 0.5, 1.0)
    assert up.tolist() == [True, False, True, False, True, False]
    assert down.tolist() == [False, True, False, True, False, False]


def test_remap_levels_keeps_angle():
    lv = torch.tensor([9, 4, 9, 0])
    ty = torch.tensor([1, 1, 0, 1])
    t15, t33 = math.tan(math.radians(15)), math.tan(math.radians(33))
    out = remap_levels_by_tan(lv, ty, [0.0, t15], [0.0, t33], 10)
    assert out.tolist() == [3, 1, 9, 0]   # column 0 (not a slope) untouched
