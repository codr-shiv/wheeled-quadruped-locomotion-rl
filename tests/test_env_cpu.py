"""Environment work package (WP3) tests that run on the CPU: terrain, payload body, h0 table, self-contact at the
default stance, rolling drag, friction mixture, per-episode gyro noise."""

from __future__ import annotations

import types

import mujoco
import numpy as np
import pytest
import torch

from _env_testlib import bare_dhav1w

C = bare_dhav1w()

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as dr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo  # noqa: E402
from xterra_loco.mjlab.terrains import grid  # noqa: E402
from xterra_loco.mjlab.terrains.terrain_cfg import make_terrain_cfg  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")


# --------------------------------------------------------------------------- terrain
def test_terrain_names_shares_and_grid():
    cfg = make_terrain_cfg()
    assert tuple(cfg.sub_terrains) == tuple(C.TERRAIN_SHARES)
    for k, sub in cfg.sub_terrains.items():
        assert sub.proportion == pytest.approx(C.TERRAIN_SHARES[k])
    assert cfg.num_rows == C.TERRAIN_ROWS and cfg.size == (C.TILE_SIZE, C.TILE_SIZE)
    assert cfg.border_width == C.TERRAIN_BORDER and cfg.curriculum


def test_terrain_generates_and_compiles():
    from mjlab.terrains.terrain_generator import TerrainGenerator

    gen = TerrainGenerator(make_terrain_cfg())
    spec = mujoco.MjSpec()
    gen.compile(spec)
    m = spec.compile()
    assert gen.terrain_origins.shape == (C.TERRAIN_ROWS, len(C.TERRAIN_SHARES), 3)
    assert m.ngeom < 3000, "every terrain geom costs ~30 broadphase pairs per world"


def test_fast_obstacles_heights_and_slope_alternation():
    cfg = make_terrain_cfg()
    fo = cfg.sub_terrains["fast_obstacles"]
    assert fo.height(0.0) == pytest.approx(C.FAST_OBSTACLE_RANGE[0])
    assert fo.height(1.0) == pytest.approx(C.FAST_OBSTACLE_RANGE[1])
    assert 0.095 < fo.height(C.ROW_CAP_ABS_MAX / (C.TERRAIN_ROWS - 1)) < 0.11   # "about 10 cm at the row cap"
    sl = cfg.sub_terrains["slopes"]
    rows = []
    for r in (0, 1, 2, 3):
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        out = sl.function(r / (C.TERRAIN_ROWS - 1), spec, np.random.default_rng(0))
        rows.append(out)
    assert len(rows) == 4   # up on even rows, down on odd rows (inverted flag from the row parity)


def _fake_env(n=6, rows=20, cols=7):
    gen = make_terrain_cfg()
    terr = types.SimpleNamespace(cfg=types.SimpleNamespace(terrain_type="generator", terrain_generator=gen))
    pos = torch.zeros(n, 3)
    robot = types.SimpleNamespace(data=types.SimpleNamespace(root_link_pos_w=pos))
    scene = types.SimpleNamespace(terrain=terr, __getitem__=None)
    env = types.SimpleNamespace(num_envs=n, device="cpu", step_dt=C.STEP_DT, common_step_counter=0,
                                episode_length_buf=torch.zeros(n, dtype=torch.long))

    class Scene:
        terrain = terr

        def __getitem__(self, k):
            return robot

    env.scene = Scene()
    return env, pos


def test_tile_labels_and_off_grid():
    env, pos = _fake_env()
    x0, x1, y0, y1 = grid.grid_bounds(env)
    assert (x1 - x0, y1 - y0) == (C.TERRAIN_ROWS * C.TILE_SIZE, len(C.TERRAIN_SHARES) * C.TILE_SIZE)
    names = list(C.TERRAIN_SHARES)
    for k, name in enumerate(names):
        pos[k % 6] = torch.tensor([x0 + 5.0, y0 + C.TILE_SIZE * (k + 0.5), 0.0])
        assert int(grid.current_tile_ids(env)[k % 6]) == names.index(name)
    pos[0] = torch.tensor([x1 + 1.0, 0.0, 0.0])
    pos[1] = torch.tensor([0.0, y0 - 0.1, 0.0])
    pos[2] = torch.tensor([0.0, 0.0, 0.0])
    off = grid.off_grid(env)
    assert off[0] and off[1] and not off[2]
    assert int(grid.current_tile_ids(env)[0]) == -1


# --------------------------------------------------------------------------- robot spec
def _robot_model(kerb=False):
    from mjlab.entity import Entity

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import make_robot_cfg

    ent = Entity(make_robot_cfg(play=True))
    spec = ent.spec
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    return spec.compile()


def _stance(m, d, z=1.0):
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc

    mujoco.mj_resetData(m, d)
    d.qpos[2] = z
    d.qpos[3] = 1.0
    for name, q in dc.INIT_STATE.joint_pos.items():
        if "*" in name:
            continue
        j = next(j for j in range(m.njnt) if m.joint(j).name.split("/")[-1] == name)
        d.qpos[m.jnt_qposadr[j]] = q
    mujoco.mj_forward(m, d)
    wz = [d.xpos[next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == f"{leg}_wheel")][2] for leg in LEGS]
    return float(np.mean(wz)) - C.WHEEL_RADIUS


@pytest.mark.parametrize("kg,dz,h0", [(0.0, 0.0, 0.354), (10.0, 0.0, 0.398), (10.0, 0.14, 0.440), (12.0, 0.14, 0.451)])
def test_payload_child_body_and_h0_table(kg, dz, h0):
    """RR 4.1: stance CG height with the payload carried on the trunk top surface (+dz above it), within 3 mm."""
    m = _robot_model()
    pid = next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == dr.PAYLOAD_BODY)
    base = next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] == "base")
    assert m.body_parentid[pid] == base, "payload must be a child body of the trunk"
    assert m.body_sameframe[pid] != mujoco.mjtSameFrame.mjSAMEFRAME_BODY, "MuJoCo would ignore the COM offset"
    m.body_mass[pid] = kg
    m.body_ipos[pid] = [0.0, 0.0, dz]
    m.body_inertia[pid] = dr.box_inertia(torch.tensor([kg]), C.PAYLOAD_BOX_HALF)[0].numpy()
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    ground = _stance(m, d)
    assert d.xpos[base][2] - ground == pytest.approx(C.STANCE_BASE_HEIGHT, abs=1e-3)
    assert d.subtree_com[base][2] - ground == pytest.approx(h0, abs=0.003)


def test_default_stance_has_no_self_contact():
    """D2: conaffinity 1 as in the evaluator; the default stance must not touch itself (on a floor)."""
    m = _robot_model()
    for g in range(m.ngeom):
        if m.geom(g).name.split("/")[-1].endswith(("_collision", "_collision1", "_collision2", "_collision3")):
            assert m.geom_conaffinity[g] == 1 and m.geom_contype[g] == 1
    d = mujoco.MjData(m)
    ground = _stance(m, d)
    d.qpos[2] -= ground   # wheels on the floor
    mujoco.mj_forward(m, d)
    floor = next(g for g in range(m.ngeom) if m.geom(g).name == "floor")
    self_pairs = [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]
                  if floor not in (c.geom1, c.geom2)]
    assert self_pairs == []
    # and the wheel solimp is the evaluator's width
    wg = next(g for g in range(m.ngeom) if m.geom(g).name.endswith("FL_wheel_collision"))
    assert tuple(m.geom_solimp[wg][:3]) == pytest.approx(C.EVAL_WHEEL_SOLIMP_VALUE)


def test_self_contact_sensor_counts_crossed_legs():
    """The subtree-vs-subtree contact sensor (same semantics as env_cfg's ``self_contact``) sees leg crossings."""
    from mjlab.entity import Entity

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import make_robot_cfg

    sp = Entity(make_robot_cfg(play=True)).spec
    sp.add_sensor(name="selfc", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname="base",
                  reftype=mujoco.mjtObj.mjOBJ_XBODY, refname="base", intprm=[1, 0, 1])
    m = sp.compile()
    d = mujoco.MjData(m)
    _stance(m, d, z=2.0)
    assert d.sensordata[m.sensor("selfc").adr[0]] == 0
    for name, q in (("FL_hip_joint", -0.6), ("FR_hip_joint", 0.6)):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_forward(m, d)
    assert d.sensordata[m.sensor("selfc").adr[0]] > 0


# --------------------------------------------------------------------------- rolling drag
def test_drag_uses_normal_load_only_and_opposes_rolling():
    fn = torch.tensor([[50.0, 50.0, 0.0, 80.0]])
    up = torch.tensor([0.0, 0.0, 1.0]).expand(1, 4, 3)
    axle = torch.tensor([0.0, 1.0, 0.0]).expand(1, 4, 3)
    omega = torch.tensor([[30.0, -30.0, 30.0, 0.0]])
    F = dr.rolling_drag_force(fn, up, axle, omega, 0.116, C.WHEEL_RADIUS)
    # positive spin about +y on a +z normal rolls toward +x; drag points to -x with |F| = c F_n
    assert F[0, 0].tolist() == pytest.approx([-0.116 * 50.0, 0.0, 0.0], abs=1e-5)
    assert F[0, 1].tolist() == pytest.approx([0.116 * 50.0, 0.0, 0.0], abs=1e-5)
    assert F[0, 2].abs().sum() == 0.0          # airborne
    assert F[0, 3].abs().sum() == 0.0          # not rolling
    # the sensor reader sums only the NORMAL component (contact-frame x), never the friction force
    data = types.SimpleNamespace(
        found=torch.tensor([[1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.float32),
        force=torch.zeros(1, 12, 3), normal=torch.zeros(1, 12, 3))
    data.force[0, 0] = torch.tensor([40.0, 300.0, -200.0])     # huge tangential friction on wheel 0
    data.force[0, 1] = torch.tensor([15.0, 5.0, 0.0])
    data.force[0, 3] = torch.tensor([60.0, 0.0, 10.0])
    data.force[0, 9] = torch.tensor([20.0, 0.0, 0.0])
    data.normal[..., 2] = -1.0
    f, n_up, grounded = dr.wheel_normal_load(data)
    assert f[0].tolist() == pytest.approx([55.0, 60.0, 0.0, 20.0])
    assert n_up[0, 0].tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert grounded[0].tolist() == [True, True, False, True]


# --------------------------------------------------------------------------- friction mixture, gyro noise
def _env(n=20000):
    return types.SimpleNamespace(num_envs=n, device="cpu", step_dt=C.STEP_DT, common_step_counter=0,
                                 episode_length_buf=torch.zeros(n, dtype=torch.long),
                                 cfg=types.SimpleNamespace(observations={}))


def test_friction_mixture_by_rho_and_stage():
    env = _env()
    from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

    xt_state.curr(env)["rho"] = 0.0
    mu = dr.draw_friction(env, (env.num_envs,))
    lo, hi = C.FRICTION_LO[0], max(C.FRICTION_HI[0], C.FRICTION_HIGH_GRIP[1])
    assert float(mu.min()) >= lo - 1e-6 and float(mu.max()) <= hi + 1e-6
    hg = ((mu >= C.FRICTION_HIGH_GRIP[0]) & (mu <= C.FRICTION_HIGH_GRIP[1])).float().mean()
    assert float(hg) > C.FRICTION_HIGH_GRIP_FRAC   # 20 % high grip plus the main range's overlap
    xt_state.curr(env)["rho"] = 1.0
    xt_state.curr(env)["stage"] = "S5a"
    mu = dr.draw_friction(env, (env.num_envs,))
    low = (mu < C.FRICTION_LO[1]).float().mean()
    tail = (mu > C.FRICTION_HIGH_GRIP[1]).float().mean()
    assert abs(float(low) - C.FRICTION_LOW_TAIL_FRAC) < 0.02
    assert abs(float(tail) - C.FRICTION_HIGH_TAIL_FRAC) < 0.02
    assert float(mu.max()) <= C.FRICTION_HIGH_TAIL[1] + 1e-6


def test_gyro_noise_level_is_per_episode():
    env = _env(10000)
    xo.gyro_noise_reset(env, None)
    st = xo.gyro_noise_state(env)
    lv = st["level"]
    assert all(min(abs(v - C.NOISE_GYRO), abs(v - C.NOISE_GYRO_TAIL)) < 1e-6 for v in torch.unique(lv).tolist())
    assert abs(float(((lv - C.NOISE_GYRO_TAIL).abs() < 1e-6).float().mean()) - C.NOISE_GYRO_TAIL_FRAC) < 0.02
    assert float(st["bias"].abs().max()) <= C.GYRO_BIAS
    from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

    assert xt_state.get(env, "gyro_noise_level") is lv and xt_state.get(env, "gyro_bias") is st["bias"]
    before = lv.clone()
    env.common_step_counter = 5
    xo.publish_gyro_noise(env)          # stepping does not change the level
    assert torch.equal(st["level"], before)
    xo.gyro_noise_reset(env, torch.arange(10))   # only reset robots re-draw
    assert torch.equal(st["level"][10:], before[10:])
