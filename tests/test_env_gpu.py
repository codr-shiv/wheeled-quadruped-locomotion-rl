"""WP3 environment on the GPU: one tiny env (16 robots, cuda:0), a few hundred steps, zero actions.

Skipped without a free GPU. Builds ``dhav1w_env_cfg(env_only=True)`` (no rewards / curriculum machine)."""

from __future__ import annotations

import pytest
import torch

from _env_testlib import bare_dhav1w, gpu_free_enough

C = bare_dhav1w()
pytestmark = pytest.mark.skipif(not gpu_free_enough(), reason="needs a free GPU (cuda:0)")
N = 16
DEV = "cuda:0"


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfg import dhav1w_env_cfg

    cfg = dhav1w_env_cfg(env_only=True)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    e.reset()
    yield e
    e.close()


def _step(env, n=1):
    act = torch.zeros(N, 16, device=DEV)
    out = None
    for _ in range(n):
        out = env.step(act)
    return out


def _term_slice(env, group, term):
    """(start, width) of a term's newest frame in a term-major concatenated group."""
    om = env.observation_manager
    names = om.active_terms[group]
    dims = om.group_obs_term_dim[group]
    start = 0
    for nme, d in zip(names, dims):
        w = d[-1] if len(d) == 1 else d[0] * d[1] if len(d) == 2 else int(torch.tensor(d).prod())
        if nme == term:
            return start, w
        start += w
    raise KeyError(term)


def test_shapes_and_stance(env):
    obs = env.observation_manager.compute()
    assert obs["actor"].shape == (N, 60 * C.ACTOR_HISTORY_LEN)
    assert obs["cg_target"].shape == (N, 25)
    assert obs["est_target"].shape == (N, 16)
    _step(env, 5)
    assert env.scene["self_contact"].data.found.sum() == 0, "self contact at the default stance"
    names = env.scene["robot"].body_names
    assert "payload" in names


def test_payload_descriptor_reads_the_payload_body(env):
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as dr

    obs = env.observation_manager.compute()
    s, _ = _term_slice(env, "est_target", "payload")
    kg = dr.payload_state(env)["kg"]
    assert torch.allclose(obs["est_target"][:, s] * 20.0, kg, atol=1e-4)
    pid = dr.payload_body_id(env)
    assert torch.allclose(env.sim.model.body_mass[:, pid], kg)


def test_noise_raw_before_scale_and_gyro_level_per_episode(env):
    from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

    _step(env, 2)
    obs = env.obs_buf["actor"]
    H = C.ACTOR_HISTORY_LEN
    a = env.scene["robot"]
    # term-major: command 3H | base_ang_vel 3H | gravity 3H | joint_pos 16H | joint_vel 16H | ...
    g0 = 3 * H
    gyro = obs[:, g0 + 3 * (H - 1): g0 + 3 * H] / 0.25
    true = env.scene["robot/imu_ang_vel"].data
    st = xo.gyro_noise_state(env)
    err = (gyro - true - st["bias"]).abs()
    assert bool((err <= st["level"].unsqueeze(1) + 1e-4).all())
    jv0 = (3 + 3 + 3 + 16) * H
    jv = obs[:, jv0 + 16 * (H - 1): jv0 + 16 * H] / 0.05
    d = (jv - a.data.joint_vel).abs()
    assert float(d.max()) <= C.NOISE_JOINT_VEL + 1e-3 and float(d.max()) > 0.05   # raw units, then scaled
    crit = env.obs_buf["critic"]
    s, _ = _term_slice(env, "critic", "joint_vel")
    assert torch.allclose(crit[:, s:s + 16] / 0.05, a.data.joint_vel, atol=1e-3)     # critic clean


def test_friction_changes_mid_episode_and_pushes_happen(env):
    fr = env._xt_friction
    fo = env._xt_forces
    mu0 = fr.mu.clone()
    len0 = env.episode_length_buf.clone()
    pushed = torch.zeros(N, dtype=torch.bool, device=DEV)
    for _ in range(250):
        _step(env)
        pushed |= fo.push_active
    same_ep = env.episode_length_buf > len0
    changed = (fr.mu != mu0).any(dim=1)
    assert bool((changed & same_ep & fr.redraw).any()), "no wheel friction re-drawn mid-episode"
    assert not bool((changed & same_ep & ~fr.redraw & ~fr.slippery).any())
    from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

    assert xt_state.get(env, "mu_wheel").shape == (N, 4)
    gids = __import__("xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization", fromlist=["x"]).wheel_geom_ids(env)
    assert torch.allclose(env.sim.model.geom_friction[:, gids, 0], fr.mu)
    assert bool(pushed.any())


def test_off_grid_is_a_time_out(env):
    from xterra_loco.mjlab.terrains.grid import grid_bounds

    a = env.scene["robot"]
    x0, x1, y0, y1 = grid_bounds(env)
    st = a.data.root_link_state_w[0:1].clone() if hasattr(a.data, "root_link_state_w") else None
    pose = torch.cat([a.data.root_link_pos_w[0:1], a.data.root_link_quat_w[0:1]], dim=-1).clone()
    pose[0, 0] = x1 + 5.0
    a.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0], device=DEV))
    _, _, term, to, _ = _step(env)
    assert bool(to[0]) and not bool(term[0])
    del st


def test_nan_is_a_time_out(env):
    a = env.scene["robot"]
    a.data.data.qvel[3, :] = float("nan")
    _, _, term, to, _ = _step(env)
    assert bool(to[3]) and not bool(term[3])
    assert torch.isfinite(env.obs_buf["actor"]).all()
