"""Env-free checks of the MUJICA modules (run: python -m pytest tests/test_mujica.py)."""

import io

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.mujica.networks import (
    HistoryReshaper,
    MujicaActor,
    SkillSelectorNet,
    SwAVLoss,
    sinkhorn_knopp,
)
from xterra_loco.mjlab.rl.mujica.symmetry import MirrorOperator

TERMS = ["command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "pose_commands"]
DIMS = [3, 3, 3, 16, 16, 16, 3]
H = 6
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}


def _term_major(frames: torch.Tensor) -> torch.Tensor:
    b = frames.shape[0]
    out, off = [], 0
    for w in DIMS:
        out.append(frames[:, :, off : off + w].reshape(b, H * w))
        off += w
    return torch.cat(out, -1)


def _actor(skills: int = 2) -> tuple[MujicaActor, TensorDict]:
    flat = _term_major(torch.randn(4, H, sum(DIMS)))
    g = {"actor": flat}
    if skills > 1:
        g["skill"] = torch.nn.functional.one_hot(torch.zeros(4, dtype=torch.long), skills).float()
    obs = TensorDict(g, batch_size=[4])
    a = MujicaActor(obs, 16, term_dims=DIMS, history_length=H, skill_group="skill" if skills > 1 else None,
                    num_skills=skills, distribution_cfg=DIST)
    return a, obs


def test_history_reshaper_is_exact():
    frames = torch.randn(3, H, sum(DIMS))
    assert torch.equal(HistoryReshaper(DIMS, H)(_term_major(frames)), frames)


def test_export_matches_eager_and_is_stateless():
    a, obs = _actor()
    ts = torch.jit.script(a.as_jit(skill_index=0))
    ref = a.action_mean(obs)
    assert torch.allclose(ts(obs["actor"]), ref, atol=1e-6)
    assert torch.allclose(ts(obs["actor"]), ts(obs["actor"]))  # no state between calls
    buf = io.BytesIO(); torch.jit.save(ts, buf); buf.seek(0)
    assert torch.allclose(torch.jit.load(buf)(obs["actor"]), ref, atol=1e-6)


def test_rebuild_from_meta_and_selector_export():
    a, obs = _actor()
    b = MujicaActor.from_meta(a.export_meta)
    b.load_state_dict(a.state_dict())
    assert torch.allclose(b.action_mean(obs), a.action_mean(obs))
    sel = SkillSelectorNet(obs["actor"].shape[1], 2)
    assert torch.jit.script(a.as_jit(selector=sel))(obs["actor"]).shape == (4, 16)


def test_mirror_is_involution_and_flips_the_right_signs():
    m = MirrorOperator(TERMS, DIMS, H)
    x = torch.randn(5, sum(DIMS) * H)
    assert torch.allclose(m.obs(m.obs(x)), x)
    a = torch.randn(5, 16)
    assert torch.allclose(m.actions(m.actions(a)), a)
    # command (vx, vy, wz) -> (vx, -vy, -wz) in every frame
    cmd = torch.tensor([[1.0, 0.5, 0.3]]).repeat(1, H)
    x = torch.zeros(1, sum(DIMS) * H); x[:, : 3 * H] = cmd
    assert torch.allclose(m.obs(x)[:, : 3 * H], torch.tensor([[1.0, -0.5, -0.3]]).repeat(1, H))
    # FL hip action mirrors to FR hip with flipped sign; thigh/calf/wheel keep sign
    a = torch.zeros(1, 16); a[0, 0:4] = torch.tensor([0.2, 0.3, -0.4, 5.0])
    ma = m.actions(a)
    assert torch.allclose(ma[0, 4:8], torch.tensor([-0.2, 0.3, -0.4, 5.0])) and torch.all(ma[0, 0:4] == 0)


def test_sinkhorn_and_swav():
    q = sinkhorn_knopp(torch.randn(64, 32))
    assert torch.allclose(q.sum(-1), torch.ones(64), atol=1e-4)
    sw = SwAVLoss(16, 32)
    z = torch.nn.functional.normalize(torch.randn(64, 16), dim=-1)
    same, diff = sw(z, z), sw(z, torch.nn.functional.normalize(torch.randn(64, 16), dim=-1))
    assert torch.isfinite(same) and torch.isfinite(diff)


def _fake_env(wheel_angle: float):
    """Minimal env stand-in: 1 env, zero command, legs at default, wheels rotated."""
    from types import SimpleNamespace as NS

    names = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
    q0 = torch.zeros(1, 16)
    q = q0.clone()
    q[:, 3::4] = wheel_angle  # accumulated wheel rotation
    data = NS(joint_pos=q, default_joint_pos=q0,
              soft_joint_pos_limits=torch.stack([torch.full((1, 16), -3.0), torch.full((1, 16), 3.0)], -1),
              projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]))
    robot = NS(joint_names=names, data=data)
    cmd = NS(get_command=lambda name: torch.zeros(1, 3))
    return NS(scene={"robot": robot}, command_manager=cmd, device="cpu", num_envs=1)


def test_posture_terms_ignore_wheel_rotation():
    """Regression: a default SceneEntityCfg selector is unresolved (= all 16 joints),
    which once put accumulated wheel angles into the zero-command posture penalty
    and taught the policy never to turn its wheels."""
    from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj

    for fn in (mj.zero_command_stance_l2,):
        assert float(fn(_fake_env(0.0), command_name="twist")) == 0.0
        assert float(fn(_fake_env(500.0), command_name="twist")) == 0.0
    assert float(mj.stand_pose_exp(_fake_env(500.0))) == 1.0
    assert float(mj.cost_joint_limits(_fake_env(500.0))) == 0.0


def test_left_right_symmetry_reward():
    """Mirrored legs (hip opposite, thigh/calf equal) score 0; wheel angle ignored."""
    from types import SimpleNamespace as NS

    from xterra_loco.mjlab.tasks.velocity.mdp import mujica as mj

    names = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]

    def env(q, cmd):
        d = NS(joint_pos=q, default_joint_pos=torch.zeros(1, 16))
        return NS(scene={"robot": NS(joint_names=names, data=d)}, device="cpu", num_envs=1,
                  command_manager=NS(get_command=lambda n: torch.tensor([cmd])))

    sym = torch.zeros(1, 16)
    sym[0, [0, 4]] = torch.tensor([0.1, -0.1]); sym[0, [1, 5]] = 0.4; sym[0, [2, 6]] = -0.3; sym[0, 3] = 50.0
    assert float(mj.left_right_symmetry_l2(env(sym, [3.0, 0.0, 0.0]), "twist")) == 0.0
    asym = sym.clone(); asym[0, 5] = -0.2
    assert abs(float(mj.left_right_symmetry_l2(env(asym, [3.0, 0.0, 0.0]), "twist")) - 0.36) < 1e-5
    assert float(mj.left_right_symmetry_l2(env(asym, [3.0, 0.0, 1.0]), "twist")) == 0.0  # turning: off
