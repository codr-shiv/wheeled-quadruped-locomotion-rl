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
