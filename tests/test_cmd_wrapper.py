"""WP4: the deploy wrapper (``xterra_loco/deploy/wrapper.py``) and the heading slots (``mdp/heading.py``).

CURRICULUM_PLAN 7.1 (heading error in every segment), 12.4 (clamp, governor, 3 m/s^2 shaper, turn limit, declared
state, reset on a back-filled observation).

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -m pytest tests/test_cmd_wrapper.py -q
"""

from __future__ import annotations

import io

import torch
import torch.nn as nn

from _cmd_common import FakeEnv, cfg, import_mdp

from xterra_loco.deploy.wrapper import (
    WHEEL_SLOT_SIGN,
    WHEEL_SLOTS,
    CommandShaper,
    build_deploy_wrapper,
    shaper_kwargs,
)

C = cfg()
F = C.ACTOR_HISTORY_LEN
SCALE = 0.25          # actor base_ang_vel obs scale (env_cfg)


class Probe(nn.Module):
    """A stand-in actor whose output depends on every input column (so a wrong rewrite shows)."""

    def __init__(self, dim: int = 60 * F) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = nn.Parameter(torch.randn(dim, 16, generator=g) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w


def frame(cmd, gyro_scaled, jv, slots=None) -> torch.Tensor:
    """One 60-d frame per robot: cmd 3 | gyro 3 | gravity 3 | joint_pos 16 | joint_vel 16 | action 16 | pose 3."""
    B = cmd.shape[0]
    jp = torch.zeros(B, 16)
    if slots is not None:
        jp[:, list(WHEEL_SLOTS)] = slots
    grav = torch.tensor([0.0, 0.0, -1.0]).expand(B, 3)
    return torch.cat([cmd, gyro_scaled, grav, jp, jv, torch.zeros(B, 16), torch.zeros(B, 3)], 1)


def term_major(frames: list[torch.Tensor]) -> torch.Tensor:
    """oldest-first list of [B,60] frames -> [B, 60 F] term-major."""
    x = torch.stack(frames, 1)                       # B, F, 60
    out, o = [], 0
    for d in (3, 3, 3, 16, 16, 16, 3):
        out.append(x[:, :, o:o + d].reshape(x.shape[0], -1))
        o += d
    return torch.cat(out, 1)


class History:
    def __init__(self):
        self.frames = None

    def push(self, f: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        if self.frames is None:
            self.frames = [f.clone() for _ in range(F)]
        else:
            self.frames = self.frames[1:] + [f.clone()]
            for i in range(F):
                self.frames[i][reset] = f[reset]
        return term_major(self.frames)


def test_scriptable_and_saveable():
    w = build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE, governor=True)
    s = torch.jit.script(w)
    buf = io.BytesIO()
    torch.jit.save(s, buf)
    buf.seek(0)
    s2 = torch.jit.load(buf)
    x = torch.randn(3, 60 * F)
    assert s2(x).shape == (3, 16)
    assert s2.limits()[:4] == [-2.0, 5.0, C.DEPLOY_VY_MAX, C.DEPLOY_WZ_MAX]


def _episode(B: int, T: int, seed: int, vx_cmd: float = 6.0, wz_cmd: float = 1.5):
    g = torch.Generator().manual_seed(seed)
    cmds, gyros, jvs = [], [], []
    for t in range(T):
        cmds.append(torch.tensor([vx_cmd, 0.9, wz_cmd]).expand(B, 3) + 0.05 * torch.randn(B, 3, generator=g))
        gyros.append(0.3 * torch.randn(B, 3, generator=g) * SCALE)
        jvs.append(torch.randn(B, 16, generator=g))
    return cmds, gyros, jvs


def _run(model, cmds, gyros, jvs, extra=None):
    hist, outs, shaped = History(), [], []
    B = cmds[0].shape[0]
    for t in range(len(cmds)):
        x = hist.push(frame(cmds[t], gyros[t], jvs[t]), torch.full((B,), t == 0))
        outs.append(model(x))
        shaped.append(model.shape(x) if extra else None)
    return outs, shaped


def test_two_episodes_back_to_back_identical_and_reset_on_backfill():
    s = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE))
    cmds, gyros, jvs = _episode(2, 120, seed=1)
    o1, _ = _run(s, cmds, gyros, jvs)
    o2, _ = _run(s, cmds, gyros, jvs)        # same module, state carried over, new back-filled start
    for a, b in zip(o1, o2):
        assert torch.equal(a, b)
    s.reset()
    o3, _ = _run(s, cmds, gyros, jvs)
    for a, b in zip(o1, o3):
        assert torch.equal(a, b)


def test_batch_independent():
    """Each robot's output depends only on its own stream, whatever the others do (and their resets)."""
    s = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE))
    cmds, gyros, jvs = _episode(3, 80, seed=2)
    out_b, _ = _run(s, cmds, gyros, jvs)
    for i in range(3):
        s1 = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE))
        out_1, _ = _run(s1, [c[i:i + 1] for c in cmds], [g[i:i + 1] for g in gyros], [j[i:i + 1] for j in jvs])
        for a, b in zip(out_b, out_1):
            assert torch.allclose(a[i:i + 1], b, atol=1e-6)
    # robot 1 restarts mid-stream: robots 0 and 2 are unaffected
    s2 = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE))
    hist = History()
    for t in range(80):
        reset = torch.tensor([t == 0, t in (0, 40), t == 0])
        x = hist.push(frame(cmds[t], gyros[t], jvs[t]), reset)
        y = s2(x)
        assert torch.allclose(y[[0, 2]], out_b[t][[0, 2]], atol=1e-6)


def test_clamp_shaper_turn_limit_and_every_frame_rewritten():
    w = build_deploy_wrapper(Probe(), vx_max=5.0, gyro_scale=SCALE)
    cmds, gyros, jvs = _episode(1, 200, seed=3, vx_cmd=9.0, wz_cmd=1.8)
    hist = History()
    prev_vx, vx_hist = 0.0, []
    for t in range(200):
        x = hist.push(frame(cmds[t], gyros[t], jvs[t]), torch.tensor([t == 0]))
        y = w.shape(x)
        cmd = y[:, :3 * F].reshape(1, F, 3)
        vx, vy, wz = (float(v) for v in cmd[0, -1])
        assert vx <= 5.0 + 1e-6 and abs(vy) <= C.DEPLOY_VY_MAX + 1e-6
        assert abs(vx - prev_vx) <= C.DEPLOY_ACC * C.STEP_DT + 1e-5             # 3 m/s^2
        lim = min(max(C.TURN_LAT_ACC / max(abs(vx), 1e-6), C.TURN_LIMIT_CLIP[0]), C.DEPLOY_WZ_MAX)
        assert abs(wz) <= lim + 1e-6
        vx_hist.append(vx)
        prev_vx = vx
        # every history frame holds the shaped command of its own step (back-filled at the start)
        ring = [vx_hist[0]] * max(0, F - len(vx_hist)) + vx_hist[-F:]
        assert torch.allclose(cmd[0, :, 0], torch.tensor(ring), atol=1e-6)
        assert bool((cmd[0, :, 1].abs() <= C.DEPLOY_VY_MAX + 1e-6).all())
    assert abs(vx_hist[-1] - 5.0) < 1e-5 and abs(vx_hist[0] - 3.0 * C.STEP_DT) < 1e-6
    # braking at 3 m/s^2 and reverse limited to -min(cap, 2)
    for t in range(200, 400):
        c = torch.tensor([[-9.0, 0.0, 0.0]])
        x = hist.push(frame(c, gyros[t % 200], torch.randn(1, 16)), torch.tensor([False]))
        vx = float(w.shape(x)[0, 3 * F - 3])
        assert abs(vx - prev_vx) <= C.DEPLOY_BRAKE * C.STEP_DT + 1e-5
        prev_vx = vx
    assert abs(prev_vx + min(5.0, C.REVERSE_MAX)) < 1e-5


def test_governor_built_off_by_default_and_works_when_on():
    assert build_deploy_wrapper(Probe(), vx_max=5.0).shaper.governor == bool(C.GOVERNOR)
    sh = CommandShaper(**shaper_kwargs(6.0, governor=True))
    vx, hold, lim = sh.init_state(1, torch.device("cpu"), torch.float32)
    vx = torch.tensor([5.0])
    a = torch.tensor([3.0])
    raw = torch.tensor([[6.0, 0.0, 0.0]])
    v_gov = C.V_ROLL - C.GOVERNOR_BELOW_VROLL
    _, vx, hold, lim = sh.step(raw, vx, hold, lim, torch.tensor([2.0]), a)    # roll rate above 1.5: trigger
    assert abs(float(lim) - v_gov) < 1e-6
    for _ in range(int(C.GOVERNOR_HOLD_S / C.STEP_DT) - 1):
        _, vx, hold, lim = sh.step(raw, vx, hold, lim, torch.tensor([0.0]), a)
        assert abs(float(lim) - v_gov) < 1e-6
    assert abs(float(vx) - v_gov) < 1e-5                                         # braked to the limit at 3 m/s^2
    _, vx, hold, lim = sh.step(raw, vx, hold, lim, torch.tensor([0.0]), a)
    _, vx, hold, lim = sh.step(raw, vx, hold, lim, torch.tensor([0.0]), a)
    assert abs(float(lim) - v_gov - C.GOVERNOR_RELEASE_ACC * C.STEP_DT) < 1e-5     # released at 1.5 m/s^2
    off = CommandShaper(**shaper_kwargs(6.0, governor=False))
    cmd, *_ = off.step(raw, torch.tensor([5.0]), torch.zeros(1), torch.full((1,), 1e3), torch.tensor([9.0]), a)
    assert abs(float(cmd[0, 0]) - 5.06) < 1e-5


def test_heading_slots_training_equals_final_pt():
    """The same gyro / command stream through ``mdp/heading.py`` (training) and the exported wrapper gives the
    same heading error in every wheel slot of every frame, across an episode boundary."""
    heading = import_mdp("heading")
    xt = import_mdp("xt_state")
    B, T = 6, 260
    env = FakeEnv(B, stage="S2", cap_x=3.0)
    g = torch.Generator().manual_seed(5)
    # a wrapper-feasible command stream: |vx| ramps <= 3 m/s^2, |wz| within the turn limit
    vx = torch.zeros(B)
    stream = []
    for t in range(T):
        if t == 150:
            vx = torch.zeros(B)                                               # the next episode starts at rest
        vx = torch.clamp(vx + 0.05 * torch.rand(B, generator=g), max=3.0)
        wz = torch.clamp(torch.sin(torch.tensor(t / 17.0) + torch.arange(B)) * 0.9, -1.0, 1.0)
        wz = torch.where(torch.arange(B) % 3 == 0, torch.zeros(B), wz)         # some straight robots
        stream.append(torch.stack([vx.clone(), torch.zeros(B), wz], 1))
    cur = {"cmd": stream[0]}
    env.command_manager.get_command = lambda name: cur["cmd"]
    level = torch.tensor([0.05, 0.2, 0.05, 0.05, 0.2, 0.05])
    wrapper = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=3.0, gyro_scale=SCALE))
    hist = History()
    for t in range(T):
        if t:
            env.common_step_counter += 1
            env.episode_length_buf += 1
        if t == 150:
            env.episode_length_buf[:] = 0                                     # a new episode for everyone
        cur["cmd"] = stream[t]
        env.data.root_link_ang_vel_b = 0.5 * torch.randn(B, 3, generator=g)
        xt.put(env, "gyro_noise_level", level)
        e = heading.heading_error(env)
        gy = heading.actor_gyro(env)
        slots = heading.heading_slot_values(env)
        reset = env.episode_length_buf == 0
        x = hist.push(frame(cur["cmd"], gy * SCALE, torch.randn(B, 16, generator=g), slots), reset)
        y = wrapper.shape(x)
        assert torch.equal(y[:, :3 * F], x[:, :3 * F]) or torch.allclose(y[:, :3 * F], x[:, :3 * F], atol=1e-5)
        jp = y[:, 9 * F:25 * F].reshape(B, F, 16)[:, :, list(WHEEL_SLOTS)]
        jp_train = x[:, 9 * F:25 * F].reshape(B, F, 16)[:, :, list(WHEEL_SLOTS)]
        assert torch.allclose(jp, jp_train, atol=1e-6), (t, (jp - jp_train).abs().max())
        assert torch.allclose(jp[:, -1], C.HEADING_SLOT_K * e.unsqueeze(1) * torch.tensor(WHEEL_SLOT_SIGN),
                              atol=1e-6)
        if t == 150:
            assert bool((e == 0).all())
    assert float(e.abs().max()) > 0.0 and float(e.abs().max()) <= C.HEADING_SLOT_EMAX + 1e-6


def test_heading_noise_is_per_episode_level_and_biased():
    heading = import_mdp("heading")
    xt = import_mdp("xt_state")
    B = 4000
    env = FakeEnv(B, stage="S1")
    env.command_manager.get_command = lambda name: torch.zeros(B, 3)
    level = torch.where(torch.arange(B) < B // 2, torch.tensor(0.05), torch.tensor(0.2))
    xt.put(env, "gyro_noise_level", level)
    g0 = heading.actor_gyro(env).clone()
    bias = heading.heading_state(env)["bias"].clone()
    assert float(bias.abs().max()) <= C.GYRO_BIAS + 1e-7
    assert float((g0 - bias)[: B // 2].abs().max()) <= 0.05 + 1e-6
    assert float((g0 - bias)[B // 2:].abs().max()) > 0.1
    env.common_step_counter += 1
    env.episode_length_buf += 1
    g1 = heading.actor_gyro(env)
    assert not torch.equal(g0, g1)                                    # fresh noise every step
    assert torch.equal(heading.heading_state(env)["bias"], bias)      # constant bias within the episode


def test_training_wrapper_lanes_equal_exported_wrapper():
    """WP9: the command a full-stick robot is shown in training (the jittered stick through CommandShaper) is
    what final.pt's wrapper makes of the same stick, step for step over an episode."""
    cm = import_mdp("commands")
    env = FakeEnv(3000, stage="S2", cap_x=3.0, cap_y=0.3)
    term = env.build_twist()
    sel = term.full_stick.nonzero().flatten()[:8]
    assert sel.numel() >= 4
    wrapper = torch.jit.script(build_deploy_wrapper(Probe(), vx_max=3.0, gyro_scale=SCALE))
    hist = History()
    g = torch.Generator().manual_seed(9)
    for t in range(int(C.SEGMENT_S / C.STEP_DT) - 5):
        if t:
            env.step()
        raw = cm.apply_jitter(term.target, term.j_abs, term.j_rel)[sel]
        x = hist.push(frame(raw, 0.1 * torch.randn(sel.numel(), 3, generator=g), torch.randn(sel.numel(), 16,
                                                                                          generator=g)),
                      torch.full((sel.numel(),), t == 0))
        y = wrapper.shape(x)
        assert torch.allclose(y[:, 3 * F - 3:3 * F], term.command[sel], atol=1e-5), t
    assert float(term.command[sel, 0].min()) > 2.9
