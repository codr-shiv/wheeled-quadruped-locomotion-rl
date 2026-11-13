"""CPU tests for the two-fold curriculum's pure logic and the shared reward fixes.

    PYTHONPATH=. python -m unittest tests.test_twofold_curriculum -v

No simulator is created: the reward terms are driven with a minimal stub env.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import common_fix_rewards as cfr
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import (
    at_lock, decide_axis, lerp, rho_ceiling, speed_unlocked, unlock_reached,
)


# --------------------------------------------------------------------------- #
# Stub env                                                                    #
# --------------------------------------------------------------------------- #
class _CmdMgr:
    def __init__(self, n):
        self.cmd = torch.zeros(n, 3)
        self.term = SimpleNamespace(command_counter=torch.ones(n, dtype=torch.long))

    def get_command(self, name):
        return self.cmd

    def get_term(self, name):
        return self.term


class _Env(SimpleNamespace):
    def __getitem__(self, key):  # env.scene["robot"]
        return self.robot


def make_env(n=2, dt=0.02):
    data = SimpleNamespace(
        root_link_pos_w=torch.zeros(n, 3),
        heading_w=torch.zeros(n),
        root_link_lin_vel_b=torch.zeros(n, 3),
        root_link_ang_vel_b=torch.zeros(n, 3),
    )
    robot = SimpleNamespace(data=data)
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=dt,
        episode_length_buf=torch.full((n,), 100),
        command_manager=_CmdMgr(n),
    )
    env.scene = _Env(robot=robot)
    return env


# --------------------------------------------------------------------------- #
class RobustFirstTest(unittest.TestCase):
    def test_default_ties_rho_to_speed(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import CurriculumCfg as TwoFoldCurriculumCfg
        tf = TwoFoldCurriculumCfg(rho_first=False, rho_min_cap_x=2.0, rho_full_cap_x=3.4)
        self.assertEqual(rho_ceiling(tf, 1.0), 0.0)
        self.assertAlmostEqual(rho_ceiling(tf, 2.7), 0.5)
        self.assertTrue(speed_unlocked(tf, 3.0, 0.0))

    def test_no_lock_is_unlocked_from_the_start(self):
        """gait_v2: with rho_first off the state starts unlocked (skate lane, terrain rows past 5)."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import CurriculumCfg as TwoFoldCurriculumCfg
        from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import _new_state

        self.assertTrue(_new_state(TwoFoldCurriculumCfg(rho_first=False))["speed_unlocked"])
        self.assertFalse(_new_state(TwoFoldCurriculumCfg(rho_first=True))["speed_unlocked"])
        tf = TwoFoldCurriculumCfg()  # the gait_v2 defaults
        self.assertFalse(tf.rho_first)
        self.assertEqual(rho_ceiling(tf, tf.x_start), 0.0)
        self.assertAlmostEqual(rho_ceiling(tf, 3.5), 0.5)
        self.assertEqual(rho_ceiling(tf, 5.5), 1.0)

    def test_robust_first(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import CurriculumCfg as TwoFoldCurriculumCfg
        tf = TwoFoldCurriculumCfg(rho_first=True, x_step=0.2, rho_full_before_cap_x=2.0, rho_unlock_at=1.0, lock_max_decisions=0)
        self.assertEqual(rho_ceiling(tf, 1.0), 1.0)
        self.assertTrue(speed_unlocked(tf, 1.8, 0.0))  # may still step up to 2.0
        self.assertFalse(speed_unlocked(tf, 1.0 + 5 * 0.2, 0.5))  # float 1.9999999: no step to 2.2
        cap = 1.0
        while speed_unlocked(tf, cap, 0.5):
            cap += tf.x_step
        self.assertAlmostEqual(cap, 2.0)
        self.assertFalse(speed_unlocked(tf, 2.0, 0.95))  # held until full robustness
        self.assertTrue(speed_unlocked(tf, 2.0, 1.0))


class AntiStallTest(unittest.TestCase):
    def cfg(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import CurriculumCfg as TwoFoldCurriculumCfg
        return TwoFoldCurriculumCfg(rho_first=True, x_step=0.2, rho_full_before_cap_x=2.0,
                                    rho_unlock_at=0.8, lock_max_decisions=60)

    def test_unlock_at_rho_08(self):
        tf = self.cfg()
        self.assertFalse(speed_unlocked(tf, 2.0, 0.75))
        self.assertTrue(speed_unlocked(tf, 2.0, 0.8))

    def test_timeout_unlocks(self):
        tf = self.cfg()
        self.assertFalse(speed_unlocked(tf, 2.0, 0.3, locked_decisions=59))
        self.assertTrue(speed_unlocked(tf, 2.0, 0.3, locked_decisions=60))
        self.assertTrue(unlock_reached(tf, 0.0, 60))

    def test_latch_survives_rho_retreat(self):
        tf = self.cfg()
        self.assertTrue(speed_unlocked(tf, 3.0, 0.2, latched=True))

    def test_at_lock(self):
        tf = self.cfg()
        self.assertFalse(at_lock(tf, 1.6))
        self.assertTrue(at_lock(tf, 1.0 + 5 * 0.2))  # float 1.9999999 counts as at the lock

    def test_simulated_stall_unlocks(self):
        # rho never rises: the lock must still open after lock_max_decisions decisions.
        tf = self.cfg()
        cap, st = 1.0, {"speed_unlocked": False, "locked_decisions": 0}
        for _ in range(200):
            if not st["speed_unlocked"] and at_lock(tf, cap):
                st["locked_decisions"] += 1
                if unlock_reached(tf, 0.1, st["locked_decisions"]):
                    st["speed_unlocked"] = True
            if speed_unlocked(tf, cap, 0.1, st["speed_unlocked"], st["locked_decisions"]):
                cap = min(cap + tf.x_step, tf.x_limit)
        self.assertTrue(st["speed_unlocked"])
        self.assertEqual(st["locked_decisions"], 60)
        self.assertAlmostEqual(cap, tf.x_limit)


class DecideAxisTest(unittest.TestCase):
    kw = dict(start=1.0, limit=6.0, step=0.2, passes_needed=2, min_cnt=100,
              up_rel=0.2, up_abs=0.15, down_rel=0.35, down_abs=0.30)

    def test_waits_without_evidence(self):
        cap, streak, st = decide_axis(2.0, streak=1, err_sum=0, tgt_sum=0, cnt=10, **self.kw)
        self.assertEqual((cap, streak, st), (2.0, 1, "wait"))

    def test_needs_two_passes(self):
        cap, streak, st = decide_axis(2.0, streak=0, err_sum=10, tgt_sum=200, cnt=100, **self.kw)
        self.assertEqual((cap, streak, st), (2.0, 1, "pass"))
        cap, streak, st = decide_axis(cap, streak=streak, err_sum=10, tgt_sum=200, cnt=100, **self.kw)
        self.assertAlmostEqual(cap, 2.2)
        self.assertEqual((streak, st), (0, "expand"))

    def test_abs_floor_at_low_cap(self):
        # 0.14 m/s error at a 0.5 m/s target is 28% relative but under the 0.15 floor.
        _, _, st = decide_axis(1.0, streak=0, err_sum=14, tgt_sum=50, cnt=100, **self.kw)
        self.assertEqual(st, "pass")

    def test_hold_between_bars(self):
        # 25% error at 3 m/s: above the 20% up bar, below the 35% down bar.
        cap, streak, st = decide_axis(3.0, streak=1, err_sum=75, tgt_sum=300, cnt=100, **self.kw)
        self.assertEqual((cap, streak, st), (3.0, 0, "hold"))

    def test_retreat_and_floor(self):
        cap, _, st = decide_axis(3.0, streak=1, err_sum=120, tgt_sum=300, cnt=100, **self.kw)
        self.assertEqual(st, "retreat")
        self.assertAlmostEqual(cap, 2.8)
        cap, _, _ = decide_axis(1.0, streak=0, err_sum=0, tgt_sum=100, cnt=100,
                                force_retreat=True, **self.kw)
        self.assertEqual(cap, 1.0)  # never below start

    def test_regression_blocks_expansion(self):
        _, streak, st = decide_axis(2.0, streak=1, err_sum=10, tgt_sum=200, cnt=100,
                                    extra_ok=False, **self.kw)
        self.assertEqual((streak, st), (0, "hold"))

    def test_rolling_wall_reasoning(self):
        # Pure rolling (3.44 m/s) still passes at cap 4.2 (top band 3.15-4.2,
        # mean target ~3.7) and fails by cap 5.0 (mean ~4.4).
        def run(mean_tgt):
            err = max(mean_tgt - 3.44, 0.0)
            return decide_axis(4.0, streak=0, err_sum=err * 100, tgt_sum=mean_tgt * 100,
                               cnt=100, **self.kw)[2]
        self.assertEqual(run(3.7), "pass")
        self.assertIn(run(4.4), ("hold", "retreat"))

    def test_limit(self):
        cap, _, _ = decide_axis(5.9, streak=1, err_sum=0, tgt_sum=500, cnt=100, **self.kw)
        self.assertEqual(cap, 6.0)

    def test_lerp(self):
        self.assertAlmostEqual(lerp((0.025, 0.07), 0.0), 0.025)
        self.assertAlmostEqual(lerp((0.025, 0.07), 1.0), 0.07)


class SpeedGateTest(unittest.TestCase):
    def test_scale(self):
        env = make_env(4)
        env.command_manager.cmd[:, 0] = torch.tensor([0.0, 2.5, 2.95, 5.0])
        s = cfr.speed_gate_scale(env, "twist", 2.5, 3.4, 0.9)
        self.assertTrue(torch.allclose(s, torch.tensor([1.0, 1.0, 0.55, 0.1]), atol=1e-5))


class LinearKernelTest(unittest.TestCase):
    def test_percmd_scale(self):
        env = make_env(2)
        env.command_manager.cmd[:, 0] = torch.tensor([0.5, 5.0])
        env.scene.robot.data.root_link_lin_vel_b[:, 0] = torch.tensor([1.5, 4.0])
        r = cfr.track_lin_vel_x_lin_percmd(env, "twist")
        # 1 m/s error: 1 - 1/1.5 at the slow command, 1 - 1/6 at 5 m/s.
        self.assertTrue(torch.allclose(r, torch.tensor([1 - 1 / 1.5, 1 - 1 / 6.0]), atol=1e-5))

    def test_yaw_lin(self):
        env = make_env(1)
        env.command_manager.cmd[0, 2] = 1.0
        env.scene.robot.data.root_link_ang_vel_b[0, 2] = 0.25
        self.assertAlmostEqual(float(cfr.track_ang_vel_z_lin(env, "twist", 1.0)), 0.25, places=5)


class ProgressTest(unittest.TestCase):
    def _drive(self, env, speeds_cmd, v, steps):
        out = []
        for c in speeds_cmd[:steps]:
            env.command_manager.cmd[:, 0] = c
            env.scene.robot.data.root_link_pos_w[:, 0] += v * env.step_dt
            out.append(cfr.directional_progress_segmented(
                env, "twist", command_threshold=0.1, max_progress_rate=6.0))
        return out

    def test_ramped_command_still_pays(self):
        """The original detects a new leg on ANY command change; under a ramp that
        zeroes progress every step. The segmented version must keep paying."""
        env = make_env(1)
        ramp = [0.2 + 0.04 * i for i in range(50)]  # 0.2 -> 2.16 m/s
        out = self._drive(env, ramp, v=1.0, steps=50)
        paid = torch.stack(out[5:]).squeeze(-1)
        expect = torch.tensor([min(1.0, c) for c in ramp[5:]])  # min(rate, |cmd|)
        self.assertTrue(torch.allclose(paid, expect, atol=1e-4), paid)

        # The original term really does pay nothing under the same ramp.
        from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
        env = make_env(1)
        orig = []
        for c in ramp:
            env.command_manager.cmd[:, 0] = c
            env.scene.robot.data.root_link_pos_w[:, 0] += 1.0 * env.step_dt
            orig.append(float(gpr.directional_progress(env, "twist", 0.1, 6.0)))
        self.assertEqual(max(orig), 0.0)

    def test_capped_to_command(self):
        env = make_env(1)
        out = self._drive(env, [0.5] * 30, v=2.0, steps=30)
        self.assertAlmostEqual(float(out[-1]), 0.5, places=4)  # not 2.0

    def test_new_segment_resets_ledger(self):
        env = make_env(1)
        self._drive(env, [1.0] * 20, v=1.0, steps=20)
        env.command_manager.term.command_counter += 1  # resample
        out = cfr.directional_progress_segmented(env, "twist", 0.1, 6.0)
        self.assertEqual(float(out), 0.0)  # the boundary step is dropped

    def test_reversal_through_zero(self):
        """Command ramps 1 -> -1 while the robot reverses; after the zero
        crossing the reverse progress must be paid without re-earning the
        forward ledger."""
        env = make_env(1)
        self._drive(env, [1.0] * 20, v=1.0, steps=20)
        cmds = [1.0 - 0.08 * i for i in range(26)]  # crosses zero at i=12.5
        vs = [1.0 - 0.08 * i for i in range(26)]
        out = []
        for c, v in zip(cmds, vs):
            env.command_manager.cmd[:, 0] = c
            env.scene.robot.data.root_link_pos_w[:, 0] += v * env.step_dt
            out.append(float(cfr.directional_progress_segmented(env, "twist", 0.1, 6.0)))
        self.assertGreater(out[-1], 0.5)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- #
# Command generator, driven by a stub robot (first-order lag, rolling cap)    #
# --------------------------------------------------------------------------- #
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import (  # noqa: E402
    CurriculumCfg as TwoFoldCurriculumCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.twofold_commands import (  # noqa: E402
    TwoFoldVelocityCommand,
    TwoFoldVelocityCommandCfg,
)


class _PoseTerm:
    def __init__(self, n):
        self.pose_command_b = torch.ones(n, 3)


class _StubCmdMgr:
    def __init__(self, n):
        self.pose = _PoseTerm(n)

    def get_term(self, name):
        if name == "base_pose":
            return self.pose
        raise KeyError(name)


def make_command(n=512, cap=(4.0, 0.5, 1.0), **tf_kw):
    torch.manual_seed(0)
    data = SimpleNamespace(
        root_link_lin_vel_b=torch.zeros(n, 3),
        root_link_ang_vel_b=torch.zeros(n, 3),
        heading_w=torch.zeros(n),
        root_link_pos_w=torch.zeros(n, 3),
        root_link_lin_vel_w=torch.zeros(n, 3),
    )
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, command_manager=_StubCmdMgr(n))
    env.scene = _Env(robot=SimpleNamespace(data=data))
    cfg = TwoFoldVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(7.0, 7.0),
        heading_command=False,
        rel_standing_envs=0.15,
        rel_heading_envs=0.0,
        rel_forward_envs=0.2,
        rel_atcap_envs=0.25,
        atcap_band_frac=0.1,
        rel_lowspeed_envs=0.15,
        rel_probe_envs=0.05,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-min(cap[0], 2.0), cap[0]), lin_vel_y=(-cap[1], cap[1]),
            ang_vel_z=(-cap[2], cap[2]), heading=None,
        ),
        twofold=TwoFoldCurriculumCfg(**tf_kw),
    )
    term = TwoFoldVelocityCommand(cfg, env)
    return term, env, data


def step_robot(data, cmd, dt, a_max=2.0, v_max=3.44, tau=0.3):
    """Robot speed chases the command with a lag, a max acceleration and the
    rolling cap (an under-powered robot, to exercise the leash)."""
    vx = data.root_link_lin_vel_b[:, 0]
    want = torch.clamp(cmd[:, 0], -v_max, v_max)
    dv = torch.clamp((want - vx) * dt / tau, -a_max * dt, a_max * dt)
    data.root_link_lin_vel_b[:, 0] = vx + dv
    data.root_link_lin_vel_b[:, 1] = cmd[:, 1]
    data.root_link_ang_vel_b[:, 2] = cmd[:, 2]


class CommandGeneratorTest(unittest.TestCase):
    def run_sim(self, term, data, steps):
        all_ids = torch.arange(term.num_envs)
        term.reset(all_ids)
        hist = []
        for _ in range(steps):
            prev = term.cmd.clone()
            term.compute(0.02)
            step_robot(data, term.cmd, 0.02)
            hist.append((prev, term.cmd.clone(), data.root_link_lin_vel_b[:, 0].clone(),
                         term.target.clone(), term.accel_x.clone()))
        return hist

    def test_invariants(self):
        term, env, data = make_command()
        hist = self.run_sim(term, data, 700)  # two command segments
        cap_x = 4.0
        for prev, cmd, vx, tgt, accel in hist:
            dx = (cmd[:, 0] - prev[:, 0]).abs()
            ramping = (~term.is_dash) & (cmd[:, 0] != tgt[:, 0]) & (prev[:, 0] != 0)
            # Ramp rate never exceeds the sampled acceleration (+ float slack),
            # except where the leash pulled the command down to the robot.
            leash_pull = term.is_leashed & (cmd[:, 0] < prev[:, 0])
            ok = (dx <= accel * 0.02 + 1e-5) | leash_pull | ~ramping
            self.assertTrue(bool(ok.all()))
            # Never beyond the forward cap (probe envs may exceed by <= 0.5).
            self.assertTrue(bool((cmd[:, 0] <= cap_x * 1.2 + 1e-5).all()))
            # Yaw cap at speed.
            yaw_cap = torch.clamp(3.0 / cmd[:, 0].abs().clamp(min=1e-3), min=0.3, max=1.0)
            self.assertTrue(bool((cmd[:, 2].abs() <= yaw_cap + 1e-5).all()))

    def test_leash_bound(self):
        term, env, data = make_command(dash_frac=0.0, leash_frac=1.0)
        all_ids = torch.arange(term.num_envs)
        term.reset(all_ids)
        worst = 0.0
        for _ in range(300):
            term.compute(0.02)
            vx = data.root_link_lin_vel_b[:, 0].clone()
            fwd = (term.target[:, 0] > term.cmd[:, 0]) & (term.cmd[:, 0] > 0)
            if fwd.any():
                worst = max(worst, float((term.cmd[fwd, 0] - vx[fwd]).max()))
            step_robot(data, term.cmd, 0.02)
        self.assertLessEqual(worst, 1.0 + 1e-5)

    def test_dash_lane_is_a_step(self):
        term, env, data = make_command(dash_frac=1.0)
        term.reset(torch.arange(term.num_envs))
        dash = term.is_dash
        self.assertGreater(int(dash.sum()), 0)
        self.assertTrue(bool((term.cmd[dash, 0] >= 0.7 * 4.0 - 1e-5).all()))
        self.assertTrue(bool((term.cmd[dash, 1:] == 0).all()))
        self.assertFalse(bool(term.is_leashed[dash].any()))
        self.assertFalse(bool(term.is_standing_env[dash].any()))

    def test_episode_starts_from_rest(self):
        term, env, data = make_command(dash_frac=0.0)
        term.cmd[:] = 3.0
        term.reset(torch.arange(term.num_envs))
        self.assertTrue(bool((term.cmd == 0).all()))

    def test_standing_ramps_to_zero_and_counts(self):
        term, env, data = make_command(dash_frac=0.0)
        hist = self.run_sim(term, data, 340)
        st = term.is_standing_env
        self.assertTrue(bool((term.cmd[st].abs().sum(dim=1) < 1e-5).all()))
        self.assertGreater(float(term.gate["st_cnt"].sum()), 0)
        del hist

    def test_yaw_delay(self):
        term, env, data = make_command(dash_frac=0.0, delayed_yaw_frac=1.0)
        term.reset(torch.arange(term.num_envs))
        delayed = (term.yaw_delay > 0) & (term.target[:, 2].abs() > 0.2)
        self.assertGreater(int(delayed.sum()), 0)
        for _ in range(25):  # 0.5 s < the 1 s minimum delay
            term.compute(0.02)
        self.assertTrue(bool((term.cmd[delayed, 2] == 0).all()))

    def test_gate_judges_unreachable_target(self):
        """A 4 m/s target the 3.44 m/s robot cannot reach must show up as error."""
        term, env, data = make_command(dash_frac=1.0)
        self.run_sim(term, data, 340)
        g = term.gate
        cnt = float(g["hi_cnt"].sum())
        self.assertGreater(cnt, 0)
        mean_err = float(g["hi_err"].sum()) / cnt
        mean_tgt = float(g["hi_tgt"].sum()) / cnt
        self.assertGreater(mean_err, 0.1)
        self.assertGreater(mean_tgt, 3.0)

    def test_pose_pinned_at_speed(self):
        term, env, data = make_command(dash_frac=1.0)
        term.reset(torch.arange(term.num_envs))
        term.compute(0.02)
        fast = term.cmd[:, 0].abs() > 2.5
        self.assertTrue(bool((env.command_manager.pose.pose_command_b[fast] == 0).all()))
        self.assertTrue(bool((env.command_manager.pose.pose_command_b[~fast & (term.target[:, 0].abs() <= 2.5)] == 1).all()))


class NanGuardTest(unittest.TestCase):
    def test_sanitize_flag_and_reset(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.nan_guard import _make_safe, nonfinite_obs_reset

        env = SimpleNamespace(num_envs=3, device="cpu", common_step_counter=7,
                              episode_length_buf=torch.zeros(3), scene=_Env(robot=None),
                              command_manager=None)

        def obs(env, scale):
            o = torch.ones(3, 2) * scale
            o[1, 0] = float("nan")
            o[2, 1] = float("inf")
            return o

        out = _make_safe(obs, "critic", "x")(env, scale=2.0)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(float(out[1, 0]), 0.0)
        self.assertEqual(float(out[2, 1]), 100.0)
        self.assertEqual(nonfinite_obs_reset(env).tolist(), [False, True, True])
        self.assertEqual(nonfinite_obs_reset(env).tolist(), [False, False, False])  # cleared
        self.assertEqual(env._xt_nonfinite_counts["critic/x"], 2)


class Stage3CapTest(unittest.TestCase):
    """Stage 3: the forward cap steps back when the top band is far short, and can be reset."""

    def test_gate_settings(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        tf = GAIT.curriculum
        self.assertEqual((tf.x_down_rel, tf.x_passes_to_expand, tf.x_up_rel), (0.25, 3, 0.14))

    def test_band_15_to_20_percent_short_holds_and_26_retreats(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        tf = GAIT.curriculum
        kw = dict(start=tf.x_start, limit=tf.x_limit, step=tf.x_step, passes_needed=tf.x_passes_to_expand,
                  min_cnt=10, up_rel=tf.x_up_rel, up_abs=tf.x_up_abs, down_rel=tf.x_down_rel, down_abs=tf.x_down_abs)
        for short, want in ((0.16, "hold"), (0.20, "hold"), (0.26, "retreat")):  # gait_v2b sat at 15-20 %
            cap, _, st = decide_axis(5.5, streak=0, err_sum=short * 5.05 * 100, tgt_sum=5.05 * 100, cnt=100, **kw)
            self.assertEqual(st, want)
            self.assertEqual(cap, 5.25 if want == "retreat" else 5.5)
        cap, streak = 5.0, 0
        for want in ("pass", "pass", "expand"):  # three passes, not two
            cap, streak, st = decide_axis(cap, streak=streak, err_sum=0.12 * 460, tgt_sum=460, cnt=100, **kw)
            self.assertEqual(st, want)
        self.assertEqual(cap, 5.25)

    def test_reset_state_lowers_cap_and_rho_and_clears_the_gate(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from set_curriculum import reset_state
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        st = {"cap_x": 5.5, "cap_y": 0.5, "cap_yaw": 0.5, "rho": 1.0, "speed_unlocked": True, "streak_x": 1,
              "streak_y": 2, "streak_yaw": 0, "sums": {"hi_err": 9.0, "hi_cnt": 3.0}, "eps_hi": 97.0, "falls_hi": 7.0}
        new = reset_state(st, 4.75, GAIT.curriculum)
        self.assertEqual(new["cap_x"], 4.75)
        self.assertAlmostEqual(new["rho"], rho_ceiling(GAIT.curriculum, 4.75))
        self.assertAlmostEqual(new["rho"], 0.8125)
        self.assertEqual((new["streak_x"], new["streak_y"], new["eps_hi"], new["falls_hi"]), (0, 0, 0.0, 0.0))
        self.assertEqual(new["sums"], {"hi_err": 0.0, "hi_cnt": 0.0})
        self.assertEqual((new["cap_y"], new["speed_unlocked"]), (0.5, True))
        self.assertEqual(st["cap_x"], 5.5)  # the input is not modified
        self.assertEqual(reset_state({**st, "rho": 0.5}, 4.75, GAIT.curriculum)["rho"], 0.5)  # never raised


class Stage7TurnCapTest(unittest.TestCase):
    """Stage 7: sideways and yaw caps can be set on a checkpoint; spot turns stay out of the yaw gate."""

    def test_reset_sets_and_clamps_y_and_yaw_caps(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from set_curriculum import reset_state
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        tf = GAIT.curriculum
        st = {"cap_x": 5.25, "cap_y": 0.5, "cap_yaw": 0.5, "rho": 0.9375, "streak_x": 0, "streak_y": 0,
              "streak_yaw": 0, "sums": {}, "eps_hi": 0.0, "falls_hi": 0.0}
        new = reset_state(st, 5.25, tf, cap_y=0.75, cap_yaw=1.0)
        self.assertEqual((new["cap_x"], new["cap_y"], new["cap_yaw"], new["rho"]), (5.25, 0.75, 1.0, 0.9375))
        self.assertEqual(reset_state(st, 5.25, tf)["cap_yaw"], 0.5)  # unchanged by default
        hi = reset_state(st, 5.25, tf, cap_y=9.0, cap_yaw=9.0)
        self.assertEqual((hi["cap_y"], hi["cap_yaw"]), (tf.y_limit, tf.yaw_limit))

    def test_spot_turn_threshold(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        self.assertEqual(GAIT.curriculum.yaw_gate_min_vx, 0.0)  # stage 7 reverted


class Stage4CeilingTest(unittest.TestCase):
    """Stage 4: the forward cap may lead the speed measured in MuJoCo by one step at most."""

    def test_ceiling_from_measured_speed(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT
        from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import ceiling_from_speed

        tf = GAIT.curriculum
        self.assertEqual((tf.x_cap_ceiling, tf.x_cap_lead), (5.0, 0.25))
        for top, want in ((4.59, 4.75), (4.74, 5.0), (4.77, 5.0), (4.87, 5.0), (4.88, 5.25), (5.04, 5.25), (0.2, 1.5), (9.0, 7.5)):
            self.assertAlmostEqual(ceiling_from_speed(tf, top), want)

    def test_file_overrides_config_and_bad_file_falls_back(self):
        import os
        import tempfile

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT
        from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import cap_ceiling

        tf = GAIT.curriculum
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cap_ceiling")
            self.assertEqual(cap_ceiling(tf, p), 5.0)  # no file yet
            for text, want in (("5.25\n", 5.25), ("junk", 5.0), ("", 5.0), ("99", tf.x_limit), ("0.1", tf.x_start)):
                with open(p, "w") as f:
                    f.write(text)
                self.assertEqual(cap_ceiling(tf, p), want)

    def test_cap_cannot_pass_the_ceiling_and_comes_down_to_it(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT

        tf = GAIT.curriculum
        kw = dict(start=tf.x_start, step=tf.x_step, passes_needed=tf.x_passes_to_expand, min_cnt=10,
                  up_rel=tf.x_up_rel, up_abs=tf.x_up_abs, down_rel=tf.x_down_rel, down_abs=tf.x_down_abs)
        cap, streak = 4.75, 0
        for _ in range(12):  # 10 % error, the gait_v2c numbers that took the cap to 5.75
            cap, streak, _s = decide_axis(min(cap, 5.0), limit=5.0, streak=streak, err_sum=0.10 * 440, tgt_sum=440, cnt=100, **kw)
        self.assertEqual(cap, 5.0)
        cap, _, _s = decide_axis(min(5.75, 5.0), limit=5.0, streak=0, err_sum=0.16 * 500, tgt_sum=500, cnt=100, **kw)
        self.assertEqual(cap, 5.0)  # a cap above a lowered ceiling is brought down
