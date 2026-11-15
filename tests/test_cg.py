"""CPU tests for the CG task (CG_IMPLEMENTATION_PLAN.md): physics wrapper, P2 model, caches, mirror, band.

    OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest tests.test_cg -v
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl import cg_physics as cp

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "models/final_weights.pt"


def _model(frames: int = 50):
    from xterra_loco.mjlab.rl.cg_model import CgPredictorWindowRNNModel
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_cg_ppo_runner_cfg

    a = asdict(dhav1w_cg_ppo_runner_cfg().actor)
    for k in ("class_name", "cnn_cfg"):
        a.pop(k, None)
    obs = TensorDict({"actor": torch.zeros(2, 60 * frames)}, batch_size=[2])
    return CgPredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, **a)


def _seq(B=3, T=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, T, 60, generator=g) * 0.3
    s[..., 6:9] = torch.nn.functional.normalize(torch.tensor([0.05, -0.03, -1.0]), dim=0)
    return s


class FkTest(unittest.TestCase):
    def test_hubs_and_cg0_match_mujoco(self):
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
        d = mujoco.MjData(m)
        pw = cp.PhysicsWrapper()
        g = torch.Generator().manual_seed(1)
        for _ in range(50):
            q = torch.tensor(cp.DEFAULT_Q) + torch.randn(16, generator=g) * 0.3
            q[[3, 7, 11, 15]] = 0.0
            q[[0, 4, 8, 12]] = q[[0, 4, 8, 12]].clamp(-0.41, 0.41)
            d.qpos[:] = 0
            d.qpos[2] = 1.0
            d.qpos[3] = 1.0
            for i, leg in enumerate(cp.LEGS):
                for j, jn in enumerate(("hip", "thigh", "calf", "wheel")):
                    d.qpos[m.jnt_qposadr[m.joint(f"{leg}_{jn}_joint").id]] = float(q[4 * i + j])
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            fr = torch.zeros(1, 60)
            fr[0, 6:9] = torch.tensor([0.0, 0.0, -1.0])
            fr[0, 9:25] = q - torch.tensor(cp.DEFAULT_Q)
            feats, *_ = pw.frame_features(fr)
            hubs = feats[0, 20:32].reshape(4, 3) * 0.5
            for i, leg in enumerate(cp.LEGS):
                ref = torch.tensor(d.xpos[m.body(f"{leg}_wheel").id] - d.xpos[m.body("base").id], dtype=torch.float32)
                self.assertLess(float((hubs[i] - ref).norm()), 1e-3)
            cg_ref = torch.tensor(d.subtree_com[m.body("base").id] - d.xpos[m.body("base").id], dtype=torch.float32)
            self.assertLess(float((feats[0, 32:35] * 0.3 - cg_ref).norm()), 1e-3)


class PhysicsTest(unittest.TestCase):
    def test_torchscript_matches(self):
        pw = cp.PhysicsWrapper()
        js = torch.jit.script(pw)
        s = _seq()
        for a, b in zip(pw(s), js(s)):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_dc_motor_clip_is_mjlab(self):
        from mjlab.actuator.dc_actuator import dc_motor_clip as ref

        e = torch.randn(100, 16) * 60
        v = torch.randn(100, 16) * 20
        pw = cp.PhysicsWrapper()
        self.assertTrue(torch.allclose(cp.dc_motor_clip(e, pw.sat, pw.vlim, pw.flim, v),
                                       ref(e, pw.sat, pw.vlim, pw.flim, v)))

    def test_incremental_equals_full(self):
        m = _model()
        s0 = _seq(B=4, T=51, seed=3)
        a = s0[:, :50].contiguous()
        b = s0[:, 1:].contiguous()
        b[2] = _seq(B=1, seed=9)[0]  # env 2 "reset": history does not continue
        m._rc = None
        m._physics_incremental(a)
        inc = m._physics_incremental(b)
        full = m.physics(b)
        for x, y in zip(inc, full):
            self.assertTrue(torch.allclose(x, y, atol=1e-5))


class ModelTest(unittest.TestCase):
    @unittest.skipUnless(CKPT.exists(), "models/final_weights.pt not present")
    def test_11400_unchanged_and_caches(self):
        from xterra_loco.mjlab.rl.predictor import PredictorWindowRNNModel
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_skate10p_ppo_runner_cfg

        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
        new = _model().eval()
        new.load_state_dict(sd)
        a = asdict(dhav1w_skate10p_ppo_runner_cfg().actor)
        for k in ("class_name", "cnn_cfg"):
            a.pop(k, None)
        old = PredictorWindowRNNModel(TensorDict({"actor": torch.zeros(2, 3000)}, batch_size=[2]),
                                      {"actor": ["actor"]}, "actor", 16, **a).eval()
        old.load_state_dict(sd)
        x = torch.cat([s.reshape(5, -1) for s in torch.split(_seq(B=5, seed=4), [3, 3, 3, 16, 16, 16, 3], dim=-1)], 1)
        o = TensorDict({"actor": x}, batch_size=[5])
        with torch.no_grad():
            self.assertTrue(torch.allclose(new(o), old(o), atol=1e-5))
            # PPO head cache path == live path
            seq = new._seq(o)
            cgp = cp.pack_physics(*new.physics(seq))
            hc = new.head_cache(TensorDict({"actor": x, "cgp": cgp}, batch_size=[5]))
            live = new.get_latent(o)
            cached = new.get_latent(TensorDict({"actor": x, "cgh": hc}, batch_size=[5]))
            self.assertTrue(torch.allclose(live, cached, atol=1e-4))
            # export
            jit = torch.jit.script(new.as_jit())
            self.assertTrue(torch.allclose(jit(x), new(o), atol=1e-5))


class MirrorTest(unittest.TestCase):
    def test_new_terms_are_involutions(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import symmetry as sym

        for name, dim in (("cg_label", 24), ("cg_privileged", 23)):
            p, s = sym._term_frame(None, name, dim)
            p, s = torch.tensor(p), torch.tensor(s)
            x = torch.randn(7, dim)
            self.assertTrue(torch.allclose((x[:, p] * s)[:, p] * s, x), name)


class BandTest(unittest.TestCase):
    def test_table_and_interp(self):
        t = json.load(open(REPO / "xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_band_11400.json"))
        b = cp.CgBand(t["v"], t["h_safe"], t["h_limit"], t["h_lo"])
        lo, hs, hl = b(torch.tensor([t["v"][0], t["v"][3], 100.0, 0.0]))
        self.assertAlmostEqual(float(hs[1]), t["h_safe"][3], places=5)
        self.assertAlmostEqual(float(hs[2]), t["h_safe"][-1], places=5)  # held flat beyond the table
        self.assertTrue(bool((hl >= hs).all()) and bool((hs > lo).all()))

    def test_watch_update_rule(self):
        spec = importlib.util.spec_from_file_location("bw", REPO / "scripts/cg_band_watch.py")
        bw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bw)
        old = {"v": [1.0, 2.0, 3.0], "h_safe": [0.50, 0.48, 0.47], "h_limit": [0.55, 0.53, 0.52], "h_lo": 0.24}
        meas = {"v": [1.0, 2.0, 3.0], "measured_safe": [0.60, None, 0.40], "h_limit": [0.65, 0.53, 0.45]}
        new, reg = bw.update_rule(old, meas, [])
        self.assertAlmostEqual(new["h_safe"][1], 0.48)                 # no fit: unchanged
        self.assertLessEqual(new["h_safe"][0] - 0.50, 0.015 + 1e-9)    # step limited
        self.assertTrue(all(a >= b for a, b in zip(new["h_safe"], new["h_safe"][1:])))  # non-increasing
        self.assertTrue(all(l_ >= s + 0.0099 for l_, s in zip(new["h_limit"], new["h_safe"])))


class LabelGateTest(unittest.TestCase):
    """Substep-averaged contact/force labels and the gate scores that read them (15 Nov fix)."""

    def test_substep_average(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.cg_terms import substep_contact

        fh = torch.zeros(1, 4, 4, 3)
        fh[0, 0, :, 2] = -100.0  # FL loaded every substep (sensor reports the reaction: -z)
        fh[0, 1, :2, 2] = -80.0  # FR loaded in 2 of 4 substeps (chatter)
        fh[0, 2, 0, 2] = -0.5  # RL: below the 1 N threshold
        F, frac = substep_contact(fh)
        self.assertEqual(frac[0].tolist(), [1.0, 0.5, 0.0, 0.0])
        self.assertAlmostEqual(float(F[0, 0, 2]), 100.0)  # force ON the wheel, upward
        self.assertAlmostEqual(float(F[0, 1, 2]), 40.0)  # averaged over the step

    def test_scores_skip_chatter_and_scale_by_load(self):
        from xterra_loco.mjlab.rl.cg_model import contact_force_scores

        frac = torch.tensor([[1.0, 0.0, 0.5, 1.0]])
        cont = torch.tensor([[True, False, False, True]])  # the chattering wheel is "wrong" but not scored
        fscale = 56.0
        fn_true = torch.tensor([[250.0, 0.0, 30.0, 20.0]])
        fn_est = torch.tensor([[275.0, 0.0, 30.0, 25.6]])  # 10 % of 250; 5.6 N on 20 N -> / floor 56
        acc, chatter, efn = contact_force_scores(cont, frac, fn_est, fn_true, fscale)
        self.assertAlmostEqual(acc, 1.0)
        self.assertAlmostEqual(chatter, 0.25)
        self.assertAlmostEqual(efn, 0.1, places=5)  # median of [0.10, 0.10]


class HeldCurriculumTest(unittest.TestCase):
    """Warm-up stages hold the caps but must still apply them (15 Nov: they ran at +-1 m/s, rho 0)."""

    def _env(self, phase):
        from types import SimpleNamespace

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TwoFoldCurriculumCfg

        ranges = SimpleNamespace(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5))
        term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges, twofold=TwoFoldCurriculumCfg()))
        params = {"base_inertia": {"t1_range": (-0.025, 0.025), "t2_range": (-0.025, 0.025), "t3_range": (-0.03, 0.1)}}

        def get_term_cfg(name):
            if name not in params:
                raise ValueError(name)
            return SimpleNamespace(params=params[name])

        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda n: term),
            event_manager=SimpleNamespace(get_term_cfg=get_term_cfg),
            _xt_speed_cg={"phase": phase, "ft_iters": 0},
            _xt_speed_twofold={"cap_x": 7.4, "cap_y": 1.0, "cap_yaw": 2.5, "rho": 1.0},
        )
        return env, ranges, params

    def test_held_stage_applies_caps_and_rho(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.cg_terms import twofold_curriculum_staged

        env, r, p = self._env(phase=0)
        out = twofold_curriculum_staged(env, torch.arange(4), command_name="twist", friction_phased=True)
        self.assertEqual(float(out["held"]), 1.0)
        self.assertAlmostEqual(r.lin_vel_x[1], 7.4)
        self.assertEqual(r.lin_vel_y, (-1.0, 1.0))
        self.assertEqual(r.ang_vel_z, (-2.5, 2.5))
        tf = env.command_manager.get_term("twist").cfg.twofold
        self.assertAlmostEqual(p["base_inertia"]["t1_range"][1], tf.com_xy_range[1])  # rho 1 COM band
        self.assertEqual(env._xt_speed_twofold["cap_x"], 7.4)  # nothing decided

    def test_yaw_gate_blocks_expansion(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum import decide_axis

        args = (2.5, 0.5, 4.0, 0.1, 5, 1, 1.0, 10.0, 100.0, 10.0, 0.4, 0.05)
        self.assertEqual(decide_axis(*args, extra_ok=True)[2], "expand")
        cap, streak, status = decide_axis(*args, extra_ok=False)
        self.assertEqual((cap, streak, status), (2.5, 0, "hold"))


class LiveBandTest(unittest.TestCase):
    """Plan 5.5 as built on 15 Nov: table growth, restore-on-launch, guard history."""

    def _bw(self):
        spec = importlib.util.spec_from_file_location("bw2", REPO / "scripts/cg_band_watch.py")
        bw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bw)
        return bw

    def test_table_grows_past_last_speed(self):
        bw = self._bw()
        old = {"v": [1.0, 2.0], "h_safe": [0.50, 0.48], "h_limit": [0.55, 0.53], "h_lo": 0.24}
        meas = {"v": [1.0, 2.0, 7.25, 7.75], "measured_safe": [0.50, 0.48, 0.45, None],
                "h_limit": [0.55, 0.53, 0.50, 0.52]}
        new, _ = bw.update_rule(old, meas, [])
        self.assertEqual(new["v"], [1.0, 2.0, 7.25])  # a bin without a fit is not appended
        self.assertAlmostEqual(new["h_safe"][-1], 0.45)
        self.assertTrue(new["h_limit"][-1] >= new["h_safe"][-1] + 0.0099)
        # an older, shorter table in the guard history must not crash the next update
        new2, _ = bw.update_rule(new, meas, [old, new])
        self.assertEqual(len(new2["v"]), 3)

    def test_restore_uses_the_checkpoint_band_or_seed(self):
        import tempfile

        bw = self._bw()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            band = d / "current.json"
            band.write_text(json.dumps({"v": [1.0], "h_safe": [0.3], "h_limit": [0.4], "version": 9}))
            ck = d / "model_16000.pt"
            torch.save({"actor_state_dict": {"derived.band.v": torch.tensor([0.75, 1.25]),
                                             "derived.band.h_safe": torch.tensor([0.487, 0.456]),
                                             "derived.band.h_limit": torch.tensor([0.556, 0.547]),
                                             "derived.band.h_lo": torch.tensor(0.24)}}, ck)
            t = bw.restore(ck, band)
            self.assertEqual(t["h_safe"], [0.487, 0.456])
            self.assertEqual((t["version"], t["iteration"]), (10, 16000))
            seed = d / "model_11400.pt"
            torch.save({"actor_state_dict": {"mlp.0.weight": torch.zeros(1)}}, seed)
            t = bw.restore(seed, band)
            self.assertAlmostEqual(t["h_safe"][0], 0.5121)  # plan 5.3 table
            self.assertEqual(json.loads(band.read_text())["h_safe"], t["h_safe"])


class NonFiniteStateTest(unittest.TestCase):
    """A single non-finite step must not leave a filter state NaN (15 Nov: env reset loop from 15,825)."""

    def test_accel_filter_recovers(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.cg_terms import accel_filter_step

        dt = 0.02
        ema, prev = torch.zeros(2, 2), torch.zeros(2, 2)
        v = torch.tensor([[1.0, 0.0], [float("nan"), 0.0]])  # env 1 blows up for one step
        ema, prev = accel_filter_step(ema, prev, v, dt, torch.tensor([False, False]))
        self.assertTrue(bool(torch.isfinite(ema).all()) and bool(torch.isfinite(prev).all()))
        self.assertAlmostEqual(float(ema[0, 0]), 0.3 * 1.0 / dt, places=4)
        # a NaN carried in from an older version of the state is cleared too, and a reset zeroes it
        ema = torch.tensor([[float("nan"), 0.0], [5.0, 5.0]])
        ema, prev = accel_filter_step(ema, prev, torch.zeros(2, 2), dt, torch.tensor([False, True]))
        self.assertTrue(bool(torch.isfinite(ema).all()))
        self.assertEqual(ema[1].tolist(), [0.0, 0.0])

    def test_gate_ema_skips_nan(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.cg_terms import rlat_gate_ema

        e = rlat_gate_ema(None, 0.6, 0.1)
        self.assertAlmostEqual(e, 0.6)
        e = rlat_gate_ema(e, float("nan"), 0.1)
        self.assertAlmostEqual(e, 0.6)  # skipped, not poisoned
        self.assertAlmostEqual(rlat_gate_ema(e, 0.8, 0.5), 0.7)
        self.assertAlmostEqual(rlat_gate_ema(float("nan"), 0.5, 0.1), 0.5)  # a poisoned state restarts
        self.assertEqual(rlat_gate_ema(None, float("nan"), 0.1), float("inf"))  # closed until a real sample


if __name__ == "__main__":
    unittest.main()
