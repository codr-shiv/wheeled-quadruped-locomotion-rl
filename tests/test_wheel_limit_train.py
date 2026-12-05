"""Unit tests for the wheel max-speed adaptation schedule, dynamic gates, and configs."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import yaml

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import e2e_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6

REPO = Path(__file__).resolve().parents[1]


class TestWheelAdaptMath(unittest.TestCase):
    def test_damping_and_vnl_match_equilibrium(self):
        self.assertEqual(C.WHEEL_MAX_SPEED, 35.0)
        self.assertEqual(C.WHEEL_NO_LOAD_SPEED, 38.85)
        self.assertAlmostEqual(C.WHEEL_ROLL_LIMIT, 3.01, places=6)
        self.assertAlmostEqual(C.WHEEL_JOINT_DAMPING, 0.0339, places=4)
        self.assertEqual(C.DHAV1W_WHEEL_VEL_LIMIT, 45.0)
        self.assertEqual(C.HIP_NO_LOAD_SPEED, 24.3)
        self.assertEqual(C.KNEE_NO_LOAD_SPEED, 12.15)
        for wmax in (33.0, 34.0, 35.0):
            bw = s6.wheel_damping_for_wmax(wmax)
            tau_motor = C.WHEEL_SATURATION_EFFORT * (1.0 - wmax / C.WHEEL_NO_LOAD_SPEED)
            tau_loss = C.WHEEL_JOINT_FRICTIONLOSS + bw * wmax
            self.assertAlmostEqual(tau_motor, tau_loss, places=6)

            vnl = s6.wheel_vnl_for_wmax(wmax)
            tau_motor_vnl = C.WHEEL_SATURATION_EFFORT * (1.0 - wmax / vnl)
            tau_loss_nom = C.WHEEL_JOINT_FRICTIONLOSS + C.WHEEL_JOINT_DAMPING * wmax
            self.assertAlmostEqual(tau_motor_vnl, tau_loss_nom, places=6)

        self.assertAlmostEqual(s6.wheel_damping_for_wmax(C.WHEEL_MAX_SPEED), C.WHEEL_JOINT_DAMPING, places=7)

    def test_anneal_band_linear_and_clamped(self):
        lo0, hi0, f0 = s6.wheel_band_at_step(0, steps_per_iter=24, anneal_iters=350)
        self.assertEqual((lo0, hi0, f0), (35.0, 35.0, 0.0))

        lom, him, fm = s6.wheel_band_at_step(175 * 24, steps_per_iter=24, anneal_iters=350)
        self.assertAlmostEqual(fm, 0.5, places=6)
        self.assertAlmostEqual(lom, 34.0, places=6)
        self.assertAlmostEqual(him, 35.0, places=6)

        lo1, hi1, f1 = s6.wheel_band_at_step(450 * 24, steps_per_iter=24, anneal_iters=350)
        self.assertEqual((lo1, hi1, f1), (33.0, 35.0, 1.0))

        # Clamps any caller passing > 35.0 down to WHEEL_MAX_SPEED (35.0).
        lo_c, hi_c, _ = s6.wheel_band_at_step(0, steps_per_iter=24, anneal_iters=100, w_start=40.0, w_lo_end=33.0, w_hi_end=40.0)
        self.assertEqual((lo_c, hi_c), (35.0, 35.0))

    def test_reset_does_not_compound_and_clamps_35(self):
        import types
        import torch

        class _Idx:
            joint_v_adr = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        class _ActCfg:
            target_names_expr = (".*_wheel_joint",)

        class _Act:
            cfg = _ActCfg()
            velocity_limit_motor = torch.full((2, 4), C.WHEEL_NO_LOAD_SPEED)

        class _Robot:
            indexing = _Idx()
            _actuators = [_Act()]

            def find_joints(self, pattern, preserve_order=True):
                return ([0, 1, 2, 3], ["FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint"])

        class _Sim:
            def __init__(self, def_d):
                self._def = def_d
                self.model = types.SimpleNamespace(dof_damping=def_d.unsqueeze(0).repeat(2, 1).clone())

            def get_default_field(self, name):
                assert name == "dof_damping"
                return self._def

        def_d = torch.full((4,), C.WHEEL_JOINT_DAMPING)
        env = types.SimpleNamespace(
            num_envs=2, device="cpu", common_step_counter=2400,
            scene={"robot": _Robot()}, sim=_Sim(def_d),
        )
        reset = s6.wheel_max_speed_reset(types.SimpleNamespace(params={}), env)
        # First without _xt_adr_joint_damping_scale (e.g. ADR set dof_damping once * 1.2)
        env.sim.model.dof_damping[:] = def_d * 1.2
        ids = torch.tensor([0, 1])
        reset(env, ids, mode="damping", steps_per_iter=24, anneal_iters=0, w_start=40.0, w_lo_end=35.0, w_hi_end=35.0)
        first = env.sim.model.dof_damping[:, 0].clone()
        reset(env, ids, mode="damping", steps_per_iter=24, anneal_iters=0, w_start=40.0, w_lo_end=35.0, w_hi_end=35.0)
        second = env.sim.model.dof_damping[:, 0].clone()
        self.assertTrue(torch.allclose(first, second, atol=1e-6))
        self.assertTrue(bool((env._xt_wheel_wmax <= 35.0).all()))
        # Now with explicit ADR scale (1.5x)
        env._xt_adr_joint_damping_scale = torch.tensor([1.5, 0.8])
        reset(env, ids, mode="damping", steps_per_iter=24, anneal_iters=0, w_lo_end=35.0, w_hi_end=35.0)
        self.assertTrue(torch.allclose(env.sim.model.dof_damping[:, 0], torch.tensor([1.5, 0.8]) * C.WHEEL_JOINT_DAMPING, atol=1e-6))


class TestWheelAdaptConfigAndWrapper(unittest.TestCase):
    def test_configs_build_and_wrap_cleanly(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            for name, exp_mode in (("speed6_wheel_m2.yaml", "damping"), ("speed6_sw1.yaml", "mixed")):
                E.CONFIG_PATH = REPO / "configs" / "branches" / name
                cfg = e2e_env_cfg("S4V", play=False)
                self.assertIn("wheel_max_speed", cfg.events)
                self.assertEqual(cfg.events["wheel_max_speed"].params["mode"], exp_mode)
                ev_keys = list(cfg.events)
                self.assertGreater(ev_keys.index("wheel_max_speed"), ev_keys.index("xt_adr_sample"))
                self.assertEqual(list(cfg.rewards)[0], "stumble_reflex")
                from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
                self.assertIs(cfg.rewards["joint_pos_penalty"].func, dt.slope_scaled)
                self.assertIs(cfg.rewards["joint_pos_penalty"].params["inner"], s6.wheel_gate_shift)
                self.assertIs(cfg.rewards["joint_pos_penalty"].params["shift_inner"], dt.joint_pos_penalty_speed)
                self.assertIs(cfg.rewards["stroke_headroom"].func, s6.impact_speed_relax)
                self.assertIs(cfg.rewards["stroke_headroom"].params["inner"], s6.wheel_gate_shift)
                self.assertIs(cfg.rewards["stroke_headroom"].params["shift_inner"], dt.stroke_headroom)
                self.assertAlmostEqual(cfg.rewards["stroke_headroom"].params["relax_v_gate_end"], 2.924, places=5)
                self.assertAlmostEqual(cfg.commands["twist"].acs_floor_end, 2.924, places=5)
            E.CONFIG_PATH = REPO / "configs" / "branches" / "speed6_sw2.yaml"
            sw2 = e2e_env_cfg("S4V", play=False)
            self.assertEqual(sw2.events["wheel_max_speed"].params["anneal_iters"], 0)
            self.assertAlmostEqual(sw2.rewards["track_lin_vel_x_wide"].weight, 5.0, places=6)
            self.assertAlmostEqual(sw2.rewards["track_lin_vel_x_progress"].weight, 3.0, places=6)
            self.assertAlmostEqual(sw2.rewards["stroke_headroom"].weight, 1.5, places=6)
            self.assertAlmostEqual(sw2.rewards["thigh_drive"].weight, 2.0, places=6)
            self.assertAlmostEqual(sw2.rewards["sustained_torque"].params["frac"], 0.56, places=6)
            self.assertAlmostEqual(sw2.rewards["joint_pos_penalty"].params["s_min"], 0.1, places=6)
            self.assertAlmostEqual(sw2.rewards["track_lin_vel_x_exp"].params["k"], 0.8, places=6)
            self.assertAlmostEqual(sw2.rewards["action_rate_l2"].weight, -0.008, places=6)
            self.assertAlmostEqual(sw2.rewards["smoothness_legs"].weight, -0.008, places=6)
        finally:
            E.CONFIG_PATH = old

    def test_wheel_gate_shift_interpolates(self):
        class _DummyEnv:
            _xt_wheel_frac = 0.0

        def _dummy_rew(env, v0=0.0, v_wheel_target=0.0):
            return (v0, v_wheel_target)

        term = yaml.safe_load("weight: 1.0")
        assert term["weight"] == 1.0
        from mjlab.managers.reward_manager import RewardTermCfg

        rcfg = RewardTermCfg(
            func=s6.wheel_gate_shift,
            weight=1.0,
            params={
                "shift_inner": _dummy_rew,
                "wheel_shifts": {"v0": (C.WHEEL_ROLL_LIMIT, 2.924), "v_wheel_target": (3.0, 2.45)},
            },
        )
        env = _DummyEnv()
        w = s6.wheel_gate_shift(rcfg, env)
        self.assertAlmostEqual(w(env)[0], C.WHEEL_ROLL_LIMIT, places=6)
        self.assertAlmostEqual(w(env)[1], 3.0, places=6)
        env._xt_wheel_frac = 0.5
        self.assertAlmostEqual(w(env)[0], 0.5 * (C.WHEEL_ROLL_LIMIT + 2.924), places=6)
        self.assertAlmostEqual(w(env)[1], 2.725, places=6)
        env._xt_wheel_frac = 1.0
        self.assertAlmostEqual(w(env)[0], 2.924, places=6)
        self.assertAlmostEqual(w(env)[1], 2.45, places=6)


if __name__ == "__main__":
    unittest.main()
