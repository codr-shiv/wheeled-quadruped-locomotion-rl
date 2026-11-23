"""CPU tests for CG v2 (CG_V2_PLAN.md): leg-gap geometry, virtual skin, trunk clearance, adaptive track
width, thigh share, gait pattern, mirror symmetry, curb terrain, task config. No simulator.

    OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest tests.test_cg_v2 -v
"""

from __future__ import annotations

import types
import unittest

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import cg_v2_terms as v2

# Default-stance knee / wheel-centre positions, base frame (approximate dhav1w FK; x fwd, y left).
KNEE = torch.tensor([[[0.30, 0.152, -0.20], [0.30, -0.152, -0.20], [-0.15, 0.152, -0.20], [-0.15, -0.152, -0.20]]])
WHEEL = torch.tensor([[[0.27, 0.198, -0.35], [0.27, -0.198, -0.35], [-0.27, 0.198, -0.35], [-0.27, -0.198, -0.35]]])
MIRROR_LEGS = [1, 0, 3, 2]  # FL<->FR, RL<->RR
# pair index map under the left/right mirror: same side (0,2)<->(1,3); (0,1),(2,3) fixed; (0,3)<->(1,2)
MIRROR_PAIRS = [1, 0, 2, 3, 5, 4]


def _mirror(x):
    y = x[:, MIRROR_LEGS].clone()
    y[..., 1] = -y[..., 1]
    return y


class TestGaps(unittest.TestCase):
    def test_default_stance_is_far_from_contact(self):
        g = v2.pair_gaps(KNEE, WHEEL)[0]
        self.assertGreater(float(g[:2].min()), 0.30)   # tyre gap ~0.37 m at a 0.54 m wheelbase
        self.assertGreater(float(g[2:].min()), 0.20)
        self.assertEqual(float(v2.skin_penalty(g[None], 0.05, 0.04, 0.04, 3.0)), 0.0)

    def test_same_side_tyres_touching_is_zero_gap(self):
        w = WHEEL.clone()
        k = KNEE.clone()
        w[0, 2, 0] = w[0, 0, 0] - 2 * v2.WHEEL_R  # rear-left wheel tucked under the front-left one
        k[0, 2] = w[0, 2] + torch.tensor([-0.10, 0.0, 0.10])
        k[0, 0] = w[0, 0] + torch.tensor([0.10, 0.0, 0.10])
        g = v2.pair_gaps(k, w)[0]
        self.assertAlmostEqual(float(g[0]), 0.0, places=4)
        self.assertGreater(float(g[1]), 0.30)

    def test_wheel_against_other_calf(self):
        # rear-left wheel pushed against the front-left calf segment, tyres not touching
        k = KNEE.clone()
        w = WHEEL.clone()
        k[0, 0] = torch.tensor([0.30, 0.152, -0.10])
        w[0, 0] = torch.tensor([0.30, 0.198, -0.40])
        w[0, 2] = torch.tensor([0.30 - v2.WHEEL_R - v2.CALF_R - 0.01, 0.198, -0.25])
        g = v2.pair_gaps(k, w)[0]
        self.assertLess(float(g[0]), 0.02)

    def test_virtual_count_and_skin_ramp(self):
        g = torch.tensor([[0.01, 0.30, 0.25, 0.25, 0.25, 0.25], [0.04, 0.30, 0.25, 0.25, 0.25, 0.03]])
        self.assertEqual((g < 0.015).float().sum(-1).tolist(), [1.0, 0.0])
        p = v2.skin_penalty(g, 0.05, 0.04, 0.04, 3.0)
        self.assertAlmostEqual(float(p[0]), 1.0, places=5)        # (0.05 - 0.01) / 0.04 = 1
        self.assertAlmostEqual(float(p[1]), 0.0625 + 0.0625, places=5)
        # stronger than the old barrier at 1.5 cm from tyre contact (old: d_same 0.19 -> 0.0033)
        self.assertGreater(float(v2.skin_penalty(torch.tensor([[0.015] + [0.3] * 5]), 0.05, 0.04, 0.04, 3.0)), 0.7)

    def test_mirror_symmetry(self):
        torch.manual_seed(0)
        k = KNEE + 0.03 * torch.randn(8, 4, 3)
        w = WHEEL + 0.03 * torch.randn(8, 4, 3)
        g = v2.pair_gaps(k, w)
        gm = v2.pair_gaps(_mirror(k), _mirror(w))
        self.assertTrue(torch.allclose(g[:, MIRROR_PAIRS], gm, atol=1e-6))


class TestTrunk(unittest.TestCase):
    def test_clearance_penalty_shape(self):
        c = torch.tensor([0.20, 0.10, 0.07, 0.04, 0.02, 0.0, -0.02])
        p = v2.clearance_penalty(c, 0.10, 0.04, 4.0)
        self.assertEqual(float(p[0]), 0.0)
        self.assertEqual(float(p[1]), 0.0)
        self.assertAlmostEqual(float(p[2]), 0.25, places=5)
        self.assertAlmostEqual(float(p[3]), 1.0, places=5)
        self.assertTrue(bool((p[3:].diff() > 0).all()))           # monotone towards contact
        self.assertGreater(float(p[5] - p[4]), float(p[3] - p[2]))  # steeper near contact

    def test_trunk_points_lowest_is_under_trunk_box(self):
        z = min(p[2] for p in v2._TRUNK_PTS)
        self.assertAlmostEqual(z, -0.107, places=6)


class TestJointsByRole(unittest.TestCase):
    def test_balance_demand(self):
        z = torch.zeros(3)
        d = v2.balance_demand(torch.tensor([0.0, 0.6, 0.0]), z, z, torch.tensor([0.0, 0.0, 7.0]))
        self.assertEqual(d.tolist()[0], 0.0)
        self.assertAlmostEqual(d.tolist()[1], 1.0, places=6)
        self.assertAlmostEqual(d.tolist()[2], 0.4, places=6)   # speed alone: partial widening
        # symmetric in roll direction
        d1 = v2.balance_demand(z, torch.tensor([0.15, -0.15, 0.0]), z, z)
        self.assertAlmostEqual(float(d1[0]), float(d1[1]), places=6)

    def test_width_penalty_prefers_default_when_calm_and_wide_when_needed(self):
        w_def = torch.tensor([[0.395, 0.395]])
        w_wide = torch.tensor([[0.50, 0.50]])
        calm = torch.tensor([0.395])
        need = torch.tensor([0.50])
        self.assertEqual(float(v2.width_penalty(w_def, calm, 0.03, 0.05)), 0.0)
        self.assertGreater(float(v2.width_penalty(w_wide, calm, 0.03, 0.05)), 0.0)  # max width all the time costs
        self.assertEqual(float(v2.width_penalty(w_wide, need, 0.03, 0.05)), 0.0)
        self.assertGreater(float(v2.width_penalty(w_def, need, 0.03, 0.05)), 0.0)

    def test_thigh_share(self):
        s = v2.thigh_share(torch.tensor([-1.0, 0.0, -1.0, 1.0]), torch.tensor([0.0, -1.0, -1.0, -1.0]))
        self.assertAlmostEqual(float(s[0]), 1.0, places=2)
        self.assertAlmostEqual(float(s[1]), 0.0, places=6)
        self.assertAlmostEqual(float(s[2]), 0.5, places=2)
        self.assertAlmostEqual(float(s[3]), 0.0, places=6)  # thigh swinging forward is no share
        mult = 0.6 + 0.8 * s
        self.assertTrue(bool((mult >= 0.6).all() and (mult <= 1.4).all()))


class TestGait(unittest.TestCase):
    def test_pattern_shares(self):
        c = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]],
                         dtype=torch.bool)
        out = v2.gait_pattern(c)
        self.assertAlmostEqual(float(out["gait_n2"]), 4 / 6, places=6)
        self.assertAlmostEqual(float(out["gait2_diag"]), 0.5, places=6)
        self.assertAlmostEqual(float(out["gait2_fore_hind"]), 0.25, places=6)
        self.assertAlmostEqual(float(out["gait2_side"]), 0.25, places=6)
        self.assertAlmostEqual(float(out["duty"]), 12 / 24, places=6)


class TestRamp(unittest.TestCase):
    def test_ramp(self):
        env = types.SimpleNamespace(_xt_speed_cg={"phase": 2, "ft_iters": 250})
        self.assertAlmostEqual(v2.new_terms_ramp(env, 500), 0.5)
        env._xt_speed_cg = {"phase": 1, "ft_iters": 0}
        self.assertEqual(v2.new_terms_ramp(env, 500), 0.0)
        self.assertEqual(v2.new_terms_ramp(types.SimpleNamespace(), 500), 1.0)  # play / eval


class TestCurbTerrain(unittest.TestCase):
    def test_rings_cross_every_heading(self):
        import mujoco
        import numpy as np

        from xterra_loco.mjlab.terrains import CurbRingsTerrainCfg

        cfg = CurbRingsTerrainCfg(height_range=(0.04, 0.14))
        cfg.size = (8.0, 8.0)
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        out = cfg.function(0.5, spec, np.random.default_rng(0))
        bars = out.geometries[1:]
        self.assertGreaterEqual(len(bars), 8)       # at least two rings of four bars
        self.assertEqual(len(bars) % 4, 0)
        h = [2 * g.geom.size[2] for g in bars]
        self.assertTrue(all(0.07 <= x <= 0.11 for x in h))  # 9 cm +-20 % at difficulty 0.5
        self.assertTrue(np.allclose(out.origin, [4.0, 4.0, 0.0]))
        # every bar stays inside the tile
        for g in bars:
            p, s = np.array(g.geom.pos), np.array(g.geom.size)
            self.assertTrue(((p[:2] - s[:2]) >= 0).all() and ((p[:2] + s[:2]) <= 8.0).all())


class TestTaskConfig(unittest.TestCase):
    def test_v2_config(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
        )

        c = dhav1w_highspeed_twofold_cg_v2_env_cfg()
        o = dhav1w_highspeed_twofold_cg_scratch_env_cfg()
        # policy contract unchanged: same observation terms everywhere, same actor history
        for g in o.observations:
            self.assertEqual(list(c.observations[g].terms), list(o.observations[g].terms))
        self.assertEqual(c.observations["actor"].history_length, o.observations["actor"].history_length)
        self.assertEqual(set(c.actions), set(o.actions))
        # existing CG terms keep their weights
        for k in ("cg_band_inside", "cg_band_violation", "tip_margin_lateral", "tip_margin_longitudinal",
                  "load_transfer", "friction_use", "hip_excess", "flat_orientation", "stance_width"):
            self.assertEqual(c.rewards[k].weight, o.rewards[k].weight, k)
        self.assertNotIn("self_collision_barrier", c.rewards)
        self.assertIn("self_collision", c.terminations)       # section 14: back, armed after the ramp
        self.assertEqual(c.terminations["self_collision"].params.get("ramp_iters"), 500)
        self.assertIn("knee_trunk_clearance", c.rewards)
        self.assertEqual(c.rewards["self_collision"].weight, -5.0)
        self.assertIn("curbs", c.scene.terrain.terrain_generator.sub_terrains)
        self.assertAlmostEqual(c.scene.terrain.terrain_generator.sub_terrains["flat"].proportion, 0.40)
        self.assertAlmostEqual(sum(v.proportion for v in c.scene.terrain.terrain_generator.sub_terrains.values()), 1.0)
        self.assertIn("curbs", c.commands["twist"].twofold.gate_exclude_terrains)
        trunk = next(s for s in c.scene.sensors if s.name == "trunk_ground_touch")
        self.assertEqual(len(trunk.primary.pattern), 2)


class _FakeCmd:
    def __init__(self, cmd):
        self.cmd = cmd

    def get_command(self, name):
        return self.cmd


class TestAgilityRelax(unittest.TestCase):
    """Sideways / turn-in-place fix: wheelbase floor and adaptive width back off under vy / wz commands."""

    # commands: straight 1 m/s, stand, spot turn 0.5 rad/s, sideways 0.3 m/s, small turn 0.1 rad/s
    CMD = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.3, 0.0], [0.0, 0.0, 0.1]])

    def _env(self):
        return types.SimpleNamespace(command_manager=_FakeCmd(self.CMD), num_envs=5, device="cpu")

    def _patch(self, axles):
        from xterra_loco.mjlab.tasks.velocity.mdp import skate_rewards as skr
        old = skr._axle_pos_b
        skr._axle_pos_b = lambda env, cfg: axles.expand(5, 4, 3)
        self.addCleanup(setattr, skr, "_axle_pos_b", old)

    def test_wheelbase_floor_off_for_spot_turn_and_sidestep(self):
        w = WHEEL.clone()
        w[0, :2, 0] = 0.115
        w[0, 2:, 0] = -0.115                   # 0.23 m wheelbase: how 34,900 pivots on the spot
        self._patch(w)
        p = v2.wheelbase_floor(self._env(), None, agility_relax=1.0, vy_ref=0.25, wz_ref=0.4)
        self.assertGreater(float(p[0]), 0.0)    # straight driving: still charged
        self.assertGreater(float(p[1]), 0.0)    # standing: still charged
        self.assertEqual(float(p[2]), 0.0)      # spot turn: free
        self.assertEqual(float(p[3]), 0.0)      # sideways: free
        self.assertAlmostEqual(float(p[4]), float(p[0]) * 0.75, places=5)  # 0.1 rad/s: 25 % off
        p0 = v2.wheelbase_floor(self._env(), None, agility_relax=0.0)
        self.assertTrue(bool((p0[:4] > 0).all()))  # relax 0 = the old term

    def test_stance_width_off_for_sidestep(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import cg_terms as cgt
        w = WHEEL.clone()
        w[0, 0, 1], w[0, 1, 1] = 0.265, -0.265  # front track 0.53 m mid-sidestep
        self._patch(w)
        old = cgt.cg_state
        z = torch.zeros(5)
        cgt.cg_state = lambda env: {"r_lat": z, "v_b": torch.zeros(5, 3)}
        self.addCleanup(setattr, cgt, "cg_state", old)
        env = self._env()
        env.scene = {"robot": types.SimpleNamespace(data=types.SimpleNamespace(
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(5, 3),
            root_link_ang_vel_b=torch.zeros(5, 3)))}
        cfg = types.SimpleNamespace(name="robot")
        p = v2.stance_width_adaptive(env, cfg, agility_relax=1.0, vy_ref=0.25, wz_ref=0.4)
        self.assertGreater(float(p[0]), 0.0)
        self.assertEqual(float(p[3]), 0.0)
        self.assertEqual(float(p[2]), 0.0)

    def test_config_wires_relax(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
        )
        import dataclasses

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import CG_V2

        # off by default since round 3 (section 12); the wiring still works when switched on
        c = dhav1w_highspeed_twofold_cg_v2_env_cfg(v2=dataclasses.replace(CG_V2, wheelbase=True, stance_adaptive=True))
        for k in ("wheelbase_floor", "stance_width_adaptive"):
            self.assertEqual(c.rewards[k].params["agility_relax"], 1.0, k)
            self.assertEqual(c.rewards[k].params["vy_ref"], 0.25, k)
            self.assertEqual(c.rewards[k].params["wz_ref"], 0.4, k)


class TestCgOverContacts(unittest.TestCase):
    PTS = torch.tensor([[[0.27, 0.20], [0.27, -0.20], [-0.27, 0.20], [-0.27, -0.20]]])  # FL FR RL RR

    def test_polygon_margin_square(self):
        m = torch.ones(1, 4, dtype=torch.bool)
        self.assertAlmostEqual(float(v2.polygon_margin(self.PTS, m, torch.tensor([[0.0, 0.0]]))), 0.20, places=5)
        self.assertAlmostEqual(float(v2.polygon_margin(self.PTS, m, torch.tensor([[0.0, 0.25]]))), -0.05, places=5)
        self.assertAlmostEqual(float(v2.polygon_margin(self.PTS, m, torch.tensor([[0.30, 0.0]]))), -0.03, places=5)

    def test_polygon_margin_triangle(self):
        m = torch.tensor([[True, True, True, False]])  # RR lifted: triangle FL FR RL
        z = torch.tensor([[-0.10, -0.10]])               # behind-right of the FR-RL diagonal: outside
        self.assertLess(float(v2.polygon_margin(self.PTS, m, z)), 0.0)
        z = torch.tensor([[0.10, 0.10]])                 # front-left of it: inside
        self.assertGreater(float(v2.polygon_margin(self.PTS, m, z)), 0.0)

    def test_mirror_symmetric(self):
        torch.manual_seed(1)
        pts = self.PTS + 0.02 * torch.randn(16, 4, 2)
        m = torch.rand(16, 4) > 0.2
        m[:, :3] = True
        z = 0.1 * torch.randn(16, 2)
        mp = pts[:, MIRROR_LEGS].clone()
        mp[..., 1] = -mp[..., 1]
        zm = z.clone()
        zm[:, 1] = -zm[:, 1]
        self.assertTrue(torch.allclose(v2.polygon_margin(pts, m, z), v2.polygon_margin(mp, m[:, MIRROR_LEGS], zm),
                                       atol=1e-6))

    def test_pair_line(self):
        m = torch.tensor([[True, False, False, True]])  # FL + RR diagonal
        self.assertAlmostEqual(float(v2.pair_line_dist(self.PTS, m, torch.tensor([[0.0, 0.0]]))), 0.0, places=6)
        d = float(v2.pair_line_dist(self.PTS, m, torch.tensor([[0.0, 0.2]])))
        self.assertGreater(d, 0.1)

    def test_penalty_by_contacts(self):
        mg = torch.tensor([0.10, 0.02, -0.03, float("inf"), float("inf"), float("inf")])
        d2 = torch.tensor([0.0, 0.0, 0.0, 0.20, 0.35, 0.50])
        n = torch.tensor([4, 3, 3, 2, 2, 1])
        p = v2.support_penalty(mg, d2, n, 0.02, 0.05, 0.30, 0.10, 0.5)
        self.assertEqual(float(p[0]), 0.0)
        self.assertEqual(float(p[1]), 0.0)
        self.assertAlmostEqual(float(p[2]), 1.0, places=5)   # 5 cm below the 2 cm margin
        self.assertEqual(float(p[3]), 0.0)                   # 34,900's typical gallop pair distance: free
        self.assertAlmostEqual(float(p[4]), 0.5 * 0.25, places=5)
        self.assertEqual(float(p[5]), 0.0)                   # flight / one wheel: no rule

    def test_zmp_shifts_against_acceleration(self):
        s = {"cg_proj": torch.zeros(1, 3), "h": torch.tensor([0.4]), "a_x": torch.tensor([-3.0]),
             "a_y": torch.tensor([0.0])}
        z = v2.zmp_b(s)
        self.assertAlmostEqual(float(z[0, 0]), 0.4 * 3.0 / 9.81, places=5)  # braking moves it forward


class TestRearDrive(unittest.TestCase):
    def test_share_excess(self):
        sh = torch.tensor([0.33, 0.45, 0.60, 0.65])
        p = v2.share_excess(sh, 0.45, 0.15)
        self.assertEqual(float(p[0]), 0.0)                   # 34,900 at 5.8 m/s
        self.assertEqual(float(p[1]), 0.0)
        self.assertAlmostEqual(float(p[2]), 1.0, places=5)
        self.assertGreater(float(p[3]), 1.0)                 # v2 at 7,700

    def test_leg_weights_keep_even_push(self):
        lw = torch.tensor([0.7, 0.7, 1.3, 1.3])
        self.assertAlmostEqual(float(lw.mean()), 1.0, places=6)


class TestNoRegression(unittest.TestCase):
    def test_regressions(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("probe", "scripts/cg_goal_probe.py")
        pr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pr)
        import json
        base = json.loads(__import__("pathlib").Path("xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_goal_baseline_34900.json").read_text())
        same = {k: base[k] for k in pr.REGRESSION_METRICS}
        self.assertEqual(pr.regressions(same, base), [])
        worse = dict(same, top_speed_flat_0kg=base["top_speed_flat_0kg"] * 0.95, vy_ratio_05=0.0, falls=1)
        self.assertEqual(set(pr.regressions(worse, base)), {"top_speed_flat_0kg", "vy_ratio_05", "falls"})
        ok = dict(same, top_speed_flat_0kg=base["top_speed_flat_0kg"] * 0.98)   # within 3 %
        self.assertEqual(pr.regressions(ok, base), [])
        self.assertIsNone(pr.noreg_score(dict(same, regressions=["falls"])))
        self.assertIsNotNone(pr.noreg_score(dict(same, regressions=[])))
        # round 3b: any MuJoCo self-collision is a regression (baseline 0)
        self.assertEqual(base["self_collision_steps"], 0.0)
        self.assertEqual(pr.regressions(dict(same, self_collision_steps=0.004), base), ["self_collision_steps"])
        # section 14: closest pair must not shrink (baseline 2.6 mm, wheel vs wheel in the spot turn)
        self.assertAlmostEqual(base["min_self_clearance_m"], 0.0026, places=4)
        self.assertEqual(pr.regressions(dict(same, min_self_clearance_m=0.0), base), ["min_self_clearance_m"])
        self.assertEqual(pr.regressions(dict(same, min_self_clearance_m=0.03), base), [])


class TestRound2Config(unittest.TestCase):
    def test_round2_wiring_and_no_leak(self):
        import json

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
        )
        from xterra_loco.mjlab.tasks.velocity.mdp import cg_terms as cgt

        c = dhav1w_highspeed_twofold_cg_v2_env_cfg()
        self.assertEqual(cgt.H_LO_OVERRIDE, 0.25)
        self.assertEqual(cgt.FAST_H_LO, 0.25)
        self.assertIn("cg_over_contacts", c.rewards)
        self.assertIn("front_thigh_economy", c.rewards)
        self.assertEqual(tuple(c.rewards["coordinated_stroke"].params["leg_w"]), (0.7, 1.3))
        b = json.loads(__import__("pathlib").Path("xterra_loco/mjlab/tasks/velocity/config/dhav1w/cg_band_v2.json").read_text())
        self.assertEqual(b["h_lo"], 0.25)
        dhav1w_highspeed_twofold_cg_scratch_env_cfg()   # another task in the same process: v2 globals cleared
        self.assertIsNone(cgt.H_LO_OVERRIDE)
        self.assertIsNone(cgt.FAST_LOW_SCALE_CONTACT)


class TestAgilityLane(unittest.TestCase):
    """Round 2b: spot-turn / sidestep practice lane beyond the caps, gate-excluded."""

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
        )

        self.assertAlmostEqual(dhav1w_highspeed_twofold_cg_v2_env_cfg().commands["twist"].twofold.agility_frac, 0.06)
        self.assertEqual(dhav1w_highspeed_twofold_cg_scratch_env_cfg().commands["twist"].twofold.agility_frac, 0.0)

    def _cmd(self, n=4000, frac=1.0):
        from unittest import mock

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TwoFoldCurriculumCfg
        from xterra_loco.mjlab.tasks.velocity.mdp import twofold_commands as tc

        tf = TwoFoldCurriculumCfg()
        tf.agility_frac = frac
        c = object.__new__(tc.TwoFoldVelocityCommand)
        z = lambda: torch.zeros(n)  # noqa: E731
        b = lambda: torch.zeros(n, dtype=torch.bool)  # noqa: E731
        c.__dict__.update(
            cfg=types.SimpleNamespace(twofold=tf, ranges=types.SimpleNamespace(
                lin_vel_x=(-1.0, 3.4), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5))),
            target=torch.zeros(n, 3), cmd=torch.zeros(n, 3), vel_command_b=torch.zeros(n, 3),
            vel_command_w=torch.zeros(n, 3), accel_x=z(), accel_yaw=z(), yaw_delay=z(), settle_left=z(),
            is_leashed=b(), is_dash=b(), is_skate_env=b(), is_fullstick_env=b(), is_agility_env=b(),
            _episode_start=b(), is_standing_env=b(), is_probe_env=b(), probe_axis=torch.zeros(n, dtype=torch.long),
            is_lowspeed_env=b(), is_atcap_env=b(), _pose_term=None,
            robot=types.SimpleNamespace(data=types.SimpleNamespace(root_link_lin_vel_b=torch.zeros(n, 3))),
            _env=types.SimpleNamespace(step_dt=0.02, num_envs=n, device="cpu"),
        )
        p1 = mock.patch.object(tc.XTerraVelocityCommand, "_resample_command", lambda self, ids: None)
        p2 = mock.patch.object(tc.XTerraVelocityCommand, "_update_command", lambda self: None)
        p3 = mock.patch.object(tc.TwoFoldVelocityCommand, "_pin_pose_at_speed", lambda self: None)
        return c, tf, (p1, p2, p3)

    def test_lane_targets_beyond_caps_and_unclamped(self):
        c, tf, patches = self._cmd()
        n = c.num_envs
        for p in patches:
            p.start()
        try:
            c._resample_command(torch.arange(n))
            ag = c.is_agility_env
            self.assertGreater(ag.float().mean().item(), 0.95)
            self.assertTrue(c.is_probe_env[ag].all())          # gate-excluded
            t = c.target[ag]
            yaw = t[:, 2] != 0
            self.assertTrue((t[yaw, 0] == 0).all() and (t[yaw, 1] == 0).all())
            self.assertTrue((t[~yaw, 0] == 0).all() and (t[~yaw, 2] == 0).all())
            self.assertGreater(t[:, 2].abs().max().item(), 1.5)  # beyond cap_yaw 0.5
            self.assertTrue((c.yaw_delay[ag] == 0).all())
            for _ in range(150):                                 # ramp to target (3 s)
                c._update_command()
            m = c.cmd[ag]
            self.assertGreater(m[:, 2].abs().max().item(), 1.5)  # the cap clamp does not apply
            self.assertLessEqual(m[:, 2].abs().max().item(), tf.agility_wz_range[1] + 1e-6)
            self.assertLessEqual(m[:, 1].abs().max().item(), tf.agility_vy_range[1] + 1e-6)
        finally:
            for p in patches:
                p.stop()

    def test_off_by_default_keeps_cap(self):
        c, tf, patches = self._cmd(frac=0.0)
        for p in patches:
            p.start()
        try:
            c._resample_command(torch.arange(c.num_envs))
            self.assertFalse(c.is_agility_env.any())
            c.target[:, 2] = 2.0
            for _ in range(150):
                c._update_command()
            self.assertLessEqual(c.cmd[:, 2].abs().max().item(), 0.5 + 1e-6)
        finally:
            for p in patches:
                p.stop()


class TestSkidSteer(unittest.TestCase):
    """Round 2c: opposite-sign wheel action shaping for spot turns (section 11)."""

    def f(self, diff, wz_cmd, wz=0.0, vx=0.0):
        t = lambda x: torch.tensor([float(x)])  # noqa: E731
        return float(v2.spot_turn_differential(t(diff), t(wz_cmd), t(wz), t(vx))[0])

    def test_target_matches_sweep(self):
        # +-12 rad/s per side gave 1.0 rad/s in the scripted sweep -> 12.5/5 = 2.5 action units
        self.assertAlmostEqual(float(v2.skid_target_action(torch.tensor(1.0))), 2.5, places=6)

    def test_linear_inside_deadzone_and_capped(self):
        tgt = float(v2.skid_target_action(torch.tensor(1.0)))
        self.assertAlmostEqual(self.f(0.25 * tgt, 1.0), 0.25, places=5)   # small differential already pays
        self.assertAlmostEqual(self.f(0.5 * tgt, 1.0), 0.5, places=5)
        self.assertAlmostEqual(self.f(3.0 * tgt, 1.0), 1.0, places=5)     # no incentive to over-spin

    def test_direction_and_gates(self):
        self.assertEqual(self.f(-2.0, 1.0), 0.0)            # wrong direction
        self.assertGreater(self.f(-2.0, -1.0), 0.7)          # negative yaw needs left forward
        self.assertEqual(self.f(2.0, 1.0, vx=1.0), 0.0)      # not a spot command
        self.assertEqual(self.f(2.0, 0.1), 0.0)              # yaw too small
        self.assertEqual(self.f(2.0, 1.0, wz=1.0), 0.0)      # turn achieved: no effect
        self.assertAlmostEqual(self.f(10.0, 1.0, wz=0.5), 0.5, places=5)  # half achieved

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
        )

        # section 16: off by default (identically 0 once turning works); still wires when switched on
        import dataclasses

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import CG_V2
        self.assertNotIn("skid_steer_shaping", dhav1w_highspeed_twofold_cg_v2_env_cfg().rewards)
        r = dhav1w_highspeed_twofold_cg_v2_env_cfg(v2=dataclasses.replace(CG_V2, skid_steer_shaping=True)).rewards["skid_steer_shaping"]
        self.assertGreater(r.weight, 0.0)
        self.assertNotIn("skid_steer_shaping", dhav1w_highspeed_twofold_cg_scratch_env_cfg().rewards)
        self.assertEqual(v2.WHEEL_ACT_COLS, (3, 7, 11, 15))


class TestRound3FineTune(unittest.TestCase):
    """Round 3 (section 12): fine-tune 34,900; harmful terms off; ramp from the warm start."""

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_v2_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_ft_env_cfg,
        )

        ft, sc = dhav1w_highspeed_twofold_cg_v2_ft_env_cfg(), dhav1w_highspeed_twofold_cg_v2_env_cfg()
        self.assertTrue(ft.xt_v2_ramp_from_start)
        self.assertFalse(sc.xt_v2_ramp_from_start)
        for c in (ft, sc):
            self.assertNotIn("wheelbase_floor", c.rewards)
            self.assertNotIn("stance_width_adaptive", c.rewards)
            for k in ("cg_over_contacts", "front_thigh_economy", "self_collision_skin"):
                self.assertIn(k, c.rewards)
        import copy
        self.assertTrue(copy.deepcopy(ft).xt_v2_ramp_from_start)

    def _env(self, flag, ft):
        return types.SimpleNamespace(cfg=types.SimpleNamespace(xt_v2_ramp_from_start=flag),
                                     _xt_speed_cg={"phase": 2, "ft_iters": ft})

    def test_ramp_from_warm_start(self):
        e = self._env(True, 34917)
        self.assertEqual(v2.new_terms_ramp(e, 500), 0.0)          # starts at 0, not 1
        self.assertEqual(e._xt_speed_v2ramp, {"ft0": 34917})      # persisted as _xt_speed* state
        e._xt_speed_cg["ft_iters"] = 34917 + 250
        self.assertAlmostEqual(v2.new_terms_ramp(e, 500), 0.5)
        e._xt_speed_cg["ft_iters"] = 34917 + 900
        self.assertEqual(v2.new_terms_ramp(e, 500), 1.0)

    def test_scratch_ramp_unchanged(self):
        self.assertEqual(v2.new_terms_ramp(self._env(False, 34917), 500), 1.0)
        self.assertAlmostEqual(v2.new_terms_ramp(self._env(False, 100), 500), 0.2)
        self.assertEqual(v2.new_terms_ramp(types.SimpleNamespace(), 500), 1.0)  # play: no stage state


class TestKneeTrunkAndGatedTermination(unittest.TestCase):
    """Section 14: knee/trunk clearance barrier; self-contact termination armed after the ramp."""

    def test_box_distance(self):
        h = torch.tensor(v2.TRUNK_HALF)
        self.assertAlmostEqual(float(v2.box_signed_dist(torch.tensor([0.0, 0.0, -0.157]), h)), 0.10, places=5)
        self.assertLess(float(v2.box_signed_dist(torch.tensor([0.0, 0.0, 0.0]), h)), 0.0)

    def test_knee_gap(self):
        # knee 5 cm below the trunk bottom (z = -0.057), calf hanging straight down
        knee = torch.tensor([[[0.10, 0.05, -0.107]] * 4])
        wheel = knee + torch.tensor([0.0, 0.0, -0.21])
        g = v2.knee_trunk_gaps_b(knee, wheel)
        self.assertTrue(torch.allclose(g, torch.full((1, 4), 0.05 - v2.CALF_R), atol=1e-5))

    def test_termination_gated(self):
        found = torch.tensor([[1, 0], [0, 0]])
        mk = lambda ft: types.SimpleNamespace(  # noqa: E731
            scene={"self_contact": types.SimpleNamespace(data=types.SimpleNamespace(found=found))},
            cfg=types.SimpleNamespace(xt_v2_ramp_from_start=False), _xt_speed_cg={"phase": 2, "ft_iters": ft})
        self.assertEqual(v2.self_contact_termination(mk(250), ramp_iters=500).tolist(), [False, False])  # ramping
        self.assertEqual(v2.self_contact_termination(mk(600), ramp_iters=500).tolist(), [True, False])   # armed
        self.assertEqual(v2.self_contact_termination(mk(250)).tolist(), [True, False])                   # ungated


class TestRearThighDrive(unittest.TestCase):
    """Section 15: rear-thigh stance work credit; stance_leg_push sweep clip 2 -> 4 m/s."""

    def test_value(self):
        p = torch.tensor([[150.0, 600.0], [-200.0, 300.0], [300.0, 300.0]])
        g = torch.tensor([[True, True], [True, False], [False, False]])
        v = v2.rear_thigh_drive_value(p, g, 300.0)
        self.assertTrue(torch.allclose(v, torch.tensor([0.75, 0.0, 0.0])))  # capped; braking and air pay 0

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_ft_env_cfg,
        )

        c = dhav1w_highspeed_twofold_cg_v2_ft_env_cfg()
        self.assertEqual(c.rewards["rear_thigh_drive"].weight, 5.0)
        self.assertEqual(c.rewards["rear_thigh_drive"].params["sensor_name"], "wheels_ground_contact")
        self.assertEqual(c.rewards["stance_leg_push"].params["v_max"], 4.0)
        sc = dhav1w_highspeed_twofold_cg_scratch_env_cfg()
        self.assertNotIn("rear_thigh_drive", sc.rewards)
        self.assertEqual(sc.rewards["stance_leg_push"].params["v_max"], 2.0)
        self.assertEqual((v2.REAR_THIGH_COLS, v2.REAR_LEGS), ((9, 13), (2, 3)))


class TestThreeWheelRule(unittest.TestCase):
    """Section 16: 3-wheel limit -4 cm (a centred CG sits on the edge of any 3-wheel triangle)."""

    def test_config_and_effect(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_v2_ft_env_cfg,
        )

        pr = dhav1w_highspeed_twofold_cg_v2_ft_env_cfg().rewards["cg_over_contacts"].params
        self.assertAlmostEqual(pr["margin_m"], -0.04)
        n3 = torch.tensor([3.0, 3.0, 3.0]); d2 = torch.zeros(3)
        mg = torch.tensor([0.0, -0.03, -0.09])  # on the edge (normal step), 3 cm out, 9 cm out (push-like)
        p = v2.support_penalty(mg, d2, n3, pr["margin_m"], pr["band_m"], pr["line_tol_m"], pr["line_band_m"], pr["line_w"])
        self.assertEqual(p[0].item(), 0.0)
        self.assertEqual(p[1].item(), 0.0)
        self.assertGreater(p[2].item(), 0.9)  # real excursion still charged


class TestNeighborGate(unittest.TestCase):
    """Section 17: neighbor_swing faded out over 3.6-4.4 m/s forward command."""

    def test_gate(self):
        from unittest import mock

        cmd = torch.tensor([[1.0, 0, 0], [4.0, 0, 0], [6.0, 0, 0], [-6.0, 0, 0]])
        env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_command=lambda n: cmd))
        with mock.patch.object(v2.skr, "neighbor_swing", lambda e, s: torch.full((4,), 2.0)):
            v = v2.neighbor_swing_gated(env)
        self.assertTrue(torch.allclose(v, torch.tensor([2.0, 1.0, 0.0, 0.0])))

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
            dhav1w_highspeed_twofold_cg_v2_ft_env_cfg,
        )

        import dataclasses

        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import CG_V2_FT
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import dhav1w_highspeed_twofold_cg_v2_env_cfg
        # section 18: off by default (it cost the rear-drive bound); still wires when switched on
        self.assertIsNot(dhav1w_highspeed_twofold_cg_v2_ft_env_cfg().rewards["neighbor_swing"].func, v2.neighbor_swing_gated)
        r = dhav1w_highspeed_twofold_cg_v2_env_cfg(v2=dataclasses.replace(CG_V2_FT, neighbor_gate=True)).rewards["neighbor_swing"]
        self.assertIs(r.func, v2.neighbor_swing_gated)
        self.assertEqual(tuple(r.params["cmd_ramp"]), (3.6, 4.4))
        self.assertIsNot(dhav1w_highspeed_twofold_cg_scratch_env_cfg().rewards["neighbor_swing"].func, v2.neighbor_swing_gated)


class TestAdaptiveArming(unittest.TestCase):
    """Section 19: the self-contact termination latches on once training contacts stay rare (or at a deadline)."""

    def test_arm_update(self):
        st = {}
        for _ in range(50):  # contacts frequent: EMA stays high, not armed
            st = v2.self_contact_arm_update(st, 1e-3, 2e-5, hold_steps=10, max_steps=10**6, alpha=0.2)
        self.assertFalse(st.get("armed"))
        for _ in range(200):  # contacts gone: EMA decays below the rate, armed after the hold
            st = v2.self_contact_arm_update(st, 0.0, 2e-5, hold_steps=10, max_steps=10**6, alpha=0.2)
        self.assertTrue(st["armed"])
        st = v2.self_contact_arm_update(st, 1.0, 2e-5, hold_steps=10, max_steps=10**6, alpha=0.2)
        self.assertTrue(st["armed"])  # latched
        dl = {}
        for _ in range(30):  # deadline arms even if contacts persist
            dl = v2.self_contact_arm_update(dl, 1e-2, 2e-5, hold_steps=10, max_steps=30, alpha=0.2)
        self.assertTrue(dl["armed"])

    def test_termination_path(self):
        found = torch.tensor([[1, 0], [0, 0]])
        env = types.SimpleNamespace(
            scene={"self_contact": types.SimpleNamespace(data=types.SimpleNamespace(found=found))},
            cfg=types.SimpleNamespace(xt_v2_ramp_from_start=False), _xt_speed_cg={"phase": 2, "ft_iters": 10_000})
        out = v2.self_contact_termination(env, ramp_iters=500, arm_rate=2e-5, arm_hold_iters=1, arm_max_iters=1000, steps_per_iter=1)
        self.assertEqual(out.tolist(), [False, False])           # not armed yet (contact rate high)
        env._xt_speed_selfc["armed"] = True
        self.assertEqual(v2.self_contact_termination(env, ramp_iters=500, arm_rate=2e-5).tolist(), [True, False])

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_v2_ft_env_cfg,
        )

        c = dhav1w_highspeed_twofold_cg_v2_ft_env_cfg()
        tp = c.terminations["self_collision"].params
        self.assertEqual((tp["arm_rate"], tp["arm_hold_iters"], tp["arm_max_iters"], tp["ramp_iters"]), (2e-5, 100, 3000, 500))
        self.assertEqual(c.rewards["knee_trunk_clearance"].weight, -18.0)


if __name__ == "__main__":
    unittest.main()
