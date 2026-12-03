"""Speed-6 curriculum (rebuilt from s4v_high_speed.md; docs/speed6/SPEED6_REBUILD.md). CPU only.

Checks: the S0-S4V configs/env are untouched by the addition; each stage config = configs/pipeline.yaml + its speed6
block; the stage env builds with exactly the documented terms; the pure helpers.
"""
import os
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6  # noqa: E402

STAGES = ("speed6_dash_lane", "speed6_P", "speed6_stage1", "speed6_stage2", "speed6_stage3", "speed6_stage4", "speed6_stage5")


def build(cfg_path: Path, stage: str = "S4V", play: bool = False):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
    old = E.CONFIG_PATH
    try:
        E.CONFIG_PATH = cfg_path
        return E.e2e_env_cfg(stage, play=play)
    finally:
        E.CONFIG_PATH = old


class TestConfigs(unittest.TestCase):
    def test_pipeline_has_no_speed6(self):
        self.assertNotIn("speed6", yaml.safe_load(open(REPO / "configs/pipeline.yaml")))

    def test_stage_config_is_pipeline_plus_block(self):
        base = open(REPO / "configs/pipeline.yaml").read()
        for name in STAGES:
            txt = open(REPO / f"configs/branches/{name}.yaml").read()
            body = txt.split("\n", 2)[2]          # drop the 2-line header
            head, blk = body.split("\nspeed6:\n", 1)
            keep = lambda t: [l for l in t.splitlines() if not l.startswith("  same_side:")]  # noqa: E731
            self.assertEqual(keep(head), keep(base), name)
            y = yaml.safe_load(txt)
            self.assertTrue(y["speed6"]["enabled"], name)
            self.assertEqual(y["speed"]["same_side"]["enabled"], name in ("speed6_stage1", "speed6_stage2", "speed6_stage3", "speed6_stage4", "speed6_stage5"))


class TestEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build(REPO / "configs/pipeline.yaml")
        cls.st = {n: build(REPO / f"configs/branches/{n}.yaml") for n in STAGES}

    def test_s4v_unchanged(self):
        b = self.base
        self.assertNotIn("dash_reset", b.events)
        self.assertNotIn("payload", b.observations["critic"].terms)
        self.assertEqual(type(b.commands["twist"]).__name__, "DeployRampVelocityCommandCfg")
        for k in ("sustained_torque", "thigh_drive"):
            self.assertNotIn(k, b.rewards)
        self.assertEqual(b.rewards["stumble_reflex"].params["frames"], 3)

    def test_a2(self):
        e = self.st["speed6_dash_lane"]
        tw = e.commands["twist"]
        self.assertIsInstance(tw, s6.Speed6VelocityCommandCfg)
        self.assertEqual((tw.lane_share, tw.lane_lo, tw.dash_lo), (0.15, 5.0, 5.0))
        self.assertEqual(tw.acs_delta, 1.0)
        self.assertEqual(list(e.events)[-1], "dash_reset")
        self.assertNotIn("payload", e.observations["critic"].terms)
        self.assertEqual(set(e.rewards), set(self.base.rewards))   # rewards identical to S4V
        self.assertIn("payload", self.st["speed6_P"].observations["critic"].terms)

    def test_stage1(self):
        e = self.st["speed6_stage1"]
        g = e.scene.terrain.terrain_generator
        self.assertEqual(tuple(g.sub_terrains["boxes_c"].box_height_range), (0.07, 0.12))
        self.assertEqual(tuple(g.sub_terrains["boxes_a"].box_height_range), (0.025, 0.12))
        self.assertIs(e.curriculum["terrain_levels"].func, s6.terrain_levels_box_mix)
        self.assertEqual(e.events["base_inertia"].params["corner_frac"], 0.6)
        r = e.rewards
        self.assertEqual(list(r)[0], "stumble_reflex")
        self.assertIs(r["stumble_reflex"].func, s6.stumble_reflex6)
        self.assertEqual(r["stumble_reflex"].params["frames"], 1)
        for t in ("track_lin_vel_x_wide", "track_lin_vel_x_progress", "track_lin_vel_x_exp"):
            self.assertIs(r[t].func, s6.impact_speed_relax)
            self.assertEqual(r[t].params["relax_scale"], 0.2)
            self.assertEqual(r[t].weight, self.base.rewards[t].weight)
        self.assertIsNotNone(r["self_clearance"].params.get("same_side"))
        self.assertEqual(e.commands["twist"].dash_lo, 4.0)

    def test_stage2_stage3(self):
        e2, e3 = self.st["speed6_stage2"], self.st["speed6_stage3"]
        self.assertEqual(e2.commands["twist"].dash_lo, 5.5)
        self.assertEqual(e2.commands["twist"].lane_lo, 4.0)
        self.assertAlmostEqual(e2.rewards["thigh_drive"].weight, 0.75)
        self.assertAlmostEqual(e2.rewards["sustained_torque"].weight, -1.5)
        self.assertIsNot(e2.rewards["thigh_drive"].func, s6.impact_speed_relax)
        for t in ("diagonal_pair_gait", "stroke_headroom", "thigh_drive"):
            self.assertIs(e3.rewards[t].func, s6.impact_speed_relax)
        self.assertEqual(e3.rewards["thigh_drive"].params["relax_hold_s"], 1.5)
        self.assertAlmostEqual(e3.rewards["sustained_torque"].weight, -10.0)
        self.assertEqual(e3.rewards["sustained_torque"].params["frac"], 0.38)
        self.assertEqual(e3.rewards["self_clearance"].params["same_side"]["floor"], 0.045)

    def test_stage4(self):
        e3, e4 = self.st["speed6_stage3"], self.st["speed6_stage4"]
        self.assertAlmostEqual(e4.rewards["sustained_torque"].weight, -3.0)
        self.assertEqual(e4.rewards["sustained_torque"].params["frac"], 0.48)
        self.assertAlmostEqual(e4.rewards["thigh_drive"].weight, 0.75)
        self.assertIs(e4.rewards["thigh_drive"].func, s6.impact_speed_relax)
        for k in set(e3.rewards) - {"sustained_torque", "thigh_drive"}:
            self.assertEqual(e3.rewards[k].weight, e4.rewards[k].weight, k)
        self.assertEqual(e4.rewards["self_clearance"].params["same_side"]["floor"], 0.045)
        self.assertEqual(e4.commands["twist"].dash_lo, 5.5)

    def test_stage5(self):
        e4, e5 = self.st["speed6_stage4"], self.st["speed6_stage5"]
        g = e5.scene.terrain.terrain_generator
        for c in ("boxes_a", "boxes_b", "boxes_c", "boxes_d"):
            self.assertEqual(tuple(g.sub_terrains[c].box_height_range), (0.07, 0.12), c)
        self.assertEqual(e5.curriculum["terrain_levels"].params["frac"], 0.75)
        self.assertEqual(set(e4.rewards), set(e5.rewards))
        for k in e4.rewards:
            self.assertEqual(e4.rewards[k].weight, e5.rewards[k].weight, k)
        tw4, tw5 = e4.commands["twist"], e5.commands["twist"]
        self.assertEqual((tw4.lane_share, tw4.lane_lo, tw4.dash_lo), (tw5.lane_share, tw5.lane_lo, tw5.dash_lo))
        self.assertEqual(e5.events["base_inertia"].params["corner_frac"], 0.6)

    def test_play_keeps_critic_payload(self):
        e = build(REPO / "configs/branches/speed6_P.yaml", play=True)
        self.assertIn("payload", e.observations["critic"].terms)


class TestHelpers(unittest.TestCase):
    def test_acs(self):
        c = s6.acs_ceiling(torch.tensor([0.0, 6.0, 3.0]), torch.tensor([5.0, 5.0, 3.44]), 1.0)
        self.assertTrue(torch.allclose(c, torch.tensor([6.0, 7.0, 4.44])))

    def test_rms(self):
        p = s6.ema_rms_penalty(torch.tensor([[100.0, 400.0]]), 0.5, 20.0)   # rms 10, 20 vs 10 -> (0 + 10) / 20
        self.assertAlmostEqual(float(p), 0.5)

    def test_impact_timer(self):
        t = torch.tensor([0.0, 0.5, 0.01, 1.0])
        out = s6.impact_timer_step(t, torch.tensor([True, False, False, False]), torch.tensor([False, False, False, True]),
                                   1.2, 0.02)
        self.assertTrue(torch.allclose(out, torch.tensor([1.2, 0.48, 0.0, 0.0])))

    def test_box_rows(self):
        g = torch.Generator().manual_seed(0)
        lv = torch.zeros(4000, dtype=torch.long)
        ty = torch.tensor([0, 2] * 2000)
        new, pick = s6.mix_box_rows(lv, ty, (2,), 0.5, 7, 10, g)
        self.assertFalse(bool(pick[ty == 0].any()))
        self.assertTrue(0.45 < float(pick[ty == 2].float().mean()) < 0.55)
        self.assertTrue(bool(((new[pick] >= 7) & (new[pick] <= 9)).all()))

    def test_rear_anticipation(self):
        r = s6.rear_of_front(torch.tensor([[True, False, False, False], [False, True, True, False]]))
        self.assertEqual(r.tolist(), [[False, False, True, False], [False, False, False, True]])


if __name__ == "__main__":
    unittest.main()


class TestWheelLimit(unittest.TestCase):
    """Wheel top-speed hardware change (organisers 2026-12-03: actual max wheel speed 33-35 rad/s)."""

    def test_damping_law(self):
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
        self.assertAlmostEqual(float(s6.wheel_damping_for(torch.tensor(40.0))), C.WHEEL_JOINT_DAMPING, places=6)
        for w, b in ((33.0, 0.10707), (34.0, 0.09477), (35.0, 0.08317)):
            self.assertAlmostEqual(float(s6.wheel_damping_for(torch.tensor(w))), b, places=4)
            # free-spin balance: available torque == friction + damping x w
            avail = C.WHEEL_SATURATION_EFFORT * (1 - w / C.WHEEL_NO_LOAD_SPEED)
            self.assertAlmostEqual(avail, C.WHEEL_JOINT_FRICTIONLOSS + float(s6.wheel_damping_for(torch.tensor(w))) * w, 6)
        sys.path.insert(0, str(REPO / "scripts"))
        import _wheel_limit as wl
        self.assertAlmostEqual(float(wl.damping_for(34.0)), float(s6.wheel_damping_for(torch.tensor(34.0))), places=6)

    def test_band(self):
        self.assertEqual(s6.wheel_band(0, 40, 32, 36, 400), (40.0, 40.0))
        self.assertEqual(s6.wheel_band(200, 40, 32, 36, 400), (36.0, 38.0))
        self.assertEqual(s6.wheel_band(400, 40, 32, 36, 400), (32.0, 36.0))
        self.assertEqual(s6.wheel_band(900, 40, 32, 36, 400), (32.0, 36.0))

    def test_env(self):
        e5 = build(REPO / "configs/branches/speed6_stage5.yaml")
        ew = build(REPO / "configs/branches/speed6_wheel34.yaml")
        self.assertEqual(list(ew.events)[-1], "wheel_limit")
        self.assertIs(ew.events["wheel_limit"].func, s6.wheel_limit_damping)
        self.assertEqual((ew.events["wheel_limit"].params["lo"], ew.events["wheel_limit"].params["hi"]), (32.0, 36.0))
        roll = 34.0 * 0.086
        self.assertEqual(set(ew.rewards), set(e5.rewards))
        for k in ew.rewards:
            self.assertEqual(ew.rewards[k].weight, e5.rewards[k].weight, k)
        for name, key in (("track_lin_vel_x_wide", "v0"), ("thigh_drive", "gate_v"), ("diagonal_pair_gait", "v0"),
                          ("stroke_headroom", "v0"), ("joint_pos_penalty", "v_hi"), ("track_lin_vel_x_progress", "relax_v_gate")):
            self.assertAlmostEqual(ew.rewards[name].params[key], roll, 6, (name, key))
            self.assertAlmostEqual(e5.rewards[name].params[key], 3.44, 6, (name, key))
        self.assertAlmostEqual(ew.rewards["joint_pos_penalty"].params["v_lo"], 3.0 * roll / 3.44, 6)
        self.assertAlmostEqual(ew.rewards["stroke_headroom"].params["v_wheel_target"], 3.0 * roll / 3.44, 6)
        self.assertAlmostEqual(ew.curriculum["command_levels"].params["x_band_from"], roll, 6)
        self.assertAlmostEqual(ew.commands["twist"].acs_floor, roll, 6)
        left = [(n, k) for n, t in ew.rewards.items() for k, v in (t.params or {}).items()
                if isinstance(v, float) and abs(v - 3.44) < 1e-6]
        self.assertEqual(left, [])
        self.assertEqual(ew.commands["twist"].acs_free_envs, 0.0)
        eb = build(REPO / "configs/branches/speed6_wheel34b.yaml")   # option A: 20 % ACS-free steps, gates as wheel34
        self.assertAlmostEqual(eb.commands["twist"].acs_floor, roll, 6)
        self.assertEqual(eb.commands["twist"].acs_free_envs, 0.2)
        self.assertEqual(e5.commands["twist"].acs_free_envs, 0.0)
        for name in eb.rewards:
            self.assertEqual(eb.rewards[name].params, ew.rewards[name].params, name)
            self.assertEqual(eb.rewards[name].weight, ew.rewards[name].weight, name)
        self.assertEqual(eb.events["wheel_limit"].params, ew.events["wheel_limit"].params)

    def test_acs_skip(self):
        import types
        import torch
        from xterra_loco.mjlab.tasks.velocity.mdp.commands import DeployRampVelocityCommand as D
        o = types.SimpleNamespace(cfg=types.SimpleNamespace(acs_delta=1.0, acs_floor=3.44),
                                  robot=types.SimpleNamespace(data=types.SimpleNamespace(
                                      root_link_lin_vel_b=torch.zeros(4, 3))),
                                  vel_command_b=torch.full((4, 3), 7.0), vel_command_w=torch.full((4, 3), 7.0))
        D._acs_clip(o, torch.arange(4), skip=torch.tensor([False, True, False, True]))
        for a, b in zip(o.vel_command_b[:, 0].tolist(), [4.44, 7.0, 4.44, 7.0]):
            self.assertAlmostEqual(a, b, 5)
