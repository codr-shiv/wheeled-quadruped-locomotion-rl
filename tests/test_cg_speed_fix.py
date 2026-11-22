"""Stride-length fix at 11,000 (CgCfg): forward-cap ceiling, eased lin_vel_z, air-time weight. CPU only."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from xterra_loco.mjlab.tasks.velocity.mdp import cg_terms as cgt  # noqa: E402


class _Cmd:
    def __init__(self, vx):
        self.c = torch.tensor([[v, 0.0, 0.0] for v in vx])

    def get_command(self, name):
        return self.c


class CapCeilingFileTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.f = os.path.join(self.d, "cap_ceiling.txt")
        os.environ["XT_CAP_CEILING_FILE"] = self.f
        cgt._CAP_CEIL.update(path=None, mtime=None, val=None)

    def tearDown(self):
        os.environ.pop("XT_CAP_CEILING_FILE", None)

    def test_missing_and_garbage_give_none(self):
        self.assertIsNone(cgt.cap_ceiling())
        Path(self.f).write_text("not-a-number\n")
        self.assertIsNone(cgt.cap_ceiling())

    def test_reads_value_and_rereads_on_change(self):
        Path(self.f).write_text("5.50\n")
        self.assertAlmostEqual(cgt.cap_ceiling(), 5.5)
        Path(self.f).write_text("5.75\n")
        os.utime(self.f, (1e9, 1e9 + 7))  # force a new mtime
        self.assertAlmostEqual(cgt.cap_ceiling(), 5.75)

    def test_unset_env_gives_none(self):
        os.environ.pop("XT_CAP_CEILING_FILE")
        self.assertIsNone(cgt.cap_ceiling())


class StagedClampTest(unittest.TestCase):
    def test_cap_clamped_only_above_ceiling(self):
        d = tempfile.mkdtemp()
        f = os.path.join(d, "c.txt")
        Path(f).write_text("5.5\n")
        os.environ["XT_CAP_CEILING_FILE"] = f
        cgt._CAP_CEIL.update(path=None, mtime=None, val=None)
        import xterra_loco.mjlab.tasks.velocity.mdp.twofold_curriculum as tc

        orig_phase, orig_cur = cgt.cg_phase, tc.twofold_command_curriculum
        try:
            cgt.cg_phase = lambda env: (2, 10)
            for cap, want in ((6.0, 5.5), (5.0, 5.0)):
                env = types.SimpleNamespace(_xt_speed_twofold={"cap_x": cap})
                tc.twofold_command_curriculum = lambda env, env_ids, **p: {"cap_x": torch.tensor(cap)}
                out = cgt.twofold_curriculum_staged(env, None)
                self.assertAlmostEqual(env._xt_speed_twofold["cap_x"], want)
                self.assertAlmostEqual(float(out["cap_ceiling"]), 5.5)
        finally:
            cgt.cg_phase, tc.twofold_command_curriculum = orig_phase, orig_cur
            os.environ.pop("XT_CAP_CEILING_FILE", None)


class GoalWatcherCeilingTest(unittest.TestCase):
    def test_best_of_last_three_plus_margin_rounded(self):
        import cg_goal_probe as gp

        d = Path(tempfile.mkdtemp())
        for n, v in ((4000, 6.0), (4200, 4.84), (4400, 5.07), (4600, 3.93)):
            (d / f"{n}.json").write_text(json.dumps({"top_speed_flat_0kg": v}))
        (d / "4400").mkdir()  # sub-folders and non-numeric files are ignored
        self.assertAlmostEqual(gp.cap_ceiling_from(d, 0.5), 5.5)  # max(4.84, 5.07, 3.93) + 0.5 = 5.57
        self.assertIsNone(gp.cap_ceiling_from(Path(tempfile.mkdtemp()), 0.5))
        # a noisy folder (best 4.71) cannot pull the cap below the saved best (5.07) + margin
        d2 = Path(tempfile.mkdtemp())
        (d2 / "11000.json").write_text(json.dumps({"top_speed_flat_0kg": 4.71}))
        self.assertAlmostEqual(gp.cap_ceiling_from(d2, 0.5), 5.25)
        self.assertAlmostEqual(gp.cap_ceiling_from(d2, 0.5, floor_speed=5.07), 5.5)
        bd = Path(tempfile.mkdtemp())
        self.assertIsNone(gp.best_top_speed(bd))
        (bd / "best.json").write_text(json.dumps({"top_speed_flat_0kg": 5.07}))
        self.assertAlmostEqual(gp.best_top_speed(bd), 5.07)
        out = d / "c.txt"
        gp.write_ceiling(out, 5.5)
        self.assertEqual(out.read_text().strip(), "5.50")


class BestModelTest(unittest.TestCase):
    def _summary(self, v0, v10, falls=0, push=1, yaw=1.0):
        return {"top_speed_flat_0kg": v0, "top_speed_flat_10kg": v10, "falls": falls, "push_survived": push,
                "yaw_ratio_spot_2rad": yaw, "yaw_ratio_5ms_05rad": yaw}

    def test_score_gates(self):
        import cg_goal_probe as gp

        self.assertAlmostEqual(gp.goal_score(self._summary(5.0, 4.6)), 4.8)
        self.assertIsNone(gp.goal_score(self._summary(6.0, 5.0, falls=1)))
        self.assertIsNone(gp.goal_score(self._summary(6.0, 5.0, push=0)))
        self.assertIsNone(gp.goal_score(self._summary(6.0, 5.0, yaw=0.5)))

    def test_update_best_keeps_only_better(self):
        import cg_goal_probe as gp

        root = Path(tempfile.mkdtemp())
        run = root / "2026_x_cg_scratch"
        for n in (4400, 4600):
            (run / "_goal" / str(n) / "export").mkdir(parents=True)
            (run / "_goal" / str(n) / "export" / "final.pt").write_text(f"export {n}")
            (run / f"model_{n}.pt").write_text(f"ckpt {n}")
        best = root / "best_goal"
        self.assertTrue(gp.update_best(best, run / "model_4400.pt", self._summary(5.07, 4.68)))
        self.assertFalse(gp.update_best(best, run / "model_4600.pt", self._summary(4.0, 4.0)))
        self.assertEqual((best / "final.pt").read_text(), "export 4400")
        self.assertTrue(gp.update_best(best, run / "model_4600.pt", self._summary(5.5, 5.0)))
        self.assertEqual((best / "final.pt").read_text(), "export 4600")
        self.assertTrue((best / "model_4600.pt").exists())
        self.assertFalse((best / "model_4400.pt").exists())
        self.assertEqual(json.loads((best / "best.json").read_text())["iteration"], 4600)


class LinVelZRelaxTest(unittest.TestCase):
    def test_full_below_ramp_eased_above(self):
        import xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards as gp2

        orig = gp2.lin_vel_z_l2
        try:
            gp2.lin_vel_z_l2 = lambda env, max_vel=None, **p: torch.ones(3)
            env = types.SimpleNamespace(command_manager=_Cmd([3.0, 4.75, 7.0]))
            r = cgt.lin_vel_z_speed_relaxed(env, relax=0.6, ramp=(4.0, 5.5))
            self.assertTrue(torch.allclose(r, torch.tensor([1.0, 0.7, 0.4])))
        finally:
            gp2.lin_vel_z_l2 = orig


class ConfigWiringTest(unittest.TestCase):
    def test_scratch_task_uses_the_fix(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_twofold_env_cfg import (
            dhav1w_highspeed_twofold_cg_scratch_env_cfg,
        )

        cfg = dhav1w_highspeed_twofold_cg_scratch_env_cfg()
        R = cfg.rewards
        self.assertEqual(R["stride_air_time"].weight, 1.0)
        self.assertIs(R["lin_vel_z"].func, cgt.lin_vel_z_speed_relaxed)
        self.assertEqual(R["lin_vel_z"].params["relax"], 0.6)
        self.assertEqual(R["lin_vel_z"].params["max_vel"], 1.0)
        self.assertIs(cfg.curriculum["twofold"].func, cgt.twofold_curriculum_staged)
        tg = cfg.scene.terrain.terrain_generator
        self.assertEqual(tuple(tg.sub_terrains["obstacles"].obstacle_height_range), (0.04, 0.14))
        self.assertEqual(cfg.commands["twist"].twofold.yaw_lat_accel, 4.0)
        # the speed gate must see every terrain row the terrain curriculum can reach
        tl = cfg.curriculum["terrain_levels"].params["max_row"]
        self.assertGreaterEqual(cfg.commands["twist"].twofold.gate_max_terrain_row, tl)
        self.assertEqual(tuple(cfg.commands["twist"].twofold.gate_track_terrains), ("flat",))


class GateTrackMaskTest(unittest.TestCase):
    def _env(self, terrain_types, levels):
        sub = {"flat": 0, "random_rough": 1, "obstacles": 2}
        gen = types.SimpleNamespace(sub_terrains=sub)
        terrain = types.SimpleNamespace(cfg=types.SimpleNamespace(terrain_generator=gen),
                                        terrain_levels=torch.tensor(levels),
                                        terrain_types=torch.tensor(terrain_types))
        return types.SimpleNamespace(scene=types.SimpleNamespace(terrain=terrain), device="cpu")

    def test_tracking_flat_only_falls_broad(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import twofold_curriculum as tc

        env = self._env([0, 1, 2, 0], [10, 10, 10, 11])
        tf = types.SimpleNamespace(gate_max_terrain_row=10, gate_exclude_terrains=("obstacles",),
                                   gate_track_terrains=("flat",))
        ids = torch.arange(4)
        base = tc._gate_terrain_mask(env, ids, tf)
        self.assertEqual(base.tolist(), [True, True, False, False])          # rough counts for falls
        self.assertEqual(tc._gate_track_mask(env, ids, tf, base).tolist(), [True, False, False, False])
        tf.gate_track_terrains = None                                         # default: unchanged
        self.assertEqual(tc._gate_track_mask(env, ids, tf, base).tolist(), base.tolist())

    def test_deploy_turn_clamp_unchanged(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.twofold_curriculum_cfg import TWOFOLD_CURRICULUM

        self.assertEqual(TWOFOLD_CURRICULUM.yaw_lat_accel, 3.0)  # export_cg.py reads this for wz_clip


if __name__ == "__main__":
    unittest.main()
