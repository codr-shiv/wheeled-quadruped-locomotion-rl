"""Stage 4B E75 (docs/speed6/REPRODUCE_SX_TO_C75.md 4B.1, user 2026-12-05): config diff, env wiring, extra
self-clearance pairs, exact 20 ms sensor delay. CPU only (the env config is built, not stepped)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

BASE = REPO / "configs/branches/SW2.yaml"
EDGE = REPO / "configs/branches/E75.yaml"


def _names(extra: bool):
    from xterra_loco.mjlab.tasks.velocity.mdp.self_clearance import LEGS, TRUNK_BOXES, SelfClearance
    names, types, sizes = [], [], []
    for leg in LEGS:
        for n in ("thigh_collision1", "thigh_collision2", "calf_collision1", "calf_collision2", "calf_collision3",
                  "hip_collision"):
            names.append(f"{leg}_{n}"); types.append("cylinder"); sizes.append([0.02, 0.05, 0.0])
        names.append(f"{leg}_wheel_collision"); types.append("cylinder"); sizes.append([0.086, 0.02, 0.0])
    for b in TRUNK_BOXES:
        names.append(b); types.append("box"); sizes.append([0.2, 0.1, 0.05])
    return SelfClearance(names, types, sizes, extra_pairs=extra).names


class TestEdgeStage(unittest.TestCase):
    def test_e75_yaml_is_sw2_plus_edge_block(self):
        a, b = yaml.safe_load(open(BASE)), yaml.safe_load(open(EDGE))
        self.assertEqual({k for k in b if b[k] != a.get(k)}, {"speed6"})
        self.assertEqual(set(b["speed6"]) - set(a["speed6"]), {"extra_self_clearance", "latency", "slope_terrain", "edge"})
        for k, v in a["speed6"].items():   # every SW2 value (wheel_adapt, rewards, lanes, ...) unchanged
            self.assertEqual(b["speed6"][k], v, k)
        S = b["speed6"]
        self.assertEqual(S["latency"], {"enabled": True, "min_ms": 20.0, "max_ms": 20.0, "p_nominal": 0.5,
                                        "obs_prob": 1.0, "exact_obs_20ms": True})
        self.assertAlmostEqual(sum(S["slope_terrain"]["shares"].values()) + S["slope_terrain"]["slope_up_share"]
                               + S["slope_terrain"]["slope_down_share"], 1.0)
        for k in ("low_mu_frac",):
            self.assertEqual(S["slope_terrain"][k], 0.0)
        for k in ("dash_tilt_keep_p", "mid_brake_p"):
            self.assertEqual(S["edge"][k], 0.0)

    def test_extra_pairs(self):
        base, extra = _names(False), _names(True)
        self.assertEqual(extra[:len(base)], base)
        new = extra[len(base):]
        self.assertEqual(len(new), 2 * 9 + 2 * 4 + 2 * 2)
        self.assertIn("FL_calf_collision1~FR_calf_collision3", new)
        self.assertIn("RR_wheel_collision~RL_calf_collision2", new)
        self.assertIn("FL_wheel_collision~RL_hip_collision", new)
        self.assertIn("RR_wheel_collision~FR_hip_collision", new)

    def test_exact_obs_20ms_split(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt

        class Buf:
            def __init__(self):
                self.lags = None

            def set_lags(self, lags, ids):
                self.lags = lags.clone()

        class Act:
            def __init__(self, wheel):
                self._delay_buffer = Buf()
                self._target_names = ["FL_wheel"] if wheel else ["FL_thigh"]

        class Env:
            num_envs = 20000
            device = "cpu"

        env = Env()
        legs, wheels = Act(False), Act(True)
        env.scene = {"robot": type("R", (), {"_actuators": [legs, wheels]})()}
        ev = dt.loop_latency_reset.__new__(dt.loop_latency_reset)
        ev._gen = torch.Generator().manual_seed(0)
        ev(env, torch.arange(env.num_envs), p_nominal=0.5, obs_prob=1.0, exact_obs_20ms=True)
        ticks = env._xt_obs_delay_ticks.float()
        self.assertTrue(set(ticks.unique().tolist()) <= {0.0, 1.0})
        self.assertAlmostEqual(ticks.mean().item(), 0.5, delta=0.02)
        self.assertTrue(((legs._delay_buffer.lags >= 1) & (legs._delay_buffer.lags <= 4)).all())
        self.assertTrue((wheels._delay_buffer.lags == 0).all())
        log = dt.loop_latency_log(env, None)
        self.assertGreater(float(log["total_ms_mean"]), 20.0)
        self.assertLess(float(log["total_ms_mean"]), 25.0)

    @unittest.skipUnless(os.environ.get("XT_TEST_ENV_CFG", "1") == "1", "env cfg build disabled")
    def test_e75_env_cfg(self):
        import importlib
        from unittest import mock
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        env = {"XT_E2E_CONFIG": str(EDGE), "XT_E2E_CAP": "7.5",
               "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json")}
        with mock.patch.dict(os.environ, env):
            importlib.reload(E)
            try:
                self._check_env_cfg(E)
            finally:
                pass
        importlib.reload(E)

    def _check_env_cfg(self, E):
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6
        cfg = E.e2e_env_cfg("S4V", play=False)
        g = cfg.scene.terrain.terrain_generator
        names = list(g.sub_terrains)
        self.assertEqual(names[-2:], ["slope_up", "slope_down"])
        slope_cols = (names.index("slope_up"), names.index("slope_down"))
        ev = list(cfg.events)
        self.assertLess(ev.index("xt_adr_sample"), ev.index("loop_latency"))
        self.assertLess(ev.index("dash_reset"), ev.index("edge_reset"))
        self.assertEqual(tuple(cfg.events["tilt_gravity"].params["skip_cols"]), slope_cols)
        self.assertEqual(cfg.events["loop_latency"].params,
                         {"p_nominal": 0.5, "obs_prob": 1.0, "exact_obs_20ms": True})
        d = cfg.events["xt_adr_sample"].params["dims"]["loop_latency_ms"]
        self.assertEqual((d["init_lo"], d["init_hi"], d["fixed"]), (20.0, 20.0, True))
        self.assertIn("loop_latency_ms", cfg.curriculum["xt_adr"].params["dims"])
        self.assertTrue(cfg.rewards["self_clearance"].params["extra_pairs"])
        tw = cfg.commands["twist"]
        self.assertIsInstance(tw, s6.Speed6VelocityCommandCfg)
        self.assertEqual((tw.edge_box_share, tw.edge_slope_share, tw.mid_brake_p), (0.15, 0.45, 0.0))
        self.assertEqual(tw.edge_slope_cols, slope_cols)
        tl = cfg.curriculum["terrain_levels"].params
        self.assertEqual((tuple(tl["slope_cols"]), tl["slope_frac"], tl["slope_row_lo"]), (slope_cols, 0.5, 6))
        for t in E._DELAY_TERMS:
            self.assertIn("obs_delayed", cfg.observations["actor"].terms[t].func.__qualname__)
        for a in cfg.scene.entities["robot"].articulation.actuators:
            self.assertEqual(a.delay_max_lag, dt.LAG_CAPACITY)


if __name__ == "__main__":
    unittest.main()
