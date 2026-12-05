"""Unit tests for the hi75 pre-conv2 edge-case robustness stage (speed6_wheel_m5_edge.yaml)."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import yaml

from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc

REPO = Path(__file__).resolve().parents[1]


def _build(cfg_path: Path, play: bool = False):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E

    old = E.CONFIG_PATH
    try:
        E.CONFIG_PATH = cfg_path
        return E.e2e_env_cfg("S4V", play=play)
    finally:
        E.CONFIG_PATH = old


class TestEdgeStage(unittest.TestCase):
    def test_extra_self_clearance_pairs_opt_in(self):
        names = []
        for leg in sc.LEGS:
            names += [f"{leg}_thigh_collision1", f"{leg}_thigh_collision2",
                      f"{leg}_calf_collision1", f"{leg}_calf_collision2", f"{leg}_calf_collision3",
                      f"{leg}_hip_collision", f"{leg}_wheel_collision"]
        names += list(sc.TRUNK_BOXES)
        types = ["box" if ("thigh" in n or "trunk" in n) else "cylinder" for n in names]
        sizes = [[0.03, 0.03, 0.1] for _ in names]

        base = sc.SelfClearance(names, types, sizes, extra_pairs=False)
        extra = sc.SelfClearance(names, types, sizes, extra_pairs=True)
        self.assertNotIn("FL_calf_collision3~FR_calf_collision3", base.names)
        self.assertNotIn("FR_wheel_collision~RR_hip_collision", base.names)
        self.assertIn("FL_calf_collision3~FR_calf_collision3", extra.names)
        self.assertIn("RL_calf_collision3~RR_calf_collision3", extra.names)
        self.assertIn("FL_wheel_collision~FR_calf_collision3", extra.names)
        self.assertIn("FR_wheel_collision~RR_hip_collision", extra.names)

    def test_edge_yaml_keeps_m5_base_and_wires_hooks(self):
        m5 = _build(REPO / "configs/branches/speed6_wheel_m5.yaml")
        edge = _build(REPO / "configs/branches/speed6_wheel_m5_edge.yaml")

        # Existing m5 stage remains untouched without edge hooks
        self.assertNotIn("loop_latency", m5.events)
        self.assertNotIn("edge_reset", m5.events)
        self.assertNotIn("extra_pairs", m5.rewards["self_clearance"].params)

        # Edge stage enables extra_pairs, 20-25 ms latency, 3D slope columns, and edge resets/commands
        self.assertTrue(edge.rewards["self_clearance"].params["extra_pairs"])
        self.assertIn("loop_latency", edge.events)
        self.assertIn("loop_latency", edge.curriculum)
        self.assertIn("edge_reset", edge.events)

        # Shared ADR dims dict between xt_adr_sample and xt_adr with loop_latency_ms fixed at 25.0 ms
        self.assertIs(edge.events["xt_adr_sample"].params["dims"], edge.curriculum["xt_adr"].params["dims"])
        lat_dim = edge.events["xt_adr_sample"].params["dims"]["loop_latency_ms"]
        self.assertTrue(lat_dim["fixed"])
        self.assertEqual((lat_dim["init_lo"], lat_dim["init_hi"]), (25.0, 25.0))

        # Event ordering: loop_latency, wheel_max_speed, tilt_gravity, dash_reset, edge_reset all run after xt_adr_sample
        ev_order = list(edge.events)
        idx_adr = ev_order.index("xt_adr_sample")
        for name in ("tilt_gravity", "dash_reset", "edge_reset", "wheel_max_speed", "loop_latency"):
            self.assertGreater(ev_order.index(name), idx_adr, name)

        # Terrain geometry & friction hooks
        gen = edge.scene.terrain.terrain_generator
        self.assertIn("slope_down", gen.sub_terrains)
        self.assertIn("slope_up", gen.sub_terrains)
        self.assertAlmostEqual(sum(t.proportion for t in gen.sub_terrains.values()), 1.0, places=6)
        self.assertTrue(edge.events["tilt_gravity"].params["skip_cols"])
        self.assertAlmostEqual(edge.events["tilt_gravity"].params["low_mu_frac"], 0.20)
        self.assertAlmostEqual(edge.events["wheel_friction"].params["low_mu_frac"], 0.20)

        # Command lane knobs preserve speed cap while enabling multi-angle & mid-brake
        tw = edge.commands["twist"]
        self.assertGreater(tw.edge_box_share, 0.0)
        self.assertGreater(tw.edge_slope_share, 0.0)
        self.assertGreater(tw.mid_brake_p, 0.0)
        self.assertEqual(len(tw.edge_box_cols), 4)
        self.assertEqual(len(tw.edge_slope_cols), 2)

        # obs_delayed wrapped on actor proprioception
        for k in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            self.assertTrue(edge.observations["actor"].terms[k].func.__name__.startswith("obs_delayed_"), k)

    def test_edge_v2_yaml_and_exact_obs_20ms(self):
        import types
        import torch
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt

        v2 = _build(REPO / "configs/branches/speed6_wheel_m5_edge_v2.yaml")
        self.assertTrue(v2.rewards["self_clearance"].params["extra_pairs"])
        self.assertTrue(v2.events["loop_latency"].params["exact_obs_20ms"])
        self.assertAlmostEqual(v2.events["loop_latency"].params["p_nominal"], 0.50)
        self.assertEqual(v2.events["tilt_gravity"].params.get("low_mu_frac", 0.0), 0.0)
        self.assertNotIn("low_mu_frac", v2.events["wheel_friction"].params)
        self.assertAlmostEqual(v2.commands["twist"].mid_brake_p, 0.0)
        self.assertAlmostEqual(v2.commands["twist"].edge_box_share, 0.15)
        self.assertEqual(v2.events["dash_reset"].params.get("tilt_keep_p", 0.0), 0.0)
        gen = v2.scene.terrain.terrain_generator
        self.assertAlmostEqual(sum(t.proportion for t in gen.sub_terrains.values()), 1.0, places=6)

        # Verify loop_latency_reset(exact_obs_20ms=True) sets only 0/1 obs ticks, 0 wheel lag, and 1..4 leg lag
        class _FakeBuf:
            def __init__(self):
                self.lags = None
            def set_lags(self, val, ids):
                self.lags = val.clone()

        leg_act = types.SimpleNamespace(_delay_buffer=_FakeBuf(), _target_names=["FL_hip_joint"])
        wheel_act = types.SimpleNamespace(_delay_buffer=_FakeBuf(), _target_names=["FL_wheel_joint"])
        fake_env = types.SimpleNamespace(
            num_envs=200, device="cpu",
            scene={"robot": types.SimpleNamespace(_actuators=[leg_act, wheel_act])},
        )
        rst = dt.loop_latency_reset(None, fake_env)
        rst(fake_env, None, p_nominal=0.50, obs_prob=1.0, exact_obs_20ms=True)
        self.assertTrue(torch.all((fake_env._xt_obs_delay_ticks == 0) | (fake_env._xt_obs_delay_ticks == 1)))
        share = float((fake_env._xt_obs_delay_ticks == 1).float().mean())
        self.assertGreater(share, 0.35)
        self.assertLess(share, 0.65)
        self.assertTrue(torch.all(wheel_act._delay_buffer.lags == 0))
        self.assertTrue(torch.all((leg_act._delay_buffer.lags >= 1) & (leg_act._delay_buffer.lags <= 4)))
