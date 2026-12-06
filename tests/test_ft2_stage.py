"""FT2 (docs/finetune/FT2.md): configs FT2a / FT2b = FT1.yaml + the r75 blocks (r75g), lanes off by default (FT1 and every
earlier stage build unchanged), lane helpers, and the robustness gate's selection rule (train/branches/eval_robust.py)."""
import math
import os
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train" / "branches"))
BR = REPO / "configs" / "branches"
R75_KEYS = {"extra_self_clearance", "latency", "slope_terrain", "edge", "brake", "gap"}

from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6  # noqa: E402


def _load(name):
    return yaml.safe_load((BR / name).read_text())


class TestFT2Config(unittest.TestCase):
    def test_ft2a_is_ft1_plus_r75_blocks(self):
        ft1, a = _load("FT1.yaml"), _load("FT2a.yaml")
        self.assertEqual({k: v for k, v in a.items() if k != "speed6"}, {k: v for k, v in ft1.items() if k != "speed6"})
        self.assertEqual(set(a["speed6"]) - set(ft1["speed6"]), R75_KEYS)
        same = {k for k in ft1["speed6"] if k != "impact_relax"}
        self.assertEqual({k: a["speed6"][k] for k in same}, {k: ft1["speed6"][k] for k in same})
        self.assertEqual(a["speed6"]["impact_relax"], {**ft1["speed6"]["impact_relax"],
                                                       "scale_by_term": {"track_lin_vel_x_progress": 0.5}})
        s = a["speed6"]
        self.assertEqual((s["edge"]["box_yaw_p"], s["edge"]["box_min_v"], s["edge"]["box_share"]), (0.0, 2.0, 0.15))
        self.assertEqual(s["gap"], {"enabled": True, "share": 0.8, "cols": ["flat", "random_rough"], "lo": 3.0, "hi": 7.5})
        self.assertEqual(a["fine_tune"], ft1["fine_tune"])   # FT1's own reward scales and frozen forces

    def test_ft2b_differs_only_in_edge_box_lane(self):
        a, b = _load("FT2a.yaml"), _load("FT2b.yaml")
        self.assertEqual(b["speed6"]["edge"], {**a["speed6"]["edge"], "box_share": 0.0})
        self.assertEqual({k: v for k, v in b["speed6"].items() if k != "edge"},
                         {k: v for k, v in a["speed6"].items() if k != "edge"})
        self.assertEqual({k: v for k, v in b.items() if k != "speed6"}, {k: v for k, v in a.items() if k != "speed6"})

    def _build(self, name):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        env = {"XT_E2E_CAP": "7.0", "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json")}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            E.CONFIG_PATH = BR / name
            return E.pbt_env_cfg(play=False)
        finally:
            E.CONFIG_PATH = old
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_ft1_lanes_off(self):
        cfg = self._build("FT1.yaml")
        c = cfg.commands["twist"]
        self.assertEqual((c.gap_share, c.mid_brake_p, c.edge_box_min_v, c.edge_box_share), (0.0, 0.0, 0.0, 0.0))
        self.assertNotIn("loop_latency", cfg.events)

    def test_ft2a_builds_with_lanes(self):
        cfg = self._build("FT2a.yaml")
        c = cfg.commands["twist"]
        self.assertEqual((c.gap_share, c.gap_lo, c.mid_brake_p, c.edge_box_min_v, c.edge_box_share),
                         (0.8, 3.0, 0.5, 2.0, 0.15))
        self.assertFalse(set(c.gap_cols) & set(c.edge_box_cols))   # gap lane never on boxes
        self.assertAlmostEqual(cfg.events["tilt_gravity"].params["low_mu_frac"], 0.2)
        self.assertIn("loop_latency", cfg.events)
        self.assertTrue(cfg.rewards["self_clearance"].params.get("extra_pairs"))
        relax = {n: t.params["relax_scale"] for n, t in cfg.rewards.items() if "relax_scale" in t.params}
        self.assertEqual(relax.pop("track_lin_vel_x_progress"), 0.5)
        self.assertEqual(set(relax.values()), {0.0})
        self.assertAlmostEqual(cfg.rewards["lin_vel_z_l2"].weight, -2.8)   # FT1's G1 x1.4 still applied
        self.assertEqual(float(c.ranges.lin_vel_x[1]), 7.0)               # FT2 clamps at 7 m/s (user 2026-12-06)

    def test_clamp_7_everywhere(self):
        import eval_robust as G
        G.stage_setup("FT2", 7.0)
        self.assertEqual(G.AR.EXPORT[G.AR.EXPORT.index("--vx-max") + 1], "7")   # gate exports with vx <= 7.0
        self.assertEqual(float(s6.gap_command(torch.tensor([6.9]), torch.ones(1), 7.0, 3.0, 7.5)), 7.0)
        doc = (REPO / "docs/finetune/FT2.md").read_text()
        for arm in ("FT2a", "FT2b"):
            self.assertIn(f"launch_finetune.sh {arm} configs/branches/{arm}.yaml $FT1 0.35 400 7 $FT1 42", doc)


class TestLaneHelpers(unittest.TestCase):
    def test_gap_command(self):
        vx = torch.tensor([0.0, -0.3, 3.0, 6.5])
        self.assertTrue(torch.allclose(s6.gap_command(vx, torch.zeros(4), 7.0, 3.0, 7.5), torch.tensor([3.0, 3.0, 6.0, 7.0])))

    def test_downhill_brake_mask(self):
        s10 = math.sin(math.radians(10.0))
        m = s6.downhill_brake_mask(torch.tensor([s10, s10, -s10, s10]), torch.tensor([3.0, 1.0, 3.0, 3.0]),
                                   torch.tensor([0.1, 0.1, 0.1, 0.9]), 0.5, 5.0, 2.0)
        self.assertEqual(m.tolist(), [True, False, False, False])

    def test_slippery_wheel_mask(self):
        m = dt.slippery_wheel_mask(torch.tensor([True, True, False]), torch.tensor([0.1, 0.9, 0.1]), torch.tensor([0, 2, 1]))
        self.assertEqual(m.tolist(), [[False, False, True, True], [False, False, True, False], [False] * 4])


def _m(falls=(30, 30, 100), side=(4, 150), rim=(10, 700), hw=(), speed=6.0, census=None, org=None, yaw=(0.41, 0.21),
       tip=30):
    m = {"falls_screen": falls[0], "runs_screen": 288, "falls_fresh": falls[1], "runs_fresh": 288,
         "falls_lat20": falls[2], "runs_lat20": 288, "std": 1.8,
         "speed": {"0kg@6.0": speed, "10kg@6.0": speed - 0.4}, "org": {"0kg@6.0": speed, "10kg@6.0": speed - 0.4},
         "obstacle": {"cruise55": 3.2, "steer4": 4.0, "stopgo": 2.2}, "audit_pass": 276, "audit_total": 307,
         "audit_fall_scen": [], "audit_selfc_scen": [], "slope_falls": 0, "slope_runs": 72, "thigh_win5s_max": 27.0,
         "hw_failed": list(hw), "wheel_contact": {"onsets": {"side_obs": side[1], "rim_obs": rim[1], "tread_obs": 9000,
                                                             "side_floor": tip},
                                                  "fall_within_2s": {"side_obs": side[0], "rim_obs": rim[0]}},
         "yaw": {"falls": 0, "wz_ratio@4": yaw[0], "wz_ratio@5.5": yaw[1]}}
    if org is not None:
        m["org"] = dict(org)
    if census is not None:
        m["census"] = {"calf_hip": census, "wheel_wheel_same_side": 0, "thigh_trunk": 0, "other": 0}
    return m


class TestRobustGate(unittest.TestCase):
    def setUp(self):
        import eval_robust as G
        self.G = G

    def test_contact_rate(self):
        self.assertAlmostEqual(self.G.contact_rate(_m(side=(4, 150), rim=(10, 700))), 14 / 850)

    def test_falls_must_drop(self):
        s = _m()
        self.assertTrue(any("not below start" in v for v in self.G.vetoes(_m(), s)))
        self.assertEqual(self.G.vetoes(_m(falls=(20, 20, 80), side=(1, 150), rim=(2, 700)), s), [])

    def test_contact_rate_veto_and_hw(self):
        s = _m(hw=["CMB_07"])
        v = self.G.vetoes(_m(falls=(20, 20, 80), side=(10, 150), rim=(10, 700), hw=["HSS_03", "WFR_26"]), s)
        self.assertTrue(any("contact -> fall" in x for x in v))
        self.assertTrue(any("HSS_03" in x for x in v) and not any("WFR_26" in x for x in v))

    def test_speed_loss_veto(self):
        v = self.G.vetoes(_m(falls=(20, 20, 80), side=(1, 150), rim=(2, 700), speed=5.7), _m())
        self.assertTrue(any(x.startswith("speed") for x in v))

    def test_choose_fewest_falls_then_contact_then_census(self):
        s = _m()
        c = {"FT2a_300": _m(falls=(20, 20, 80), side=(1, 150), rim=(2, 700), census=150),
             "FT2a_399": _m(falls=(20, 20, 80), side=(0, 150), rim=(2, 700), census=200),
             "FT2b_399": _m(falls=(25, 20, 80), side=(0, 150), rim=(0, 700), census=100)}
        best, rows = self.G.choose(c, s)
        self.assertEqual(best, "FT2a_399")
        self.assertEqual(rows["FT2b_399"]["vetoes"], [])


GOOD = dict(falls=(20, 20, 80), side=(1, 150), rim=(2, 700))


class TestNoStallsNoRegressions(unittest.TestCase):
    def setUp(self):
        import eval_robust as G
        self.G = G
        G.CAP[0] = 7.0

    def test_stall_veto(self):
        s = _m(org={"10kg@5.0": 5.4, "0kg@5.0": 5.6})
        v = self.G.vetoes(_m(**GOOD, org={"10kg@5.0": 3.4, "0kg@5.0": 5.6}), s)
        self.assertTrue(any("STALL" in x for x in v))

    def test_fall_in_a_speed_cell_is_a_veto(self):
        s = _m(org={"10kg@7.0": 5.6})
        self.assertTrue(any("fell" in x for x in self.G.vetoes(_m(**GOOD, org={"10kg@7.0": None}), s)))

    def test_tracking_closer_than_start_is_not_a_loss(self):
        s = _m(org={"0kg@3.0": 3.26, "10kg@3.0": 3.12})          # the start overshoots a 3.0 command
        v = self.G.vetoes(_m(**GOOD, org={"0kg@3.0": 3.01, "10kg@3.0": 2.97}), s)
        self.assertFalse([x for x in v if x.startswith("org")])
        v = self.G.vetoes(_m(**GOOD, org={"0kg@3.0": 2.70, "10kg@3.0": 3.12}), s)
        self.assertTrue([x for x in v if x.startswith("org")])

    def test_cap_clamps_the_target(self):
        s = _m(org={"0kg@7.5": 6.70})                             # cap 7.0: target 7.0, not 7.5
        self.assertFalse([x for x in self.G.vetoes(_m(**GOOD, org={"0kg@7.5": 6.95}), s) if x.startswith("org")])

    def test_yaw_tip_census_lat20(self):
        s = _m(census=150)
        v = self.G.vetoes(_m(falls=(20, 20, 103), side=(1, 150), rim=(2, 700), yaw=(0.30, 0.21), tip=60,
                             census=250), s)
        self.assertTrue(any(x.startswith("yaw wz_ratio@4") for x in v))
        self.assertTrue(any("tipped" in x for x in v))
        self.assertTrue(any("census self-contacts" in x for x in v))
        self.assertTrue(any(x.startswith("+20 ms falls") for x in v))

    def test_downhill_target(self):
        s = _m(hw=["CMB_07", "WFR_25", "WFR_26"])
        self.assertTrue(any("downhill" in x for x in self.G.vetoes(_m(**GOOD, hw=["CMB_07", "WFR_25"]), s)))
        self.assertFalse(any("downhill" in x for x in self.G.vetoes(_m(**GOOD, hw=["CMB_07", "WFR_26"]), s)))
        self.assertTrue(set(self.G.HW_DOWNHILL) <= set(self.G.HW_SCEN))


def _rows(n=400, ep=850.0, fell=0.0, reward=90.0, value=0.8, std=1.82, nf_its=(), lanes=True):
    rows = {}
    for i in range(n):
        late = i >= n - 20
        rows[i] = {"Train/mean_reward": reward if not late else reward * 0.4 if reward < 0 else reward,
                   "Train/mean_episode_length": ep, "Loss/value": value, "Policy/mean_std": std,
                   "Episode_Termination/fell_over": fell if late else 0.0, "Episode_Termination/self_collision": 0.5,
                   "Loss/anchor": 0.005, "Episode_Reward/track_lin_vel_x_exp": 0.7,
                   "Episode_Termination/nonfinite_obs": 0.05 if i in nf_its else 0.0}
        if lanes:
            rows[i].update({"Curriculum/launch/share": 0.05, "Curriculum/launch/brake_share": 0.004 if i > 10 else 0.0,
                            "Curriculum/loop_latency/obs_delay_share": 0.5})
    return rows


class TestTrainingCheck(unittest.TestCase):
    def setUp(self):
        import check_training as C
        self.C = C

    def test_healthy(self):
        r = self.C.check(_rows(nf_its=(120,)), lanes=True)
        self.assertTrue(r["ok"])
        self.assertTrue(any("nonfinite" in w for w in r["warn"]))

    def test_collapse_and_falls(self):
        rows = _rows(fell=0.3)
        for i in range(380, 400):
            rows[i]["Train/mean_episode_length"] = 300.0
        r = self.C.check(rows)
        self.assertFalse(r["ok"])
        self.assertTrue(any("episode length" in h for h in r["hard"]) and any("fell_over" in h for h in r["hard"]))

    def test_nan_and_frequent_nonfinite(self):
        rows = _rows(nf_its=tuple(range(100, 140)))
        self.assertFalse(self.C.check(rows)["ok"])
        rows = _rows()
        rows[200]["Loss/value"] = float("nan")
        self.assertFalse(self.C.check(rows)["ok"])

    def test_lanes_never_fired(self):
        r = self.C.check(_rows(n=25, lanes=False), lanes=True)
        self.assertEqual(len([w for w in r["warn"] if "lane never fired" in w]), 3)


if __name__ == "__main__":
    unittest.main()
