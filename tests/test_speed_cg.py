"""Stage S4V (speed after slopes, SLOPE_PLAN.md 10) and the horizontal CG guard on contact points projected along
gravity (approved plan, 2026-11-30): geometry, the same-side clearance floor, the S4V environment and stage wiring,
and S4V's acceptance rule."""
import math
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc  # noqa: E402


class TestGravityProjection(unittest.TestCase):
    def test_vertical_gravity_is_world_xy(self):
        p = torch.tensor([[0.3, -0.2, 0.5], [1.0, 2.0, -3.0]])
        self.assertTrue(torch.allclose(dt.gravity_plane_coords(p, torch.tensor([0.0, 0.0, -9.81])), p[:, :2]))

    def test_points_along_gravity_coincide(self):
        th = math.radians(30.0)
        g = torch.tensor([-9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)])
        a = torch.tensor([[0.2, 0.1, 0.4]])
        b = a + 0.7 * g / 9.81                      # same point moved along gravity
        self.assertTrue(torch.allclose(dt.gravity_plane_coords(a, g), dt.gravity_plane_coords(b, g), atol=1e-6))

    def test_contact_points_shift_uphill(self):
        th = math.radians(30.0)
        n = torch.tensor([[-math.sin(th), 0.0, math.cos(th)]])   # slope rising along +x
        axle = torch.zeros(1, 4, 3)
        cp = dt.wheel_contact_points(axle, n, 0.086)
        self.assertAlmostEqual(float(cp[0, 0, 0]), 0.086 * math.sin(th), places=6)   # 4.3 cm uphill
        flat = dt.wheel_contact_points(axle, torch.tensor([[0.0, 0.0, 1.0]]), 0.086)
        self.assertTrue(torch.allclose(flat[..., :2], axle[..., :2]))                 # flat: same xy as the axle


class TestClearanceFloor(unittest.TestCase):
    def test_same_side_mask(self):
        names = ["FL_wheel_collision~RL_wheel_collision", "FR_calf_collision1~RR_calf_collision2",
                 "FL_wheel_collision~FR_wheel_collision", "FL_thigh_collision1~trunk_collision",
                 "FL_calf_collision1~FL_hip_collision"]
        self.assertEqual(sc.same_side_mask(names).tolist(), [True, True, False, False, False])

    def test_floor_penalty(self):
        f = lambda g: float(sc.floor_penalty(torch.tensor([[g]]), 0.04, 0.05, 10.0)[0])  # noqa: E731
        self.assertEqual(f(0.08), 0.0)                       # free above 5 cm
        self.assertAlmostEqual(f(0.045), 0.25, places=6)     # quadratic 5 -> 4 cm
        self.assertAlmostEqual(f(0.04), 1.0, places=6)
        self.assertAlmostEqual(f(0.02), 1.0 + 10.0 * 0.25, places=6)   # steep below the floor


class TestStages(unittest.TestCase):
    def _cfg(self, stage):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            return E.e2e_env_cfg(stage)
        finally:
            E.CONFIG_PATH = old

    def test_cg_contact_from_s4s_only(self):
        s4, s4s = self._cfg("S4"), self._cfg("S4S")
        for n in ("cg_circle", "cg_rate", "cg_outside"):
            self.assertNotIn("contact", s4.rewards[n].params)
            self.assertTrue(s4s.rewards[n].params.get("contact"))

    def test_s4v_env(self):
        P = rp.load_cfg()
        s4s, v = self._cfg("S4T"), self._cfg("S4V")   # S4V is built on S4T (2026-12-01)
        self.assertEqual(list(v.observations["actor"].terms), list(s4s.observations["actor"].terms))
        self.assertEqual(list(v.observations["critic"].terms), list(s4s.observations["critic"].terms))
        self.assertIn("track_lin_vel_x_wide", v.rewards)
        self.assertEqual(v.commands["twist"].acs_delta, 1.0)
        if P["speed"]["same_side"].get("enabled", True):
            self.assertEqual(v.rewards["self_clearance"].params["same_side"],
                             {k: x for k, x in P["speed"]["same_side"].items() if k != "enabled"})
        else:   # G picked 2026-12-01: today's 2 cm rule (test_same_side_switch_off covers the switch)
            self.assertNotIn("same_side", v.rewards["self_clearance"].params)
        self.assertNotIn("same_side", s4s.rewards["self_clearance"].params)
        self.assertEqual("thigh_drive" in v.rewards, float(P["speed"]["thigh_drive"]["weight"]) > 0)
        self.assertIs(v.rewards["stand_hold"].func, dt.stand_hold)                   # S4T terms carried into S4V
        self.assertIn("tilt_gravity", v.events)

    def test_same_side_switch_off(self):
        import yaml, tempfile
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        P = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
        P["speed"]["same_side"]["enabled"] = False
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(P, f)
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = Path(f.name)
            v = E.e2e_env_cfg("S4V")
        finally:
            E.CONFIG_PATH = old
        self.assertNotIn("same_side", v.rewards["self_clearance"].params)   # today's 2 cm rule

    def test_s4v_stage_env(self):
        P = rp.load_cfg()
        st = {"stages": {"S1": {"cap": 4.19}, "S4T": {"selected": "/x/S4T/model_2000.pt"}}}
        e = rp.stage_env(P, st, "S4V", check=False)
        self.assertEqual(float(e["XT_E2E_CAP"]), float(P["speed"]["cap"]))
        self.assertEqual((e["XT_ANCHOR_BETA"], e["XT_ANCHOR_CKPT"]), ("0.3", "/x/S4T/model_2000.pt"))
        self.assertEqual(e["XT_E2E_CARRIED"], str(rp.PIPE / "S4T" / "carried_ranges.json"))
        names = [s["name"] for s in P["stages"]]
        self.assertEqual(names[-3:], ["S4S", "S4T", "S4V"])
        self.assertIn("S4V", P["gates"]["slope_stages"])

    def test_s4v_accepts(self):
        P = rp.load_cfg()
        ref = {"sel_falls": 9, "sel_runs": 288, "slope_falls": 4}
        ok = {"sel_falls": 11, "sel_runs": 288, "slope_falls": 5, "same_side_gap_min": 0.045}
        self.assertTrue(rp.s4v_accepts(P, ref, ok, 4.3, 5.5)[0])
        self.assertFalse(rp.s4v_accepts(P, ref, {**ok, "sel_falls": 40}, 4.3, 5.5)[0])        # falls worse
        self.assertFalse(rp.s4v_accepts(P, ref, {**ok, "slope_falls": 9}, 4.3, 5.5)[0])       # slopes worse
        self.assertFalse(rp.s4v_accepts(P, ref, {**ok, "same_side_gap_min": 0.03}, 4.3, 5.5)[0])   # gap < 4 cm
        self.assertFalse(rp.s4v_accepts(P, ref, ok, 4.3, 4.35)[0])                            # no speed gain
        self.assertTrue(rp.s4v_accepts(P, {**ref, "ww_events": 27}, {**ok, "ww_events": 35}, 4.3, 5.5)[0])   # within noise
        self.assertFalse(rp.s4v_accepts(P, {**ref, "ww_events": 27}, {**ok, "ww_events": 45}, 4.3, 5.5)[0])  # 45 > 27+2*sqrt(28)+2

    def test_same_side_gap_from_audit(self):
        a = {"results": {"x": {"min_same_side_clear_m": 0.05}, "y": {"min_same_side_clear_m": 0.042}, "z": {}}}
        self.assertAlmostEqual(rp.same_side_gap(a), 0.042)


if __name__ == "__main__":
    unittest.main()


class TestGateLast(unittest.TestCase):
    """gates.gate_last (user 2026-12-01): S4T / S4V also gate their last checkpoint (model_1999 / model_1000)."""

    def test_config_and_points(self):
        P = rp.load_cfg()
        self.assertEqual(P["gates"]["gate_last"][-2:], ["S4T", "S4V"])
        ck = {n: Path(f"m{n}") for n in (100, 500, 1000, 1500, 1900, 1999)}
        self.assertEqual(rp.end_gate_points(ck, 500, 2000, step=False), [500, 1000, 1500])
        self.assertEqual(rp.end_gate_points(ck, 500, 2000, step=True), [500, 1000, 1500, 1999])


class TestSpeedProgress(unittest.TestCase):
    """gates.speed_progress (user 2026-12-01): faster at cmd 6.0 counts as progress only if stability holds."""

    def test_rule(self):
        P = rp.load_cfg()
        sp = {("S4V", 500): 4.4, ("S4V", 1000): 4.7, ("S4V", 1500): 4.75}
        old = rp.speed_at
        try:
            rp.speed_at = lambda g, cmd: sp[(g["stage"], g["iter"])]
            b = {"stage": "S4V", "iter": 500, "falls": 1, "runs": 72, "slope_falls": 0}
            n = {"stage": "S4V", "iter": 1000, "falls": 6, "runs": 72, "slope_falls": 0}
            self.assertTrue(rp.gate_speed_progress(P, "S4V", n, b))                                # +0.3, falls not sig. worse
            self.assertFalse(rp.gate_speed_progress(P, "S4V", {**n, "falls": 20}, b))              # falls significantly worse
            self.assertFalse(rp.gate_speed_progress(P, "S4V", {**n, "slope_falls": 1}, b))         # slopes worse
            self.assertFalse(rp.gate_speed_progress(P, "S4V", {**n, "iter": 1500}, {**b, "iter": 1000}))   # +0.05 < 0.1
            self.assertFalse(rp.gate_speed_progress(P, "S4T", n, b))                               # other stages unchanged
        finally:
            rp.speed_at = old


class TestTurnHoldGate(unittest.TestCase):
    """curriculum_till_speed J3: turning / slope-hold battery in S4T / S4V gates and selection tie-break; T4."""

    def test_summary(self):
        R = {"syaw0_turn3_up_0kg": {"wz_ratio": 0.8}, "syaw15_turn3_up_0kg": {"wz_ratio": 0.6},
             "syaw25_turn3_across_10kg": {"wz_ratio": 0.2}, "syaw0_spin_+1_0kg": {"wz_ratio": 1.0},
             "syaw25_spin_-1_0kg": {"wz_ratio": -0.9, "fell": True},
             "syaw25_hold_up_0kg": {"hold_speed_mps": 0.42}, "syaw0_hold_up_0kg": {"hold_speed_mps": 0.0}}
        s = rp.summarize_turn_hold(R)
        self.assertEqual(s["yaw_falls"], 1)
        self.assertAlmostEqual(s["turn_ratio_flat"], 0.8)
        self.assertAlmostEqual(s["turn_ratio_slope"], 0.4)
        self.assertAlmostEqual(s["spin_ratio"], 0.95)
        self.assertAlmostEqual(s["hold_max_mps"], 0.42)

    def test_selection_key(self):
        a = {"sel_falls": 5, "slope_falls": 0, "yaw_falls": 0, "hold_max_mps": 0.40, "turn_ratio_slope": 0.6, "sel_cruise_v": 4.0}
        b = {**a, "hold_max_mps": 0.20}                    # same falls, holds better
        c = {**a, "sel_falls": 4, "hold_max_mps": 0.60}    # fewer falls wins first
        self.assertEqual(min([a, b], key=rp.selection_key), b)
        self.assertEqual(min([a, b, c], key=rp.selection_key), c)
        self.assertEqual(min([a, {**a, "turn_ratio_slope": 0.8}], key=rp.selection_key)["turn_ratio_slope"], 0.8)
        old = {"sel_falls": 5, "sel_cruise_v": 4.0}        # stages without the battery: falls, then cruise
        self.assertEqual(min([old, {**old, "sel_cruise_v": 4.1}], key=rp.selection_key)["sel_cruise_v"], 4.1)

    def test_config(self):
        P = rp.load_cfg()
        self.assertEqual(P["gates"]["turn_hold"]["stages"], ["S4T", "S4V"])
        self.assertEqual(P["gates"]["gate_last"], [s["name"] for s in P["stages"]])   # T4: every stage

class TestAcceptOverride(unittest.TestCase):
    def test_override_recorded(self):
        P = rp.load_cfg()
        self.assertIn("accept_override", rp.stage_spec(P, "S4V"))
        st = {"stages": {"S4V": {}}, "events": []}
        old = (rp.s4v_accepts, rp.save_state, rp.log, rp.top_speed_0kg)
        try:
            rp.s4v_accepts = lambda *a: (False, "wheel contacts")
            rp.save_state = lambda s: None
            rp.log = lambda s, m: s["events"].append(m)
            import json as _j
            info = {"selected_iter": 1, "winner": {}}
            st["stages"] = {"S4V": dict(info), "S4T": dict(info)}
            orig_load = _j.load
            _j.load = lambda f: {"stage": "x", "iter": 1}
            rp.top_speed_0kg = lambda g: 5.0
            import builtins
            orig_open = builtins.open
            builtins.open = lambda *a, **k: None
            try:
                P2 = {**P, "gates": {**P["gates"], "s4v_ww": False}}
                rp.apply_accept(P2, st, "S4V", "S4T")
            finally:
                builtins.open = orig_open; _j.load = orig_load
        finally:
            rp.s4v_accepts, rp.save_state, rp.log, rp.top_speed_0kg = old
        s = st["stages"]["S4V"]
        self.assertTrue(s["accepted"]); self.assertEqual(s["accept_rule_failed"], "wheel contacts")
        self.assertIn("USER OVERRIDE", st["events"][-1])
